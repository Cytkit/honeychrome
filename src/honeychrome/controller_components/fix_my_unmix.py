"""
fix_my_unmix.py
---------------
Fix My Unmix: corrects the part of a reference-spectrum error that lies
inside the row space of the spectra, from fully stained samples, using the
fact that a marker-negative population must read zero in every channel it is
negative for. Developed from AutoSpectral's ``fix.my.unmix()``. Numerics
only, no Qt; the experiment-level run (sample groups, unstained match,
storage) is ``spectral_correction.py``.

It complements row-shape corrections from single-stain controls, which
cannot see in-span error.

Background
    Every event is unmixed by the main app's per-cell AF
    (``autospectral_functions.apply_af_unmixing``: the positivity-weighted AF
    choice with the profile's negative envelope, saturated detectors
    re-fitted, no positivity prior on the fluorophores) with the AF library
    assigned to its own sample (``project_events``); samples run together
    keep their own libraries (``concatenate``). ``Background`` holds the
    fixed background row of the design (the AF mean) and every AF spectrum
    the events were unmixed with.
Phase one
    Residual spillover, pair by pair. For every source fluorophore, its
    clearly positive events are those above both the spread-scaled
    unstained threshold and the upper bound of the sample's own negative
    population in that channel (its mode plus the mirrored lower tail,
    ``negative_bound``), which excludes the tilted tail of a collinear
    negative population. For every other channel a Huber line is fitted
    through those events that are negative for the channel, anchored at the
    robust centre of the source-negative bulk (``anchored_slopes``): the
    bulk fixes the origin but not the slope. Target negativity is a band
    around the current line, after a first one-sided pass, so the source's
    own cell-to-cell variation is trimmed on both sides; negativity is
    re-decided with the current slope removed (``max_mask_passes``).

    Each coefficient earns a trust weight from a prior variance (spectral
    variants propagated through the unmixing matrix) against the binned
    envelope's or the fit's standard error, from the agreement between the
    envelope and median slopes, from its agreement with a joint lasso of the
    channel over every other fluorophore (``glasso_check``), from how many
    clearly positive source events the sample has beyond the unstained
    sample's rate (``source_events_low`` to ``source_events_high``), and
    from the share of the source's positive population it leaves (or newly
    pushes, ``hypernegative_rule``) below the channel's negative boundary.
    With ``glasso_warm`` the lasso is fitted after the pair slopes and its
    first negativity mask has them removed: without it, a source whose
    positive residual spillover lifts its positive events above the target's
    boundary is missing from the lasso's fit, the lasso returns zero or the
    wrong sign and the agreement zeroes the trust of a well-fitted slope.
    With ``line_start='refused'`` a pair the masked fit refuses (no slope,
    or too few target-negative events among the source's brightest third)
    is looked at without the mask. A spectral error moves every event of
    the source along one line through the origin, so a large one lifts all
    of them above the target's boundary and leaves the fit no negative
    events to start on, while a marker expressed on some of the cells
    leaves a group at zero and adds a second one. The line the source's
    events lie on (the half-sample mode of target / source,
    ``line_through_events``) becomes the fit's starting slope when at least
    ``line_min_share`` of the events are within ``line_band`` noise SDs of
    it, at most ``line_zero_ratio`` of that share are within the band of
    zero, and the slope is at least ``line_min_slope``. The anchored fit
    then gives the coefficient and its standard error as for any pair, and
    every later test applies to it. Two dyes always present together in a
    near-constant proportion look the same as an error; the plausibility
    bounds and phase two's gates are what stand against that.
    Where only part of a source's events follow the line (a tandem broken
    down more on some cells than on others), its whole slope leaves the
    rest below the target's negative boundary and the hypernegative check
    takes all its trust. With ``line_backoff`` (parts of the slope, tried
    in the order given) the first part the check lets through is taken in
    its place: a partial correction, right for none of the cells exactly
    and closer for most.
    ``hypernegative_rule='weight'`` replaces the fixed shares by a weight
    read on the scale of each event's own noise. Spread alone leaves some
    of a bright dye's cells below zero in a neighbouring channel, more of
    them the brighter the cells and the larger that dye's spread into the
    channel, so a fixed share is too strict for some pairs and too lenient
    for others. Each event's value in the channel is divided by the noise
    SD expected for it (the channel's negative population and the source's
    spread at the event's brightness), and the share of the source's
    events more than ``hypernegative_k`` SDs below zero is compared with
    its reference: the share before any coefficient of the run was taken
    out, or the share a normal distribution gives for the events not above
    zero once the coefficient is, whichever is greater. The excess over the
    reference is counted in its binomial standard error (few events allow
    more) or ``hypernegative_floor``, whichever is greater; trust is full
    up to ``hypernegative_low`` of those and none from
    ``hypernegative_high`` (``tail_weight``). A coefficient that loses
    trust is not dropped: the largest part of it that keeps full trust is
    taken (a tandem broken down more on some cells than on others gets the
    part that is right for the least broken-down cells).
    The noise SD of an event in a target channel (``pair_sd``) is the
    target's negative variance plus the spread the source adds at the
    event's brightness. ``pair_noise`` ({'line', 'square'}: source x
    target) gives that spread as fitted on the single-stain controls with
    a term in brightness and a term in brightness squared (handed over by
    the controller when ``fitted_noise`` is on); without it the spread
    matrix alone is used. It scales the line start, the
    hypernegative weight, the proportion check and the co-expression gate;
    with ``fitted_boundaries`` (on) the per-event positive and negative
    boundaries as well.
    With ``tandem_majority`` (a share, 0.75; 0 is off) a tandem's coefficient
    into its parent is read from the tandem's own cells alone. A tandem
    that has broken down emits its parent's light in proportion to its
    own, and the single-stain control cannot show by how much the sample's
    cells do. Where at least that share of the tandem's cells lie on one
    line through the origin (``majority_line``), with their parent over
    tandem ratio no wider than ``tandem_majority_width`` about it, the
    line's slope is the coefficient and the pair's other tests are left
    out: the cells that do not share the proportion (a population whose
    tandem is intact) are then pushed below zero in the parent, which is
    the price of correcting the rest. A line too shallow to act on
    (under ``line_min_slope``, or fewer than ``tandem_majority_clear`` of
    the cells' own SDs from zero, so that the cells on it cannot be told
    from cells without breakdown) is not taken, and the pair is fitted as
    any other. Once a tandem's line has been taken in a run
    (``majority_taken``), the decision is kept for the rest of the run: a
    later line of at least ``line_min_slope`` is taken as well (what a low
    trust left of the first), and with ``tandem_majority_parent_first``
    phase two offers the tandem's parent-fraction row before its
    re-measured and back-solved rows; otherwise the pair is settled with no
    coefficient, whether or not a line is found again, so that the cells
    pushed below zero are not fitted and the correction undone; phase
    two's co-expression gate leaves the parent's part of that tandem's
    row in; and ``smooth_fix`` adopts the tandem's parent-fraction row
    whole in the round that accepts it, the line being read from most of
    the tandem's cells and not from a noisy re-measurement.
    ``tandem_majority_below`` (a slope, 0.003; 0 is off) keeps a settled tandem
    open to one more correction: a later line that runs below zero in the
    parent by at least this slope is taken. Cells cannot hold less than
    none of the parent, so such a line says that the control still has
    more breakdown than the sample's cells. It shows on the brightest
    cells, where a fraction of a percent of the tandem's light is many
    times the noise. With ``tandem_majority_whole`` (on) the rows of tandems
    whose line was taken are not shrunk toward their control
    (``row_shrink_trust``), the control being what the line corrects.
    With ``proportion_check`` a measured lean loses its trust when the
    source's cells do not share it: an error moves every cell by the same
    proportion of its brightness, so with the lean taken out the cells lie
    within ``line_band`` noise SDs of zero. Trust falls from full at
    ``line_min_share`` of the cells there to none at half that share.
    With ``hypernegative_dominant`` only events the source dominates are
    judged, so another dye's error, which makes its events read positive for
    the source, does not count against the source's coefficient.
    The optional AF gate (``af_gate``) drops a source's step when the change
    it implies for that row looks like an AF spectrum. The spillover matrix
    is updated by the trust-damped error and decayed toward zero where
    trust is weak, until the ``convergence_quantile`` of the off-diagonal
    error (``stop_rule='all'``) or of the step applied (``'applied'``) falls
    below ``convergence_threshold`` (with ``'settled'``: the error of every
    coefficient with at least ``stop_trust`` trust, for ``stop_confirm``
    iterations in a row, so slopes too weakly trusted ever to finish do not
    hold phase one open), or delta stalls (``stall_rule``: its
    3-iteration trend rises, or it sets no new minimum for
    ``stall_patience`` iterations). ``seed_streams`` gives every random
    draw its own generator keyed by (seed, purpose, fluorophore), so a
    change in one population's count moves no other draw.
Phase two
    Each changed fluorophore's signature (``phase_two_rows``) is re-measured
    from background-subtracted raw data of the events it dominates
    (``extract_raw_signature``) and adopted only if it passes every gate.
    The abundances fitted jointly with the signature are those of the dyes
    present in that population (``phase_two_active='present'``: above their
    boundary in a share of its events, correlated with the target, or with
    a mean |abundance| of a fraction of their boundary), so a population of
    a few hundred events still gets a joint fit; with ``'all'`` every panel
    abundance is a regressor and a small population falls back to a fit
    with every other row held at its spectrum, which books any co-expression
    or skew of those rows against the target (``phase_two_fallback`` adopts
    that row, phase one's back-solved row, or rejects it). Because the
    regressors are the phase-one-compensated abundances, the in-span part of
    a re-measured row is the back-solved phase-one row plus noise;
    With ``coexpression_gate`` a candidate row is first read against two
    signs of a second marker on the dye's cells taken for an error. A
    spectrum error puts the same proportion of false signal on every cell,
    so in the channel of a dye the row's change is made of, the cells lie
    on one line through zero; a marker expressed at its own level on each
    cell does not, and where fewer than ``line_min_share`` of the cells
    lie on the line (``line_through_events``) that dye's part of the
    change is taken out of the candidate. The change read is the whole
    one, from the reference row the run started with and in amounts of the
    reference rows, so that parts too small to be read in one step cannot
    add up over steps unread; a dye's part is read from
    ``coexpression_min_amount`` of the row's own signal. A real error along a dye that is
    always on the same cells at its own level is given up with it: these
    cells cannot tell the two apart.
    ``phase_two_adopt='combined'`` adopts phase one's own row plus the part
    of the re-measured row that lies outside the span of the present rows
    (``combined_part``), which the back-solved row cannot hold.
    ``phase_two_adopt='backsolved'`` adopts phase one's own row when the
    candidate passes. When the re-measured row fails a gate that says
    nothing against the row itself (``rescue_reasons``: leakage,
    conditioning, or no fit) and phase one's evidence for the row is strong
    (``rescue_min_weight``), the back-solved row is tried as a second
    candidate through the same box, AF, angle, conditioning and leakage
    gates (``phase_two_rescue='backsolved'``). A tandem fluorophore whose
    parent is in the panel (``tandems``, from the fluorophore database's
    ``tandem.parent``) has a third candidate when the others fail: its
    starting row with only its parent fraction changed, by phase one's
    tandem-to-parent coefficient when that is at least
    ``tandem_min_coefficient`` (``tandem_candidate``). Breakdown emits the
    parent, and a reference with more breakdown than the sample carries
    too much of it, so the parent direction is the expected one: the
    candidate passes the angle, conditioning and leakage gates but not the
    plausibility box. The leakage gate sums the off-target medians of the
    row's own population over the channels that population is negative for
    (``leakage_channels='negative'``: fewer than half its events above the
    channel's boundary); a marker expressed on the same cells is not
    leakage, and would otherwise swamp the residual the row corrects. A
    candidate passes only if it lowers that leakage to at most
    ``1 + leakage_margin`` of what it was (0.9 by default): a change that
    leaves the off-target signal as it was is not taken. The
    optional residual gate
    compares the OLS residual of the fluorophore's positive events before
    and after the change; with the whole panel in the design it is blind to
    the in-span part of a change by construction. With
    ``residual_gate='restricted'`` each of the row's own events is unmixed
    with the background, the row and only the dyes present on that event:
    among so few rows an error the whole panel would absorb is left in the
    residual, and a dye some of the events carry is not left in it as noise.
    A dye is present on an event when it is above its boundary both as the
    event is unmixed now and as it is unmixed with the candidate in the
    panel, so the false signal a wrong row gives its neighbours, which a
    right candidate removes, does not count as a dye and take the error up,
    and a false signal the candidate itself creates is left in the residual
    against it. Without an AF background (beads), the mean of the unstained
    sample's events stands in as the background row, or the particles' own
    signal would be booked to whichever row takes it up best. The events are split into ``restricted_folds`` parts; each
    part is scored with the candidate fitted on the others, so every event
    is scored by a row it had no say in and the row is fitted on nearly all
    of the events. Each event gives the change of its squared residual from
    the present row to the candidate, and the candidate passes only if the
    mean change is negative by at least ``restricted_min_z`` of its own
    standard errors: a fall beyond what the events' noise gives by chance,
    whatever its size. A candidate not fitted on these events (phase one's
    own row, the parent-fraction row) is scored on all of them as it is,
    and a row with too few events to score is not blocked.
Plausibility bounds
    A detector of a row may change by at most ``plausibility_ratio`` x its
    value in the reference row (the spectra the run, or ``smooth_fix``'s
    rounds, started from) or ``plausibility_floor``, whichever is greater
    (defaults 1 and 0.01: a value can at most double, a detector with no
    signal can gain 1% of the peak). Real bead-to-cell errors fit inside
    this box; a dim marker co-expressed on a dye's cells, or AF taken up
    by it, does not, because it adds signal where the dye had none. Phase
    one takes the part of each back-solved row outside the box back out of
    its coefficients by least squares over the other rows (to the bound),
    so a contaminated coefficient stops steering phase two's regressors;
    phase two rejects a row with more than ``plausibility_reject`` of its
    change (norm) out of bounds ('implausible') and resets the detectors
    out of bounds of the row it adopts to the reference value
    (``plausibility_reset``; else to the bound). With ``tandem_parent_free``
    a tandem's coefficient into its parent is outside phase one's bounds, as
    the parent-fraction candidate is outside phase two's: breakdown adds the
    parent's whole spectrum, signal where the tandem had none included, and
    bounding it holds the coefficient back before the candidate can use it.
    The box bounds back-solved rows, not single pair coefficients or whole
    phase-one steps: bounding those holds back real corrections.
Shared directions (off by default)
    ``shared_direction``: when mutually unrelated sources (cosine below
    ``shared_cosine``) carry coefficients of the same sign into one channel,
    and each source's whole row change points at that channel's dye
    (``shared_alignment``), the dye is more likely expressed on their cells
    than every one of their rows wrong in the same way: each such
    coefficient's fixed point is shrunk by (number of unrelated sources) **
    -``shared_power``. Bead-to-cell errors share directions too (systematic
    bead differences), so the check costs real corrections there.
AF penalty (off by default)
    ``af_penalty``: a source's step is damped when its row change is more
    AF-like (squared cosine to the nearest AF spectrum) than the dye itself
    by more than ``af_penalty_margin``, to nothing ``af_penalty_width``
    further on, so an AF-like dye may still move in AF-like directions.
AF trend
    ``af_trend``: where the AF fit of a cell is imperfect, what it leaves
    is read as a little of several fluorophores at once, more of it the
    more autofluorescent the cell. Two fluorophores that both follow the
    AF level this way rise together, and a marker carried by the more
    autofluorescent cells then looks as if it leaned into the other. Each
    fluorophore's trend with the event's AF amount (``af_scale``) is read
    on the unstained sample, where no dye is present (``af_trend_slopes``),
    and taken out of the stained and the unstained abundances before
    phase one measures any pair, in every iteration. The source log gives
    each fluorophore's trend (``af_trend``) and, measured only, the slope
    of the AF amount against the fluorophore's brightness on its own
    positive events (``af_lean``). One trend per fluorophore for the whole
    run: events unmixed with different AF spectra are not told apart.
AF exclusion (off by default)
    ``af_exclude`` (a number of directions; 0 off): the change a row is
    judged and adopted with keeps no part along the leading directions of
    the AF spectra the events were unmixed with. AF left on a dye's cells
    (the cells that carry a marker need not have the AF the library was
    built on) reads as an error of the dye's row along those directions;
    a real error that happens to lie along them is given up with it.
Fluorophores kept fixed
    ``fixed_fluorophores`` names rows that are never corrected: a fixed
    fluorophore is no pair's source in phase one (no evidence is gathered
    and its off-diagonal spillover stays zero, so its back-solved row is its
    spectrum) and phase two leaves its spectrum as it is ('fixed'). It still
    counts as a target channel, as a lasso regressor and in the background.
    With ``exclude_fixed_targets`` (off by default) a fixed fluorophore is 
    also no pair's target channel, no lasso target or regressor and no 
    phase-two leakage target: it stays in the design, the background and the
    dominance of events, so its signal is still unmixed, but evidence in its
    channel never changes another row.
Smooth updates
    ``smooth_fix`` runs Fix My Unmix in rounds on fresh subsamples. With
    ``smooth_mode='damped'`` each round starts from the current spectra and
    moves them a step 1 / (round + 1) toward its result, so a subsample's
    noise is averaged rather than adopted. With ``'consensus'`` every round
    runs from the starting spectra on its own subsample, and a row is
    adopted as the mean of the rounds that accepted it only when at least
    ``consensus_min_rounds`` of them did and their mean angle to that mean
    is at most ``consensus_max_spread`` of the move it makes: only
    corrections the rounds agree on are kept. The Spectral Correction page
    uses smooth updates unless ``smooth_updates`` is switched off.
    With ``smooth_step='row'`` a damped step shrinks with the steps the row
    itself has taken, so a row first accepted in a late round still takes
    a whole step. ``relax_from`` and ``relax_settings`` change settings from
    a given round on. By default the first five rounds run under every
    gate of phase two; from round six the gates are lifted (``GATES_LIFTED``)
    and every row adopts the combined row, so errors the gates held back
    are taken once the rows the gates accept have settled.

The pair slopes run in a compiled kernel (``bundled_plugins/
fix_my_unmix_kernel.cpp``, built by ``build_fix_my_unmix_kernel.py``) when it
is present, else in numpy, with the same results. Each source's pair slopes
(``envelope_slopes_indexed``) read the events in place through the kernel
instead of numpy copies, with numpy's numbers (``pair_kernel``, on by
default). Two further parts of phase one run there, also on by default:
the proportion check and hypernegative weight of every candidate
coefficient (``check_kernel``, numpy's numbers), and the joint lasso
(``lasso_kernel``), whose numbers are numpy's to about 1e-13 with the
lasso path solved tightly, as it is by default (``glasso_tol``,
``_glasso_kernel``). ``use_kernel`` off turns all of them off.

Conventions
    * Spectra are fluorophores x detectors, L-inf normalised; raw data are
      events x detectors in the same detector order.
    * Spillover matrices are source (rows) x target (columns); compensated
      abundance is ``abundance @ inv(spillover)``.
    * Index ``-1`` means "none" wherever R used 0 (dominant fluorophore, AF
      row of an event unmixed without AF).

v1 simplifications
    * The restricted residual gate counts every detector (no restriction to
      the detectors the dye emits into) and takes a candidate whole or not
      at all (no search over step sizes).
    * The design's background row (conditioning, leakage, the variant
      prior) is a single AF mean row even when samples run together use
      different AF libraries; samples without AF add none.
"""

from __future__ import annotations

import logging
import sys
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)


def _load_kernel():
    """The compiled pair-slope kernel from bundled_plugins/, or None."""
    from honeychrome.controller_components.plugin_loaders import bundled_plugins_path
    if str(bundled_plugins_path) not in sys.path:
        sys.path.insert(0, str(bundled_plugins_path))
    try:
        import _fmu_kernel
    except (ImportError, OSError):
        return None
    if not hasattr(_fmu_kernel.lib, 'fmu_anchored_batch'):     # built from an older kernel source
        return None
    return _fmu_kernel


_kernel = _load_kernel()
KERNEL_AVAILABLE = _kernel is not None
PAIR_KERNEL_AVAILABLE = KERNEL_AVAILABLE and hasattr(_kernel.lib, 'fmu_envelope_source')
CHECK_KERNEL_AVAILABLE = KERNEL_AVAILABLE and hasattr(_kernel.lib, 'fmu_pair_checks')
LASSO_KERNEL_AVAILABLE = KERNEL_AVAILABLE and hasattr(_kernel.lib, 'fmu_glasso_targets')
LASSO_SIZE_KERNEL_AVAILABLE = KERNEL_AVAILABLE and hasattr(_kernel.lib, 'fmu_glasso_targets_graded')

_EPS = np.finfo(float).eps
AF_NAME = 'AF'
RESIDUAL_GATES = ('off', 'no_increase', 'decrease', 'restricted')
LINE_STARTS = ('off', 'refused')
HYPERNEGATIVE_RULES = ('after', 'new', 'weight')
PHASE_TWO_ROWS = ('all', 'flagged')
PHASE_TWO_ADOPT = ('remeasured', 'backsolved', 'combined')
COMBINED_PARTS = ('whole', 'replicated')
PHASE_TWO_FALLBACK = ('remeasured', 'backsolved', 'reject')
STOP_RULES = ('all', 'applied', 'trusted', 'settled')
DISAGREEMENT_REFERENCES = ('envelope', 'anchored', 'envelope_corrected')
STALL_RULES = ('trend', 'patience')
PHASE_TWO_ACTIVE = ('all', 'present')
PHASE_TWO_RESCUE = ('off', 'backsolved')
SMOOTH_MODES = ('damped', 'consensus')
SMOOTH_STEPS = ('round', 'row')
# settings under which phase two refuses no row and every row adopts the combined row (FixSettings.relax_settings)
GATES_LIFTED = (
    ('max_resid', 1e9), ('max_intercept', 1e9), ('max_clamp_frac', 1.0), ('max_angle', 180.0),
    ('min_explained', -1e9), ('max_explained', 1e9), ('min_bg_align', -2.0), ('max_anchor', 1e9),
    ('max_vif', 1e12), ('plausibility_ratio', 0.0), ('leakage_margin', 1e9), ('max_condition_increase', 1e9),
    ('residual_gate', 'off'), ('coexpression_gate', False), ('phase_two_adopt', 'combined'),
    ('combined_part', 'replicated'), ('phase_two_rows', 'all'),
)
LEAKAGE_CHANNELS = ('all', 'negative')
# generator keys of seed_streams, one stream per purpose and fluorophore
_STREAM_EVIDENCE, _STREAM_LASSO, _STREAM_SLOPES, _STREAM_DOWNSAMPLE, _STREAM_SMOOTH, _STREAM_LINE = 1, 2, 3, 4, 5, 6
# stable_draws: the generator key of the events' fixed random order, the purposes that have no generator of
# their own, and the turn of that order from one purpose and fluorophore to the next
_STREAM_ORDER, _STREAM_LEAKAGE, _STREAM_FOLDS, _STREAM_HALVES = 7, 8, 9, 10
_ORDER_TURN = 0.6180339887498949


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class FixSettings:
    """
    Settings of a run. Where a setting comes from ``fix.my.unmix()`` it keeps
    R's default, except ``spread_kappa`` (3: the Residual Model spread is
    narrower than the real cell-to-cell variation of stained cells) and
    ``convergence_quantile`` (1: phase one runs until the largest
    off-diagonal error is below ``convergence_threshold``). R's estimator
    options that proved less accurate (the bulk in the fit, the one-sided
    cut, the binned envelope and the joint lasso as estimators) are not
    offered.

    The defaults were chosen on bead-to-cell spectral errors with known cell
    references and checked on real panels. The hypernegative check as a
    weight, the proportion check and the co-expression gate are on: on
    mixtures of cell controls with known spectra they stop a second marker
    on a dye's cells being taken for an error of its spectrum, and on fully
    stained panels they leave fewer cells pushed below zero. ``glasso_warm``
    and ``hypernegative_dominant`` are on; the other stop and stall rules,
    ``seed_streams`` and the non-joint fallbacks other than 'remeasured' are
    off (no gain in accuracy, or a loss; 'applied' can stop after one partly
    trusted step, below the flag threshold). The plausibility box (ratio 1,
    floor 0.003, reject 0.5, reset) is on: it removes most of the
    co-expression and AF taken up on real panels at no cost on bead-to-cell
    errors. The shared-direction check and the AF penalty are off.
    ``stop_rule='settled'`` and ``disagreement_reference='envelope_corrected'``
    lose no accuracy against 'all' and 'envelope' and are a quarter faster
    with smooth updates; 'anchored' remains an option.

    Six defaults come from a factorial scan on bead-to-cell errors (Aurora,
    FACSDiscover A8, ID7000) checked on three real panels over three seeds
    and disjoint halves of the events: ``max_angle`` 30 (a large real
    correction, e.g. a tandem on the A8, needs about 20 degrees),
    ``coefficient_decay`` 0, ``convergence_threshold`` 0.003,
    ``plausibility_floor`` 0.003 and ``unstained_threshold`` 0.95 for the
    upper boundary (the lower one keeps the 0.99 quantile,
    ``lower_unstained_threshold``, as a lower boundary at the 5th percentile
    puts about 5% of a correctly corrected population below it and the
    hypernegative check then takes the trust of correct coefficients).
    Together they cut the summed bead-to-cell error by a fifth and lower the
    change into detectors where a dye has no signal on two of the three
    panels, at no cost in run time or in agreement between halves of the
    events. The scan's ``phase_two_rows`` 'all' was taken back: it let a
    dye without clearly positive events be re-measured from whatever events
    it dominated. Phase two regresses on the dyes present in a population
    (``phase_two_active`` 'present') and tries phase one's back-solved row
    when the re-measured one fails a leakage, conditioning or no-fit gate
    (``phase_two_rescue`` 'backsolved'): on three fully stained panels this
    removed the skews the re-measurement introduced between collinear dyes
    and corrected residual spillover the re-measurement had rejected, at no
    cost on Aurora and A8 bead-to-cell errors and a cost on ID7000 BD beads.
    ``smooth_updates``, ``smooth_rounds``, ``smooth_fraction`` and
    ``smooth_mode`` are read by ``smooth_fix`` and ``spectral_correction``,
    not by ``fix_my_unmix``.

    Four settings put a graded answer in the place of a yes or no and are
    on: with them a change of one part in a billion in the starting
    spectra no longer changes the result (it moved it by a third to a half
    of the whole correction on two fully stained panels), at no loss on
    bead mixtures with known spectra. ``stable_draws``: every subsample and split of the events follows
    one fixed random order of the events (``stable_subsample``), so a set
    that gains or loses an event keeps the rest of its subsample; without
    it a changed set is drawn afresh. ``glasso_share``: a pair's agreement
    with the joint lasso is scaled by the share of the lasso's fits that
    keep the pair (``glasso_row``), where otherwise a pair the one chosen
    fit leaves out has none. ``eligibility_ramp``: the coverage, rise and
    span tests of a pair scale its trust along a ramp from
    ``eligibility_low`` to ``eligibility_high`` times each cut
    (``cut_ramp``), where otherwise a pair below a cut is refused; with
    ``glasso_share`` the lasso's own span and rise tests scale that share
    the same way. ``hypernegative_graded``: where the hypernegative weight
    lets only a part of a coefficient through, the coefficient stays whole
    and its trust is multiplied by that part, and the stop rules judge the
    part of its error that can be taken; otherwise the coefficient is cut
    to the part and keeps full trust however small the part, and has none
    when no part passes.

    ``glasso_size_ramp`` is off. Without it the joint lasso drops a
    coefficient smaller than ``glasso_tolerance`` and keeps one at or above
    it whole. With it (and ``glasso_share``) the share of a coefficient is
    scaled along the same ramp as the eligibility tests: none at
    ``eligibility_low`` times ``glasso_tolerance`` or less, where the
    coefficient is dropped, the whole share from ``eligibility_high`` times
    it, an S-curve in the logarithm of its size between.

    ``residual_ramp`` is off. With it, where the residual gate is not
    'restricted' (the rounds of ``smooth_fix`` under ``relax_settings``),
    the restricted residual is still measured and scales the row's step:
    no step where the residual of the row's held-out events does not fall
    with the candidate, the whole step from a fall of ``restricted_min_z``
    of its standard errors, an S-curve between. For the combined row each
    fold is scored by the out-of-span part measured on the other folds,
    with the back-solved row and the replication weight of all the events.

    ``gate_ramp`` is 2 (0: off). Without it phase two refuses a row that
    misses a gate by any margin and moves a row that passes them all the
    whole way to its candidate. With it (a number above 1) four of the
    gates scale the row's step. The fit (``max_resid``), the offset
    (``max_intercept``) and the share of the change outside the
    plausibility box (``plausibility_reject``) each give the whole step at
    their cut, none at ``gate_ramp`` times it, where the row is refused as
    before, and an S-curve in the logarithm between. The leakage gate gives
    the whole step where the row's leakage falls to ``1 + leakage_margin``
    of what it was, none where it does not fall, and an S-curve between.
    The row moves the product of the four shares of the way to its
    candidate (the re-measured row, or the combined or back-solved row
    adopted in its place). The candidates tried after a refusal (the
    back-solved rescue, the parent fraction of a tandem) are judged as
    without it, and the leakage of a part step is not measured again.
    Settings that lift a gate (``relax_settings``) lift its ramp with it.

    ``row_event_trust`` and ``source_event_trust`` are 0 (off). Each is the
    ``k`` of a trust ``n / (n + k)`` in a number of events ``n``: the
    control spectrum counts as ``k`` events of evidence, and the events
    get the share they add to it (0.80 of the trust at 500 events with
    ``k`` of 125, 0.64 with 285). With ``row_event_trust`` the damped
    rounds of ``smooth_fix`` hold a row at its start spectrum plus that
    trust times the correction the rounds have averaged, ``n`` being the
    row's events (mean over the rounds that moved it): with
    ``row_event_count`` of ``'own'`` the events phase two measured the row
    on, with ``'clear'`` the fluorophore's clearly positive events of
    phase one, which a round counts for every fluorophore and which do not
    shrink when phase two keeps only a part of them. Without the trust a
    row with enough events for phase two is corrected whole.
    With ``source_event_trust`` the trust is a source's weight in phase
    one from ``source_events_low`` excess events up (none below), in the
    place of the ramp from ``source_events_low`` to ``source_events_high``.
    ``event_trust_floor`` (0: none) is a number of events taken off ``n``
    before either trust, ``(n - floor) / (n - floor + k)``: no trust at the
    floor and a rise from there, in the place of a step up at the least
    number of events a row or a source is corrected with.

    ``row_shrink_trust`` is 16 (0: off). With it the damped rounds of
    ``smooth_fix`` hold a row at its start spectrum plus a trust times the
    correction the rounds have averaged, the trust being read from the
    rounds themselves. Every round that moves a row measures it on its own
    draw of the events, so the rows those rounds returned show how far one
    measurement lies from another, and from that how uncertain their mean
    is (its standard error, summed in squares over the detectors). The
    trust is ``size / (size + row_shrink_trust * error)``, ``size`` being
    the squared length of the averaged correction and ``error`` the squared
    standard error: near 1 for a correction many times larger than its
    uncertainty, one half for a correction as large as it, and near 0 for
    one the rounds do not agree on. A row moved by fewer than two rounds
    has no such measure and is left whole. With ``row_event_trust`` as
    well the two trusts multiply. The rounds of one run share events and
    each starts from the last, so their standard error understates how far
    two runs differ; the multiple makes up for that.

    ``mode_polish`` is off. The negativity boundary of each fluorophore
    (``negative_bound``) and the lines of phase one are placed at a
    half-sample mode, which keeps the densest half of the values again
    and again: where two halves are almost equally dense, a few events
    entering or leaving the sample can move the mode from one to the
    other, by a sizeable part of the population's SD. With ``mode_polish``
    that mode is only the start of a search for the peak of a smoothed
    density of the values (``density_peak``): starts that close together
    end on the same peak, and a few events more or less move the peak a
    little where they moved the mode not at all or a long way.

    ``plausibility_ramp`` is 2 (0 switches it off). With a value above 1, the rounds of
    ``smooth_fix`` whose ``relax_settings`` lift the plausibility box keep
    it as a ramp: a detector's change up to its bound is kept whole as
    under the box, beyond the bound it is brought toward the bound along
    an S-curve in the logarithm of its size, and from
    ``plausibility_ramp`` times the bound it is the bound. No row is refused for the
    share of its change out of bounds, and phase one takes the part of a
    back-solved row beyond the ramp back out of its coefficients as it
    does under the box. A second marker on a dye's cells adds signal where
    the dye had none, which is the change the ramp holds back.
    ``plausibility_ramp_parts`` names where those rounds apply the ramp:
    'projection' (phase one's back-solved rows), 'trial' (phase two's
    candidate rows) and 'step' (the row after its step). The default is
    phase two only ('trial' and 'step'): with the projection the result
    is not reproducible from a start changed in its ninth decimal.

    ``check_kernel`` and ``lasso_kernel`` run the candidate coefficients'
    checks and the joint lasso in the compiled kernel when it is built
    (see the module docstring). ``glasso_tol`` is the duality gap the
    lasso path is solved to, in numpy and in the kernel: at the default
    1e-12 the two give the same coefficients, at 1e-4 (scikit-learn's own
    default) they stop a path at slightly different points
    (``_glasso_kernel``).
    """
    max_iter: int = 20
    downsample: int = 0                     # 0: off; else events kept (stratified)
    downsample_background_frac: float = 0.3
    downsample_min_stratum: int = 2000
    unstained_threshold: float = 0.95
    lower_unstained_threshold: float = 0.99   # the lower (hypernegative) boundary's quantile, 1 - this, of the unstained
    unstained_margin: float = 1.3
    spread_kappa: float = 3.0
    negative_tail: float = 0.001            # tail share of the sample's negative population left above its bound
    envelope_quantile: float = 0.05
    compare_quantile: float = 0.5
    min_negative_frac: float = 0.10
    max_disagreement: float = 0.5
    disagreement_reference: str = 'envelope_corrected'  # slope the binned median is compared with, see DISAGREEMENT_REFERENCES
    envelope_scale_quantile: float = 0.25   # 'envelope_corrected': upper quantile of each bin's lower-tail scale
    min_hypernegative_frac: float = 0.01
    max_hypernegative_frac: float = 0.05
    min_hypernegative_events: int = 200
    hypernegative_scope: str = 'pair'       # or 'exclusive': leave out events other candidates move
    hypernegative_rule: str = 'weight'      # see HYPERNEGATIVE_RULES
    hypernegative_dominant: bool = True     # judge only the source's own (dominated) positive events
    hypernegative_k: float = 2.0            # 'weight': an event is hypernegative this many noise SDs below zero
    hypernegative_low: float = 2.0          # 'weight': full trust up to this excess (standard errors, or floors)
    hypernegative_high: float = 5.0         # 'weight': no trust from this excess
    hypernegative_floor: float = 0.005      # 'weight': the least share of events one unit of excess stands for
    hypernegative_graded: bool = True       # 'weight': trust scaled by the part of the coefficient that passes
    fitted_noise: bool = True               # per-event noise from the controls' spread in two terms
    fitted_boundaries: bool = True          # ... and the per-event positive and negative boundaries from it too
    proportion_check: bool = True           # phase one: a lean the source's cells do not share loses its trust
    coexpression_gate: bool = True          # phase two: a second marker on the dye's cells is not taken into its row
    coexpression_min_amount: float = 0.003  # ... a dye's part of the row's whole change is read from this size (as convergence_threshold)
    leakage_prior: bool = False
    span_fraction: float = 0.6
    source_events_low: int = 200            # clearly positive source events beyond the unstained rate: no trust below
    source_events_high: int = 400           # ... full trust above
    min_negative_events: int = 200
    min_bin_negative: int = 25
    min_span: float = 5.0
    min_rise: float = 1.0
    n_levels: int = 60
    min_bin_events: int = 50
    n_levels_pair: int = 10
    multivariate: bool = True
    ridge: float = 1e-6
    max_truncated_events: int = 20_000
    negative_bound_events: int = 50_000     # events of a channel's negative population behind its upper bound
    max_mask_passes: int = 3
    line_start: str = 'refused'             # see LINE_STARTS: a pair the masked fit refuses starts from the line its events lie on
    line_backoff: tuple = ()                # parts of a line-started slope tried in turn when the hypernegative check takes all its trust
    line_band: float = 2.0                  # line start: an event within this many noise SDs of a line lies on it
    line_min_share: float = 0.4             # line start: share of the source's events that must lie on the line
    line_zero_ratio: float = 0.25           # line start: share lying at zero, at most this x the share on the line
    line_min_slope: float = 0.02            # line start: smallest slope that is given a start
    mask_tolerance: float = 0.05
    glasso_check: bool = True               # scale pair trust by agreement with the joint lasso
    glasso_warm: bool = True                # ... fitted after the pair slopes, its first mask removing them
    glasso_n_lambda: int = 40
    glasso_lambda_min_ratio: float = 1e-3
    glasso_margin_frac: float = 0.05
    glasso_tolerance: float = 1e-4
    glasso_tol: float = 1e-12               # duality-gap tolerance the lasso path is solved to (share of the target's sum of squares)
    glasso_refit: bool = True               # least squares on the lasso's selection (relaxed lasso)
    af_gate: bool = False                   # drop row changes that look like an AF spectrum
    af_gate_max: float = 0.8                # ... cos^2 to the nearest AF library spectrum above this
    plausibility_ratio: float = 1.0         # 0: off; else a detector may change by at most this x its reference value
    plausibility_floor: float = 0.003       # ... or by this (peak = 1), whichever is greater
    plausibility_reject: float = 0.5        # reject a row when more than this share of its change is out of bounds
    plausibility_reset: bool = True         # an adopted row's detector out of bounds keeps its reference value
    plausibility_ramp_parts: tuple = ('trial', 'step')  # where the ramp's rounds apply it: phase one's projection, phase two's trial rows, the row after its step
    plausibility_ramp: float = 2.0          # 0: off; else rounds with the box lifted bring a detector beyond its bound back to it along a ramp ending at this x the bound
    shared_direction: bool = False          # shrink coefficients that unrelated sources share into one channel
    shared_cosine: float = 0.5              # ... sources above this cosine to each other are related (count once)
    shared_min_slope: float = 0.01          # ... a source shares a direction with a coefficient of at least this
    shared_alignment: float = 0.5           # ... and its whole row change at least this cosine to the channel's dye
    shared_power: float = 1.0               # ... coefficient x (unrelated sources sharing it) ** -power
    af_penalty: bool = False                # damp a source's step that is more AF-like than the dye itself
    af_penalty_margin: float = 0.3          # ... no damping up to the dye's own AF likeness + margin
    af_penalty_width: float = 0.3           # ... no trust beyond that + width
    af_exclude: int = 0                     # 0: off; else a row's change keeps no part along this many AF directions
    af_trend: bool = True                   # each fluorophore's trend with the AF amount, read on the unstained sample, taken out before phase one's pair fits
    source_dominant: bool = True
    spread_addback: bool = False
    max_coefficient: float = 0.5
    convergence_threshold: float = 0.003
    convergence_quantile: float = 1.0
    stop_rule: str = 'settled'              # see STOP_RULES: every fitted error, the step applied, trusted, or settled
    stall_rule: str = 'trend'               # see STALL_RULES: 3-iteration trend of delta, or no new minimum
    stall_patience: int = 3                 # ... for stall_patience iterations
    stop_trust: float = 0.05                # 'settled': a coefficient below this trust does not hold phase one open
    stop_confirm: int = 2                   # 'settled': iterations in a row every trusted error must be below threshold
    coefficient_decay: float = 0.0
    update_spectra: bool = True
    phase_two_rows: str = 'flagged'         # see PHASE_TWO_ROWS
    phase_two_adopt: str = 'remeasured'     # see PHASE_TWO_ADOPT
    combined_part: str = 'replicated'       # see COMBINED_PARTS: how much of the re-measured row's part outside the span is added
    phase_two_fallback: str = 'remeasured'  # see PHASE_TWO_FALLBACK: a row too small for the joint fit
    phase_two_active: str = 'present'       # see PHASE_TWO_ACTIVE: the dyes fitted jointly with a signature
    phase_two_present_frac: float = 0.02    # present: above its boundary in this share of the population
    phase_two_present_corr: float = 0.3     # ... or its abundance correlated with the target's at least this
    phase_two_present_mean: float = 0.5     # ... or its mean |abundance| at least this x its boundary
    phase_two_rescue: str = 'backsolved'    # see PHASE_TWO_RESCUE: phase one's row when the re-measured one fails
    rescue_reasons: tuple = ('leakage', 'conditioning', 'no.fit', 'not.joint')   # ... after these rejections
    rescue_min_weight: float = 0.5          # ... for rows whose source weight is at least this
    leakage_channels: str = 'negative'      # see LEAKAGE_CHANNELS: the channels the leakage gate sums over
    tandem_candidate: bool = True           # a tandem row: the parent-fraction row when the others fail
    tandem_min_coefficient: float = 0.01    # ... with a tandem -> parent coefficient of at least this
    tandem_parent_free: bool = True         # phase one: a tandem's coefficient into its parent is outside the plausibility bounds
    tandem_majority: float = 0.75           # 0: off; else a tandem's coefficient into its parent is the line this share of its cells lie on
    tandem_majority_width: float = 0.05     # ... with their parent over tandem ratio no wider than this about the line (its SD)
    tandem_majority_clear: float = 2.0      # ... and the line at least this many of those SDs from zero
    tandem_majority_below: float = 0.003    # 0: off; else a taken tandem's later line below zero by this slope is taken too
    tandem_majority_whole: bool = True      # a tandem whose line was taken is not shrunk toward its control
    tandem_majority_parent_first: bool = False  # a tandem whose line was taken: the parent-fraction row before the others
    step: float = 1.0
    intercept: bool = True
    min_explained: float = 0.8
    max_explained: float = 1.2
    max_resid: float = 0.03
    max_intercept: float = 0.03
    min_bg_align: float = -0.9
    max_angle: float = 30.0
    max_clamp_frac: float = 0.15
    max_anchor: float = 0.10
    max_vif: float = 500.0
    max_condition_increase: float = 1.05
    peak_shift_min_rel: float = 0.7
    leakage_margin: float = -0.1            # a candidate must bring the row's leakage to 1 + this of what it was
    min_deg_start: float = 0.1
    huber_k: float = 1.345
    huber_max_iter: int = 100
    huber_tol: float = 1e-4
    residual_gate: str = 'restricted'       # see RESIDUAL_GATES: phase two's test on the residual of a row's events
    residual_margin: float = 0.0            # relative tolerance of the 'no_increase' and 'decrease' gates
    restricted_folds: int = 5               # 'restricted': parts the row's events are split into; each is scored by a fit on the rest
    restricted_min_z: float = 3.0           # 'restricted': fall of the held-out residual a candidate needs, in its standard errors
    residual_ramp: bool = False             # residual gate not 'restricted': that fall scales the row's step, 0 to restricted_min_z
    gate_ramp: float = 2.0                  # 0: off; else the fit, offset, out-of-box and leakage gates scale a row's step: whole at the cut, none at this x the cut
    use_kernel: bool = True                 # compiled pair slopes when built
    pair_kernel: bool = True                # each source's pair slopes in the compiled kernel, events read in place
    check_kernel: bool = True               # the candidates' proportion check and hypernegative weight in the compiled kernel
    lasso_kernel: bool = True               # the joint lasso in the compiled kernel (stable_draws with glasso_share)
    n_threads: int = 0                      # kernel threads; 0 = all cores
    keep_history: bool = False
    seed: int = 42
    seed_streams: bool = False              # one generator per purpose and fluorophore, not one shared
    stable_draws: bool = True               # subsamples and splits follow one fixed random order of the events
    glasso_share: bool = True               # lasso agreement scaled by the share of the lasso's fits that keep the pair
    glasso_size_ramp: bool = False          # glasso_share: the lasso's size cut (glasso_tolerance) is a ramp on the share
    mode_polish: bool = False               # modes (negativity boundaries, lines) are peaks of a smoothed density
    row_event_trust: float = 0.0            # 0: off; else k of the trust n / (n + k) in a row's events (smooth_fix)
    source_event_trust: float = 0.0         # 0: off; else k of the same trust as a source's weight in phase one
    row_event_count: str = 'own'            # the n of row_event_trust: 'own' events of phase two, or 'clear' positives
    event_trust_floor: float = 0.0          # events taken off n before either trust: none at the floor, rising from it
    row_shrink_trust: float = 16.0          # 0: off; else rows shrink to the start by the rounds' disagreement times this
    eligibility_ramp: bool = True           # a pair's coverage, rise and span tests are ramps about their cuts
    eligibility_low: float = 0.5            # eligibility_ramp: no trust at this multiple of a cut
    eligibility_high: float = 2.0           # eligibility_ramp: full trust from this multiple
    smooth_updates: bool = True             # smooth_fix: rounds averaged, not one run adopted
    smooth_rounds: int = 10
    smooth_fraction: float = 0.5            # share of the stained events each round draws
    smooth_mode: str = 'damped'             # see SMOOTH_MODES: damped steps, or rounds from the start with consensus
    smooth_step: str = 'row'                # see SMOOTH_STEPS: a damped step shrinks with the round, or with the steps the row has taken
    relax_from: int = 6                     # 0: off; else the round of smooth_fix from which relax_settings apply
    relax_settings: tuple = GATES_LIFTED    # settings (name, value) that replace the ones above from that round on
    consensus_min_rounds: float = 0.6       # consensus: share of the rounds that must accept a row
    consensus_max_spread: float = 0.5       # ... their mean angle to their mean row, as a share of its move
    fixed_fluorophores: tuple = ()          # rows never corrected; names not in the panel ignored
    exclude_fixed_targets: bool = False     # fixed rows are also no target channel, lasso regressor or leakage target


# ---------------------------------------------------------------------------
# Small linear-algebra helpers
# ---------------------------------------------------------------------------

def unmixing_matrix(design: np.ndarray) -> np.ndarray:
    """OLS unmixing matrix (rows x detectors) of a design (rows x detectors)."""
    return np.linalg.solve(design @ design.T, design)


def unmix_ols(raw: np.ndarray, design: np.ndarray) -> np.ndarray:
    return raw @ unmixing_matrix(design).T


def cosine_similarity(spectra: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(spectra, axis=1), _EPS)
    unit = spectra / norms[:, None]
    return unit @ unit.T


def hotspot_matrix(spectra: np.ndarray) -> np.ndarray:
    """Unmixing spread scale, ``sqrt(|pinv(cosine similarity)|)``."""
    return np.sqrt(np.abs(np.linalg.pinv(cosine_similarity(spectra))))


def condition_number(spectra: np.ndarray) -> float:
    sv = np.linalg.svd(spectra, compute_uv=False)
    return float(round(sv.max() / max(sv.min(), _EPS), 2))


def row_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between matching rows of ``a`` and ``b``."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    cs = np.einsum('ij,ij->i', a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), _EPS)
    return np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def _mad(x: np.ndarray, axis=0) -> np.ndarray:
    if axis == 0 and np.ndim(x) == 2:
        x, axis = np.ascontiguousarray(np.transpose(x)), 1      # medians along contiguous rows
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def _weighted_line(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Closed-form weighted least-squares slope and its standard error."""
    sw = w.sum()
    xm = (w * x).sum() / sw
    ym = (w * y).sum() / sw
    sxx = (w * (x - xm) ** 2).sum()
    if not sxx > 0:
        return np.nan, np.nan
    slope = (w * (x - xm) * (y - ym)).sum() / sxx
    resid = y - (ym - slope * xm + slope * x)
    dof = len(x) - 2
    se = np.sqrt((w * resid ** 2).sum() / dof / sxx) if dof > 0 else np.nan
    return float(slope), float(se)



# ---------------------------------------------------------------------------
# Autofluorescence background
# ---------------------------------------------------------------------------

@dataclass
class Background:
    """
    The fixed background of a run. ``basis`` (rows x detectors: the AF mean
    row of the run's main AF library, or no rows without AF) is the
    background part of the design used for conditioning, leakage and the
    variant prior; ``af_spectra`` holds every AF spectrum the events were
    unmixed with (the AF gate and the AF likeness of a change), in the
    order of the projections' ``af_idx``.
    """
    basis: np.ndarray
    af_spectra: np.ndarray

    @property
    def n_bg(self) -> int:
        return int(self.basis.shape[0])


def background_for(libraries: list, n_detectors: int) -> Background:
    """
    Background of AF libraries (each spectra x detectors, row 0 its mean;
    None for a sample without AF), stacked in the given order: the basis is
    the first library's mean row.
    """
    used = [np.asarray(lib, dtype=np.float64) for lib in libraries if lib is not None and len(lib)]
    if not used:
        empty = np.zeros((0, n_detectors))
        return Background(basis=empty, af_spectra=empty.copy())
    return Background(basis=used[0][:1].copy(), af_spectra=np.vstack(used))


def project_events(raw: np.ndarray, spectra_fluor: np.ndarray, af_precomputed: dict | None = None,
                   af_spectra: np.ndarray | None = None) -> dict:
    """
    Raw fluorescence events unmixed by per-cell AF with one AF library
    (``apply_af_unmixing``; ``af_precomputed`` built on ``spectra_fluor``,
    scored with its envelope when it has one), or by OLS without one.

    Returns ``abundance`` (n, F, OLS space, uncompensated), ``residual``
    (n, D: the raw events less each event's AF), ``af_idx`` (0-based into
    ``af_spectra``, -1 without AF) and ``af_scale``.
    """
    from honeychrome.controller_components.autospectral_functions import apply_af_unmixing

    raw = np.ascontiguousarray(raw, dtype=np.float64)
    spectra_fluor = np.asarray(spectra_fluor, dtype=np.float64)
    n = len(raw)
    if af_precomputed is None or af_spectra is None or len(af_spectra) == 0:
        return {'abundance': unmix_ols(raw, spectra_fluor), 'residual': raw.copy(),
                'af_idx': np.full(n, -1, dtype=np.int64), 'af_scale': np.zeros(n)}
    lib = np.asarray(af_spectra, dtype=np.float64)
    out = apply_af_unmixing(raw, af_precomputed, lib)
    idx = np.asarray(out['af_idx'], dtype=np.int64) - 1
    scale = np.asarray(out['af_scale'], dtype=np.float64)
    return {'abundance': np.asarray(out['unmixed'], dtype=np.float64),
            'residual': raw - scale[:, None] * lib[idx], 'af_idx': idx, 'af_scale': scale}


def concatenate(projections: list, offsets: list | None = None) -> dict:
    """
    Projections of several samples as one; ``offsets`` (one per projection)
    shift each one's ``af_idx`` into the stacked AF library of
    ``background_for``.
    """
    if not projections:
        raise ValueError('Nothing to concatenate.')
    offsets = [0] * len(projections) if offsets is None else list(offsets)
    out = {}
    for key in ('abundance', 'residual', 'af_scale'):
        out[key] = np.concatenate([np.asarray(p[key], dtype=np.float64) for p in projections], axis=0)
    out['af_idx'] = np.concatenate([np.where(np.asarray(p['af_idx']) >= 0, np.asarray(p['af_idx']) + o, -1)
                                    for p, o in zip(projections, offsets)]).astype(np.int64)
    return out


def af_likeness(change: np.ndarray, af_spectra: np.ndarray) -> float:
    """
    How much a spectral change looks like autofluorescence: the largest
    squared cosine between ``change`` (detectors) and any AF library
    spectrum; 0 for no change or no AF.
    """
    change = np.asarray(change, dtype=np.float64)
    norm_c = float(np.linalg.norm(change))
    lib = np.asarray(af_spectra, dtype=np.float64)
    if not norm_c > 0 or lib.size == 0:
        return 0.0
    cos = (lib @ change) / np.maximum(np.linalg.norm(lib, axis=1) * norm_c, _EPS)
    return float(np.max(cos ** 2))


def af_trend_slopes(abundance: np.ndarray, af_scale: np.ndarray, tail: float = 0.01) -> tuple[np.ndarray, float]:
    """
    (slope per fluorophore, centre): the least-squares slope of each
    fluorophore's abundance against the events' AF amount about its median
    (the centre), with both held within their ``tail`` and 1 - ``tail``
    quantiles so that a few extreme events do not set it. Zero slopes when
    the AF amount does not vary.
    """
    abundance = np.asarray(abundance, dtype=np.float64)
    amount = np.asarray(af_scale, dtype=np.float64)
    centre = float(np.median(amount))
    x = np.clip(amount, *np.quantile(amount, [tail, 1.0 - tail])) - centre
    y = np.ascontiguousarray(abundance.T)                   # fluorophores x events
    y = np.clip(y, np.quantile(y, tail, axis=1)[:, None], np.quantile(y, 1.0 - tail, axis=1)[:, None])
    y = y - np.median(y, axis=1, keepdims=True)
    spread = float(x @ x)
    if not spread > 0:
        return np.zeros(abundance.shape[1]), centre
    return (y @ x) / spread, centre


def af_directions(af_spectra: np.ndarray, n: int) -> np.ndarray:
    """
    The ``n`` leading directions of the AF library (orthonormal rows x
    detectors, from the singular vectors of its unit-length spectra; the
    first is close to the library mean). No rows without AF or for n = 0.
    """
    lib = np.asarray(af_spectra, dtype=np.float64)
    if n <= 0 or lib.size == 0:
        return np.empty((0, lib.shape[1] if lib.ndim == 2 else 0))
    unit = lib / np.maximum(np.linalg.norm(lib, axis=1, keepdims=True), _EPS)
    return np.linalg.svd(unit, full_matrices=False)[2][:n]


def without_directions(row: np.ndarray, current: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """
    ``row`` with the part of its change from ``current`` along
    ``directions`` (orthonormal rows) taken out, non-negative and
    peak-normalised.
    """
    if len(directions) == 0:
        return row
    change = np.asarray(row, dtype=np.float64) - current
    out = np.maximum(current + change - (change @ directions.T) @ directions, 0.0)
    peak = out.max()
    return out / peak if peak > 0 else row


# ---------------------------------------------------------------------------
# Plausibility bounds
# ---------------------------------------------------------------------------

def plausible_change(reference: np.ndarray, ratio: float, floor: float) -> np.ndarray:
    """
    The largest change each detector of a row may take (peak-normalised
    reference rows): ``ratio`` x the reference value or ``floor``,
    whichever is greater. A detector with no starting signal may gain no
    more than the floor; a detector's value cannot more than double at
    ratio 1.
    """
    ref = np.maximum(np.asarray(reference, dtype=np.float64), 0.0)
    return np.maximum(ratio * ref, floor)


def clip_to_plausible(row: np.ndarray, reference: np.ndarray, allow: np.ndarray,
                      reset: bool = False, ramp: float = 0.0) -> tuple[np.ndarray, float]:
    """
    ``row`` with each detector's change from ``reference`` clipped to
    +/- ``allow`` (with ``reset``, a detector out of bounds takes no change
    at all), peak-normalised and non-negative, and the share of the change
    (Euclidean norm) that was out of bounds. With ``ramp`` (above 1) a
    detector out of bounds is brought toward its bound and ``reset`` is
    not used: its change goes from kept whole at the bound to clipped to
    the bound at ``ramp`` times the bound, along an S-curve in the
    logarithm of its size.
    """
    ref = np.asarray(reference, dtype=np.float64)
    change = np.asarray(row, dtype=np.float64) - ref
    norm_c = float(np.linalg.norm(change))
    if not norm_c > 0:
        return np.asarray(row, dtype=np.float64).copy(), 0.0
    kept = np.clip(change, -allow, allow)
    if ramp > 1.0:
        beyond = np.log(np.maximum(np.abs(change), _EPS) / np.maximum(allow, _EPS))
        held = smoothstep(beyond, 0.0, np.log(ramp))
        kept = change + held * (kept - change)
    elif reset:
        kept = np.where(np.abs(change) > allow, 0.0, change)
    out = np.maximum(ref + kept, 0.0)
    peak = out.max()
    out = out / peak if peak > 0 else ref.copy()
    return out, float(np.linalg.norm(change - np.clip(change, -allow, allow)) / norm_c)


def _plausible_project(spill: np.ndarray, spectra: np.ndarray, reference: np.ndarray, allow: np.ndarray,
                       passes: int = 3, rows: np.ndarray | None = None,
                       basis: np.ndarray | None = None, free: dict | None = None,
                       ramp: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    ``spill`` with each row's off-diagonal coefficients adjusted, by least
    squares over the other rows' spectra, so that its back-solved row moves
    back toward reference +/- allow where it lies outside (``passes``
    rounds; a part of the excess outside the panel's span cannot be taken
    back and is left to the clip of the adopted row). Returns the
    spillover and, per row, the share of its change from the reference that
    was out of bounds before the first pass (0 for rows inside). ``rows``
    (bool) limits the rows adjusted and ``basis`` (bool) the rows whose
    coefficients may be adjusted (default all). ``free`` ({row: column})
    names one coefficient per row that is outside the bounds: its part of
    the back-solved row is not judged and the coefficient is not adjusted
    (a tandem's coefficient into its parent). ``ramp`` is
    ``clip_to_plausible``'s.
    """
    out = spill.copy()
    n = out.shape[0]
    share = np.zeros(n)
    rows = np.ones(n, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    basis_ok = np.ones(n, dtype=bool) if basis is None else np.asarray(basis, dtype=bool)
    for f in np.flatnonzero(rows):
        loose = (free or {}).get(int(f))
        others = np.flatnonzero(basis_ok & (np.arange(n) != f) & (np.arange(n) != (-1 if loose is None else loose)))
        if others.size == 0:
            continue
        cols = spectra[others].T                            # D x (others)
        for k in range(passes):
            judged = out[f].copy()
            if loose is not None:
                judged[loose] = 0.0
            row = np.maximum(judged @ spectra, 0.0)
            peak = row.max()
            if not peak > 0:
                break
            normed = row / peak
            clipped, frac = clip_to_plausible(normed, reference[f], allow[f], ramp=ramp)
            if k == 0:
                share[f] = frac
            if frac <= 1e-6:
                break
            delta = (clipped - normed) * peak
            coef = np.linalg.lstsq(cols, delta, rcond=None)[0]
            out[f, others] += coef
    return out, share


def cosine_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m) cosines between the rows of ``a`` and of ``b`` (0 for a zero row)."""
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    return (a @ b.T) / np.maximum(na * nb.T, _EPS)


def shared_direction_counts(marker: np.ndarray, trust: np.ndarray, candidates: list, cosine: np.ndarray,
                            s: 'FixSettings', aligned: np.ndarray | None = None) -> np.ndarray:
    """
    Per coefficient (source, channel), how many mutually unrelated sources
    (cosine below ``shared_cosine``; with ``aligned``, only the (source,
    channel) pairs it marks count) carry a trusted slope of at least ``shared_min_slope``
    with the same sign into that channel; 1 where it is not shared or the
    source is related to the channel. Real residual spillover is a
    property of each source's row, so unrelated rows erring toward the same
    fluorophore point to that fluorophore being expressed on their cells.
    """
    counts = np.ones_like(marker)
    by_channel: dict = {}
    for src, ch, _r in candidates:
        if aligned is not None and not aligned[src, ch]:
            continue
        if trust[src, ch] > 0 and abs(marker[src, ch]) >= s.shared_min_slope:
            by_channel.setdefault((ch, marker[src, ch] > 0), []).append(src)
    for (ch, _sign), members in by_channel.items():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda m: -abs(marker[m, ch]))
        picked = []
        for m in members:
            if all(cosine[m, p] < s.shared_cosine for p in picked):
                picked.append(m)
        if len(picked) >= 2:
            counts[members, ch] = len(picked)
    return counts


# ---------------------------------------------------------------------------
# Positivity boundaries and the variant prior
# ---------------------------------------------------------------------------

def align_spread(spread: np.ndarray | None, n: int) -> np.ndarray:
    """Finite, non-negative, zero-diagonal source x target spread (``.align.spillover.spread``)."""
    if spread is None:
        return np.zeros((n, n))
    s = np.where(np.isfinite(spread), spread, 0.0)
    s = np.maximum(s, 0.0)
    np.fill_diagonal(s, 0.0)
    return s


def spread_thresholds(unmixed: np.ndarray, thresholds: np.ndarray, spread: np.ndarray | None,
                      kappa: float, side: str = 'upper', square: np.ndarray | None = None) -> np.ndarray:
    """
    Per-event boundaries (``get.spread.thresholds()``): the flat threshold
    widened by ``kappa * sqrt(sum_a SS[a, f] * max(x_a, 0))``, added for the
    upper side and subtracted for the lower. With ``square`` (source x
    target), the spread each dye adds per unit of its brightness squared is
    under the root as well. Flat when ``spread`` is None or zero.
    """
    n = unmixed.shape[0]
    if spread is None or not (np.any(spread) or (square is not None and np.any(square))):
        return np.broadcast_to(thresholds, (n, len(thresholds))).copy()
    sign = 1.0 if side == 'upper' else -1.0
    bright = np.maximum(unmixed, 0.0)
    added = bright @ spread
    if square is not None:
        added = added + (bright * bright) @ square
    return thresholds[None, :] + sign * kappa * np.sqrt(added)


def variant_leakage_prior(spectra_fluor: np.ndarray, deltas: list, extra_rows: np.ndarray | None = None,
                          span_fraction: float = 0.6, min_variants: int = 3) -> dict | None:
    """
    Prior variance of each residual spillover coefficient
    (``get.variant.leakage.prior()``). Each fluorophore's variant deltas
    (variants x detectors, or None) are pushed through the production
    unmixing matrix: ``variance[f, c]`` is the spillover from ``f`` into
    ``c`` a plausible reference error could produce. A ridge sized from
    ``span_fraction`` keeps directions the variants never explored possible.
    Fluorophores with fewer than ``min_variants`` take the panel median.

    Returns ``{'variance': (F, F) NaN diagonal, 'fallback': [indices]}``, or
    None when no fluorophore has enough variants.
    """
    n_fluor, n_det = spectra_fluor.shape
    design = spectra_fluor if extra_rows is None else np.vstack([extra_rows, spectra_fluor])
    unmixing = unmixing_matrix(design)[design.shape[0] - n_fluor:]
    variance = np.full((n_fluor, n_fluor), np.nan)
    fallback = []
    for j in range(n_fluor):
        delta = None if j >= len(deltas) else deltas[j]
        if delta is None or np.asarray(delta).shape[0] < min_variants:
            fallback.append(j)
            continue
        delta = np.asarray(delta, dtype=np.float64)
        if delta.shape[1] != n_det:
            raise ValueError(f'Variant deltas of row {j} have {delta.shape[1]} detectors, spectra have {n_det}.')
        sigma_e = np.cov(delta, rowvar=False)
        sigma_e[np.diag_indices(n_det)] += (1.0 - span_fraction) / span_fraction * np.trace(sigma_e) / n_det
        variance[j] = np.maximum(np.diag(unmixing @ sigma_e @ unmixing.T), 0.0)
    if len(fallback) == n_fluor:
        return None
    if fallback:
        median = np.nanmedian(variance, axis=0)
        for j in fallback:
            variance[j] = median
    np.fill_diagonal(variance, np.nan)
    return {'variance': variance, 'fallback': fallback}


def _dynamic_range(unmixed: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.maximum(np.quantile(unmixed, 0.999, axis=0) - thresholds, _EPS)


def _dominance(unmixed: np.ndarray, thresholds: np.ndarray, threshold_matrix: np.ndarray,
               dyn: np.ndarray | None = None) -> np.ndarray:
    """
    Winning fluorophore per event, scored against its own boundary over each
    channel's dynamic range (``dyn``, by default that of ``unmixed``); -1 for
    none.
    """
    dyn = _dynamic_range(unmixed, thresholds) if dyn is None else dyn
    score = np.maximum(unmixed - threshold_matrix, 0.0) / dyn
    dom = np.argmax(score, axis=1)
    dom[score[np.arange(len(dom)), dom] <= 0] = -1
    return dom


def density_peak(values: np.ndarray, start: float) -> float:
    """
    The peak of a smoothed density of ``values`` (sorted, finite) reached
    by climbing from ``start``: a Gaussian kernel density whose bandwidth
    is ``0.9 x (interquartile range / 1.349) x n^(-1/7)``, wide enough
    that the density about a population's centre has one peak. The climb
    takes Newton steps on the density's slope where the density curves
    downward and the step is under one bandwidth, and mean-shift steps
    (to the kernel-weighted mean of the values) elsewhere, until a step is
    under 1e-10 of the bandwidth. Starts on the same rise end on the same
    peak, and the peak moves smoothly with the values. ``start`` is
    returned when the values have no spread.
    """
    q25, q75 = np.quantile(values, [0.25, 0.75])
    width = 0.9 * (q75 - q25) / 1.349 * values.size ** (-1.0 / 7.0)
    if not (np.isfinite(width) and width > 0 and np.isfinite(start)):
        return float(start)
    at = float(start)
    for _ in range(200):
        lo, hi = np.searchsorted(values, [at - 8.0 * width, at + 8.0 * width])
        d = (values[lo:hi] - at) / width
        w = np.exp(-0.5 * d * d)
        total = float(w.sum())
        if not total > 0:
            return float(start)
        slope = float(w @ d)
        curve = float(w @ (d * d - 1.0))
        step = width * slope / total                    # mean shift
        if curve < 0 and abs(slope / curve) <= 1.0:
            step = -width * slope / curve               # Newton
        at += step
        if abs(step) <= 1e-10 * width:
            break
    return at


def half_sample_mode(x: np.ndarray, polish: bool = False) -> float:
    """
    Robust mode (Bickel's half-sample mode): repeatedly keep the densest
    half of the sorted values until three or fewer remain. Needs no
    bandwidth, so the long positive tail of a channel does not blur it.
    With ``polish`` it is the start of ``density_peak``, whose result is
    returned.
    """
    y = np.sort(np.asarray(x, dtype=np.float64)[np.isfinite(x)])
    if y.size == 0:
        return np.nan
    values = y
    while y.size > 3:
        h = int(np.ceil(y.size / 2))
        widths = y[h - 1:] - y[:y.size - h + 1]
        i = int(np.argmin(widths))
        y = y[i:i + h]
    if y.size == 3:
        lo, hi = y[1] - y[0], y[2] - y[1]
        mode = float(y[:2].mean() if lo < hi else y[1:].mean() if hi < lo else y[1])
    else:
        mode = float(y.mean())
    return density_peak(values, mode) if polish and values.size > 3 else mode


def stable_subsample(members: np.ndarray, size: int, priority: np.ndarray, key: int = 0) -> np.ndarray:
    """
    The ``size`` of ``members`` (ascending indices) that come first in a
    fixed random order, ascending. ``priority`` holds one random number in
    [0, 1) per index, drawn once; ``key`` turns that order, so each purpose
    and fluorophore reads its own from the one array. A set that gains or
    loses a member changes its subsample by at most one member, where a
    fresh draw from the changed set would replace all of it. Only the
    members near the front of the order are ranked: those below a cut six
    standard deviations above the subsample's share of the set (all of
    them in the rare case that this leaves too few).
    """
    size = int(size)
    if members.size <= size:
        return members
    order = priority[members] + key * _ORDER_TURN
    order -= np.floor(order)
    front = np.flatnonzero(order < (size + 6.0 * np.sqrt(size)) / members.size)
    if front.size < size:
        front = np.arange(members.size)
    return np.sort(members[front[np.argpartition(order[front], size - 1)[:size]]])


def stable_parts(priority: np.ndarray, parts: int, key: int = 0) -> np.ndarray:
    """
    The part (0 to ``parts`` - 1) each event falls in, from its own place
    in the fixed random order (``stable_subsample``): an event keeps its
    part whichever other events are in the set.
    """
    return np.minimum((np.mod(priority + key * _ORDER_TURN, 1.0) * parts).astype(np.int64), parts - 1)


def cut_ramp(value: float, cut: float, low: float, high: float) -> float:
    """
    0 where ``value`` is at most ``low`` times ``cut``, 1 from ``high``
    times it, and a smooth S-curve in the logarithm of ``value / cut``
    between (a half at the cut when ``low`` and ``high`` are reciprocal).
    0 when either is not a number; a cut of zero or less is passed by any
    value above it.
    """
    if not (np.isfinite(value) and np.isfinite(cut)):
        return 0.0
    if cut <= 0:
        return float(value > cut)
    if value <= 0:
        return 0.0
    return float(smoothstep(np.log(value / cut), np.log(low), np.log(high)))


def negative_bound(x: np.ndarray, t_event: np.ndarray, tail: float, rng, max_events: int = 50_000,
                   min_events: int = 200, priority: np.ndarray | None = None, key: int = 0,
                   polish: bool = False) -> float:
    """
    Upper bound of a sample's own negative population in one channel, as the
    autogating plugin's ``tail`` threshold: the events below their own
    positivity boundary ``t_event`` (so a majority-positive marker still
    gives the negative mode) are mirrored about their mode, and the bound is
    the mirrored population's ``1 - tail`` quantile,
    ``2 mode - quantile(lower half, 2 tail)``. The spread of the negative
    population in the stained sample (other dyes' spillover spread,
    collinearity) is in this bound; the unstained threshold does not see
    it. -inf when too few events are negative. More than ``max_events``
    negative events are subsampled: with ``rng``, or with ``priority`` (one
    per event) by ``stable_subsample``. ``polish`` is ``half_sample_mode``'s.
    """
    neg = np.asarray(x, dtype=np.float64)[np.asarray(x) <= t_event]
    if neg.size < min_events:
        return -np.inf
    if neg.size > max_events and priority is not None:
        members = np.flatnonzero(np.asarray(x) <= t_event)
        neg = np.asarray(x, dtype=np.float64)[stable_subsample(members, max_events, priority, key)]
    elif neg.size > max_events:
        neg = neg[rng.choice(neg.size, max_events, replace=False)]
    mode = half_sample_mode(neg, polish)
    lower = neg[neg <= mode]
    if lower.size < 5:
        return -np.inf
    return float(2.0 * mode - np.quantile(lower, min(max(2.0 * tail, 0.0), 1.0)))


def line_through_events(x: np.ndarray, y: np.ndarray, sd: np.ndarray, band: float,
                        polish: bool = False) -> tuple[float, float, float]:
    """
    The line through the origin that a source's events lie on in one target
    channel, found without deciding which events are negative for the
    target: its slope is the half-sample mode of ``y / x``, the ratio most
    events share. ``x`` (positive) and ``y`` are the events' source and
    target values from the centre of the source-negative events, ``sd`` each
    event's noise SD in the target. ``polish`` is ``half_sample_mode``'s.

    Returns ``(slope, line_share, zero_share)``: the shares of the events
    within ``band`` SDs of the line and of zero. A spectral error puts most
    events on the line and few at zero; a marker on some of the cells leaves
    a group at zero.
    """
    slope = half_sample_mode(y / x, polish)
    if not np.isfinite(slope):
        return np.nan, 0.0, 0.0
    reach = band * sd
    return float(slope), float(np.mean(np.abs(y - slope * x) <= reach)), float(np.mean(np.abs(y) <= reach))


def majority_line(x: np.ndarray, y: np.ndarray, sd: np.ndarray, band: float,
                  polish: bool = False) -> tuple[float, float, float]:
    """
    The line through the origin that most of a tandem's events lie on in
    its parent's channel, with a width read from the events themselves:
    how much breakdown differs from cell to cell is not in the control, so
    the expected noise alone is too narrow. ``x`` (positive) and ``y`` are
    the events' tandem and parent values, ``sd`` each event's noise SD in
    the parent. ``polish`` is ``half_sample_mode``'s.

    Returns ``(slope, width, share)``: the half-sample mode of ``y / x``;
    the SD of that ratio among the events about the mode (the length of
    the shortest interval holding half of the ratios, over the 1.349 SDs
    such an interval spans in a normal distribution); and the share of
    the events within ``band`` SDs of the line, an event's SD being the
    larger of its noise and ``width`` times its brightness.
    """
    ratio = np.sort(y / x)
    slope = half_sample_mode(ratio, polish)
    if not np.isfinite(slope) or ratio.size < 4:
        return np.nan, np.nan, 0.0
    half = int(np.ceil(ratio.size / 2))
    width = float(np.min(ratio[half - 1:] - ratio[:ratio.size - half + 1])) / (2.0 * float(norm.ppf(0.75)))
    reach = band * np.maximum(sd, width * x)
    return float(slope), width, float(np.mean(np.abs(y - slope * x) <= reach))


def tail_weight(z: np.ndarray, start: float, k: float, low: float, high: float, floor: float) -> tuple[float, float]:
    """
    (weight, share) for events' values over their own noise SDs (``z``):
    the share more than ``k`` SDs below zero, and a weight of 1 while that
    share exceeds its reference by no more than ``low`` units, 0 from
    ``high`` units. The reference is ``start`` (the share before any
    coefficient was taken out) or the share a normal distribution gives
    for the events not above zero (twice the share below zero, as negative
    events lie evenly about it; at most the normal share itself, however
    far the events are pushed), whichever is greater. A unit is the
    binomial standard error of the reference for this many events, or
    ``floor``, whichever is greater.
    """
    if z.size == 0:
        return 1.0, 0.0
    share = float(np.mean(z < -k))
    reference = max(start, min(1.0, 2.0 * float(np.mean(z < 0.0))) * float(norm.cdf(-k)))
    unit = max(float(np.sqrt(max(reference * (1.0 - reference), 1.0 / z.size) / z.size)), floor)
    return 1.0 - float(smoothstep((share - reference) / unit, low, high)), share


def pair_sd(x: np.ndarray, floor: float, line: float, square: float) -> np.ndarray:
    """
    The noise SD expected in a target channel for events of a source at
    brightness ``x``: the target's own negative variance (``floor``), the
    variance the source adds per unit of brightness (``line``: photon
    noise) and per unit of brightness squared (``square``: differences in
    the source's own spectrum from cell to cell).
    """
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return np.sqrt(np.maximum(floor + line * x + square * x * x, _EPS))


def smoothstep(value, low: float, high: float):
    """0 at or below ``low``, 1 at or above ``high``, a smooth S-curve between."""
    t = np.clip((np.asarray(value, dtype=np.float64) - low) / max(high - low, _EPS), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Pair estimator
# ---------------------------------------------------------------------------

def _huber_slope_origin(x: np.ndarray, y: np.ndarray, start_slope: float, k: float, max_iter: int,
                        tol: float) -> tuple[float, float]:
    """
    Huber IRLS slope of a line through the origin, warm-started at
    ``start_slope``, and its standard error (robust scale over
    ``sqrt(sum w x^2)``). ``(0, NaN)`` when it does not converge.
    """
    b = float(start_slope)
    for _ in range(int(max_iter)):
        r = y - b * x
        scale = max(np.median(np.abs(r - np.median(r))) / 0.6745, _EPS)
        w = np.minimum(1.0, k / np.maximum(np.abs(r / scale), _EPS))
        sxx = float(w @ (x * x))
        if not sxx > 0:
            return 0.0, np.nan
        b_new = float(w @ (x * y)) / sxx
        settled = abs(b_new - b) < tol * max(abs(b_new), 1.0)
        b = b_new
        if settled:
            r = y - b * x
            scale = max(np.median(np.abs(r - np.median(r))) / 0.6745, _EPS)
            w = np.minimum(1.0, k / np.maximum(np.abs(r / scale), _EPS))
            return b, scale / np.sqrt(max(float(w @ (x * x)), _EPS))
    return 0.0, np.nan


def _anchored_numpy(xb, Yb, Tb, Lb, xk, Yk, Tk, start, floor: int, s: FixSettings):
    m = Yb.shape[1]
    slope_out = np.full(m, np.nan)
    se_out = np.full(m, np.nan)
    n_out = np.zeros(m, dtype=np.int64)
    for j in range(m):
        slope_curr = start[j]
        if not np.isfinite(slope_curr) or abs(slope_curr) > s.max_coefficient:
            slope_curr = 0.0
        yb, yk = Yb[:, j], Yk[:, j]
        tb, tk = Tb[:, j], Tk[:, j]
        lb = None if Lb is None else Lb[:, j]
        for p in range(int(s.max_mask_passes) + 1):
            neg_k = (yk - slope_curr * xk) < tk
            resid_b = yb - slope_curr * xb
            neg_b = resid_b < tb
            if lb is not None and p > 0:
                neg_b &= resid_b > lb
            if neg_k.sum() < floor or neg_b.sum() < floor:
                break
            x0 = float(np.median(xk[neg_k]))
            y0 = float(np.median(yk[neg_k]))
            slope_next, se = _huber_slope_origin(xb[neg_b] - x0, yb[neg_b] - y0, slope_curr, s.huber_k,
                                                 s.huber_max_iter, s.huber_tol)
            n_out[j] = int(neg_b.sum())
            slope_out[j] = slope_next
            se_out[j] = se
            valid = abs(slope_next) <= s.max_coefficient
            settled = abs(slope_next - slope_curr) <= s.mask_tolerance * abs(slope_next)
            slope_curr = slope_next
            if not valid or settled:
                break
    return slope_out, n_out, se_out


def _anchored_kernel(xb, Yb, Tb, Lb, xk, Yk, Tk, start, floor: int, s: FixSettings):
    ffi, lib = _kernel.ffi, _kernel.lib
    m = Yb.shape[1]

    def arr(a):
        return np.ascontiguousarray(a, dtype=np.float64)

    xb_c, xk_c, st = arr(xb), arr(xk), arr(start)
    yb_t, tb_t, yk_t, tk_t = arr(Yb.T), arr(Tb.T), arr(Yk.T), arr(Tk.T)
    lb_t = None if Lb is None else arr(Lb.T)
    slope_out = np.empty(m, dtype=np.float64)
    se_out = np.empty(m, dtype=np.float64)
    n_out = np.empty(m, dtype=np.int32)

    def ptr(kind, a):
        return ffi.NULL if a is None else ffi.cast(kind, a.ctypes.data)

    lib.fmu_anchored_batch(
        ptr('double *', xb_c), ptr('double *', yb_t), ptr('double *', tb_t), ptr('double *', lb_t), int(len(xb_c)),
        ptr('double *', xk_c), ptr('double *', yk_t), ptr('double *', tk_t), int(len(xk_c)),
        ptr('double *', st), int(m), float(s.max_coefficient), int(s.max_mask_passes), float(s.mask_tolerance),
        int(floor), int(lb_t is not None), float(s.huber_k), int(s.huber_max_iter), float(s.huber_tol),
        int(s.n_threads), ptr('double *', slope_out), ptr('int *', n_out), ptr('double *', se_out))
    return slope_out, n_out.astype(np.int64), se_out


def anchored_slopes(x: np.ndarray, Y: np.ndarray, T_target: np.ndarray, t_source: np.ndarray, start: np.ndarray,
                    rng, s: FixSettings, T_lower: np.ndarray | None = None,
                    priority: np.ndarray | None = None, key: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Residual spillover slope from one source into every target, fitted on
    the source's clearly positive events (``x > t_source``) through the
    robust centre of the source-negative bulk.

    The bulk fixes where the line passes through the origin but does not
    set its slope. Its own spread in source and target comes from other
    dyes' spillover spread, the noise covariance of collinear rows and AF
    residuals, none of which is spillover from the source; in a fit over all
    target-negative events it would dominate a small positive population.

    Negativity for the target is decided by its upper boundary ``T_target``
    with the current slope removed, and re-decided up to
    ``max_mask_passes`` times. With ``T_lower`` (the per-event negative
    boundaries) every pass after the first also drops positive events below
    the lower boundary: a one-sided cut removes only the upper tail of the
    source's own cell-to-cell spectral variation and so pulls the slope
    down, the more so the narrower the boundary is against that variation,
    while a band around the current line trims both tails. The first pass
    stays one-sided, so a large negative coefficient is found before the
    band centres on it. The bulk is subsampled to ``max_truncated_events``
    for its centre; the positive events are capped at the same number
    (both with ``rng``, or with ``priority``, one per event, by
    ``stable_subsample``).
    Runs in the compiled kernel when it is built and ``use_kernel`` is set,
    with the same results.

    Returns ``(slope, n, se)``: NaN where fewer than ``min_bin_negative``
    positive or bulk events are target-negative.
    """
    m = Y.shape[1]
    floor = max(int(s.min_bin_negative), 3)
    bright_all = x > t_source
    bright = np.flatnonzero(bright_all)
    bulk = np.flatnonzero(~bright_all)
    if m == 0 or bright.size < floor or bulk.size < floor:
        return np.full(m, np.nan), np.zeros(m, dtype=np.int64), np.full(m, np.nan)
    if priority is not None:
        bulk = stable_subsample(bulk, s.max_truncated_events, priority, key)
        bright = stable_subsample(bright, s.max_truncated_events, priority, key)
    else:
        if bulk.size > s.max_truncated_events:
            bulk = np.sort(rng.choice(bulk, int(s.max_truncated_events), replace=False))
        if bright.size > s.max_truncated_events:
            bright = np.sort(rng.choice(bright, int(s.max_truncated_events), replace=False))
    args = (x[bright], Y[bright], T_target[bright], None if T_lower is None else T_lower[bright],
            x[bulk], Y[bulk], T_target[bulk], start, floor, s)
    if _kernel is not None and s.use_kernel:
        return _anchored_kernel(*args)
    return _anchored_numpy(*args)


def kernel_status() -> str:
    """One line on whether the compiled pair-slope kernel is in use."""
    if _kernel is None:
        return 'numpy (compiled kernel not built or out of date: run build_fix_my_unmix_kernel.py)'
    return f'compiled kernel, up to {int(_kernel.lib.fmu_max_threads())} thread(s)'


def _cut_bins(values: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    """1-based right-closed bins, as R's ``cut()`` with ``include.lowest = TRUE``."""
    return np.clip(np.searchsorted(breaks, values, side='left'), 1, len(breaks) - 1)


def envelope_slopes(x: np.ndarray, Y: np.ndarray, t_source: np.ndarray, T_target: np.ndarray,
                    spread_var: np.ndarray, neg_var: np.ndarray, source_mask: np.ndarray | None,
                    start: np.ndarray, rng, s: FixSettings, T_lower: np.ndarray | None = None,
                    priority: np.ndarray | None = None, key: int = 0) -> dict | None:
    """
    Residual spillover of one source into every target, with the
    diagnostics its trust weight needs (after ``.fix.envelope.slope.batch()``).

    ``t_source`` is the per-event clearly-positive boundary of the source.
    Events positive for the source but dominated by another fluorophore are
    dropped first: their source abundance is that fluorophore read through
    a spectral error. ``slope_anchored`` and its ``se_fit`` come from
    ``anchored_slopes``. The binned envelope slope (``slope``, with ``se``)
    is a weighted line through the ``envelope_quantile`` of the
    target-negative events in quantile bins of the source-positive
    abundance, and ``slope_alt`` the same through the ``compare_quantile``
    of all events, so ``disagreement`` between the two reports
    co-expression. The lower envelope falls with the spread as the source
    brightens, so it runs steeper than the line it bounds. With
    ``disagreement_reference='anchored'`` the median is compared with the
    anchored slope instead, which has no such bias but moves with any
    co-expression inside the band, as the median does; with
    ``'envelope_corrected'`` each bin's envelope is moved back to its centre
    by the bin's own lower-tail scale, ``(q(envelope_scale_quantile) -
    q(envelope_quantile)) / (z(envelope_quantile) - z(envelope_scale_quantile))``,
    which needs no spread model and stays below most co-expression. Either
    way the envelope's own line still gives the standard error. ``coverage`` is the share of target-negative events in
    the brightest third of the source population, the identifiability test
    for co-expression. ``n_positive`` is the number of positive source
    events used.

    ``Y``, ``T_target`` and ``T_lower`` are (n, m); a transposed view of a
    target-major (m, n) array avoids every copy. ``priority`` (one per
    event) and ``key`` are ``anchored_slopes``' stable subsampling.

    Returns a dict of (m,) arrays, or None when too few events remain.
    """
    m = Y.shape[1]
    Yt = np.ascontiguousarray(Y.T)                          # targets x events
    Tt = np.ascontiguousarray(T_target.T)
    Lt = None if T_lower is None else np.ascontiguousarray(T_lower.T)
    if source_mask is not None:
        keep = np.flatnonzero(source_mask | (x <= t_source))
        x, t_source = x[keep], t_source[keep]
        Yt, Tt = np.take(Yt, keep, axis=1), np.take(Tt, keep, axis=1)
        Lt = None if Lt is None else np.take(Lt, keep, axis=1)
        priority = None if priority is None else priority[keep]
    n = len(x)
    if n < s.min_negative_events:
        return None

    seed = int(rng.integers(0, 2 ** 31 - 1))
    slope_t, n_t, se_fit = anchored_slopes(x, Yt.T, Tt.T, t_source, start, np.random.default_rng(seed), s,
                                           None if Lt is None else Lt.T, priority, key)
    slope_mask = np.where(np.isfinite(slope_t) & (np.abs(slope_t) <= s.max_coefficient), slope_t, 0.0)
    neg = (Yt - slope_mask[:, None] * x[None, :]) < Tt      # targets x events
    pos = x > t_source

    coverage = np.ones(m)
    if pos.sum() >= s.min_bin_negative:
        bright = np.flatnonzero(pos)
        cut = np.quantile(x[bright], 2.0 / 3.0)
        top = bright[x[bright] >= cut]
        if top.size >= s.min_bin_negative:
            coverage = neg[:, top].mean(axis=1)

    def negative_span() -> np.ndarray:
        span = np.zeros(m)
        for k in range(m):
            sel = x[neg[k]]
            span[k] = np.ptp(sel) if sel.size > 1 else 0.0
        return span

    out = {'slope': np.full(m, np.nan), 'slope_anchored': slope_t, 'se': np.full(m, np.nan),
           'slope_alt': np.full(m, np.nan), 'disagreement': np.full(m, np.nan), 'coverage': coverage,
           'n': n_t, 'span': None, 'noise': np.sqrt(np.maximum(neg_var, 0.0)), 'se_fit': se_fit,
           'n_positive': int(pos.sum())}

    if pos.sum() < s.min_negative_events or (~pos).sum() < s.min_bin_negative:
        out['span'] = negative_span()
        return out
    brk = np.unique(np.quantile(x[pos], np.linspace(0.0, 1.0, s.n_levels_pair + 1)))
    if brk.size < 4:
        out['span'] = negative_span()
        return out
    pos_idx = np.flatnonzero(pos)
    bin_of = _cut_bins(x[pos_idx], brk)
    bins = np.unique(bin_of)
    if bins.size < 5:
        out['span'] = negative_span()
        return out
    groups = [pos_idx[bin_of == b] for b in bins]
    centre = np.array([np.median(x[g]) for g in groups])
    bin_n = np.array([g.size for g in groups], dtype=np.float64)
    neg_n = np.array([neg[:, g].sum(axis=1) for g in groups], dtype=np.float64)    # (B, m)
    env_val = np.full((len(groups), m), np.nan)
    med_val = np.empty((len(groups), m))
    corrected = s.disagreement_reference == 'envelope_corrected'
    scale_val = np.full((len(groups), m), np.nan) if corrected else None
    for b, g in enumerate(groups):
        yg = np.take(Yt, g, axis=1)
        med_val[b] = np.quantile(yg, s.compare_quantile, axis=1)
        env_val[b] = _masked_quantile(yg, np.take(neg, g, axis=1), s.envelope_quantile, s.min_bin_negative)
        if corrected:
            scale_val[b] = _masked_quantile(yg, np.take(neg, g, axis=1), s.envelope_scale_quantile,
                                            s.min_bin_negative)
    return _envelope_lines(out, centre, bin_n, neg_n, med_val, env_val, scale_val, spread_var, neg_var, slope_t, s)


def _envelope_lines(out: dict, centre: np.ndarray, bin_n: np.ndarray, neg_n: np.ndarray, med_val: np.ndarray,
                    env_val: np.ndarray, scale_val: np.ndarray | None, spread_var: np.ndarray, neg_var: np.ndarray,
                    slope_t: np.ndarray, s: FixSettings) -> dict:
    """
    The binned lines of ``envelope_slopes`` from its per-bin values (bins x
    targets): the weighted line through each bin's envelope (``slope``,
    ``se``) and through its median (``slope_alt``), their ``disagreement``
    and the ``span`` of the bin centres, filled into ``out``.
    """
    m = neg_n.shape[1]
    usable = neg_n >= s.min_bin_negative
    sd_bin = np.sqrt(np.maximum(np.outer(np.maximum(centre, 0.0), spread_var) + neg_var[None, :], 0.0))
    z = -norm.ppf([s.envelope_quantile, s.compare_quantile]) if s.spread_addback else np.zeros(2)
    var_floor = np.maximum(sd_bin ** 2, _EPS)
    w_env = neg_n / var_floor
    w_cmp = bin_n[:, None] / var_floor

    def fit(value, weight):
        slope = np.full(m, np.nan)
        se = np.full(m, np.nan)
        for k in range(m):
            keep = usable[:, k] & np.isfinite(value[:, k])
            if keep.sum() < 4:
                continue
            slope[k], se[k] = _weighted_line(centre[keep], value[keep, k], weight[keep, k])
        return slope, se

    env_slope, env_se = fit(env_val + z[0] * sd_bin, w_env)
    cmp_slope, _ = fit(med_val + z[1] * sd_bin, w_cmp)
    out['slope'] = env_slope
    out['se'] = env_se
    out['slope_alt'] = cmp_slope
    if s.disagreement_reference == 'envelope':
        ref_slope = env_slope
    elif s.disagreement_reference == 'anchored':
        ref_slope = np.where(np.isfinite(slope_t) & (np.abs(slope_t) <= s.max_coefficient), slope_t, np.nan)
    else:
        z_env, z_scale = -norm.ppf([s.envelope_quantile, s.envelope_scale_quantile])
        ref_slope, _ = fit(env_val + z_env * (scale_val - env_val) / (z_env - z_scale), w_env)
    out['disagreement'] = np.abs(ref_slope - cmp_slope) / (np.abs(ref_slope) + np.abs(cmp_slope) + _EPS)
    out['span'] = np.full(m, centre.max() - centre.min())
    return out


def envelope_slopes_indexed(u_t: np.ndarray, tm_t: np.ndarray, ntm_t: np.ndarray | None, t_clear_t: np.ndarray,
                            src: int, chans: list, spread_var: np.ndarray, neg_var: np.ndarray,
                            source_mask: np.ndarray | None, start: np.ndarray, rng, s: FixSettings,
                            priority: np.ndarray | None = None, key: int = 0) -> dict | None:
    """
    ``envelope_slopes`` of fluorophore ``src`` into the channels ``chans``,
    from the fluorophores x events arrays of abundances (``u_t``), upper and
    lower per-event boundaries (``tm_t``, ``ntm_t``) and clearly-positive
    boundaries (``t_clear_t``). With ``pair_kernel`` and the compiled kernel
    built, the events are read where they are: the choices that depend only
    on the source (events dropped as another fluorophore's, the anchored
    subsamples drawn with the same generator, the brightest third, the
    quantile bins and their centres) are made here and the per-target work
    runs in the kernel, with the same results. Otherwise ``envelope_slopes``
    runs on copies of the channels.
    """
    if not (s.pair_kernel and PAIR_KERNEL_AVAILABLE):
        return envelope_slopes(u_t[src], u_t[chans].T, t_clear_t[src], tm_t[chans].T, spread_var, neg_var,
                               source_mask, start, rng, s, None if ntm_t is None else ntm_t[chans].T, priority, key)
    m = len(chans)
    x, t_source = u_t[src], t_clear_t[src]
    keep = None
    if source_mask is not None:
        keep = np.flatnonzero(source_mask | (x <= t_source))
        x, t_source = x[keep], t_source[keep]
        priority = None if priority is None else priority[keep]

    def events(local: np.ndarray) -> np.ndarray:
        """Columns of the event arrays from positions among the kept events."""
        return np.ascontiguousarray(local if keep is None else keep[local], dtype=np.int64)

    n = len(x)
    if n < s.min_negative_events:
        return None

    # anchored_slopes' choice of events, with its generator
    seed = int(rng.integers(0, 2 ** 31 - 1))
    anchor_rng = np.random.default_rng(seed)
    floor = max(int(s.min_bin_negative), 3)
    pos = x > t_source
    bright, bulk = np.flatnonzero(pos), np.flatnonzero(~pos)
    if m == 0 or bright.size < floor or bulk.size < floor:
        bright = bulk = np.empty(0, dtype=np.int64)
    elif priority is not None:
        bulk = stable_subsample(bulk, s.max_truncated_events, priority, key)
        bright = stable_subsample(bright, s.max_truncated_events, priority, key)
    else:
        if bulk.size > s.max_truncated_events:
            bulk = np.sort(anchor_rng.choice(bulk, int(s.max_truncated_events), replace=False))
        if bright.size > s.max_truncated_events:
            bright = np.sort(anchor_rng.choice(bright, int(s.max_truncated_events), replace=False))

    n_pos = int(pos.sum())
    top = np.empty(0, dtype=np.int64)
    if n_pos >= s.min_bin_negative:
        pos_local = np.flatnonzero(pos)
        cut = np.quantile(x[pos_local], 2.0 / 3.0)
        top = pos_local[x[pos_local] >= cut]
        if top.size < s.min_bin_negative:
            top = np.empty(0, dtype=np.int64)

    groups, centre = [], None
    binned = not (n_pos < s.min_negative_events or (~pos).sum() < s.min_bin_negative)
    if binned:
        brk = np.unique(np.quantile(x[pos], np.linspace(0.0, 1.0, s.n_levels_pair + 1)))
        binned = brk.size >= 4
    if binned:
        pos_idx = np.flatnonzero(pos)
        bin_of = _cut_bins(x[pos_idx], brk)
        bins = np.unique(bin_of)
        binned = bins.size >= 5
    if binned:
        groups = [pos_idx[bin_of == b] for b in bins]
        centre = np.array([np.median(x[g]) for g in groups])
    span_events = events(np.arange(n)) if not binned else np.empty(0, dtype=np.int64)

    corrected = s.disagreement_reference == 'envelope_corrected'
    n_bins = len(groups)
    bin_events = events(np.concatenate(groups)) if groups else np.empty(0, dtype=np.int64)
    bin_offsets = np.concatenate([[0], np.cumsum([g.size for g in groups])]).astype(np.int64)
    chans_c = np.asarray(chans, dtype=np.int64)
    bright_c, bulk_c, top_c = events(bright), events(bulk), events(top)
    start_c = np.ascontiguousarray(start, dtype=np.float64)
    slope_t, se_fit = np.empty(m), np.empty(m)
    n_t = np.empty(m, dtype=np.int32)
    coverage, span = np.ones(m), np.zeros(m)
    neg_n, med_val, env_val = (np.empty((n_bins, m)) for _ in range(3))
    scale_val = np.full((n_bins, m), np.nan)
    ffi, lib = _kernel.ffi, _kernel.lib

    def ptr(kind, a):
        return ffi.NULL if a is None else ffi.cast(kind, a.ctypes.data)

    lib.fmu_envelope_source(
        ptr('double *', u_t), ptr('double *', tm_t), ptr('double *', ntm_t), int(u_t.shape[1]), int(src),
        ptr('int64_t *', chans_c), int(m), ptr('int64_t *', bright_c), int(len(bright_c)),
        ptr('int64_t *', bulk_c), int(len(bulk_c)), ptr('double *', start_c), float(s.max_coefficient),
        int(s.max_mask_passes), float(s.mask_tolerance), int(floor), float(s.huber_k), int(s.huber_max_iter),
        float(s.huber_tol), ptr('int64_t *', top_c), int(len(top_c)), ptr('int64_t *', bin_events),
        ptr('int64_t *', bin_offsets), int(n_bins), float(s.compare_quantile), float(s.envelope_quantile),
        float(s.envelope_scale_quantile), int(corrected), int(s.min_bin_negative), ptr('int64_t *', span_events),
        int(len(span_events)), int(s.n_threads), ptr('double *', slope_t), ptr('int *', n_t),
        ptr('double *', se_fit), ptr('double *', coverage), ptr('double *', span), ptr('double *', neg_n),
        ptr('double *', med_val), ptr('double *', env_val), ptr('double *', scale_val))

    out = {'slope': np.full(m, np.nan), 'slope_anchored': slope_t, 'se': np.full(m, np.nan),
           'slope_alt': np.full(m, np.nan), 'disagreement': np.full(m, np.nan), 'coverage': coverage,
           'n': n_t.astype(np.int64), 'span': span, 'noise': np.sqrt(np.maximum(neg_var, 0.0)), 'se_fit': se_fit,
           'n_positive': n_pos}
    if not binned:
        return out
    bin_n = np.array([g.size for g in groups], dtype=np.float64)
    return _envelope_lines(out, centre, bin_n, neg_n, med_val, env_val, scale_val if corrected else None,
                           spread_var, neg_var, slope_t, s)


def _masked_quantile(values: np.ndarray, mask: np.ndarray, q: float, min_count: int) -> np.ndarray:
    """
    Per row of ``values`` (rows x events), the ``q`` quantile (numpy's
    default linear method) of the entries where ``mask`` is set; NaN for a
    row with fewer than ``min_count`` such entries.
    """
    count = mask.sum(axis=1)
    ordered = np.sort(np.where(mask, values, np.inf), axis=1)
    out = np.full(values.shape[0], np.nan)
    ok = count >= max(int(min_count), 1)
    if not ok.any():
        return out
    rows = np.flatnonzero(ok)
    pos = q * (count[rows] - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, count[rows] - 1)
    frac = pos - lo
    a = ordered[rows, lo]
    b = ordered[rows, hi]
    out[rows] = a + (b - a) * frac
    return out


# ---------------------------------------------------------------------------
# Joint lasso estimator (correct.spectra.glasso)
# ---------------------------------------------------------------------------

def _lasso_path(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray | None, n_lambda: int,
                lambda_min_ratio: float, tol: float = 1e-4) -> dict:
    """
    Lasso path of ``y`` on ``X`` with centred, standardised predictors and
    an unpenalised intercept (``.glasso.lasso.path()``): minimises
    ``||y - a - Z b||^2 / 2n + lambda * |b|_1`` by coordinate descent on the
    Gram matrix. ``lambdas`` None builds the path from ``lambda_max`` down to
    ``lambda_min_ratio`` of it. ``tol`` is the duality gap each penalty is
    solved to, as a share of the sum of squares of ``y``. Returns
    ``lambda`` (L,), ``beta`` (p, L) on the original scale and
    ``intercept`` (L,).
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import lasso_path

    n, p = X.shape
    x_centre = X.mean(axis=0)
    y_mean = float(y.mean())
    xc = X - x_centre
    yc = y - y_mean
    x_scale = np.sqrt(np.mean(xc * xc, axis=0))
    x_scale = np.where(x_scale > 0, x_scale, 1.0)
    z = xc / x_scale
    xy = z.T @ yc
    built = lambdas is None
    if built:
        lambda_max = float(np.max(np.abs(xy))) / n
        if not np.isfinite(lambda_max) or lambda_max <= 0:
            return {'lambda': np.zeros(n_lambda), 'beta': np.zeros((p, n_lambda)),
                    'intercept': np.full(n_lambda, y_mean)}
        lambdas = lambda_max * lambda_min_ratio ** np.linspace(0.0, 1.0, int(n_lambda))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        _alphas, coefs, _gaps = lasso_path(z, yc, alphas=np.asarray(lambdas, dtype=np.float64),
                                           precompute=z.T @ z, Xy=xy, tol=tol, max_iter=10_000)
    if built:
        # at the largest penalty no source enters: zero by definition, not left to rounding
        coefs[:, 0] = 0.0
    beta = coefs / x_scale[:, None]
    return {'lambda': np.asarray(lambdas, dtype=np.float64), 'beta': beta, 'intercept': y_mean - x_centre @ beta}


def glasso_row(X: np.ndarray, y: np.ndarray, s: FixSettings, half: np.ndarray | None = None,
               with_share: bool = False) -> tuple:
    """
    One row of the residual spillover matrix by neighbourhood-selection
    lasso (``.glasso.select.lambda()``). The penalty comes from a two-way
    split-half holdout over a shared grid: the largest ``lambda`` (sparsest
    fit) giving up no more than ``glasso_margin_frac`` of the error
    reduction on offer is refitted on all events. With ``glasso_refit`` the
    selected sources are then refitted by least squares, without the
    penalty's shrinkage (R keeps the shrunken coefficients, which leaves
    every correction short by the penalty). Returns the coefficients and
    the chosen ``lambda``. ``half`` (0 or 1 per event) names the two halves;
    by default every other event.

    With ``with_share`` a third value is returned: for every source, the
    share of the fits that keep it, over the fit on all events and on each
    half, at the chosen ``lambda`` and its two neighbours on the grid. A
    source kept by some of those fits but not by the chosen one gets its
    coefficient from least squares on every source that any of them keeps,
    so its size can be compared with the pair slope.
    """
    full = _lasso_path(X, y, None, s.glasso_n_lambda, s.glasso_lambda_min_ratio, s.glasso_tol)
    grid = full['lambda']
    if not np.any(grid > 0):
        return (np.zeros(X.shape[1]), 0.0, np.zeros(X.shape[1])) if with_share else (np.zeros(X.shape[1]), 0.0)
    half = np.arange(len(y)) % 2 if half is None else half
    half_paths = []

    def holdout(train, test):
        fit = _lasso_path(X[train], y[train], grid, s.glasso_n_lambda, s.glasso_lambda_min_ratio, s.glasso_tol)
        half_paths.append(fit['beta'])
        pred = X[test] @ fit['beta'] + fit['intercept'][None, :]
        return np.mean((y[test][:, None] - pred) ** 2, axis=0)

    total = holdout(half == 0, half == 1) + holdout(half == 1, half == 0)
    best = int(np.argmin(total))
    reduction = total[0] - total[best]
    tolerated = np.ones(len(total), dtype=bool) if not (np.isfinite(reduction) and reduction > 0) \
        else total <= total[best] + s.glasso_margin_frac * reduction
    li = int(np.flatnonzero(tolerated)[np.argmax(grid[tolerated])])
    beta = full['beta'][:, li].copy()
    support = np.flatnonzero(beta)
    if s.glasso_refit and support.size:
        design = np.column_stack([np.ones(len(y)), X[:, support]])
        beta[support] = np.linalg.lstsq(design, y, rcond=None)[0][1:]
    if not with_share:
        return beta, float(grid[li])
    near = [k for k in (li - 1, li, li + 1) if 0 <= k < len(grid)]
    kept_in = np.mean([path[:, k] != 0 for path in (full['beta'], *half_paths) for k in near], axis=0)
    some = np.flatnonzero(kept_in > 0)
    extra = np.isin(some, support, invert=True)
    if extra.any():
        centred = X[:, some] - X[:, some].mean(axis=0)
        fitted = np.linalg.lstsq(centred.T @ centred, centred.T @ (y - y.mean()), rcond=None)[0]
        beta[some[extra]] = fitted[extra]
    return beta, float(grid[li]), kept_in


def _glasso_kernel(u: np.ndarray, u_t: np.ndarray, tm_t: np.ndarray, lifted_t: np.ndarray | None,
                   thresholds: np.ndarray, neg_var: np.ndarray, s: FixSettings, priority: np.ndarray,
                   out: np.ndarray, share: np.ndarray) -> list:
    """
    ``glasso_matrix`` for every target in the compiled kernel, for the
    events' fixed random order with the share of the fits (``priority``
    and ``share`` given). Fills ``out`` and ``share`` and returns the
    targets the kernel could not solve, which the caller fits in numpy.

    The kernel reads the events in place and makes every fit of a target
    from one pass over its subsample: the sums and cross-products of the
    fluorophores over the events of even and of odd index give the path on
    all events, the path on each half and each half's error on the other
    half's path. The path is scikit-learn's objective, followed by cyclic
    coordinate descent and stopped by the duality gap at ``glasso_tol``.

    Solved tightly (``glasso_tol`` of 1e-10 or less) the path has one
    solution, and the kernel's coefficients and shares are numpy's to
    about 1e-13 (cross-products summed in event order rather than by BLAS,
    refits from the normal equations). At 1e-4 a path is
    stopped while sources at the edge of the fit are still entering and
    leaving, so where it stops depends on the solver's own sweeps: the
    kernel and scikit-learn then agree on most targets and differ on some
    by a source kept in one more or one fewer of the fits.
    """
    ffi, lib = _kernel.ffi, _kernel.lib
    n_fluor, n_all = u_t.shape
    beta, kept_in, span = (np.zeros((n_fluor, n_fluor)) for _ in range(3))      # target-major
    status = np.zeros(n_fluor, dtype=np.int32)
    order = np.ascontiguousarray(priority, dtype=np.float64)
    u_rows = np.ascontiguousarray(u, dtype=np.float64)          # events x fluorophores, for reads of one event

    def ptr(kind, a):
        return ffi.NULL if a is None else ffi.cast(kind, a.ctypes.data)

    arguments = (
        ptr('double *', u_rows), ptr('double *', u_t), ptr('double *', tm_t), ptr('double *', lifted_t), ptr('double *', order), int(n_all),
        int(n_fluor), int(s.min_negative_events), int(s.max_truncated_events), int(s.max_mask_passes),
        float(s.mask_tolerance), int(s.glasso_n_lambda), float(s.glasso_lambda_min_ratio),
        float(s.glasso_margin_frac), int(bool(s.glasso_refit)), float(s.glasso_tolerance), float(s.max_coefficient),
        float(s.glasso_tol), 10_000, float(_STREAM_LASSO * 1000), _ORDER_TURN, int(s.n_threads),
        ptr('double *', beta), ptr('double *', kept_in), ptr('double *', span), ptr('int *', status))
    if s.glasso_size_ramp:
        lib.fmu_glasso_targets_graded(*arguments, float(s.eligibility_low), float(s.eligibility_high))
    else:
        lib.fmu_glasso_targets(*arguments)
    left = []
    for t in range(n_fluor):
        if status[t] == 2:
            left.append(t)
            continue
        noise = np.sqrt(max(float(neg_var[t]), 0.0))
        for k in np.flatnonzero(beta[t]):
            if s.eligibility_ramp:
                kept_in[t, k] *= cut_ramp(span[t, k], s.min_span * abs(thresholds[k]), s.eligibility_low,
                                          s.eligibility_high) \
                    * cut_ramp(abs(beta[t, k]) * span[t, k], s.min_rise * noise, s.eligibility_low,
                               s.eligibility_high)
                if kept_in[t, k] <= 0:
                    beta[t, k] = 0.0
            elif not (span[t, k] > s.min_span * abs(thresholds[k])
                      and abs(beta[t, k]) * span[t, k] >= s.min_rise * noise):
                beta[t, k] = 0.0
        out[:, t] = beta[t]
        share[:, t] = np.where(beta[t] != 0, kept_in[t], 0.0)
    return left


def glasso_matrix(u: np.ndarray, tm: np.ndarray, thresholds: np.ndarray, neg_var: np.ndarray, rng,
                  s: FixSettings, warm: np.ndarray | None = None, priority: np.ndarray | None = None,
                  share: np.ndarray | None = None, u_t: np.ndarray | None = None,
                  tm_t: np.ndarray | None = None) -> np.ndarray:
    """
    Residual spillover matrix (source x target, zero diagonal) by
    ``correct.spectra.glasso()``'s phase one: every target's compensated
    abundance over its own negative events is regressed jointly on every
    other fluorophore's abundance with an L1 penalty, so a source that only
    correlates with the target through a third dye has that correlation
    absorbed by the third dye's coefficient. Negativity is re-decided with
    the fitted row removed up to ``max_mask_passes`` times. Coefficients
    below ``glasso_tolerance`` or above ``max_coefficient`` are zeroed, and
    a selected source must span ``min_span`` times its threshold over the
    target-negative events and rise by ``min_rise`` noise SDs across it.
    ``rng`` is one generator, or one per target. With ``warm`` (source x
    target slopes) the first negativity mask has them removed, so a source
    whose spillover lifts its positive events above the target's boundary
    is not left out of the fit that should find it.

    With ``priority`` (one per event) the target-negative events are
    subsampled by ``stable_subsample`` and the lasso's two halves are the
    events of even and of odd index. With ``share`` (source x target,
    filled here) each pair gets the share of the lasso's fits that keep it
    (``glasso_row``): the negativity mask then removes each coefficient
    times its share, and with ``eligibility_ramp`` the span and rise tests
    scale the share along their ramps where otherwise they zero the
    coefficient, and with ``glasso_size_ramp`` the size cut scales it too
    (a coefficient is then dropped only at ``eligibility_low`` times
    ``glasso_tolerance``). With both and ``lasso_kernel`` the targets are fitted in
    the compiled kernel when it is built (``_glasso_kernel``). ``u_t`` and
    ``tm_t`` are ``u`` and ``tm`` as contiguous fluorophores x events
    arrays, for a caller that already holds them.
    """
    n_fluor = u.shape[1]
    rngs = rng if isinstance(rng, (list, tuple)) else [rng] * n_fluor
    out = np.zeros((n_fluor, n_fluor))
    if share is not None:
        share[:] = 0.0
    u_t = np.ascontiguousarray(u.T) if u_t is None else u_t         # fluorophores x events
    tm_t = np.ascontiguousarray(tm.T) if tm_t is None else tm_t
    if warm is not None:
        # every target's lift from the other sources' slopes, in one product
        warm_off = np.array(warm, dtype=np.float64)
        np.fill_diagonal(warm_off, 0.0)
        lifted_all = np.ascontiguousarray((u @ warm_off).T)
    coefficients = np.zeros(n_fluor)
    targets = range(n_fluor)
    if s.use_kernel and s.lasso_kernel and LASSO_KERNEL_AVAILABLE and priority is not None \
            and share is not None and u_t.dtype == np.float64 and tm_t.dtype == np.float64 \
            and (not s.glasso_size_ramp or LASSO_SIZE_KERNEL_AVAILABLE):
        targets = _glasso_kernel(u, u_t, tm_t, None if warm is None else lifted_all, thresholds, neg_var, s,
                                 priority, out, share)
    for t in targets:
        rng = rngs[t]
        sources = np.array([k for k in range(n_fluor) if k != t])
        lifted = 0.0 if warm is None else lifted_all[t]
        neg_mask = u_t[t] - lifted <= tm_t[t]
        neg = np.flatnonzero(neg_mask)
        if neg.size < s.min_negative_events:
            continue
        beta = kept_in = None
        for _p in range(max(int(s.max_mask_passes), 1)):
            if priority is not None:
                idx = stable_subsample(neg, s.max_truncated_events, priority, _STREAM_LASSO * 1000 + t)
            else:
                idx = neg if neg.size <= s.max_truncated_events else \
                    np.sort(rng.choice(neg, int(s.max_truncated_events), replace=False))
            fit = glasso_row(u[np.ix_(idx, sources)], u[idx, t], s, None if priority is None else idx % 2,
                             share is not None)
            b = fit[0]
            size_share = None
            if share is not None and s.glasso_size_ramp:
                size_share = np.array([cut_ramp(abs(v), s.glasso_tolerance, s.eligibility_low, s.eligibility_high)
                                       for v in b])
                b[size_share <= 0] = 0.0
            else:
                b[np.abs(b) < s.glasso_tolerance] = 0.0
            b[np.abs(b) > s.max_coefficient] = 0.0
            beta = b
            coefficients[:] = 0.0
            coefficients[sources] = b
            if share is not None:
                kept_in = np.where(b != 0, fit[2], 0.0)
                if size_share is not None:
                    kept_in *= size_share
                coefficients[sources] *= kept_in
            nxt_mask = u_t[t] - u @ coefficients <= tm_t[t]
            if np.count_nonzero(nxt_mask) < s.min_negative_events:
                break
            moved = np.count_nonzero(neg_mask ^ nxt_mask)
            settled = moved / max(neg.size, 1) <= s.mask_tolerance
            neg_mask = nxt_mask
            neg = np.flatnonzero(nxt_mask)
            if settled:
                break
        noise = np.sqrt(max(float(neg_var[t]), 0.0))
        for k in np.flatnonzero(beta):
            span = float(np.ptp(u_t[sources[k], neg])) if neg.size > 1 else 0.0
            if kept_in is not None and s.eligibility_ramp:
                kept_in[k] *= cut_ramp(span, s.min_span * abs(thresholds[sources[k]]), s.eligibility_low,
                                       s.eligibility_high) \
                    * cut_ramp(abs(beta[k]) * span, s.min_rise * noise, s.eligibility_low, s.eligibility_high)
                if kept_in[k] <= 0:
                    beta[k] = 0.0
            elif not (span > s.min_span * abs(thresholds[sources[k]])
                      and abs(beta[k]) * span >= s.min_rise * noise):
                beta[k] = 0.0
        out[sources, t] = beta
        if share is not None:
            share[sources, t] = np.where(beta != 0, kept_in, 0.0)
    return out


# ---------------------------------------------------------------------------
# Raw-space signature
# ---------------------------------------------------------------------------

def _vif(x: np.ndarray) -> np.ndarray:
    """Variance inflation factor of each column (``.signature.vif()``)."""
    if x.shape[1] < 2:
        return np.ones(x.shape[1])
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.corrcoef(x, rowvar=False)
    r = np.where(np.isfinite(r), r, 0.0)
    np.fill_diagonal(r, 1.0)
    try:
        inv = np.linalg.inv(r)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(r)
    return np.maximum(np.diag(inv), 1.0)


def extract_raw_signature(raw: np.ndarray, spectra: np.ndarray, abundance: np.ndarray, target: int,
                          active: list | None = None, intercept: bool = True, multivariate: bool = True,
                          ridge: float = 1e-6, n_levels: int = 60, min_bin_events: int = 50,
                          min_events: int = 200, background_raw: np.ndarray | None = None,
                          detector_names: list | None = None) -> dict | None:
    """
    One fluorophore's signature from background-subtracted raw data of its
    own population (``extract.raw.signature()``).

    raw       : (n, D) raw events of the population, background removed.
    spectra   : (F, D) current spectra; rows other than ``target`` are fixed.
    abundance : (n, F) current abundance estimates of the same events.
    active    : fluorophore indices whose contribution is removed (default
                all); the target is always first.

    Events are binned by the target's abundance quantiles, as finely as
    ``min_bin_events`` per bin allows up to ``n_levels``. With
    ``multivariate`` every active abundance is a regressor of the bin-mean
    detector trace (ridge-stabilised, intercept unpenalised), so an error
    in a neighbouring row is not booked against the target. Too few bins
    for that falls back to subtracting the other rows at their current
    spectra and fitting the target alone.

    Returns None when the population cannot support a fit, otherwise
    ``signature`` (non-negative, L-inf normalised), ``signature_raw`` and
    ``stats``: n_events, n_bins, n_active, joint, x_span, explained,
    explained_total, resid_rel, intercept_rel, bg_align, clamp_frac,
    anchor_rel, vif_target, vif_max, vif_partner, deg_change, peak_curr,
    peak_new, peak_new_rel.
    """
    raw = np.asarray(raw, dtype=np.float64)
    n_fluor = spectra.shape[0]
    active = list(range(n_fluor)) if active is None else list(active)
    active = [target] + [a for a in active if a != target]
    n_floor = len(active) + 3
    if multivariate and n_levels < n_floor:
        raise ValueError(f'The joint signature fit needs more abundance bins than regressors; raise the '
                         f'bin count to at least {n_floor}.')
    n = raw.shape[0]
    if n < min_events:
        return None
    x = np.asarray(abundance, dtype=np.float64)[:, active]
    x_target = x[:, 0]
    n_levels_use = max(3, min(int(n_levels), n // int(min_bin_events)))
    fit_joint = multivariate and n_levels_use >= n_floor

    brk = np.unique(np.quantile(x_target, np.linspace(0.0, 1.0, n_levels_use + 1)))
    if brk.size < 3:
        return None
    bin_of = _cut_bins(x_target, brk) - 1
    counts = np.bincount(bin_of, minlength=brk.size - 1)
    present = np.flatnonzero(counts)
    if present.size < 3:
        return None
    counts_p = counts[present][:, None]
    y_bin = np.column_stack([np.bincount(bin_of, weights=raw[:, d], minlength=brk.size - 1)
                             for d in range(raw.shape[1])])[present] / counts_p
    x_bin = np.column_stack([np.bincount(bin_of, weights=x[:, a], minlength=brk.size - 1)
                             for a in range(x.shape[1])])[present] / counts_p
    xt = x_bin[:, 0]
    if xt.max() - xt.min() <= 0:
        return None
    nuisance = active[1:]
    n_bins = present.size

    if fit_joint and nuisance and n_bins >= x_bin.shape[1] + 2:
        design = np.column_stack([np.ones(n_bins), x_bin]) if intercept else x_bin
        scale = np.sqrt(np.mean(design ** 2, axis=0))
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        zd = design / scale
        penalty = np.diag(np.full(zd.shape[1], ridge))
        if intercept:
            penalty[0, 0] = 0.0
        try:
            coef = np.linalg.solve(zd.T @ zd + penalty, zd.T @ y_bin)
        except np.linalg.LinAlgError:
            return None
        coef = coef / scale[:, None]
        offset = coef[0].copy() if intercept else np.zeros(raw.shape[1])
        signature_raw = coef[1 if intercept else 0].copy()
        fitted = design @ coef
        y_res = y_bin
        fitted_total = fitted
    else:
        nuisance_fitted = x_bin[:, 1:] @ spectra[nuisance] if nuisance else np.zeros_like(y_bin)
        y_res = y_bin - nuisance_fitted
        if intercept:
            d2 = np.column_stack([np.ones(n_bins), xt])
            coef = np.linalg.lstsq(d2, y_res, rcond=None)[0]
            offset = coef[0].copy()
            signature_raw = coef[1].copy()
            fitted = d2 @ coef
        else:
            den = float(xt @ xt)
            if not np.isfinite(den) or den <= 0:
                return None
            offset = np.zeros(raw.shape[1])
            signature_raw = (xt @ y_res) / den
            fitted = np.outer(xt, signature_raw)
        fitted_total = fitted + nuisance_fitted

    offset[~np.isfinite(offset)] = 0.0
    signature_raw[~np.isfinite(signature_raw)] = 0.0
    resid_rel = np.linalg.norm(y_res - fitted) / max(np.linalg.norm(y_res), _EPS)
    top_signal = max(np.linalg.norm(xt.max() * signature_raw), _EPS)
    intercept_rel = np.linalg.norm(offset) / top_signal
    clamped = np.maximum(signature_raw, 0.0)
    clamp_frac = np.sum(np.maximum(-signature_raw, 0.0)) / max(np.sum(np.abs(signature_raw)), _EPS)
    if clamped.max() <= 0:
        return None
    signature = clamped / clamped.max()

    top = int(np.argmax(xt))
    top_norm = np.linalg.norm(y_bin[top])
    explained = np.linalg.norm(xt[top] * signature_raw) / top_norm if top_norm > 0 else 0.0
    for_total = fitted if fit_joint else fitted_total
    explained_total = np.linalg.norm(for_total[top]) / top_norm if top_norm > 0 else 0.0

    anchor_rel = np.nan
    if background_raw is not None and len(background_raw) > 0:
        anchor_rel = np.linalg.norm(np.asarray(background_raw).mean(axis=0)) / top_signal

    vif = _vif(x)
    vif_partner = -1
    if x.shape[1] > 1:
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.corrcoef(x, rowvar=False)[0, 1:]
        r = np.where(np.isfinite(r), r, 0.0)
        vif_partner = active[1 + int(np.argmax(np.abs(r)))]

    bg_align = np.nan
    if intercept:
        on, sn = np.linalg.norm(offset), np.linalg.norm(signature_raw)
        if on > 0 and sn > 0:
            bg_align = float(offset @ signature_raw / (on * sn))

    current = spectra[target]
    peak_curr = int(np.argmax(current))
    peak_new = int(np.argmax(signature))
    names = detector_names if detector_names is not None else [str(i) for i in range(raw.shape[1])]
    stats = {
        'n_events': int(n), 'n_bins': int(n_bins), 'n_active': len(active), 'joint': bool(fit_joint),
        'x_span': float(xt.max() - xt.min()), 'explained': float(explained),
        'explained_total': float(explained_total), 'resid_rel': float(resid_rel),
        'intercept_rel': float(intercept_rel), 'bg_align': float(bg_align), 'clamp_frac': float(clamp_frac),
        'anchor_rel': float(anchor_rel), 'vif_target': float(vif[0]), 'vif_max': float(vif.max()),
        'vif_partner': int(vif_partner), 'deg_change': float(row_angle(current, signature)[0]),
        'peak_curr': names[peak_curr], 'peak_new': names[peak_new],
        'peak_new_rel': float(current[peak_new] / max(current.max(), _EPS)),
    }
    return {'signature': signature, 'signature_raw': signature_raw, 'stats': stats}


def leakage(raw: np.ndarray, design: np.ndarray, target_row: int, panel_rows: list,
            rng, max_events: int = 20_000, priority: np.ndarray | None = None, key: int = 0) -> float:
    """
    Median off-target abundance in a fluorophore's own population as a
    fraction of its own median (``.fix.leakage()``); NaN when the own
    median is not positive. More than ``max_events`` events are subsampled:
    with ``rng``, or with ``priority`` (one per event) by
    ``stable_subsample``.
    """
    if len(raw) > max_events and priority is not None:
        raw = raw[stable_subsample(np.arange(len(raw)), max_events, priority, key)]
    elif len(raw) > max_events:
        raw = raw[rng.choice(len(raw), max_events, replace=False)]
    unmixed = unmix_ols(raw, design)
    on = np.median(unmixed[:, target_row])
    if not np.isfinite(on) or on <= 0:
        return np.nan
    off = [r for r in panel_rows if r != target_row]
    if not off:
        return np.nan
    return float(np.sum(np.abs(np.median(unmixed[:, off], axis=0))) / on)


def residual_change(raw: np.ndarray, design: np.ndarray, design_trial: np.ndarray, rng,
                    max_events: int = 20_000, priority: np.ndarray | None = None, key: int = 0) -> float:
    """
    Relative change of the OLS residual sum of squares of ``raw`` when the
    design changes from ``design`` to ``design_trial`` (same events for
    both); NaN when there are no events or no residual. A change that lies
    inside the span of the design leaves the residual unchanged, so this
    only sees the out-of-span part of a signature change. Subsampled as
    ``leakage``.
    """
    if len(raw) == 0:
        return np.nan
    if len(raw) > max_events and priority is not None:
        raw = raw[stable_subsample(np.arange(len(raw)), max_events, priority, key)]
    elif len(raw) > max_events:
        raw = raw[rng.choice(len(raw), max_events, replace=False)]

    def rss(d):
        r = raw - unmix_ols(raw, d) @ d
        return float(np.einsum('ij,ij->', r, r))

    before = rss(design)
    if not before > 0:
        return np.nan
    return rss(design_trial) / before - 1.0


def stratified_sample(abundance: np.ndarray, threshold_matrix: np.ndarray, n_total: int,
                      background_frac: float, min_stratum: int, rng) -> np.ndarray:
    """
    Event subsample stratified by positivity (``.fix.stratified.sample()``):
    every fluorophore's positive population has its own quota, with a floor
    that keeps a small population whole, and events positive for nothing
    are capped at ``background_frac`` of the total. Co-positive events
    belong to every stratum they are positive in.
    """
    n = abundance.shape[0]
    if n <= n_total:
        return np.arange(n)
    positive = (abundance - threshold_matrix) > 0
    background = np.flatnonzero(~positive.any(axis=1))
    pos_idx = [np.flatnonzero(positive[:, j]) for j in range(abundance.shape[1])]
    n_bg = min(background.size, int(round(background_frac * n_total)))
    budget = n_total - n_bg
    sizes = np.array([p.size for p in pos_idx])
    floor_n = np.minimum(sizes, int(min_stratum))
    if floor_n.sum() > budget:
        quota = np.minimum(sizes, np.floor(floor_n * budget / max(floor_n.sum(), 1)).astype(np.int64))
    else:
        spare = np.maximum(sizes - floor_n, 0)
        leftover = budget - floor_n.sum()
        extra = leftover * spare / spare.sum() if spare.sum() > 0 else np.zeros(len(sizes))
        quota = np.minimum(sizes, floor_n + np.round(extra).astype(np.int64))
    chosen = [p if p.size <= k else rng.choice(p, int(k), replace=False) for p, k in zip(pos_idx, quota)]
    chosen_pos = np.unique(np.concatenate(chosen)) if chosen else np.empty(0, dtype=np.int64)
    chosen_bg = background if n_bg >= background.size else rng.choice(background, n_bg, replace=False)
    return np.concatenate([chosen_pos, chosen_bg]).astype(np.int64)


# ---------------------------------------------------------------------------
# fix.my.unmix
# ---------------------------------------------------------------------------

@dataclass
class FixResult:
    fluor_names: list
    detector_names: list
    spectra_start: np.ndarray
    spectra: np.ndarray
    spectra_backsolved: np.ndarray
    spillover: np.ndarray
    compensation: np.ndarray
    trust: np.ndarray
    coefficient_log: list
    source_log: list
    signature_log: list
    convergence_log: list
    spillover_history: list | None
    thresholds: np.ndarray
    neg_thresholds: np.ndarray
    dominant_counts: np.ndarray
    af_assignment: list | None
    prior_fallback: list | None
    recovery: list | None
    n_events: int
    n_events_fit: int
    settings: dict = field(default_factory=dict)
    background: Background | None = field(default=None, repr=False)
    smooth_log: list | None = None          # smooth_fix: one entry per round

    @property
    def accepted(self) -> np.ndarray:
        out = np.zeros(len(self.fluor_names), dtype=bool)
        for row in self.signature_log:
            out[row['index']] = row['accepted']
        return out


def _thresholds(unstained_comp: np.ndarray, s: FixSettings) -> tuple[np.ndarray, np.ndarray]:
    """
    Flat upper and lower boundaries from the unstained events. The lower one
    has its own quantile: a share of a correctly unmixed population as large
    as 1 - its quantile lies below it, so it must stay well under
    ``max_hypernegative_frac`` or the hypernegative check takes the trust of
    correct coefficients.
    """
    by_fluor = np.ascontiguousarray(np.transpose(unstained_comp))
    upper = s.unstained_margin * np.quantile(by_fluor, s.unstained_threshold, axis=1)
    lower = s.unstained_margin * np.quantile(by_fluor, 1.0 - s.lower_unstained_threshold, axis=1)
    return upper, lower


def _reject_reason(st: dict, threshold: float, s: FixSettings, reach: float = 1.0) -> str | None:
    """First acceptance gate a candidate fails, cheapest and most decisive first. ``reach``: the multiple of
    their cuts above which the fit and the offset refuse the row (more than 1 where they scale its step up to
    that multiple, ``gate_ramp``)."""
    if st['x_span'] <= s.min_span * abs(threshold):
        return 'span'
    et = st['explained_total']
    if not np.isfinite(et) or et < s.min_explained or et > s.max_explained:
        return 'explained'
    if st['resid_rel'] > reach * s.max_resid:
        return 'fit'
    if st['intercept_rel'] > reach * s.max_intercept:
        return 'offset'
    if np.isfinite(st['bg_align']) and st['bg_align'] < s.min_bg_align:
        return 'background.confound'
    if st['clamp_frac'] > s.max_clamp_frac:
        return 'negative.mass'
    if st['deg_change'] > s.max_angle:
        return 'angle'
    if np.isfinite(st['anchor_rel']) and st['anchor_rel'] > s.max_anchor:
        return 'background'
    if st['vif_target'] > s.max_vif:
        return 'collinear'
    if st['peak_new'] != st['peak_curr'] and st['peak_new_rel'] < s.peak_shift_min_rel:
        return 'peak.shift'
    return None


def _check_settings(s: FixSettings) -> None:
    if s.phase_two_rows not in PHASE_TWO_ROWS:
        raise ValueError(f'Unknown phase-two row selection "{s.phase_two_rows}".')
    if s.phase_two_adopt not in PHASE_TWO_ADOPT:
        raise ValueError(f'Unknown phase-two adoption "{s.phase_two_adopt}".')
    if s.combined_part not in COMBINED_PARTS:
        raise ValueError(f'Unknown combined part "{s.combined_part}".')
    if s.phase_two_fallback not in PHASE_TWO_FALLBACK:
        raise ValueError(f'Unknown phase-two fallback "{s.phase_two_fallback}".')
    if s.phase_two_active not in PHASE_TWO_ACTIVE:
        raise ValueError(f'Unknown phase-two active set "{s.phase_two_active}".')
    if s.phase_two_rescue not in PHASE_TWO_RESCUE:
        raise ValueError(f'Unknown phase-two rescue "{s.phase_two_rescue}".')
    if s.smooth_mode not in SMOOTH_MODES:
        raise ValueError(f'Unknown smooth mode "{s.smooth_mode}".')
    if s.smooth_step not in SMOOTH_STEPS:
        raise ValueError(f'Unknown smooth step "{s.smooth_step}".')
    if int(s.relax_from) < 0:
        raise ValueError('The round the relaxed settings apply from must be 0 (off) or more.')
    unknown = [key for key in dict(s.relax_settings) if key not in FixSettings.__dataclass_fields__]
    if unknown:
        raise ValueError(f'Unknown relaxed settings: {", ".join(unknown)}.')
    if s.leakage_channels not in LEAKAGE_CHANNELS:
        raise ValueError(f'Unknown leakage channels "{s.leakage_channels}".')
    if s.tandem_min_coefficient < 0:
        raise ValueError('The tandem coefficient floor must be >= 0.')
    if not s.coexpression_min_amount > 0:
        raise ValueError('The co-expression gate reads parts above a size greater than 0.')
    if not 0 <= s.tandem_majority <= 1 or not s.tandem_majority_width > 0 or s.tandem_majority_clear < 0 \
            or s.tandem_majority_below < 0:
        raise ValueError('The tandem majority share must be within 0 to 1, its width above 0, and its '
                         'distance from zero and smallest slope below zero not negative.')
    if not (0.0 <= s.phase_two_present_frac <= 1.0 and 0.0 <= s.phase_two_present_corr <= 1.0
            and s.phase_two_present_mean >= 0.0 and 0.0 <= s.rescue_min_weight <= 1.0):
        raise ValueError('The present-dye shares and the rescue weight must lie between 0 and 1.')
    if not (0.0 < s.consensus_min_rounds <= 1.0 and s.consensus_max_spread >= 0.0):
        raise ValueError('Consensus needs 0 < min rounds <= 1 and a spread >= 0.')
    if s.stop_rule not in STOP_RULES:
        raise ValueError(f'Unknown stop rule "{s.stop_rule}".')
    if s.stall_rule not in STALL_RULES:
        raise ValueError(f'Unknown stall rule "{s.stall_rule}".')
    if s.stop_rule == 'settled' and (not 0.0 < s.stop_trust <= 1.0 or int(s.stop_confirm) < 1):
        raise ValueError('The settled stop rule needs 0 < stop_trust <= 1 and stop_confirm >= 1.')
    if s.disagreement_reference not in DISAGREEMENT_REFERENCES:
        raise ValueError(f'Unknown disagreement reference "{s.disagreement_reference}".')
    if not 0.0 < s.envelope_quantile < s.envelope_scale_quantile < 1.0:
        raise ValueError('The envelope scale quantile must lie between the envelope quantile and 1.')
    if int(s.smooth_rounds) < 1 or not 0.0 < s.smooth_fraction <= 1.0:
        raise ValueError('Smooth updates need at least one round and 0 < fraction <= 1.')
    if s.hypernegative_scope not in ('pair', 'exclusive'):
        raise ValueError(f'Unknown hypernegative scope "{s.hypernegative_scope}".')
    if not (s.hypernegative_k > 0 and 0 <= s.hypernegative_low < s.hypernegative_high
            and s.hypernegative_floor > 0):
        raise ValueError('The hypernegative weight needs k > 0, 0 <= low < high and floor > 0.')
    if s.hypernegative_rule not in HYPERNEGATIVE_RULES:
        raise ValueError(f'Unknown hypernegative rule "{s.hypernegative_rule}".')
    if s.residual_gate not in RESIDUAL_GATES:
        raise ValueError(f'Unknown residual gate "{s.residual_gate}".')
    if int(s.restricted_folds) < 2 or s.restricted_min_z < 0:
        raise ValueError('The restricted residual gate needs at least 2 folds and z >= 0.')
    if s.line_start not in LINE_STARTS:
        raise ValueError(f'Unknown line start "{s.line_start}".')
    if any(not 0.0 < part < 1.0 for part in s.line_backoff):
        raise ValueError('The parts of a line-started slope to fall back on lie between 0 and 1.')
    if s.line_band <= 0 or not 0.0 < s.line_min_share <= 1.0 or s.line_zero_ratio < 0 or s.line_min_slope < 0:
        raise ValueError('The line start needs a band > 0, 0 < share <= 1, a zero ratio >= 0 and a slope >= 0.')
    if not (0 <= s.source_events_low < s.source_events_high):
        raise ValueError('The source event range needs 0 <= low < high.')
    if not (0.0 < s.negative_tail < 0.5):
        raise ValueError('The negative tail must lie between 0 and 0.5.')
    if not (0.5 < s.unstained_threshold < 1.0 and 0.5 < s.lower_unstained_threshold < 1.0):
        raise ValueError('The unstained quantiles must lie between 0.5 and 1.')
    if s.row_event_trust < 0 or s.source_event_trust < 0:
        raise ValueError('An event trust is 0 (off) or a positive number of events.')
    if s.row_shrink_trust < 0:
        raise ValueError('The row shrink trust is 0 (off) or a positive multiple of the squared standard error.')
    if s.row_event_count not in ('own', 'clear') or s.event_trust_floor < 0:
        raise ValueError("row_event_count is 'own' or 'clear', and the event trust floor is 0 or more events.")
    if not set(s.plausibility_ramp_parts) <= {'projection', 'trial', 'step'}:
        raise ValueError("plausibility_ramp_parts may hold 'projection', 'trial' and 'step'.")
    if s.plausibility_ramp != 0 and not s.plausibility_ramp > 1.0:
        raise ValueError('plausibility_ramp must be 0 (off) or above 1.')
    if s.gate_ramp != 0 and not s.gate_ramp > 1.0:
        raise ValueError('gate_ramp must be 0 (off) or above 1.')
    if not s.glasso_tol > 0:
        raise ValueError('glasso_tol must be positive.')
    if s.plausibility_ratio < 0 or s.plausibility_floor < 0 or not 0.0 < s.plausibility_reject <= 1.0:
        raise ValueError('Plausibility bounds need ratio >= 0, floor >= 0 and 0 < reject share <= 1.')
    if not 0.0 < s.shared_cosine < 1.0 or s.shared_min_slope < 0 or s.shared_power < 0 or \
            not 0.0 <= s.shared_alignment <= 1.0:
        raise ValueError('The shared-direction check needs 0 < cosine < 1, slope >= 0 and power >= 0.')
    if s.af_penalty_width <= 0:
        raise ValueError('The AF penalty needs a positive width.')
    if s.af_exclude < 0:
        raise ValueError('The AF exclusion needs a number of directions of 0 (off) or more.')
    if not 0.0 < s.eligibility_low < s.eligibility_high:
        raise ValueError('The eligibility ramp needs 0 < low < high.')


def event_trust(n, k: float, floor: float = 0.0) -> np.ndarray:
    """Trust ``m / (m + k)`` in ``n`` events, ``m`` being the events above ``floor`` (no trust at or below it)."""
    above = np.maximum(np.asarray(n, dtype=float) - floor, 0.0)
    return above / (above + k)


def shrink_trust(change: np.ndarray, row_sum: np.ndarray, row_squares: np.ndarray, n: np.ndarray,
                 scale: float = 1.0) -> np.ndarray:
    """
    Trust in each row's averaged correction from how well the rounds that
    made it agree: ``size / (size + scale * error)``, ``size`` the squared
    length of ``change`` (F, D) and ``error`` the squared standard error of
    the mean of the ``n`` (F,) rows the rounds returned, whose sum is
    ``row_sum`` (F, D) and whose summed squared lengths are ``row_squares``
    (F,). 1 for a row with fewer than two rounds or with no change.
    """
    n = np.asarray(n, dtype=float)
    mean = row_sum / np.maximum(n, 1.0)[:, None]
    varied = np.maximum(row_squares - n * (mean ** 2).sum(axis=1), 0.0)
    error = varied / np.maximum(n * (n - 1.0), 1.0)
    size = (np.asarray(change, dtype=float) ** 2).sum(axis=1)
    trust = size / np.maximum(size + scale * error, _EPS)
    return np.where((n >= 2) & (size > 0), trust, 1.0)


def source_evidence(u: np.ndarray, u0: np.ndarray, thresholds: np.ndarray, spread: np.ndarray | None,
                    s: FixSettings, rng, n_events: int | None = None, square: np.ndarray | None = None,
                    priority: np.ndarray | None = None) -> dict:
    """
    Clearly positive events of every source fluorophore and the weight they
    earn.

    An event is clearly positive for a source when it is above both its
    spread-scaled unstained boundary and the upper bound of the stained
    sample's own negative population in that channel (``negative_bound``),
    and (with ``source_dominant``) the source is its dominant fluorophore.
    The unstained sample, compensated the same way and judged by the same
    rule, gives the rate of spurious clear positives (AF outliers, noise
    tails); ``excess`` is the count in ``u`` minus that rate times
    ``n_events`` (default ``len(u)``; the whole sample when ``u`` is a
    stratified subsample, which keeps small populations whole). The weight
    rises smoothly from 0 at ``source_events_low`` excess events to 1 at
    ``source_events_high``; with ``source_event_trust`` (``k``) it is
    ``event_trust`` of the excess from ``source_events_low`` up and 0 below.

    Returns ``t_clear`` (n, F) per-event boundaries, ``bound`` (F,), per
    source ``n_clear``, ``baseline``, ``excess`` and ``weight``, and each
    event's ``dominant`` fluorophore (None without ``source_dominant``).
    ``rng`` is one generator, or one per fluorophore; ``priority`` (one per
    event) is ``negative_bound``'s stable subsampling.
    """
    n_fluor = u.shape[1]
    n_events = len(u) if n_events is None else int(n_events)
    rngs = rng if isinstance(rng, (list, tuple)) else [rng] * n_fluor
    tm = spread_thresholds(u, thresholds, spread, s.spread_kappa, square=square)
    tm0 = spread_thresholds(u0, thresholds, spread, s.spread_kappa, square=square)
    dyn = _dynamic_range(u, thresholds)
    bound = np.array([negative_bound(u[:, f], tm[:, f], s.negative_tail, rngs[f], s.negative_bound_events,
                                     priority=priority, key=_STREAM_EVIDENCE * 1000 + f, polish=s.mode_polish)
                      for f in range(n_fluor)])
    t_clear = np.maximum(tm, bound[None, :])
    clear = u > t_clear
    clear0 = u0 > np.maximum(tm0, bound[None, :])
    dominant = None
    if s.source_dominant:
        own = np.arange(n_fluor)[None, :]
        dominant = _dominance(u, thresholds, tm, dyn)
        clear &= dominant[:, None] == own
        clear0 &= _dominance(u0, thresholds, tm0, dyn)[:, None] == own
    n_clear = clear.sum(axis=0)
    baseline = clear0.mean(axis=0) * n_events
    excess = n_clear - baseline
    if s.source_event_trust > 0:
        weight = np.where(excess >= s.source_events_low,
                          event_trust(excess, s.source_event_trust, s.event_trust_floor), 0.0)
    else:
        weight = smoothstep(excess, s.source_events_low, s.source_events_high)
    return {'t_clear': t_clear, 'bound': bound, 'n_clear': n_clear, 'baseline': baseline, 'excess': excess,
            'weight': weight, 'dominant': dominant}


def _pair_checks_kernel(u_t: np.ndarray, t_clear_t: np.ndarray, dominant: np.ndarray | None, candidates: list,
                        marker: np.ndarray, neg_var: np.ndarray, noise_line: np.ndarray, noise_square: np.ndarray,
                        tail_base: dict, s: FixSettings) -> dict:
    """
    The proportion check and the hypernegative weight ('weight' rule, 'pair'
    scope) of every candidate coefficient in the compiled kernel, with
    numpy's numbers. Per candidate: ``n`` the source's clearly positive
    events (those it dominates when ``dominant`` is given), ``on_line`` the
    share of them on the coefficient's line (NaN when the check does not
    apply), ``base`` the share more than ``hypernegative_k`` noise SDs
    below zero before any coefficient is taken out (``tail_base``'s when
    it holds the pair), ``weight`` and ``after`` the tail weight and that
    share with the whole coefficient taken out, ``part`` the largest part
    of the coefficient that keeps the whole weight and ``after_part`` the
    share with that part taken out (NaN when no part passes).
    """
    ffi, lib = _kernel.ffi, _kernel.lib
    src = np.array([c[0] for c in candidates], dtype=np.int64)
    ch = np.array([c[1] for c in candidates], dtype=np.int64)
    n = len(candidates)
    slope = np.ascontiguousarray(marker[src, ch], dtype=np.float64)
    floor_var = np.ascontiguousarray(neg_var[ch], dtype=np.float64)
    line = np.ascontiguousarray(noise_line[src, ch], dtype=np.float64)
    square = np.ascontiguousarray(noise_square[src, ch], dtype=np.float64)
    base_in = np.array([tail_base.get((int(a), int(b)), np.nan) for a, b in zip(src, ch)], dtype=np.float64)
    owner = None if dominant is None else np.ascontiguousarray(dominant, dtype=np.int64)
    out = {key: np.empty(n) for key in ('on_line', 'base', 'weight', 'after', 'part', 'after_part')}
    out['n'] = np.empty(n, dtype=np.int64)

    def ptr(kind, a):
        return ffi.NULL if a is None else ffi.cast(kind, a.ctypes.data)

    lib.fmu_pair_checks(
        ptr('double *', u_t), ptr('double *', t_clear_t), int(u_t.shape[1]), ptr('int64_t *', owner), int(n),
        ptr('int64_t *', src), ptr('int64_t *', ch), ptr('double *', slope), ptr('double *', floor_var),
        ptr('double *', line), ptr('double *', square), ptr('double *', base_in), int(bool(s.proportion_check)),
        float(s.line_min_slope), float(s.line_band), int(s.min_hypernegative_events), float(s.hypernegative_k),
        float(s.hypernegative_low), float(s.hypernegative_high), float(s.hypernegative_floor),
        float(norm.cdf(-s.hypernegative_k)), int(s.n_threads), ptr('double *', out['on_line']),
        ptr('int64_t *', out['n']), ptr('double *', out['base']), ptr('double *', out['weight']),
        ptr('double *', out['after']), ptr('double *', out['part']), ptr('double *', out['after_part']))
    return out


def fix_my_unmix(spectra: np.ndarray, fluor_names: list, unstained: dict, stained: dict,
                 background: Background, settings: FixSettings | None = None, spread: np.ndarray | None = None,
                 variant_deltas: list | None = None, true_spectra: np.ndarray | None = None,
                 detector_names: list | None = None, progress=None,
                 reference_spectra: np.ndarray | None = None, tandems: list | None = None,
                 pair_noise: dict | None = None, majority_taken: set | None = None,
                 box_ramp: float = 0.0) -> FixResult:
    """
    Correct in-span reference-spectrum error from fully stained events.

    spectra        : (F, D) reference spectra; a row named ``AF`` is left
                     out (the per-cell AF library replaces it).
    unstained      : the unstained sample's events unmixed by
                     ``project_events`` over the non-AF rows (thresholds).
    stained        : the fully stained events, likewise (``concatenate``
                     for several samples).
    background     : the AF background of both (``background_for``).
    spread         : (F, F) Spillover Spreading Matrix over ``fluor_names``
                     (source x target), or None for flat boundaries.
    variant_deltas : per row of ``spectra``, a (variants x D) delta matrix
                     or None; enables the variant leakage prior.
    true_spectra   : (F, D) ground truth, purely diagnostic (``recovery``).
    progress       : optional ``progress(text)`` callback.
    reference_spectra : (F, D) rows the plausibility bounds are measured
                     from (default ``spectra``; ``smooth_fix`` passes the
                     spectra its rounds started from).
    tandems        : ``(row, parent_row)`` pairs over the rows of ``spectra``
                     (``tandem_pairs``): tandem fluorophores whose parent is
                     in the panel, for the parent-fraction candidate.
    majority_taken : names of the tandems whose majority line has been
                     taken (``tandem_majority``); added to here, and handed
                     from round to round by ``smooth_fix``.
    box_ramp       : above 1, the plausibility box holds a detector back
                     along a ramp from its bound to this multiple of it
                     (``clip_to_plausible``) and refuses no row;
                     ``smooth_fix`` passes ``plausibility_ramp`` in the
                     rounds whose gates are lifted.

    See the module docstring for the method. Returns a FixResult whose
    ``spectra`` keep every row that failed a gate.
    """
    s = settings or FixSettings()
    _check_settings(s)
    say = progress or (lambda _t: None)
    rng = np.random.default_rng(s.seed)

    def streams(purpose: int, n: int):
        """The shared generator, or with ``seed_streams`` one per index keyed by (seed, purpose, index)."""
        if not s.seed_streams:
            return rng
        return [np.random.default_rng([s.seed, purpose, i]) for i in range(n)]

    spectra = np.asarray(spectra, dtype=np.float64)
    names = list(fluor_names)
    if len(names) != spectra.shape[0]:
        raise ValueError('fluor_names must name every row of spectra.')
    fl = [i for i, nm in enumerate(names) if nm != AF_NAME]
    n_fluor = len(fl)
    if n_fluor < 2:
        raise ValueError('At least two panel fluorophores are required.')
    fnames = [names[i] for i in fl]
    names_idx = {n: i for i, n in enumerate(fnames)}
    spectra_fluor = spectra[fl]
    fixed_names = [str(n) for n in (s.fixed_fluorophores or ())]
    unknown = [n for n in fixed_names if n not in fnames]
    if unknown:
        logger.warning('Fix My Unmix: fluorophores to keep fixed not in the panel, ignored: %s', ', '.join(unknown))
    fixed = np.array([n in fixed_names for n in fnames], dtype=bool)
    excluded = fixed if s.exclude_fixed_targets else np.zeros(n_fluor, dtype=bool)
    kept = np.flatnonzero(~excluded)
    for fit in (stained, unstained):
        if fit['residual'].shape[1] != spectra.shape[1]:
            raise ValueError('The spectra and the spectral channels of the data do not match.')
        if fit['abundance'].shape[1] != n_fluor:
            raise ValueError('The events were not unmixed with the panel\'s fluorophores.')
    if len(stained['abundance']) == 0 or len(unstained['abundance']) < 3:
        raise ValueError('Fix My Unmix needs fully stained and unstained events.')
    if s.multivariate and s.update_spectra and s.n_levels < n_fluor + 3:
        raise ValueError(f'The joint signature fit needs at least {n_fluor + 3} abundance bins for '
                         f'{n_fluor} fluorophores; raise the bin count.')
    det_names = detector_names or [f'D{i}' for i in range(spectra.shape[1])]
    spread_fl = None
    if spread is not None:
        spread = np.asarray(spread, dtype=np.float64)
        spread_fl = align_spread(spread[np.ix_(fl, fl)] if spread.shape[0] == len(names) else spread, n_fluor)
    # the variance a source adds to a target per unit of its brightness and per unit of brightness squared
    noise_line = align_spread(spread_fl if pair_noise is None else pair_noise['line'], n_fluor)
    noise_square = align_spread(None if pair_noise is None else pair_noise['square'], n_fluor)
    # the spread behind the per-event positive and negative boundaries
    bound_line, bound_square = spread_fl, None
    if s.fitted_boundaries and pair_noise is not None:
        bound_line, bound_square = noise_line, noise_square

    bg = background
    if bg.basis.shape[1] != spectra.shape[1]:
        raise ValueError('The AF background and the spectra have different detectors.')
    design = np.vstack([bg.basis, spectra_fluor])
    if design.shape[0] > design.shape[1]:
        raise ValueError('The AF mean plus the panel exceeds the detector count.')

    # rows the plausibility bounds, the shared-direction cosines and the dyes' own AF likeness are measured from
    reference = spectra_fluor if reference_spectra is None else np.asarray(reference_spectra, dtype=np.float64)
    if reference.shape[0] == len(names) and len(names) != n_fluor:
        reference = reference[fl]
    if reference.shape != spectra_fluor.shape:
        raise ValueError('reference_spectra must match the panel spectra.')
    reference = reference / np.maximum(reference.max(axis=1, keepdims=True), _EPS)
    plausible = s.plausibility_ratio > 0
    allow = plausible_change(reference, s.plausibility_ratio, s.plausibility_floor) if plausible else None
    box_trial = plausible and (not box_ramp > 1.0 or 'trial' in s.plausibility_ramp_parts)
    ref_cosine = cosine_similarity(reference) if s.shared_direction else None
    af_out = af_directions(bg.af_spectra, s.af_exclude)
    dye_af = None
    if s.af_penalty:
        dye_af = np.array([af_likeness(reference[i], bg.af_spectra) for i in range(n_fluor)])

    prior = None
    if s.leakage_prior and variant_deltas is not None:
        prior = variant_leakage_prior(spectra_fluor, [variant_deltas[i] for i in fl], bg.basis, s.span_fraction)

    def joint_lasso(u, tm, thresholds, neg_var, warm=None, u_t=None, tm_t=None):
        """``glasso_matrix`` over the channels that are not excluded (zero rows and columns for those), and
        with ``glasso_share`` the share of the lasso's fits that keep each pair (else None)."""
        rngs = streams(_STREAM_LASSO, n_fluor)
        share = np.zeros((n_fluor, n_fluor)) if s.glasso_share else None
        if not excluded.any():
            return glasso_matrix(u, tm, thresholds, neg_var, rngs, s, warm, draw_order, share, u_t, tm_t), share
        rngs = [rngs[k] for k in kept] if isinstance(rngs, list) else rngs
        out = np.zeros((n_fluor, n_fluor))
        if kept.size < 2:
            return out, share
        share_kept = None if share is None else np.zeros((kept.size, kept.size))
        out[np.ix_(kept, kept)] = glasso_matrix(u[:, kept], tm[:, kept], thresholds[kept], neg_var[kept], rngs, s,
                                                None if warm is None else warm[np.ix_(kept, kept)], draw_order,
                                                share_kept)
        if share is not None:
            share[np.ix_(kept, kept)] = share_kept
        return out, share

    stained_fit = {k: stained[k] for k in ('abundance', 'residual', 'af_idx', 'af_scale')}
    unstained_fit = {k: unstained[k] for k in ('abundance', 'residual', 'af_idx', 'af_scale')}
    stained_full = stained_fit
    n_events = len(stained_fit['abundance'])

    if s.downsample and s.downsample < n_events:
        thr_rough = s.unstained_margin * np.quantile(unstained_fit['abundance'], s.unstained_threshold, axis=0)
        tm_rough = spread_thresholds(stained_fit['abundance'], thr_rough, bound_line, s.spread_kappa, square=bound_square)
        keep = stratified_sample(stained_fit['abundance'], tm_rough, int(s.downsample),
                                 s.downsample_background_frac, s.downsample_min_stratum,
                                 rng if not s.seed_streams else np.random.default_rng([s.seed, _STREAM_DOWNSAMPLE]))
        stained_fit = {k: v[keep] for k, v in stained_fit.items()}
    # stable_draws: one random number per event, drawn once, that every subsample and split is read from
    draw_order = np.random.default_rng([s.seed, _STREAM_ORDER]).random(len(stained_fit['abundance'])) \
        if s.stable_draws else None

    parent_of = {}
    for row, parent in (tandems or ()):
        row, parent = int(row), int(parent)
        if row in fl and parent in fl and row != parent:
            parent_of[fl.index(row)] = fl.index(parent)

    # ---- phase one --------------------------------------------------------
    eye = np.eye(n_fluor)
    off_diag = ~eye.astype(bool)
    spill = eye.copy()
    trust = eye.copy()
    slope_warm = np.zeros((n_fluor, n_fluor))
    tail_base = {}                                          # 'weight': each pair's share before any coefficient
    majority_taken = set() if majority_taken is None else majority_taken
    convergence_log = []
    history = [] if s.keep_history else None
    delta_history = [np.nan, np.nan, np.nan]
    delta_best, since_best = np.inf, 0
    below_run = 0                           # iterations in a row below the threshold
    pair_log = []
    source_log = []
    stop_reason = 'iteration limit'
    for it in range(1, int(s.max_iter) + 1):
        try:
            comp = np.linalg.inv(spill)
        except np.linalg.LinAlgError:
            stop_reason = 'singular spillover'
            logger.warning('Fix My Unmix: spillover matrix became singular; stopping.')
            break
        say(f'Phase one: iteration {it}')
        u = stained_fit['abundance'] @ comp
        u0 = unstained_fit['abundance'] @ comp
        af_slope = None
        if s.af_trend and np.any(unstained_fit['af_scale'] > 0):
            af_slope, af_centre = af_trend_slopes(u0, unstained_fit['af_scale'])
            u = u - np.outer(stained_fit['af_scale'] - af_centre, af_slope)
            u0 = u0 - np.outer(unstained_fit['af_scale'] - af_centre, af_slope)
        thresholds, neg_thresholds = _thresholds(u0, s)
        neg_var = _mad(u0) ** 2
        tm = spread_thresholds(u, thresholds, bound_line, s.spread_kappa, square=bound_square)
        ntm = spread_thresholds(u, neg_thresholds, bound_line, s.spread_kappa, side='lower', square=bound_square)
        evidence = source_evidence(u, u0, thresholds, bound_line, s, streams(_STREAM_EVIDENCE, n_fluor), n_events,
                                   square=bound_square, priority=draw_order)
        t_clear = evidence['t_clear']
        dominant = evidence['dominant']

        marker = eye.copy()
        trust = eye.copy()
        taken_part = np.ones((n_fluor, n_fluor))            # hypernegative_graded: the part of each coefficient that passes
        pair_log = []
        source_log = []
        rows_of = {}
        candidates = []
        joint = joint_share = None
        anchored = np.zeros((n_fluor, n_fluor))
        if s.glasso_check and not s.glasso_warm:
            say(f'Phase one: iteration {it}, joint lasso')
            joint, joint_share = joint_lasso(u, tm, thresholds, neg_var)
        slope_rngs = streams(_STREAM_SLOPES, n_fluor)
        u_t = np.ascontiguousarray(u.T)                     # channels x events
        tm_t = np.ascontiguousarray(tm.T)
        ntm_t = np.ascontiguousarray(ntm.T)
        t_clear_t = np.ascontiguousarray(t_clear.T)
        for src in range(n_fluor):
            chans = [c for c in range(n_fluor) if c != src and not excluded[c]]
            w_src = 0.0 if fixed[src] else float(evidence['weight'][src])
            source_log.append({'source': fnames[src], 'negative_bound': float(evidence['bound'][src]),
                               'clear_events': int(evidence['n_clear'][src]),
                               'baseline_events': float(evidence['baseline'][src]),
                               'excess_events': float(evidence['excess'][src]), 'source_weight': w_src,
                               'af_likeness': np.nan, 'af_penalty': np.nan, 'plausible_project': 0.0, 'af_gated': False,
                               'fixed': bool(fixed[src])})
            if af_slope is not None:
                source_log[-1]['af_trend'] = float(af_slope[src])
                own = u[:, src] > t_clear[:, src]
                if own.sum() >= s.min_negative_events:
                    brightness = u[own, src] - u[own, src].mean()
                    amount = stained_fit['af_scale'][own]
                    source_log[-1]['af_lean'] = float(brightness @ (amount - amount.mean())
                                                      / max(float(brightness @ brightness), _EPS))
            est = None
            if w_src > 0:
                spread_var = np.zeros(len(chans)) if spread_fl is None else spread_fl[src, chans]
                est = envelope_slopes_indexed(u_t, tm_t, ntm_t, t_clear_t, src, chans, spread_var, neg_var[chans],
                                              None if dominant is None else dominant == src, slope_warm[src, chans],
                                              slope_rngs[src] if s.seed_streams else slope_rngs, s,
                                              draw_order, _STREAM_SLOPES * 1000 + src)
            line_of = {}
            if est is not None and s.line_start == 'refused':
                refused = [ci for ci in range(len(chans)) if not np.isfinite(est['slope_anchored'][ci])
                           or not est['coverage'][ci] >= s.min_negative_frac]
                own = u[:, src] > t_clear[:, src]
                if dominant is not None:
                    own &= dominant == src
                bulk = np.flatnonzero(u[:, src] <= t_clear[:, src])
                if refused and own.sum() >= s.min_negative_events and bulk.size >= s.min_bin_negative:
                    bulk = bulk[::max(1, bulk.size // int(s.max_truncated_events))] if draw_order is None else \
                        stable_subsample(bulk, s.max_truncated_events, draw_order, _STREAM_LINE * 1000 + src)
                    x_own = u[own, src] - float(np.median(u[bulk, src]))
                    if np.all(x_own > 0):
                        for ci in refused:
                            ch = chans[ci]
                            sd = pair_sd(x_own, neg_var[ch], noise_line[src, ch], noise_square[src, ch])
                            line_of[ci] = line_through_events(
                                x_own, u[own, ch] - half_sample_mode(u[bulk, ch], s.mode_polish), sd, s.line_band,
                                s.mode_polish)
                started = sorted(ci for ci, (slope_line, on_line, at_zero) in line_of.items()
                                 if s.line_min_slope <= abs(slope_line) <= s.max_coefficient
                                 and on_line >= s.line_min_share and at_zero <= s.line_zero_ratio * on_line)
                if started:
                    sub = [chans[ci] for ci in started]
                    again = envelope_slopes_indexed(u_t, tm_t, ntm_t, t_clear_t, src, sub, spread_var[started],
                                                    neg_var[sub], None if dominant is None else dominant == src,
                                                    np.array([line_of[ci][0] for ci in started]),
                                                    np.random.default_rng([s.seed, _STREAM_LINE, src, it]), s,
                                                    draw_order, _STREAM_SLOPES * 1000 + src)
                    if again is not None:
                        for key in ('slope', 'slope_anchored', 'se', 'slope_alt', 'disagreement', 'coverage', 'n',
                                    'span', 'noise', 'se_fit'):
                            est[key][started] = again[key]
                    else:
                        started = []
                line_of = {ci: line + (ci in started,) for ci, line in line_of.items()}
            majority = None
            if est is not None and s.tandem_majority > 0 and parent_of.get(src) in chans:
                own = u[:, src] > t_clear[:, src]
                if dominant is not None:
                    own &= dominant == src
                bulk = np.flatnonzero(u[:, src] <= t_clear[:, src])
                if own.sum() >= s.min_negative_events and bulk.size >= s.min_bin_negative:
                    bulk = bulk[::max(1, bulk.size // int(s.max_truncated_events))] if draw_order is None else \
                        stable_subsample(bulk, s.max_truncated_events, draw_order, _STREAM_LINE * 1000 + src)
                    x_own = u[own, src] - float(np.median(u[bulk, src]))
                    if np.all(x_own > 0):
                        ch = parent_of[src]
                        sd = pair_sd(x_own, neg_var[ch], noise_line[src, ch], noise_square[src, ch])
                        slope_m, width_m, share_m = majority_line(
                            x_own, u[own, ch] - half_sample_mode(u[bulk, ch], s.mode_polish), sd, s.line_band,
                            s.mode_polish)
                        if share_m >= s.tandem_majority and width_m <= s.tandem_majority_width:
                            majority = (chans.index(ch), slope_m, width_m, share_m)
            rows_of[src] = []
            for ci, ch in enumerate(chans):
                w = 0.0
                row = {'source': fnames[src], 'channel': fnames[ch], 'slope_anchored': np.nan, 'slope': np.nan,
                       'slope_median': np.nan, 'se': np.nan, 'se_fit': np.nan, 'disagreement': np.nan,
                       'coverage': np.nan, 'span': np.nan, 'noise': np.nan, 'not_eligible': 'no.slope',
                       'slope_glasso': np.nan if joint is None else float(joint[src, ch]),
                       'glasso_agreement': np.nan, 'glasso_share': np.nan, 'eligibility': np.nan,
                       'source_weight': w_src, 'hypernegative_base': np.nan,
                       'hypernegative_after': np.nan, 'hypernegative_new': np.nan,
                       'shared_sources': 1, 'shared_factor': 1.0, 'trust': 0.0,
                       'line_slope': np.nan, 'line_share': np.nan, 'zero_share': np.nan, 'line_start': False,
                       'line_part': 1.0, 'hypernegative_part': 1.0, 'proportion_share': np.nan,
                       'majority': False, 'majority_slope': np.nan, 'majority_width': np.nan,
                       'majority_share': np.nan}
                if ci in line_of:
                    row.update(line_slope=line_of[ci][0], line_share=line_of[ci][1], zero_share=line_of[ci][2],
                               line_start=line_of[ci][3])
                slope_use = np.nan
                if est is not None:
                    slope_use = est['slope_anchored'][ci]
                    if np.isfinite(slope_use):
                        slope_warm[src, ch] = slope_use
                        if abs(slope_use) <= s.max_coefficient:
                            anchored[src, ch] = slope_use
                    row.update(slope_anchored=slope_use, slope=est['slope'][ci], slope_median=est['slope_alt'][ci],
                               se=est['se'][ci], se_fit=est['se_fit'][ci], disagreement=est['disagreement'][ci],
                               coverage=est['coverage'][ci], span=est['span'][ci], noise=est['noise'][ci])
                # the first test a measured slope fails to earn trust: enough target-negative events among the
                # brightest source events, a believable size, a rise across the source's range of at least
                # min_rise noise SDs of the target, and a range that clears the source's own threshold
                eligible = 1.0
                if est is None or not np.isfinite(slope_use):
                    not_eligible = 'no.slope'
                elif s.eligibility_ramp:
                    # each test scales the pair's trust along a ramp about its cut (the size test stays a
                    # limit); the first test that leaves no trust is the one named
                    parts = (('coverage', cut_ramp(est['coverage'][ci], s.min_negative_frac, s.eligibility_low,
                                                   s.eligibility_high)),
                             ('size', float(abs(slope_use) <= s.max_coefficient)),
                             ('rise', cut_ramp(abs(slope_use) * est['span'][ci], s.min_rise * est['noise'][ci],
                                               s.eligibility_low, s.eligibility_high)),
                             ('span', cut_ramp(est['span'][ci], s.min_span * abs(thresholds[src]),
                                               s.eligibility_low, s.eligibility_high)))
                    not_eligible = next((name for name, part in parts if part <= 0), '')
                    eligible = float(np.prod([part for _name, part in parts]))
                    row['eligibility'] = eligible
                elif not est['coverage'][ci] >= s.min_negative_frac:
                    not_eligible = 'coverage'
                elif not abs(slope_use) <= s.max_coefficient:
                    not_eligible = 'size'
                elif not abs(slope_use) * est['span'][ci] >= s.min_rise * est['noise'][ci]:
                    not_eligible = 'rise'
                elif not est['span'][ci] > s.min_span * abs(thresholds[src]):
                    not_eligible = 'span'
                else:
                    not_eligible = ''
                row['not_eligible'] = not_eligible
                if majority is not None and majority[0] == ci:
                    # most of the tandem's cells share one proportion of the parent: that proportion is the
                    # coefficient, and the tests that count the cells without it are not applied to the pair
                    row.update(majority=True, majority_slope=majority[1], majority_width=majority[2],
                               majority_share=majority[3])
                    clear = s.line_min_slope <= abs(majority[1]) <= s.max_coefficient \
                        and (fnames[src] in majority_taken
                             or abs(majority[1]) >= s.tandem_majority_clear * majority[2])
                    if not clear and s.tandem_majority_below > 0 and fnames[src] in majority_taken:
                        # the parent is still over-subtracted: the tandem's cells lie below zero in it
                        clear = -s.max_coefficient <= majority[1] <= -s.tandem_majority_below
                else:
                    clear = False
                if clear:
                    w = w_src
                    marker[src, ch] = anchored[src, ch] = majority[1]
                    majority_taken.add(fnames[src])
                    row.update(slope_anchored=majority[1], not_eligible='')
                elif fnames[src] in majority_taken and parent_of.get(src) == ch:
                    row['not_eligible'] = 'majority.settled'
                elif not not_eligible:
                    prior_var = slope_use ** 2 if prior is None else prior['variance'][src, ch]
                    if not np.isfinite(prior_var) or prior_var <= 0:
                        prior_var = slope_use ** 2
                    se = est['se'][ci]
                    if not (np.isfinite(se) and se > 0):
                        se = est['se_fit'][ci]
                    # a coefficient whose uncertainty cannot be judged earns no trust
                    w = prior_var / (prior_var + se ** 2) if np.isfinite(se) and se > 0 else 0.0
                    w *= w_src * eligible
                    dis = est['disagreement'][ci]
                    if np.isfinite(dis) and dis > s.max_disagreement:
                        w *= s.max_disagreement / dis
                    if joint is not None:
                        g = float(joint[src, ch])
                        agree = 0.0 if g == 0.0 else max(0.0, 1.0 - abs(slope_use - g) / (abs(slope_use) + abs(g)))
                        if joint_share is not None:
                            agree *= float(joint_share[src, ch])
                            row['glasso_share'] = float(joint_share[src, ch])
                        row['glasso_agreement'] = agree
                        w *= agree
                    marker[src, ch] = slope_use
                    candidates.append((src, ch, len(pair_log)))
                trust[src, ch] = w
                row['trust'] = w
                rows_of[src].append(len(pair_log))
                pair_log.append(row)

        if s.glasso_check and s.glasso_warm:
            say(f'Phase one: iteration {it}, joint lasso')
            joint, joint_share = joint_lasso(u, tm, thresholds, neg_var, anchored, u_t, tm_t)
            for src, ch, r in candidates:
                g = float(joint[src, ch])
                agree = 0.0 if g == 0.0 else max(0.0, 1.0 - abs(marker[src, ch] - g) / (abs(marker[src, ch]) + abs(g)))
                if joint_share is not None:
                    agree *= float(joint_share[src, ch])
                    pair_log[r]['glasso_share'] = float(joint_share[src, ch])
                trust[src, ch] *= agree
                pair_log[r].update(slope_glasso=g, glasso_agreement=agree, trust=float(trust[src, ch]))

        # A negative correlation between a source and a corrected channel has
        # no biological explanation, so trust falls linearly from
        # min_hypernegative_frac to zero at max_hypernegative_frac of the
        # source's clearly positive population left below the channel's
        # negative boundary ('after'), or of that population the coefficient
        # newly pushes below it ('new': a coefficient that only shrinks an
        # existing hypernegative population is not penalised for what
        # remains). 'exclusive' leaves out events whose value in the channel
        # the other candidates into it would move by more than the channel's
        # flat negative boundary, so a second error into the same channel
        # from a co-expressed source does not block this one.
        upos = np.maximum(u, 0.0) if s.hypernegative_scope == 'exclusive' else None
        frac_range = max(s.max_hypernegative_frac - s.min_hypernegative_frac, _EPS)
        checked = None
        if s.use_kernel and s.check_kernel and CHECK_KERNEL_AVAILABLE and candidates \
                and s.hypernegative_rule == 'weight' and s.hypernegative_scope == 'pair' \
                and s.min_hypernegative_events >= 1 \
                and u_t.dtype == np.float64 and t_clear_t.dtype == np.float64:
            checked = _pair_checks_kernel(u_t, t_clear_t, dominant if s.hypernegative_dominant else None,
                                          candidates, marker, neg_var, noise_line, noise_square, tail_base, s)
        for at, (src, ch, r) in enumerate(candidates):
            if checked is not None:
                if np.isfinite(checked['on_line'][at]):
                    on_line = float(checked['on_line'][at])
                    trust[src, ch] *= float(smoothstep(on_line, 0.5 * s.line_min_share, s.line_min_share))
                    pair_log[r].update(proportion_share=on_line, trust=float(trust[src, ch]))
                if checked['n'][at] < s.min_hypernegative_events:
                    continue
                base = tail_base.setdefault((src, ch), float(checked['base'][at]))
                part, share, after = 1.0, float(checked['weight'][at]), float(checked['after'][at])
                if share < 1.0:
                    part = float(checked['part'][at])
                    after_part = float(checked['after_part'][at]) if part > 0 else after
                    if s.hypernegative_graded:
                        share, after = part, after_part
                        taken_part[src, ch] = part
                    else:
                        share, after = (1.0, after_part) if part > 0 else (0.0, after)
                        marker[src, ch] *= part
                trust[src, ch] *= share
                pair_log[r].update(hypernegative_base=base, hypernegative_after=after,
                                   hypernegative_new=max(after - base, 0.0), hypernegative_part=float(part),
                                   trust=float(trust[src, ch]))
                continue
            source_pos = u_t[src] > t_clear_t[src]
            if s.hypernegative_dominant and dominant is not None:
                # an event another fluorophore dominates reads positive for the source only through
                # that fluorophore's error, and removing the source's slope pushes it below zero
                source_pos &= dominant == src
            if s.proportion_check and abs(marker[src, ch]) >= s.line_min_slope \
                    and source_pos.sum() >= s.min_hypernegative_events:
                # an error leans every one of the source's cells by the same proportion
                x = u[source_pos, src]
                off = np.abs(u[source_pos, ch] - marker[src, ch] * x)
                on_line = float(np.mean(off <= s.line_band * pair_sd(x, neg_var[ch], noise_line[src, ch],
                                                                      noise_square[src, ch])))
                trust[src, ch] *= float(smoothstep(on_line, 0.5 * s.line_min_share, s.line_min_share))
                pair_log[r].update(proportion_share=on_line, trust=float(trust[src, ch]))
            if s.hypernegative_scope == 'exclusive':
                others = [sr for sr, c, _r in candidates if c == ch and sr != src]
                if others:
                    shift = upos[:, others] @ np.abs(trust[others, ch] * marker[others, ch])
                    source_pos &= shift <= abs(neg_thresholds[ch])
            if source_pos.sum() < s.min_hypernegative_events:
                continue
            if s.hypernegative_rule == 'weight':
                x = np.maximum(u[source_pos, src], 0.0)
                sd = pair_sd(x, neg_var[ch], noise_line[src, ch], noise_square[src, ch])
                z, lean = u[source_pos, ch] / sd, marker[src, ch] * x / sd
                base = tail_base.setdefault((src, ch), float(np.mean(z < -s.hypernegative_k)))

                def weigh(part, z=z, lean=lean, base=base):
                    return tail_weight(z - part * lean, base, s.hypernegative_k, s.hypernegative_low,
                                       s.hypernegative_high, s.hypernegative_floor)

                part, (share, after) = 1.0, weigh(1.0)
                if share < 1.0:
                    # the largest part of the coefficient that keeps full trust
                    part, top = 0.0, 1.0
                    for _ in range(12):
                        middle = 0.5 * (part + top)
                        if weigh(middle)[0] >= 1.0:
                            part = middle
                        else:
                            top = middle
                    if s.hypernegative_graded:
                        # the coefficient stays whole and its trust is the part that passes, so a pair of
                        # which almost nothing passes has almost no trust
                        share, after = part, (weigh(part)[1] if part > 0 else after)
                        taken_part[src, ch] = part
                    else:
                        share, after = (1.0, weigh(part)[1]) if part > 0 else (0.0, after)
                        marker[src, ch] *= part
                trust[src, ch] *= share
                pair_log[r].update(hypernegative_base=base, hypernegative_after=after,
                                   hypernegative_new=max(after - base, 0.0), hypernegative_part=float(part),
                                   trust=float(trust[src, ch]))
                continue
            boundary = ntm[source_pos, ch]
            values = u[source_pos, ch]
            base = float(np.mean(values < boundary))
            after = float(np.mean(values - marker[src, ch] * u[source_pos, src] < boundary))
            judged = after if s.hypernegative_rule == 'after' else max(after - base, 0.0)
            share = 1.0 - min(max(judged - s.min_hypernegative_frac, 0.0) / frac_range, 1.0)
            if share <= 0 and pair_log[r]['line_start']:
                # the line is the slope of the events that follow it; where the rest lie below it the whole
                # slope overshoots them, and the largest part of it that the check lets through is taken
                for part in s.line_backoff:
                    after_part = float(np.mean(values - part * marker[src, ch] * u[source_pos, src] < boundary))
                    judged = after_part if s.hypernegative_rule == 'after' else max(after_part - base, 0.0)
                    share_part = 1.0 - min(max(judged - s.min_hypernegative_frac, 0.0) / frac_range, 1.0)
                    if share_part > 0:
                        marker[src, ch] *= part
                        after, share = after_part, share_part
                        pair_log[r].update(line_part=float(part), slope_anchored=float(marker[src, ch]))
                        break
            trust[src, ch] *= share
            pair_log[r].update(hypernegative_base=base, hypernegative_after=after,
                               hypernegative_new=max(after - base, 0.0), trust=float(trust[src, ch]))

        slope_error = marker - eye
        # the error each step applies (the shared-direction check moves it)
        step_error = slope_error
        if s.shared_direction:
            # the whole coefficient (what the spillover already holds plus the error left) is judged and
            # shrunk, so the shrunk coefficient is the fixed point; a damped step would only slow the approach
            # to the same fixed point
            whole = (spill - eye) + slope_error
            aligned = None
            if s.shared_alignment > 0:
                # co-expression moves a source's row toward the co-expressed dye's spectrum; a real row error
                # reaches several channels at once, each coefficient only one part of its direction
                change = (whole * off_diag) @ spectra_fluor
                aligned = cosine_between(change, spectra_fluor) >= s.shared_alignment
            shared = shared_direction_counts(whole, trust, candidates, ref_cosine, s, aligned)
            factor = np.where(shared > 1, shared ** -s.shared_power, 1.0)
            step_error = np.where(factor < 1.0, factor * whole - (spill - eye), slope_error)
            for src, ch, r in candidates:
                if shared[src, ch] > 1:
                    pair_log[r].update(shared_sources=int(shared[src, ch]), shared_factor=float(factor[src, ch]))

        # the change each source's back-solved row would take this step
        row_change = ((trust * step_error) * off_diag) @ (spill @ spectra_fluor)
        for src in range(n_fluor):
            like = af_likeness(row_change[src], bg.af_spectra)
            source_log[src]['af_likeness'] = like
            if s.af_penalty and like > 0:
                # an AF-like dye may move in AF-like directions; an AF-unlike one only as far as the margin
                low = dye_af[src] + s.af_penalty_margin
                keep = 1.0 - float(smoothstep(like, low, low + s.af_penalty_width))
                source_log[src]['af_penalty'] = keep
                if keep < 1.0:
                    trust[src, off_diag[src]] *= keep
                    for r in rows_of[src]:
                        pair_log[r]['trust'] = float(trust[src, names_idx[pair_log[r]['channel']]])
            if s.af_gate and like > s.af_gate_max:
                trust[src, off_diag[src]] = 0.0
                source_log[src]['af_gated'] = True
                for r in rows_of[src]:
                    pair_log[r]['trust'] = 0.0

        # the next fit starts from the slope this step leaves behind
        slope_warm *= 1.0 - trust

        # 'all' judges every fitted error, trusted or not; 'applied' the step this iteration takes;
        # 'trusted' the whole error of every coefficient with any trust (a partly trusted step is small
        # while its error is not); 'settled' the whole error of every coefficient with at least
        # stop_trust trust, so a slope too weakly trusted ever to finish does not hold phase one open
        # with hypernegative_graded a coefficient's error counts by the part of it that can be taken
        reach_error = slope_error * taken_part
        if s.stop_rule == 'all':
            judged_error = reach_error
        elif s.stop_rule == 'applied':
            judged_error = trust * slope_error
        elif s.stop_rule == 'trusted':
            judged_error = np.where(trust > 0, reach_error, 0.0)
        else:
            judged_error = np.where(trust >= s.stop_trust, reach_error, 0.0)
        off = np.abs(judged_error[off_diag])
        delta = float(np.std(judged_error, ddof=1))
        delta_q = float(np.quantile(off, s.convergence_quantile))
        delta_max = float(off.max())
        n_fitted = int((trust > 0).sum() - n_fluor)
        convergence_log.append({'iter': it, 'delta': delta, 'delta_quantile': delta_q, 'delta_max': delta_max,
                                'n_fitted': n_fitted})
        logger.info('Fix My Unmix: iter %d, delta %.5f, q%.0f %.5f, max %.5f, %d coefficient(s) fitted',
                    it, delta, 100 * s.convergence_quantile, delta_q, delta_max, n_fitted)

        # trust damps the step only, so the fixed point stays the identity
        nxt = spill + (trust * step_error) @ spill
        decay = 1.0 - s.coefficient_decay * (1.0 - trust)
        np.fill_diagonal(decay, 1.0)
        nxt = nxt * decay
        if history is not None:
            history.append({'marker_spillover': marker.copy(), 'trust': trust.copy(), 'spillover_next': nxt.copy(),
                            'coefficient_log': [dict(r) for r in pair_log],
                            'source_log': [dict(r) for r in source_log]})
        diag = np.diag(nxt)
        if not np.all(np.isfinite(diag)) or np.any(diag <= 0):
            stop_reason = 'diagonal left the positive range'
            logger.warning('Fix My Unmix: spillover diagonal left the positive range; stopping.')
            break
        nxt = nxt / diag[:, None]
        if plausible and (not box_ramp > 1.0 or 'projection' in s.plausibility_ramp_parts):
            # the part of a source's back-solved row outside its box is taken back out of its coefficients
            # (to the bound: resetting detectors here, mid-fit, holds back real corrections on their way)
            # (fixed rows are not adjusted; excluded channels take no coefficient)
            nxt, moved_back = _plausible_project(nxt, spectra_fluor, reference, allow, rows=~fixed, basis=~excluded,
                                                 free=parent_of if s.tandem_parent_free else None, ramp=box_ramp)
            for src in np.flatnonzero(moved_back > 0):
                source_log[src]['plausible_project'] = float(moved_back[src])
        spill = nxt
        below_run = below_run + 1 if delta_q < s.convergence_threshold else 0
        if below_run >= (int(s.stop_confirm) if s.stop_rule == 'settled' else 1):
            stop_reason = 'converged'
            break
        delta_history = delta_history[1:] + [delta]
        if delta < delta_best:
            delta_best, since_best = delta, 0
        else:
            since_best += 1
        if s.stall_rule == 'patience':
            stalled = since_best >= int(s.stall_patience)
        else:
            stalled = bool(np.all(np.isfinite(delta_history)) and np.mean(np.diff(delta_history)) >= 0)
        if stalled:
            stop_reason = 'stalled'
            break

    comp = np.linalg.inv(spill)
    u0_final = unstained_fit['abundance'] @ comp
    thresholds_final, neg_thresholds_final = _thresholds(u0_final, s)
    u_full = stained_full['abundance'] @ comp
    tm_full = spread_thresholds(u_full, thresholds_final, bound_line, s.spread_kappa, square=bound_square)
    dom_full = _dominance(u_full, thresholds_final, tm_full)
    dominant_counts = np.bincount(dom_full + 1, minlength=n_fluor + 1)

    backsolved = spill @ spectra_fluor
    row_max = backsolved.max(axis=1)
    row_max = np.where(np.isfinite(row_max) & (row_max > 0), row_max, 1.0)
    backsolved = backsolved / row_max[:, None]

    # ---- phase two --------------------------------------------------------
    spectra_new = spectra_fluor.copy()
    signature_log = []
    if s.update_spectra:
        u = stained_fit['abundance'] @ comp
        residual = stained_fit['residual']
        tm = spread_thresholds(u, thresholds_final, bound_line, s.spread_kappa, square=bound_square)
        neg_var_final = _mad(u0_final) ** 2
        dominant = _dominance(u, thresholds_final, tm)
        background_idx = np.flatnonzero(dominant < 0)
        background_raw = residual[background_idx] if background_idx.size else None
        cond_curr = condition_number(design)
        k_bg = bg.n_bg
        panel_rows = [k_bg + i for i in range(n_fluor) if not excluded[i]]
        # a row phase one left alone has no in-span change to re-measure
        flagged = np.max(np.abs(spill - eye), axis=1) >= s.convergence_threshold
        for f in range(n_fluor):
            say(f'Phase two: {fnames[f]}')
            idx = np.flatnonzero(dominant == f)
            reject = 'not.flagged' if s.phase_two_rows == 'flagged' and not flagged[f] else None
            if fixed[f]:
                reject = 'fixed'
            cand = None
            if reject is None:
                active = None
                if s.phase_two_active == 'present' and idx.size:
                    # only the dyes present in the row's population are regressors of its signature: above
                    # their boundary in a share of its events, following the target's abundance, or carrying a
                    # mean |abundance| of a fraction of their boundary; a small population then still gets a
                    # joint fit instead of the fallback that books every other row's error against it
                    u_pop = u[idx]
                    tm_pop = tm[idx]
                    frac = np.mean(u_pop > tm_pop, axis=0)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        corr = np.corrcoef(u_pop, rowvar=False)[f]
                    corr = np.where(np.isfinite(corr), np.abs(corr), 0.0)
                    mean_abs = np.mean(np.abs(u_pop), axis=0) / np.maximum(np.mean(tm_pop, axis=0), _EPS)
                    present = ((frac >= s.phase_two_present_frac) | (corr >= s.phase_two_present_corr)
                               | (mean_abs >= s.phase_two_present_mean))
                    present &= ~excluded
                    present[f] = True
                    active = [f] + [g for g in np.flatnonzero(present) if g != f]
                cand = extract_raw_signature(
                    residual[idx], spectra_new, u[idx], f, active, s.intercept, s.multivariate, s.ridge,
                    s.n_levels, s.min_bin_events, s.min_negative_events, background_raw, det_names)
                if cand is None:
                    reject = 'no.fit'
            graded = s.gate_ramp > 1.0
            gate_parts = {}                                 # gate: the share of the row's step it allows (gate_ramp)
            if reject is None:
                reject = _reject_reason(cand['stats'], thresholds_final[f], s, s.gate_ramp if graded else 1.0)
            if reject is None and graded:
                # a fit or an offset past its cut and short of gate_ramp times it leaves the row a part of its step
                for gate, value, cut in (('fit', cand['stats']['resid_rel'], s.max_resid),
                                         ('offset', cand['stats']['intercept_rel'], s.max_intercept)):
                    gate_parts[gate] = 1.0 - cut_ramp(value, cut, 1.0, s.gate_ramp)
                    if reject is None and not gate_parts[gate] > 0.0:
                        reject = gate
            # a row with too few events for the joint fit was re-measured with every other row held at
            # its current spectrum, which books their errors against it
            not_joint = cand is not None and s.multivariate and n_fluor > 1 and not cand['stats']['joint']
            if reject is None and not_joint and s.phase_two_fallback == 'reject':
                reject = 'not.joint'
            leak_before = leak_after = cond_after = resid_change = like = implausible = np.nan
            restricted_change = restricted_z = residual_step = gate_share = np.nan
            gate_text = ''
            taken_out = []
            gate_read = []                                  # (dye, amount of the change along it, share of cells on the line)
            tandem_reason = ''
            trial = None
            rescued = None
            candidate = 'remeasured'
            # the leakage gate sums the off-target medians of the row's population; with 'negative' only over
            # the channels that population is negative for, so a marker expressed on the same cells (a median
            # of a third of the target's, with every cell above its boundary) is not counted as leakage
            leak_rows = panel_rows
            if s.leakage_channels == 'negative' and idx.size:
                share = np.mean(u[idx] > tm[idx], axis=0)
                leak_rows = [k_bg + g for g in range(n_fluor) if not excluded[g] and (g == f or share[g] < 0.5)]

            def remeasured_on(events, f=f):
                """The re-measured row of f from a part of its events, stepped and bounded as the candidate is."""
                part = extract_raw_signature(
                    residual[events], spectra_new, u[events], f, active, s.intercept, s.multivariate, s.ridge,
                    s.n_levels, s.min_bin_events, s.min_negative_events, background_raw, det_names)
                if part is None:
                    return None
                stepped = np.maximum(spectra_new[f] + s.step * (part['signature'] - spectra_new[f]), 0.0)
                if stepped.max() <= 0:
                    return None
                row = without_directions(stepped / stepped.max(), spectra_new[f], af_out)
                if taken_out:
                    # the parts of the change the candidate itself was not allowed
                    amounts = np.linalg.lstsq(reference.T, row - reference[f], rcond=None)[0]
                    row = np.maximum(row - amounts[taken_out] @ reference[taken_out], 0.0)
                    row = row / row.max() if row.max() > 0 else spectra_new[f].copy()
                return clip_to_plausible(row, reference[f], allow[f], s.plausibility_reset, box_ramp)[0] \
                    if box_trial else row

            def held_out_change(row_for, with_candidate, f=f, idx=idx):
                """
                How the residual of f's events changes when f's row becomes the candidate, each event
                unmixed with the background, f and the dyes present on that event only: above their
                boundary both now and unmixed with the panel holding the candidate (``with_candidate``,
                the design). With
                ``row_for`` (the candidate fitted on a set of events) each fold of the events is scored by
                the fit on the other folds; without, the candidate ``trial`` row is scored on every event.
                Returns (relative change of the residual sum of squares, mean per-event change in its
                standard errors); NaNs when the events are too few to score.
                """
                if idx.size < 2 * s.min_negative_events:
                    return np.nan, np.nan
                present = (u[idx] > tm[idx]) & (unmix_ols(residual[idx], with_candidate)[:, k_bg:] > tm[idx])
                present[:, f] = False
                present[:, excluded] = False
                patterns, pattern_of = np.unique(present, axis=0, return_inverse=True)
                pattern_of = np.ravel(pattern_of)
                ground = bg.basis
                if k_bg == 0:
                    ground = unstained_fit['residual'].mean(axis=0, keepdims=True)

                def squared_residual(places, row):
                    out = np.empty(len(places))
                    for k in np.unique(pattern_of[places]):
                        mine = pattern_of[places] == k
                        rows = np.vstack([ground, row[np.newaxis, :], spectra_new[patterns[k]]])
                        raw = residual[idx[places[mine]]]
                        left = raw - unmix_ols(raw, rows) @ rows
                        out[mine] = np.einsum('ij,ij->i', left, left)
                    return out

                places = np.arange(idx.size)
                if not callable(row_for):
                    folds = [places]
                elif draw_order is None:
                    folds = np.array_split(np.random.default_rng(s.seed + (f + 1) * 2003).permutation(places),
                                           int(s.restricted_folds))
                else:
                    fold_of = stable_parts(draw_order[idx], int(s.restricted_folds), _STREAM_FOLDS * 1000 + f)
                    folds = [places[fold_of == k] for k in range(int(s.restricted_folds))]
                was, change = [], []
                for k, scored in enumerate(folds):
                    row = row_for if not callable(row_for) else row_for(
                        idx[np.sort(np.concatenate([part for j, part in enumerate(folds) if j != k]))])
                    if row is None:
                        return np.nan, np.nan
                    was.append(squared_residual(scored, spectra_new[f]))
                    change.append(squared_residual(scored, row) - was[-1])
                was, change = np.concatenate(was), np.concatenate(change)
                spread = float(np.std(change, ddof=1))
                if not (was.sum() > 0 and spread > 0):
                    return np.nan, np.nan
                return float(change.sum() / was.sum()), float(change.mean() / (spread / np.sqrt(change.size)))

            def judge(target, box=True, row_for=None, graded=False, f=f, idx=idx, design=design,
                      cond_curr=cond_curr, leak_rows=leak_rows):
                """The row gates on a candidate row for f: the plausibility box and the AF gate (``box``),
                conditioning, leakage and the residual gate (``row_for``: the candidate fitted on a part of
                the row's events, for the restricted gate; default the candidate as it is). With ``graded``
                the box and the leakage gate, with the fit and the offset of ``gate_parts``, scale the row's
                step in the place of refusing it (``gate_ramp``). Returns (reject, trial, like, implausible,
                cond_after, leak_before, leak_after, resid_change)."""
                nonlocal restricted_change, restricted_z, residual_step, gate_share, gate_text
                gate_share, gate_text = np.nan, ''
                shares = dict(gate_parts) if graded else {}
                reject = None
                trial = None
                like = implausible = cond_after = leak_before = leak_after = resid_change = np.nan
                stepped = np.maximum(spectra_new[f] + s.step * (target - spectra_new[f]), 0.0)
                if stepped.max() <= 0:
                    return 'no.fit', trial, like, implausible, cond_after, leak_before, leak_after, resid_change
                trial = spectra_new.copy()
                trial[f] = without_directions(stepped / stepped.max(), spectra_new[f], af_out)
                taken_out.clear()
                gate_read.clear()
                if s.coexpression_gate and idx.size >= s.min_negative_events:
                    now = unmix_ols(residual[idx], design)[:, k_bg:]
                    x_own = np.maximum(now[:, f], 0.0)
                    sd_own = pair_sd(x_own[:, np.newaxis], neg_var_final[np.newaxis, :], noise_line[f][np.newaxis, :],
                                     noise_square[f][np.newaxis, :])
                    amounts = np.linalg.lstsq(reference.T, trial[f] - reference[f], rcond=None)[0]
                    bright = x_own > 0
                    for g in np.flatnonzero(np.abs(amounts) >= s.coexpression_min_amount):
                        if g == f or excluded[g] or bright.sum() < s.min_negative_events \
                                or np.mean(now[:, g] > tm[idx, g]) < s.phase_two_present_frac:
                            continue
                        if fnames[f] in majority_taken and parent_of.get(f) == g:
                            # the parent's part of a tandem whose majority line was taken stays in the row
                            on_line = majority_line(x_own[bright], now[bright, g], sd_own[bright, g], s.line_band,
                                                    s.mode_polish)[2]
                            passed = True
                        else:
                            on_line = line_through_events(x_own[bright], now[bright, g], sd_own[bright, g],
                                                          s.line_band, s.mode_polish)[1]
                            passed = on_line >= s.line_min_share
                        gate_read.append((int(g), float(amounts[g]), on_line))
                        if not passed:
                            taken_out.append(int(g))
                    if taken_out:
                        left = np.maximum(trial[f] - amounts[taken_out] @ reference[taken_out], 0.0)
                        trial[f] = left / left.max() if left.max() > 0 else spectra_new[f].copy()
                if box_trial and box:
                    # each detector keeps within the plausibility box of the reference row
                    trial[f], implausible = clip_to_plausible(trial[f], reference[f], allow[f], s.plausibility_reset,
                                                              box_ramp)
                    if implausible > s.plausibility_reject and not box_ramp > 1.0:
                        if graded:
                            shares['implausible'] = 1.0 - cut_ramp(implausible, s.plausibility_reject, 1.0,
                                                                   s.gate_ramp)
                        if not shares.get('implausible', 0.0) > 0.0:
                            reject = 'implausible'
                like = af_likeness(trial[f] - spectra_new[f], bg.af_spectra)
                if reject is None and box and s.af_gate and like > s.af_gate_max:
                    reject = 'af.like'
                if reject is not None:
                    return reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change
                design_trial = np.vstack([bg.basis, trial])
                cond_after = condition_number(design_trial)
                leak_seed = s.seed + (f + 1) * 1009
                leak_order = None if draw_order is None else draw_order[idx]
                leak_key = _STREAM_LEAKAGE * 1000 + f
                leak_before = leakage(residual[idx], design, k_bg + f, leak_rows, np.random.default_rng(leak_seed),
                                      priority=leak_order, key=leak_key)
                leak_after = leakage(residual[idx], design_trial, k_bg + f, leak_rows,
                                     np.random.default_rng(leak_seed), priority=leak_order, key=leak_key)
                positive = np.flatnonzero(u[:, f] > tm[:, f])
                resid_change = residual_change(residual[positive], design, design_trial,
                                               np.random.default_rng(leak_seed + 1),
                                               priority=None if draw_order is None else draw_order[positive],
                                               key=leak_key)
                restricted_change = restricted_z = residual_step = np.nan
                ramp = s.residual_ramp and s.residual_gate != 'restricted'
                if s.residual_gate == 'restricted' or ramp:
                    restricted_change, restricted_z = held_out_change(row_for if row_for is not None else trial[f],
                                                                      design_trial)
                if ramp and np.isfinite(restricted_z):
                    # the row goes the share of the way to the candidate that its held-out residual supports
                    residual_step = float(smoothstep(-restricted_z, 0.0, s.restricted_min_z))
                    if residual_step < 1.0:
                        part = spectra_new[f] + residual_step * (trial[f] - spectra_new[f])
                        trial[f] = part / part.max()
                        cond_after = condition_number(np.vstack([bg.basis, trial]))
                leak_refused = bool(np.isfinite(leak_before) and np.isfinite(leak_after)
                                    and leak_after >= (1.0 + s.leakage_margin) * leak_before)
                if graded:
                    if leak_refused and leak_after < leak_before:
                        # leakage that falls, by less than the margin asks for
                        shares['leakage'] = 1.0 - float(smoothstep(leak_after, (1.0 + s.leakage_margin) * leak_before,
                                                                   leak_before))
                        leak_refused = False
                    gate_share = float(np.prod(list(shares.values())))
                    gate_text = ' | '.join(f'{gate} {share:.3f}' for gate, share in shares.items() if share < 1.0)
                    if gate_share < 1.0:
                        # the row goes the share of the way to the candidate that its gates allow
                        part = spectra_new[f] + gate_share * (trial[f] - spectra_new[f])
                        trial[f] = part / part.max()
                        cond_after = condition_number(np.vstack([bg.basis, trial]))
                if cond_after > s.max_condition_increase * cond_curr:
                    reject = 'conditioning'
                elif leak_refused:
                    reject = 'leakage'
                elif ramp and residual_step <= 0.0:
                    reject = 'residual'
                elif s.residual_gate == 'restricted' and np.isfinite(restricted_z) and restricted_z > -s.restricted_min_z:
                    reject = 'residual'
                elif np.isfinite(resid_change) and (
                        (s.residual_gate == 'no_increase' and resid_change > s.residual_margin)
                        or (s.residual_gate == 'decrease' and resid_change > -s.residual_margin)):
                    reject = 'residual'
                return reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change

            # a tandem whose majority line was taken is wrong by an amount of its parent's spectrum: with
            # ``tandem_majority_parent_first`` the parent-fraction row is judged before the others, which
            # are tried only if it fails, so the rest of the row is not measured again from the events
            tandem_coef = float(spill[f, parent_of[f]]) if f in parent_of else np.nan
            parent_open = (s.tandem_candidate and f in parent_of and not fixed[f] and flagged[f]
                           and abs(tandem_coef) >= s.tandem_min_coefficient)
            parent_first = parent_open and s.tandem_majority_parent_first and fnames[f] in majority_taken

            def parent_fraction(f=f, tandem_coef=tandem_coef):
                """judge's verdict on f's starting row with its parent fraction changed by phase one's
                coefficient; None when that row is further than ``max_angle`` from the present one."""
                target = spectra_fluor[f] + tandem_coef * spectra_fluor[parent_of[f]]
                if target.max() > 0 and float(row_angle(spectra_new[f:f + 1], target[None, :])[0]) <= s.max_angle:
                    return judge(target / target.max(), box=False)
                return None

            outside_weight = outside_size = np.nan

            def outside_span(row, f=f):
                """The part of a row's change from f's present row that no mixture of the background and the
                panel's present rows can make: what the back-solved row cannot hold."""
                change = row / row.max() - spectra_new[f]
                return change - np.linalg.lstsq(design.T, change, rcond=None)[0] @ design

            def combined_on(events, weight=None, f=f):
                """(row, weight): phase one's back-solved row of f plus the part of the row re-measured on
                ``events`` that lies outside the span. With ``combined_part='replicated'`` that part is
                scaled by the cosine between its two estimates from random halves of the events (0 when they
                disagree in sign), so detector noise, which does not replicate, adds little. A ``weight``
                given is used as it is."""
                part = extract_raw_signature(
                    residual[events], spectra_new, u[events], f, active, s.intercept, s.multivariate, s.ridge,
                    s.n_levels, s.min_bin_events, s.min_negative_events, background_raw, det_names)
                if part is None:
                    return backsolved[f], 0.0
                if weight is not None:
                    return backsolved[f] + weight * outside_span(part['signature']), weight
                added, weight = outside_span(part['signature']), 1.0
                if s.combined_part == 'replicated':
                    if draw_order is None:
                        order = np.random.default_rng(s.seed + (f + 1) * 3001).permutation(len(events))
                        sides = (order[: len(order) // 2], order[len(order) // 2:])
                    else:
                        side = stable_parts(draw_order[events], 2, _STREAM_HALVES * 1000 + f)
                        sides = (np.flatnonzero(side == 0), np.flatnonzero(side == 1))
                    halves = []
                    for chosen in sides:
                        half = extract_raw_signature(
                            residual[events[np.sort(chosen)]], spectra_new, u[events[np.sort(chosen)]], f, active,
                            s.intercept, s.multivariate, s.ridge, s.n_levels, s.min_bin_events,
                            s.min_negative_events, background_raw, det_names)
                        halves.append(None if half is None else outside_span(half['signature']))
                    weight = 0.0
                    if halves[0] is not None and halves[1] is not None:
                        size = np.linalg.norm(halves[0]) * np.linalg.norm(halves[1])
                        weight = float(np.clip(halves[0] @ halves[1] / size, 0.0, 1.0)) if size > 0 else 0.0
                return backsolved[f] + weight * added, weight

            parent_taken = False
            if parent_first:
                judged = parent_fraction()
                if judged is not None:
                    tandem_reason = judged[0] or 'accepted'
                    if judged[0] is None:
                        parent_taken = True
                        rescued = reject
                        candidate = 'parent'
                        reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change = judged
            if reject is None and not parent_taken:
                # 'backsolved' keeps phase two as the judge but adopts phase one's own row
                use_backsolved = s.phase_two_adopt == 'backsolved' or (
                    not_joint and s.phase_two_fallback == 'backsolved')
                target = backsolved[f] if use_backsolved else cand['signature']
                if s.phase_two_adopt == 'combined' and not use_backsolved:
                    target, outside_weight = combined_on(idx)
                    outside_size = float(np.linalg.norm(target - backsolved[f]))
                    candidate = 'combined'

                def combined_row_on(events, f=f, weight=outside_weight):
                    """The combined row of f with its out-of-span part measured on a part of its events, stepped
                    as the candidate is (the folds of the restricted residual under ``residual_ramp``)."""
                    stepped = np.maximum(spectra_new[f] + s.step * (combined_on(events, weight)[0] - spectra_new[f]), 0.0)
                    return stepped / stepped.max() if stepped.max() > 0 else None

                if use_backsolved:
                    row_for = None
                elif s.phase_two_adopt == 'combined':
                    row_for = combined_row_on if s.residual_ramp and s.residual_gate != 'restricted' else None
                else:
                    row_for = remeasured_on
                reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change = judge(
                    target, row_for=row_for, graded=graded)
            # the back-solved row as a second candidate when the re-measured one failed a gate that says
            # nothing against the row itself and phase one's evidence for the row is strong
            if (reject is not None and s.phase_two_rescue == 'backsolved' and reject in s.rescue_reasons
                    and flagged[f] and not fixed[f]
                    and float(source_log[f]['source_weight']) >= s.rescue_min_weight
                    and float(row_angle(spectra_new[f:f + 1], backsolved[f:f + 1])[0]) <= s.max_angle):
                judged = judge(backsolved[f])
                if judged[0] is None:
                    rescued = reject
                    candidate = 'backsolved'
                    reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change = judged
            # a tandem row whose other candidates failed: the start row with only its parent fraction changed
            # by phase one's tandem -> parent coefficient (breakdown, or a reference with more breakdown than
            # the sample); the parent direction is the expected one, so the plausibility box does not apply
            if reject is not None and parent_open and not parent_first:
                judged = parent_fraction()
                if judged is not None:
                    tandem_reason = judged[0] or 'accepted'
                    if judged[0] is None:
                        rescued = reject
                        candidate = 'parent'
                        reject, trial, like, implausible, cond_after, leak_before, leak_after, resid_change = judged
            if reject is None:
                spectra_new = trial
                design = np.vstack([bg.basis, trial])
                cond_curr = cond_after
            entry = {'index': f, 'fluorophore': fnames[f], 'n_events': int(idx.size), 'rescued_from': rescued,
                     'candidate': candidate if reject is None else '',
                     'tandem_parent': fnames[parent_of[f]] if f in parent_of else '',
                     'tandem_coefficient': tandem_coef, 'tandem_reason': tandem_reason}
            st = cand['stats'] if cand is not None else {}
            for key in ('n_bins', 'n_active', 'joint', 'x_span', 'explained', 'explained_total', 'resid_rel', 'intercept_rel',
                        'bg_align', 'clamp_frac', 'anchor_rel', 'vif_target', 'vif_max', 'deg_change',
                        'peak_curr', 'peak_new', 'peak_new_rel'):
                entry[key] = st.get(key, np.nan)
            entry['vif_partner'] = fnames[st['vif_partner']] if st.get('vif_partner', -1) >= 0 else ''
            entry.update(af_likeness=like, implausible_frac=implausible, leak_before=leak_before, leak_after=leak_after,
                         condition_after=cond_after, resid_change=resid_change,
                         restricted_change=restricted_change, restricted_z=restricted_z,
                         residual_step=residual_step, gate_share=gate_share, gate_shares=gate_text,
                         outside_weight=outside_weight, outside_size=outside_size,
                         coexpressed=' | '.join(fnames[g] for g in taken_out),
                         coexpression_read=' | '.join(f'{fnames[g]} {amount:+.4f} {share:.3f}'
                                                      for g, amount, share in gate_read),
                         accepted=reject is None,
                         reason='accepted' if reject is None else reject)
            signature_log.append(entry)

    recovery = None
    if true_spectra is not None:
        truth = np.asarray(true_spectra, dtype=np.float64)
        truth = truth[fl] if truth.shape[0] == len(names) else truth
        deg_start = row_angle(spectra_fluor, truth)
        deg_phase1 = row_angle(backsolved, truth)
        deg_after = row_angle(spectra_new, truth)
        accepted = {r['index']: r['accepted'] for r in signature_log}
        recovery = []
        for f in range(n_fluor):
            rec = 0.0 if deg_start[f] < s.min_deg_start else (deg_start[f] - deg_after[f]) / deg_start[f]
            recovery.append({'fluorophore': fnames[f], 'deg_start': float(deg_start[f]),
                             'deg_phase1': float(deg_phase1[f]), 'deg_after': float(deg_after[f]),
                             'recovered': float(rec), 'accepted': bool(accepted.get(f, False))})

    idx = stained_fit['af_idx']
    counts = np.bincount(idx[idx >= 0], minlength=len(bg.af_spectra))
    af_assignment = [{'af_row': int(j), 'n_events': int(counts[j]),
                      'mean_abundance': float(stained_fit['af_scale'][idx == j].mean())}
                     for j in np.argsort(-counts) if counts[j] > 0]

    settings_dict = asdict(s)
    settings_dict['stop_reason'] = stop_reason
    settings_dict['kernel'] = 'compiled' if (_kernel is not None and s.use_kernel) else 'numpy'
    return FixResult(
        fluor_names=fnames, detector_names=det_names, spectra_start=spectra_fluor, spectra=spectra_new,
        spectra_backsolved=backsolved, spillover=spill, compensation=comp, trust=trust,
        coefficient_log=pair_log, source_log=source_log, signature_log=signature_log,
        convergence_log=convergence_log, spillover_history=history, thresholds=thresholds_final,
        neg_thresholds=neg_thresholds_final, dominant_counts=dominant_counts, af_assignment=af_assignment,
        prior_fallback=None if prior is None else [fnames[j] for j in prior['fallback']],
        recovery=recovery, n_events=n_events, n_events_fit=len(stained_fit['abundance']),
        settings=settings_dict, background=bg,
    )


def tandem_pairs(fluor_names: list, fluor_db: list | None = None) -> list:
    """
    ``(row, parent_row)`` over ``fluor_names`` for every tandem fluorophore
    whose parent is also in the panel, by the fluorophore database's
    ``tandem.parent`` (Protein and SIRIGEN tandems; names matched
    canonically). A tandem whose parent is not in the panel is left out.
    """
    from honeychrome.controller_components.label_matching import get_fluorophore_db, match_fluorophore

    db = get_fluorophore_db() if fluor_db is None else fluor_db
    by_name = {str(row.get('fluorophore', '')).strip().upper(): row for row in db}
    names = [str(n) for n in fluor_names]
    canonical = [(match_fluorophore(n, db) or n).strip().upper() for n in names]
    out = []
    for i, name in enumerate(canonical):
        parent = str((by_name.get(name) or {}).get('tandem.parent') or '').strip().upper()
        if not parent or names[i] == AF_NAME:
            continue
        parent_row = next((j for j, c in enumerate(canonical) if c == parent and j != i), None)
        if parent_row is not None:
            out.append((i, parent_row))
    return out


def _normalise_rows(rows: np.ndarray) -> np.ndarray:
    rows = np.maximum(rows, 0.0)
    return rows / np.maximum(rows.max(axis=1, keepdims=True), _EPS)


def smooth_fix(spectra: np.ndarray, fluor_names: list, project, n_stained: int, rounds: int | None = None,
               fraction: float | None = None, settings: FixSettings | None = None,
               true_spectra: np.ndarray | None = None, progress=None, **kwargs) -> FixResult:
    """
    Fix My Unmix as a stochastic approximation: ``rounds`` runs, each on a
    fresh random ``fraction`` of the stained events re-unmixed with the
    current spectra, and each moving the spectra a step ``1 / (r + 1)``
    (Robbins-Monro) toward that run's result. A single run adopts the
    re-measured rows, so its subsample's noise; the average of the rounds'
    results keeps what they agree on.

    spectra    : (F, D) panel spectra, no AF row.
    project    : ``project(spectra, keep) -> (unstained, stained, background)``,
                 the unstained events and the stained events ``keep``
                 (indices into ``n_stained``) unmixed with ``spectra``
                 (``project_events``), and their ``Background``.
    rounds, fraction : default ``settings.smooth_rounds`` and
                 ``settings.smooth_fraction``.
    kwargs     : passed to ``fix_my_unmix`` (spread, variant_deltas,
                 detector_names).

    Returns the last round's FixResult with ``spectra`` the averaged
    spectra, ``spectra_start`` the input, ``smooth_log`` the rounds,
    ``recovery`` against ``true_spectra`` over all rounds, and in
    ``signature_log`` every row the rounds moved accepted (its reason and
    ``rounds_accepted`` say in how many rounds); the spillover, trust and
    logs are the last round's.
    """
    s = settings or FixSettings()
    rounds = int(s.smooth_rounds if rounds is None else rounds)
    fraction = float(s.smooth_fraction if fraction is None else fraction)
    say = progress or (lambda _t: None)
    start = np.asarray(spectra, dtype=np.float64)
    if AF_NAME in fluor_names:
        raise ValueError('smooth_fix takes the panel spectra without an AF row.')
    if not 0.0 < fraction <= 1.0 or rounds < 1:
        raise ValueError('smooth_fix needs rounds >= 1 and 0 < fraction <= 1.')
    rng = np.random.default_rng([s.seed, _STREAM_SMOOTH])
    current = start.copy()
    reference = _normalise_rows(np.asarray(kwargs.get('reference_spectra', start), dtype=np.float64))
    allow = plausible_change(reference, s.plausibility_ratio, s.plausibility_floor) \
        if s.plausibility_ratio > 0 else None
    n_keep = max(1, int(round(fraction * n_stained)))
    log, result = [], None
    consensus = s.smooth_mode == 'consensus'
    round_rows, round_accepted = [], []
    unbounded = set()                       # rows adopted as a parent-fraction row, which the bounds do not apply to
    majority_taken = kwargs.get('majority_taken', set())    # tandems whose majority line a round has taken
    steps_taken = np.zeros(start.shape[0], dtype=int)
    # row_event_trust, row_shrink_trust: `current` is the correction the rounds have averaged, and `given` (what
    # a round starts from, and the result) holds each row at its start plus its trust times that correction
    trusting = (s.row_event_trust > 0 or s.row_shrink_trust > 0) and not consensus
    given = current
    events_seen = np.zeros(start.shape[0])
    whole_rows = set()
    by_events = np.ones(start.shape[0])
    by_rounds = np.ones(start.shape[0])
    returned_sum = np.zeros_like(start)
    returned_squares = np.zeros(start.shape[0])
    for r in range(int(rounds)):
        say(f'Round {r + 1} of {rounds}')
        keep = np.arange(n_stained) if n_keep >= n_stained else np.sort(rng.choice(n_stained, n_keep, replace=False))
        # consensus: every round is an independent run from the start on its own events
        unstained, stained, background = project(start if consensus else given, keep)
        s_round = FixSettings(**{**asdict(s), 'seed': s.seed + r})
        box_ramp = 0.0
        if s.relax_from and r + 1 >= int(s.relax_from):
            for key, value in dict(s.relax_settings).items():
                setattr(s_round, key, value)
            if s.plausibility_ramp > 1.0 and s.plausibility_ratio > 0 and not s_round.plausibility_ratio > 0:
                # the box these settings lift stays as a ramp
                s_round.plausibility_ratio = s.plausibility_ratio
                box_ramp = float(s.plausibility_ramp)
        result = fix_my_unmix(start if consensus else given, fluor_names, unstained, stained, background, s_round,
                              progress=lambda t, r=r: say(f'Round {r + 1}: {t}'),
                              **{'reference_spectra': start, 'majority_taken': majority_taken,
                                 'box_ramp': box_ramp, **kwargs})
        moved = row_angle(given, result.spectra)
        if consensus:
            round_rows.append(result.spectra.copy())
            round_accepted.append(result.accepted.copy())
        else:
            # only the rows this round changed take a step, so the others stay exactly as they were
            step = np.any(result.spectra != given, axis=1)
            size = (1.0 / (steps_taken[step] + 1))[:, None] if s.smooth_step == 'row' else 1.0 / (r + 1)
            current[step] = _normalise_rows(current[step] + (result.spectra[step] - current[step]) * size)
            steps_taken[step] += 1
            unbounded.update(e['index'] for e in result.signature_log if e.get('candidate') == 'parent')
            # a parent-fraction row from a tandem's majority line is taken whole
            whole = [e['index'] for e in result.signature_log
                     if e.get('candidate') == 'parent' and e['fluorophore'] in majority_taken and step[e['index']]]
            current[whole] = _normalise_rows(result.spectra[whole])
            if allow is not None and s_round.plausibility_ratio > 0 \
                    and (not box_ramp > 1.0 or 'step' in s.plausibility_ramp_parts):
                for f in np.flatnonzero(step):
                    if f not in unbounded:
                        current[f] = clip_to_plausible(current[f], reference[f], allow[f], s.plausibility_reset,
                                                       box_ramp)[0]
            if trusting:
                whole_rows.update(whole)
                if s.row_event_trust > 0:
                    clear = {e['source']: e['clear_events'] for e in result.source_log}
                    for e in result.signature_log:
                        if step[e['index']]:
                            own = e.get('n_events') if s.row_event_count == 'own' else None
                            events_seen[e['index']] += own if own is not None and np.isfinite(own) \
                                else clear.get(e['fluorophore'], 0)
                    seen = events_seen / np.maximum(steps_taken, 1)
                    by_events = np.where(steps_taken > 0,
                                         event_trust(seen, s.row_event_trust, s.event_trust_floor), 1.0)
                if s.row_shrink_trust > 0:
                    returned_sum[step] += result.spectra[step]
                    returned_squares[step] += (result.spectra[step] ** 2).sum(axis=1)
                    by_rounds = shrink_trust(current - start, returned_sum, returned_squares, steps_taken,
                                             s.row_shrink_trust)
                row_trust = by_events * by_rounds
                if s.tandem_majority_whole:
                    whole_rows.update(f for f, name in enumerate(result.fluor_names) if name in majority_taken)
                row_trust[sorted(whole_rows)] = 1.0     # a row taken whole from a tandem's majority line stays whole
                given = _normalise_rows(start + row_trust[:, None] * (current - start))
        log.append({'round': r + 1, 'n_events': int(len(keep)), 'stop_reason': result.settings['stop_reason'],
                    'iterations': len(result.convergence_log),
                    'accepted': [result.fluor_names[i] for i in np.flatnonzero(result.accepted)],
                    'max_deg_round': float(moved.max()) if moved.size else 0.0})
    agreement = {}
    if consensus:
        # a row is adopted as the mean of the rounds that accepted it when enough rounds did and they
        # agree: their mean angle to that mean is at most consensus_max_spread of the move it makes
        acc = np.array(round_accepted)
        rows = np.array(round_rows)
        for f in range(start.shape[0]):
            k = int(acc[:, f].sum())
            if k < s.consensus_min_rounds * len(round_rows):
                continue
            chosen = rows[acc[:, f], f]
            mean = _normalise_rows(chosen.mean(axis=0, keepdims=True))
            spread = float(row_angle(chosen, np.repeat(mean, len(chosen), axis=0)).mean())
            move = float(row_angle(start[f:f + 1], mean)[0])
            agreement[f] = (spread, move)
            if move > 0 and spread <= s.consensus_max_spread * move:
                current[f] = mean[0]
                if allow is not None:
                    current[f] = clip_to_plausible(current[f], reference[f], allow[f], s.plausibility_reset)[0]
    # a row counts as accepted when the rounds moved it; its reason says in how many rounds it was
    moved = np.any(current != start, axis=1)
    for entry in result.signature_log:
        f = entry['index']
        if trusting:
            whole_row = f in whole_rows
            if s.row_event_trust > 0:
                entry['event_trust'] = (1.0 if whole_row else float(by_events[f])) if steps_taken[f] else np.nan
            if s.row_shrink_trust > 0:
                entry['shrink_trust'] = (1.0 if whole_row else float(by_rounds[f])) if steps_taken[f] else np.nan
        k = sum(result.fluor_names[f] in r['accepted'] for r in log)
        entry['rounds_accepted'] = k
        if f in agreement:
            entry['consensus_spread'], entry['consensus_move'] = agreement[f]
        if moved[f]:
            entry['accepted'] = True
            entry['reason'] = 'accepted' if k == len(log) else f'accepted in {k} of {len(log)} rounds'
        elif f in agreement:
            entry['accepted'] = False
            entry['reason'] = 'rounds.disagree'
    result.spectra_start = start
    current = given
    result.spectra = current
    result.smooth_log = log
    result.settings = {**result.settings, 'smooth_rounds': int(rounds), 'smooth_fraction': float(fraction),
                       'seed': s.seed}
    if true_spectra is not None:
        truth = np.asarray(true_spectra, dtype=np.float64)
        deg_start, deg_after = row_angle(start, truth), row_angle(current, truth)
        result.recovery = [{'fluorophore': nm, 'deg_start': float(deg_start[f]), 'deg_phase1': np.nan,
                            'deg_after': float(deg_after[f]),
                            'recovered': 0.0 if deg_start[f] < s.min_deg_start
                            else float((deg_start[f] - deg_after[f]) / deg_start[f]),
                            'accepted': bool(row_angle(start[f:f + 1], current[f:f + 1])[0] > 0)}
                           for f, nm in enumerate(result.fluor_names)]
    return result
