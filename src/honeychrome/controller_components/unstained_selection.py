"""Choice of the default unstained cell sample for the spectral model.

The unstained cell sample supplies the autofluorescence (AF) taken away from
every cell control, and the AF reference used to find each control's peak
channel, so it should hold the same kind of cells as the controls. When an
experiment has more than one, they can differ: a sample from another tissue
or preparation can be twice as bright as the controls' own unstained cells.

Every non-bead sample marked as unstained, or named as unstained
(is_unstained_name), is a candidate. The choice is made on forward and side
scatter, which tells apart cells of different tissues and preparations far
better than their AF: each candidate's log10(FSC) x log10(SSC) is modelled as
a Gaussian mixture, each cell single-stain control is matched to the single
candidate under which its scatter is most likely (af_auto_assign, the same
model the AF profile assignment uses), and the candidate matching the most
controls is chosen. On the 7C panel, 34 of the 46 controls match their own
unstained and 12 the spleen unstained; none match lung or liver.

When candidates tie on matches, or no control could be matched, the tied
candidates are compared on AF instead. Each candidate's dimmest cells are
compared with those of the cell single-stain controls: the quarter of
base-gate events whose brightest detector is lowest, which in a control are
mostly its unstained cells. The reference is the per-detector median of these
spectra across all cell controls.

The mismatch looks at both the overall brightness and the shape of the AF
spectrum, on the detectors that carry AF: those whose reference is at least
AF_DETECTOR_FRACTION of the brightest reference detector (dimmer detectors
hold mostly noise). On these, with r = log2(candidate / reference):
  brightness = median(r), the overall brightness difference;
  shape = the SHAPE_QUANTILE quantile of |r - brightness|, how far the worst
          tenth of the detectors depart once the brightness is taken out.
The mismatch is the larger of |brightness| and shape. A sample from another
tissue can match in brightness on most detectors and still differ where its
own AF peaks: on the 7C panel, the lung unstained is 2 to 2.5 times brighter
than the controls' cells on UV6-UV11 (shape 0.81), while the controls' own
unstained is about 8% dimmer throughout (brightness -0.12, shape 0.10).

Among the tied candidates, the one with the smallest mismatch is chosen.
Above MATCH_TOLERANCE (about 19% brightness difference) a warning is logged.
The number of events decides only when no mismatch could be measured: tissue
unstained samples are often acquired at many times the events of the
controls' own unstained, and every candidate already has enough events for
an AF estimate.

Events are read as a random preview of at most PREVIEW_EVENTS per file, which
gives the same scores as the whole files and keeps the comparison to a few
seconds; the number of base-gate events in a file is estimated from the
fraction of the preview inside the base gate.
"""
import logging
import re

import numpy as np

from honeychrome.controller_components.particle_type import is_bead_sample

logger = logging.getLogger(__name__)

MATCH_TOLERANCE = 0.25
AF_DETECTOR_FRACTION = 0.1
SHAPE_QUANTILE = 0.9
PREVIEW_EVENTS = 20000

_UNSTAINED_WORD = re.compile(r'unstained', re.IGNORECASE)
_NEGATIVE_WORD = re.compile(r'negative', re.IGNORECASE)
# "Unst" or "Unstain" as a word of its own: not "Unstim" (unstimulated, a
# stained sample) or "Gunst".
_UNST_SHORT = re.compile(r'(?<![a-z0-9])unst(?:ain)?(?![a-z])', re.IGNORECASE)
_FCS_EXTENSION = re.compile(r'\.fcs$', re.IGNORECASE)


def tube_part(text: str) -> str:
    """The tube name in a sample name or file name: the last path part,
    without ".fcs" and without a trailing "_<group>" (Cytek writes files as
    "<well> <tube>_<group>")."""
    name = _FCS_EXTENSION.sub('', re.split(r'[\\/]', str(text or ''))[-1])
    head, sep, _tail = name.rpartition('_')
    return head if sep and head.strip() else name


def is_unstained_name(name: str, path: str = '', negative: bool = False) -> bool:
    """
    True when a sample's name or path marks it as unstained: "unstained"
    anywhere in either, or the short form "Unst" ("Unstain") as a word in the
    tube name. The short form is not looked for in folder names or in a
    Cytek group suffix, where it names the group the tube was acquired in
    ("FlowCode Control_Unst Samples" is a stained control of the group "Unst
    Samples"). With *negative*, "negative" anywhere counts too.
    """
    name, path = str(name or ''), str(path or '')
    if _UNSTAINED_WORD.search(name) or _UNSTAINED_WORD.search(path):
        return True
    if negative and (_NEGATIVE_WORD.search(name) or _NEGATIVE_WORD.search(path)):
        return True
    return bool(_UNST_SHORT.search(tube_part(name)) or (path and _UNST_SHORT.search(tube_part(path))))


def cell_unstained_candidates(samples: dict) -> list:
    """Paths of the non-bead samples marked or named as unstained, in sample order."""
    marked = set(samples.get('unstained_samples', []))
    return [
        path for path, name in samples.get('all_samples', {}).items()
        if (path in marked or is_unstained_name(name, path))
        and not is_bead_sample(samples, path, name)
    ]


def default_cell_unstained(samples: dict, process: dict) -> str | None:
    """Tube name of the default unstained cell sample: the one stored in
    process['default_cell_unstained'] (by select_cell_unstained) while it is
    still a candidate; else the first candidate among the single-stain
    controls, one named as unstained before one only marked as unstained;
    else the first candidate; None without candidates."""
    candidates = cell_unstained_candidates(samples)
    names = [samples['all_samples'][path] for path in candidates]
    stored = process.get('default_cell_unstained')
    if stored in names:
        return stored
    controls = set(samples.get('single_stain_controls', []))
    in_controls = [path for path in candidates if path in controls]
    in_controls.sort(key=lambda path: not is_unstained_name(samples['all_samples'][path], path))
    return samples['all_samples'][in_controls[0]] if in_controls else (names or [None])[0]


def dim_cells_spectrum(events: np.ndarray) -> np.ndarray:
    """Per-detector median of the quarter of events with the lowest brightest-detector value."""
    order = np.argsort(events.max(axis=1))
    return np.median(events[order[:max(2, len(events) // 4)]], axis=0)


def af_mismatch(spectrum: np.ndarray, reference: np.ndarray) -> float:
    """Larger of the brightness and shape differences between two AF spectra,
    in log2 units, on the detectors whose reference is at least
    AF_DETECTOR_FRACTION of the brightest (see the module docstring). Values
    below 1 are taken as 1."""
    reference = np.asarray(reference, dtype=np.float64)
    keep = reference >= AF_DETECTOR_FRACTION * reference.max()
    ratio = np.log2(np.clip(spectrum[keep], 1, None) / np.clip(reference[keep], 1, None))
    brightness = np.median(ratio)
    shape = np.quantile(np.abs(ratio - brightness), SHAPE_QUANTILE)
    return float(max(abs(brightness), shape))


def choose_cell_unstained(rows: list) -> str | None:
    """Path chosen from select_cell_unstained's rows: the most scatter matches;
    among candidates tied on matches, the smallest mismatch; without any
    mismatch (no cell controls could be read), the most base-gate events."""
    if not rows:
        return None
    top = max(row['votes'] for row in rows)
    rows = [row for row in rows if row['votes'] == top]
    if len(rows) == 1:
        return rows[0]['path']
    scored = [row for row in rows if row['mismatch'] is not None]
    if not scored:
        return max(rows, key=lambda row: row['n_events'] or 0)['path']
    closest = min(scored, key=lambda row: row['mismatch'])
    if closest['mismatch'] <= MATCH_TOLERANCE:
        return closest['path']
    logger.warning(
        'No unstained cell sample matches the cell controls\' autofluorescence within %.2f; '
        'using the closest, "%s" (mismatch %.2f).', MATCH_TOLERANCE, closest['name'], closest['mismatch'])
    return closest['path']


def _reference_controls(samples: dict, candidates: list) -> list:
    """Paths of the cell single-stain controls: not beads, not marked as
    unstained and not named as unstained or "negative"."""
    marked = set(samples.get('unstained_samples', [])) | set(candidates)
    all_samples = samples.get('all_samples', {})
    return [
        path for path in samples.get('single_stain_controls', [])
        if path in all_samples and path not in marked
        and not is_unstained_name(all_samples[path], path, negative=True)
        and not is_bead_sample(samples, path, all_samples[path])
    ]


def _base_gate_events(controller, path: str, gating, base_gate: str, layout: dict):
    """Fluorescence of the base-gate events in a preview of *path*, and the
    estimated number of base-gate events in the whole file."""
    from honeychrome.controller_components.fcs_preview import load_fcs_preview
    from honeychrome.controller_components.functions import sample_from_fcs
    from honeychrome.controller_components.spectral_functions import get_raw_events

    full_path = str(controller.experiment_dir / path)
    try:
        sample, events = load_fcs_preview(full_path, PREVIEW_EVENTS, col_order=layout['col_order'])
        n_read, n_file = len(events), sample.event_count
    except ValueError:
        # integer FCS data: full read
        sample = sample_from_fcs(full_path)
        n_read = n_file = sample.event_count
    gated = get_raw_events(
        sample, layout['fl_ids'],
        gate_label=None if base_gate == 'root' else base_gate,
        gating_strategy=gating,
        col_order=layout['col_order'],
        sample_key=path,
    )
    n_estimate = int(round(len(gated) / n_read * n_file)) if n_read else 0
    return gated, n_estimate


def scatter_votes(controller, candidates: list, controls: list) -> dict:
    """{candidate path: number of cell controls whose scatter is most likely
    under that candidate's scatter model} (af_auto_assign, single best
    reference). Empty when the scatter channels are unknown."""
    from honeychrome.controller_components.af_auto_assign import suggest_af_profiles
    from honeychrome.controller_components.particle_type import scatter_channel_pair, scatter_ceilings

    raw_settings = controller.experiment.settings['raw']
    pair = scatter_channel_pair(raw_settings, controller.experiment.cytometry.get('raw_plots'))
    if pair is None or not controls:
        return {}
    names = controller.experiment.samples['all_samples']
    found = suggest_af_profiles(controller.experiment_dir, {path: [names[path]] for path in candidates},
                                controls, pair, scatter_ceilings(raw_settings, pair), max_references=1)
    votes = {}
    for detail in found['details'].values():
        votes[detail['references'][0]] = votes.get(detail['references'][0], 0) + 1
    return votes


def select_cell_unstained(controller, gating, base_gate: str):
    """Path of the default unstained cell sample and the rows it was chosen
    from (path, name, scatter matches, estimated base-gate events, mismatch;
    the last two are measured only for candidates tied on matches). With one
    candidate it is returned without reading any file; (None, []) without
    candidates. *gating* is the raw SampleGating, *base_gate* the gate the
    spectral controls are drawn from."""
    from honeychrome.controller_components.spread_model import raw_layout

    samples = controller.experiment.samples
    candidates = cell_unstained_candidates(samples)
    if len(candidates) <= 1:
        return (candidates[0] if candidates else None), []

    controls = _reference_controls(samples, candidates)
    try:
        votes = scatter_votes(controller, candidates, controls)
    except Exception as e:
        logger.warning(f'select_cell_unstained: scatter matching failed: {e}')
        votes = {}
    rows = [{'path': path, 'name': samples['all_samples'][path], 'votes': votes.get(path, 0),
             'n_events': None, 'mismatch': None} for path in candidates]
    top = max(row['votes'] for row in rows)
    tied = [row for row in rows if row['votes'] == top]

    if len(tied) > 1:
        layout = raw_layout(controller)
        reference_spectra = []
        for path in controls:
            try:
                events, _ = _base_gate_events(controller, path, gating, base_gate, layout)
            except Exception as e:
                logger.warning(f'select_cell_unstained: could not read control "{path}": {e}')
                continue
            if len(events) >= 2:
                reference_spectra.append(dim_cells_spectrum(events))
        reference = np.median(reference_spectra, axis=0) if reference_spectra else None
        for row in tied:
            try:
                events, row['n_events'] = _base_gate_events(controller, row['path'], gating, base_gate, layout)
                if reference is not None and len(events) >= 2:
                    row['mismatch'] = af_mismatch(dim_cells_spectrum(events), reference)
            except Exception as e:
                logger.warning(f'select_cell_unstained: could not read unstained "{row["path"]}": {e}')

    chosen = choose_cell_unstained(rows)
    summary = '; '.join(
        f'"{row["name"]}" {row["votes"]} matches'
        + ('' if row['mismatch'] is None else f', mismatch {row["mismatch"]:.2f}')
        for row in rows)
    logger.info(f'select_cell_unstained: scatter of {len(controls)} cell controls; {summary}; '
                f'chose "{samples["all_samples"].get(chosen, chosen)}"')
    return chosen, rows
