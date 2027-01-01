"""
drc_cluster_id.py — Cluster ID suggestions (MEM + cell-type scoring) for the
Honeycluster plugin
================================================================================
Companion module to ``dr_clustering_tab.py`` (filename intentionally does NOT
end in ``_tab.py``, so it is not picked up as a separate plugin tab).

Two independent scoring mechanisms feed the Cluster Annotation tab's
"Cluster ID Suggestions" controls:

  1. MEM (Marker Enrichment Modeling; Diggins et al. 2017, Nat Methods
     14:275).
     calculate_mem_scores() -> generate_mem_labels(). A descriptive
     statistic of the cluster's own data; safe to auto-adopt.
  2. Cell-type scoring -- score_cell_types(), using the marker-signature
     score published for ScType (Ianevski, Giri and Aittokallio 2022,
     Nat Commun 13:1246) against drc_cell_type_database.csv, or, with
     SCORING_EXPRESSION, the agreement of each cluster's percentages of
     positive cells with those expected of each cell type
     (drc_expected_expression).

Both score the run's clustering channels plus every other channel with an
Antigen, viability dyes excepted (scoring_channels): every stained marker
counts for or against a cell type, so a marker the cells were gated on but
not clustered on (CD3 in a T-cell run) still has a say.

Reference population (anchor). MEM compares each cluster with the run's
other clusters, so a marker every clustered cell carries (CD3 after gating
on T cells) reads the same in every cluster and never reaches a label. With
the anchor population chosen as MEM reference (normally live single cells,
resolve_anchor), the markers on which every cluster differs from the anchor
in the same direction (shared_markers: CD3+, CD19-) are stated once, as a
prefix to every label, and the rest of each label still describes the
cluster against the other clusters. The anchor's events also give a channel
without an unstained-derived threshold a negative population for its Otsu
cut.

Values are TRANSFORMED using each channel's configured transform
(state.channel_transform_params -- the same logicle/log/linear transform
the Transforms tab and clustering itself use), via
drc_pipeline.load_sample_transformed_values(). A channel with no transform 
configured yet in the Transforms tab falls back to whatever transform_channels()'s 
default resolves to (id=1 / logicle, matching _build_flowkit_transform's default)
rather than failing.

Marker naming is enforced in two tiers, both keyed off the Spectral
Process tab's Antigen field (never overwritten -- only read and, for
scoring, canonicalised at lookup time):
  - channels_missing_antigen() -- HARD gate. Any checked channel with no
    Antigen text at all blocks the whole computation (checked by the tab
    before calling compute_cluster_id_suggestions). Without it, a blank
    Antigen would fall back to the channel's fluorophore Label in MEM
    Label output, mixing marker names and fluorophore names in the same
    run with no indication why.
  - build_channel_marker_map()'s `unmatched` return -- SOFT warning. An
    Antigen that IS filled in but doesn't match anything in
    marker_database.csv contributes nothing to cell-type scoring (no
    cell_type_database.csv row references arbitrary free text); the tab
    surfaces this as a non-blocking warning after computing, rather than
    letting it fail silently.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from honeychrome.controller_components import cell_type_panel

import ag_core
from ag_cell_types import ANY_TISSUE, offered_in, tissue_of_notes
import drc_expected_expression
import drc_pipeline
import drc_run_align
import drc_run_archive
from drc_logging import get_logger, log_stage

log = get_logger(__name__)

# What MEM compares each cluster with.
MEM_REFERENCE_ANCHOR = 'anchor'
MEM_REFERENCE_CLUSTERS = 'clusters'

# How the suggested cell type is scored: by the definitions' signs alone, or
# by these and the expected percentages of positive cells.
SCORING_DEFINITIONS = 'definitions'
SCORING_EXPRESSION = 'expression'
DEFAULT_SCORING = SCORING_EXPRESSION

# The pooled reference population is capped at ANCHOR_MAX_EVENTS events.
# Each training sample contributes a seeded subsample of about twice its
# share (2 x ANCHOR_MAX_EVENTS / number of samples, at least
# ANCHOR_MIN_EVENTS_PER_SAMPLE), since some of the events read fall outside
# the anchor gate.
ANCHOR_MAX_EVENTS = 20_000
ANCHOR_MIN_EVENTS_PER_SAMPLE = 500


# ---------------------------------------------------------------------------
# Pooling -- same pattern as ClusterAnnotationTab._plot_violins /
# drc_stats.compute_mfis, but returns full concatenated per-cluster arrays
# (not just means) since MEM needs medians and IQRs, not just a mean.
# ---------------------------------------------------------------------------

def _stored_raw_values(cl_run: dict, stored: dict, channels: list[str]) -> dict | None:
    """
    {rel_path: (labels, raw values for *channels*)} from the run's stored
    marker values (*stored*, drc_run_archive.run_marker_values: the
    untransformed values of the selected channels taken when the run was
    classified, a per-cluster sample or, for older runs, every event), or
    None when any training sample with labels lacks them or any of
    *channels*.
    """
    labels_dict = cl_run.get('labels', {}) or {}
    out = {}
    for rel in cl_run.get('training_sample_ids', []):
        labels = labels_dict.get(rel)
        if labels is None:
            continue
        entry = stored.get(rel)
        if entry is None:
            return None
        values, names = entry[0], list(entry[1])
        labels = np.asarray(labels)
        if len(entry) == 3:
            labels = labels[np.asarray(entry[2])]
        if any(ch not in names for ch in channels) or len(values) != len(labels):
            return None
        values = np.asarray(values)
        out[rel] = (np.asarray(labels), values[:, [names.index(ch) for ch in channels]])
    return out


def pool_cluster_marker_values(controller, state, cl_run: dict,
                                channels: list[str],
                                progress_callback=None,
                                af_state=None,
                                max_events_per_cluster: int | None = 1000,
                                seed: int = 42,
                                live_mode: str = drc_run_align.JOIN_NONE,
                                ) -> dict[str, dict[int, np.ndarray]]:
    """
    Pool TRANSFORMED marker values (state.channel_transform_params -- the
    SAME per-channel transform the Transforms tab and clustering itself
    use) per (channel, cluster) across cl_run's OWN training samples, split
    by cl_run's OWN per-sample label arrays -- never the "currently active"
    globals, matching _plot_violins's per-run isolation. Noise (cluster id
    < 0) is excluded, same as the violin plots.

    The values come from the run's own stored marker values when every
    training sample has them (no file is read or unmixed); the
    downsampling below is then done before the transform, so only the
    kept events are transformed. Otherwise every training sample is
    loaded, unmixed and gated again
    (drc_pipeline.load_sample_transformed_values) and its values are
    matched to the labels as *live_mode* allows (drc_run_align: by event
    key, or row for row for a legacy run in sync; computed by the caller on
    the main thread).

    progress_callback: optional callable(n_samples_done: int), invoked
    after EACH training sample is pooled (whether or not it contributed
    data) -- lets the tab drive a progress bar.

    af_state: optional unmixing snapshot -- see
    drc_pipeline.apply_unmixing_af_aware()'s docstring.
    Pass this when calling from a background worker thread; leave as None
    only for main-thread callers.

    max_events_per_cluster: caps each (channel, cluster) pooled array at
    this many events via random downsampling (default 1000). MEM's
    median/IQR and the Otsu threshold are order statistics that don't
    need every event, and calculate_mem_scores in particular rebuilds
    and np.percentile-sorts a REF array of every OTHER cluster's events
    for EVERY (channel, cluster) pair -- left uncapped, that cost scales
    with the full pooled event count, not a fixed small number.
    Downsampled INDEPENDENTLY per (channel, cluster) with a fixed seed --
    safe because every downstream stat here (MEM, cluster medians, Otsu
    thresholds) is a per-channel MARGINAL statistic; nothing compares
    events across channels, so there's no requirement that the same
    events survive downsampling in every channel. Pass None to disable
    (use every pooled event).

    seed: numpy default_rng seed for the downsampling above. Fixed at 42
    (matching drc_pipeline.load_training_pool_with_rows's downsampling
    convention) so repeated runs against the same run/channels are
    reproducible.

    Returns {channel: {cluster_id: concatenated (and possibly
    downsampled) np.ndarray}}. A channel/cluster combination with no
    data is simply absent from the inner dict (callers must use .get()).
    """
    training_samples = cl_run.get('training_sample_ids', [])
    stored = _stored_raw_values(
        cl_run, drc_run_archive.run_marker_values(controller, cl_run), channels)
    log.info(
        "pool_cluster_marker_values: pooling %d channel(s) across %d training "
        "sample(s), transformed scale, from %s",
        len(channels), len(training_samples),
        "the run's stored marker values" if stored is not None else "the sample files",
    )
    if stored is not None:
        pooled: dict[str, dict[int, list]] = {ch: {} for ch in channels}
        for i, rel in enumerate(training_samples):
            if rel not in stored:
                log.warning("pool_cluster_marker_values: %s -- no cluster labels recorded for this sample, skipped", rel)
            else:
                labels, values = stored[rel]
                _pool_sample(pooled, channels, values, channels, labels)
            if progress_callback is not None:
                progress_callback(i + 1)
        result = _downsample_pooled(pooled, max_events_per_cluster, seed)
        for ch in channels:
            params = state.channel_transform_params.get(ch, {})
            transform_id = int(params.get('id', 1)) if params else 1
            xform = drc_pipeline._build_flowkit_transform(transform_id, params)
            for cl, arr in result[ch].items():
                arr = arr.astype(np.float64)
                if xform is not None:
                    arr = xform.apply(arr)
                result[ch][cl] = arr.astype(np.float32)
        _log_pooled(result)
        return result

    labels_dict = cl_run.get('labels', {}) or {}
    pooled: dict[str, dict[int, list]] = {ch: {} for ch in channels}
    misaligned: list[str] = []
    for i, rel in enumerate(training_samples):
        mv = drc_pipeline.load_sample_transformed_values(controller, state, rel, channels, af_state=af_state)
        if mv is None:
            log.warning("pool_cluster_marker_values: %s -- could not load transformed values, skipped", rel)
            if progress_callback is not None:
                progress_callback(i + 1)
            continue
        values, names = mv
        labels = labels_dict.get(rel)
        if labels is None:
            log.warning("pool_cluster_marker_values: %s -- no cluster labels recorded for this sample, skipped", rel)
            if progress_callback is not None:
                progress_callback(i + 1)
            continue
        labels = np.asarray(labels)
        rows = drc_pipeline.load_sample_rows(controller, state, rel, af_state=af_state)
        aligned, matched = drc_run_align.pair_arrays(
            np.asarray(values, dtype=np.float64), len(labels), live_mode,
            src_rows=rows, dst_rows=drc_run_align.run_rows(cl_run, rel), fill=np.nan)
        if aligned is None:
            log.warning(
                "pool_cluster_marker_values: %s -- values (%d) vs labels (%d): the "
                "run's events cannot be matched to the current gating and unmixing.",
                rel, len(values), len(labels),
            )
            misaligned.append(rel)
            if progress_callback is not None:
                progress_callback(i + 1)
            continue
        _pool_sample(pooled, channels, aligned[matched], names, labels[matched])
        if progress_callback is not None:
            progress_callback(i + 1)

    if misaligned:
        raise RuntimeError(
            f"{len(misaligned)} of {len(training_samples)} sample(s) cannot be matched "
            "to the run's cluster labels under the current gating and unmixing (first: "
            f"{misaligned[0]}): the run was made before event keys were recorded and the "
            "gating or unmixing has changed since. Re-run the clustering, or restore the "
            "gating and unmixing the run was made with."
        )

    result = _downsample_pooled(pooled, max_events_per_cluster, seed)
    _log_pooled(result)
    return result


def _pool_sample(pooled: dict, channels: list[str], values: np.ndarray, names: list[str],
                 labels: np.ndarray):
    """Append one sample's values of each channel, split by cluster."""
    for ch in channels:
        if ch not in names:
            continue
        col = values[:, names.index(ch)]
        for cl_id in np.unique(labels):
            if cl_id < 0:
                continue
            pooled[ch].setdefault(int(cl_id), []).append(col[labels == cl_id])


def _downsample_pooled(pooled: dict, max_events_per_cluster: int | None,
                       seed: int) -> dict[str, dict[int, np.ndarray]]:
    """Concatenate each (channel, cluster) cell and cap it at
    *max_events_per_cluster* events by seeded random downsampling."""
    rng = np.random.default_rng(seed)
    result: dict[str, dict[int, np.ndarray]] = {}
    n_capped = 0
    n_total = 0
    for ch, by_cl in pooled.items():
        result[ch] = {}
        for cl, vals in by_cl.items():
            if not vals:
                continue
            arr = np.concatenate(vals)
            n_total += 1
            if max_events_per_cluster is not None and len(arr) > max_events_per_cluster:
                idx = rng.choice(len(arr), size=max_events_per_cluster, replace=False)
                arr = arr[idx]
                n_capped += 1
            result[ch][cl] = arr
    log.info(
        "pool_cluster_marker_values: capped %d/%d (channel, cluster) cell(s) "
        "to <= %s events (seed=%d)",
        n_capped, n_total, max_events_per_cluster, seed,
    )
    return result


def _log_pooled(result: dict):
    for ch, by_cl in result.items():
        if not by_cl:
            log.warning(
                "pool_cluster_marker_values: channel %r has NO pooled data for "
                "ANY cluster -- missing from every training sample's "
                "transformed columns?", ch,
            )
        else:
            log.debug(
                "  %-22s pooled %d cluster(s), n_events: %s",
                ch, len(by_cl), {cl: len(v) for cl, v in by_cl.items()},
            )


# ---------------------------------------------------------------------------
# Scoring channels and the reference (anchor) population
# ---------------------------------------------------------------------------

def _viability_channels(controller, channels) -> set:
    """Channels among *channels* carrying a viability dye: the fluorophore
    is marked ``is.viability`` in the fluorophore database
    (ag_core.viability_channels), or the Antigen reads as the 'Viability'
    marker of marker_database.csv."""
    out = set(ag_core.viability_channels(channels))
    antigens = _channel_to_antigen_map(controller)
    try:
        from honeychrome.controller_components.label_matching import match_marker, get_marker_db
        marker_db = get_marker_db()
    except ImportError:
        return out
    for ch in channels:
        antigen = (antigens.get(ch) or '').strip()
        if antigen and match_marker(antigen, marker_db) == 'Viability':
            out.add(ch)
    return out


def scoring_channels(controller, run_channels: list[str]) -> tuple[list[str], list[str]]:
    """
    The channels Cluster ID scores: the run's clustering channels, in their
    order, then every other unmixed channel with an Antigen in the Spectral
    Process tab, viability dyes excepted. Scatter, Time and AF channels
    carry no Antigen, so they never appear.

    A gating marker such as CD3 is often left out of clustering, yet it
    still tells T cells from other cells; every stained marker counts.

    Returns (channels, extra), extra being the channels added to the run's
    own.
    """
    antigens = _channel_to_antigen_map(controller)
    own = set(run_channels)
    candidates = [ch for ch in drc_pipeline.get_unmixed_channels(controller)
                  if ch not in own and ch not in drc_pipeline.META_CHANNELS
                  and (antigens.get(ch) or '').strip()]
    viability = _viability_channels(controller, candidates)
    extra = [ch for ch in candidates if ch not in viability]
    return list(run_channels) + extra, extra


def resolve_anchor(gating, run_gates, chosen: str = '', viability=frozenset()) -> tuple[str, str]:
    """
    The reference population for a run clustered on *run_gates* (gate
    names of *gating*, a FlowKit GatingStrategy; the clustered cells are
    their union).

    The anchor has to contain the clustered cells, so it is one of the
    gates that are each clustered gate or above all of them ('root' always
    is):

      - *chosen*, when it is one of them;
      - with *chosen* empty (automatic), the deepest of them that gates on
        a channel in *viability*, else the deepest named 'Singlets', else
        the deepest named 'Cells', else 'root' -- the order Automated
        Gating uses (ag_core.anchor_population);
      - a *chosen* gate that does not contain the clustered cells is
        replaced by the deepest gate that does.

    Returns (gate name, note); the note says when *chosen* was replaced.
    """
    from honeychrome.controller_components.per_sample_gating_functions import _gate_channels

    depth = {'root': 0}
    lineage = {'root': {'root'}}
    for name, path in gating.get_gate_ids():
        depth[name] = len(tuple(path))
        lineage[name] = set(path) | {name}
    sets = [lineage.get(g, {'root'}) for g in (run_gates or ['root'])]
    common = set.intersection(*sets) | {'root'}
    ordered = sorted(common, key=lambda n: depth.get(n, 0))

    if chosen:
        if chosen in common:
            return chosen, ''
        used = ordered[-1]
        return used, f'"{chosen}" does not contain the clustered cells; "{used}" is used instead.'

    def gate_channels(name):
        try:
            return set(_gate_channels(gating.get_gate(name)))
        except Exception:
            return set()

    gates = [n for n in ordered if n != 'root']
    for pick in ([n for n in gates if gate_channels(n) & set(viability)],
                 [n for n in gates if n.strip().lower() == 'singlets'],
                 [n for n in gates if n.strip().lower() == 'cells']):
        if pick:
            return pick[-1], ''
    return 'root', ''


def resolve_run_anchor(controller, cl_run: dict | None, chosen: str = '') -> tuple[str, str]:
    """
    MAIN-THREAD ONLY (reads the live gating). resolve_anchor for *cl_run*
    on the experiment's unmixed gating, viability channels taken from the
    experiment's unmixed channels. *chosen* is a gate name, or '' for
    automatic.
    """
    viability = _viability_channels(controller, drc_pipeline.get_unmixed_channels(controller))
    return resolve_anchor(controller.unmixed_gating, (cl_run or {}).get('gates') or [], chosen, viability)


def _reference_column(reference: dict | None, channel: str) -> np.ndarray | None:
    """The reference population's values on *channel*; None when there is
    no reference or it lacks the channel."""
    if reference is None or channel not in reference['names']:
        return None
    return reference['values'][:, reference['names'].index(channel)]


def _stored_event_picks(cl_run: dict, stored: dict, max_events_per_cluster: int | None,
                        seed: int) -> dict | None:
    """
    The run's stored marker-value events (drc_run_archive.run_marker_values:
    the per-cluster sample taken when the run was classified), at most
    *max_events_per_cluster* per cluster over all samples, seeded:
    {rel_path: (FCS-file rows, ascending; their cluster labels)}. None when a
    labelled training sample has no stored sample with rows or no event
    keys, so the events cannot be located in the file.
    """
    labels_dict = cl_run.get('labels', {}) or {}
    rels, rows, labs = [], [], []
    for rel in cl_run.get('training_sample_ids', []):
        labels = labels_dict.get(rel)
        if labels is None:
            continue
        entry = stored.get(rel)
        file_rows = drc_run_align.run_rows(cl_run, rel)
        if entry is None or len(entry) != 3 or file_rows is None or len(file_rows) != len(labels):
            return None
        pos = np.asarray(entry[2], dtype=np.int64)
        lab = np.asarray(labels)[pos]
        keep = lab >= 0
        rels.append(np.full(int(keep.sum()), len(rows)))
        rows.append(file_rows[pos][keep])
        labs.append(lab[keep])
    if not rows:
        return {}
    sample_of, all_rows, all_labs = np.concatenate(rels), np.concatenate(rows), np.concatenate(labs)
    chosen = np.ones(len(all_rows), dtype=bool)
    if max_events_per_cluster is not None:
        rng = np.random.default_rng(seed)
        chosen[:] = False
        for cl in np.unique(all_labs):
            idx = np.flatnonzero(all_labs == cl)
            if len(idx) > max_events_per_cluster:
                idx = rng.choice(idx, size=max_events_per_cluster, replace=False)
            chosen[idx] = True
    names = [rel for rel in cl_run.get('training_sample_ids', []) if labels_dict.get(rel) is not None]
    picks = {}
    for i, rel in enumerate(names):
        sel = chosen & (sample_of == i)
        order = np.argsort(all_rows[sel])
        picks[rel] = (all_rows[sel][order], all_labs[sel][order])
    return picks


def _read_unmixed_rows(abs_path, key: str, snap, rows: np.ndarray) -> np.ndarray:
    """One sample's events at FCS-file *rows*, unmixed with its own AF
    assignment (*snap*: an UnmixSnapshot). Only those rows are read when the
    file allows it (sample_loader), else the whole file is read and indexed."""
    from honeychrome.controller_components.fcs_preview import read_preview_metadata
    from honeychrome.controller_components.sample_loader import (
        _read_rows_streamed, read_raw_events, unmix_events)

    raw = None
    try:
        raw = _read_rows_streamed(abs_path, snap, rows, read_preview_metadata(abs_path))
    except Exception as exc:
        log.debug("_read_unmixed_rows: %s read whole (%s)", abs_path, exc)
    if raw is None:
        raw = read_raw_events(abs_path, snap)[rows]
    return unmix_events(raw, snap, snap.af_for(key), sample_key=key)['unmixed']


def load_reference_and_extra_values(controller, state, cl_run: dict, anchor: str | None,
                                    channels: list[str], extra_channels: list[str],
                                    af_state=None, progress_callback=None,
                                    max_events_per_cluster: int | None = 1000, seed: int = 42):
    """
    One pass over the run's training samples that reads and unmixes only
    the events it keeps (only those rows of a file are read where the file
    allows it; each sample is unmixed with its own AF assignment):

      - the run's own events on *extra_channels*, which its stored marker
        values do not hold. They are the stored events themselves, at most
        *max_events_per_cluster* per cluster over all samples, chosen
        before anything is read (_stored_event_picks), so the extra
        channels describe the same cells as the clustering channels. A run
        without stored events and event keys gets nothing here
        (pooled_extra is None) and the caller reads its gated events in
        full instead;
      - the reference population *anchor* (a gate name or 'root'; None
        reads none) on every channel in *channels*: a seeded subsample of
        each sample, about twice its share of ANCHOR_MAX_EVENTS (at least
        ANCHOR_MIN_EVENTS_PER_SAMPLE), since some events fall outside the
        anchor gate. Each sample is gated with its own gates (per-sample
        overrides included), and each event is tagged with its cluster in
        the run (-1 when the run did not cluster it) so that a cluster can
        be left out of its own reference. The pool is capped at
        ANCHOR_MAX_EVENTS by seeded random downsampling.

    af_state: unmixing snapshot (drc_pipeline.snapshot_af_state) taken on
    the main thread; None takes one here (main-thread callers only).

    progress_callback: optional callable(n_samples_done), after each
    training sample.

    Returns (pooled_extra, reference): pooled_extra is {channel: {cluster:
    transformed values}}, or None (see above); reference is {'values': (n,
    len(names)) float32 transformed values, 'names': channel names,
    'labels': (n,) int cluster tags}, or None.
    """
    from honeychrome.controller_components.per_sample_gating_functions import SampleGating
    from honeychrome.controller_components.sample_loader import load_unmixed, sample_key_for_path

    training_samples = cl_run.get('training_sample_ids', [])
    picks = None
    if extra_channels:
        picks = _stored_event_picks(cl_run, drc_run_archive.run_marker_values(controller, cl_run),
                                    max_events_per_cluster, seed)
    if picks is None and not anchor:
        return None, None
    if af_state is None:
        af_state = drc_pipeline.snapshot_af_state(controller)
    labels_dict = cl_run.get('labels', {}) or {}
    gating = SampleGating.from_controller(controller) if anchor and anchor != 'root' else None
    pnn = list(controller.data_for_cytometry_plots_unmixed['pnn'])
    names = list(channels)
    per_sample = max(ANCHOR_MIN_EVENTS_PER_SAMPLE,
                     math.ceil(2 * ANCHOR_MAX_EVENTS / max(len(training_samples), 1)))
    pooled_extra: dict[str, dict[int, list]] | None = (
        {ch: {} for ch in extra_channels} if picks is not None else None)
    ref_blocks: list[np.ndarray] = []
    ref_tags: list[np.ndarray] = []

    for i, rel in enumerate(training_samples):
        try:
            abs_path = drc_pipeline.sample_abs_path(controller, rel)
            key = sample_key_for_path(controller.experiment_dir, abs_path)

            pick = (picks or {}).get(rel)
            if pick is not None and len(pick[0]):
                unmixed = _read_unmixed_rows(abs_path, key, af_state, pick[0])
                values, used = drc_pipeline.transform_channels(controller, state, unmixed, extra_channels)
                _pool_sample(pooled_extra, extra_channels, values, used, pick[1])

            if anchor:
                got = load_unmixed(controller.experiment_dir, key, af_state, max_events=per_sample, seed=seed)
                unmixed, event_index = got['unmixed'], np.asarray(got['event_index'])
                if gating is not None:
                    inside = np.asarray(gating.population_mask(key, unmixed, pnn, [anchor]), dtype=bool)
                    unmixed, event_index = unmixed[inside], event_index[inside]
                rows = drc_run_align.run_rows(cl_run, rel)
                labels = labels_dict.get(rel)
                if rows is not None and labels is not None and len(rows) == len(labels):
                    tags, _matched = drc_run_align.align_values(np.asarray(labels), rows, event_index, -1)
                else:
                    tags = np.full(len(event_index), -1)
                values, used = drc_pipeline.transform_channels(controller, state, unmixed, names)
                block = np.full((len(values), len(names)), np.nan, dtype=np.float32)
                for j, ch in enumerate(used):
                    block[:, names.index(ch)] = values[:, j]
                ref_blocks.append(block)
                ref_tags.append(np.asarray(tags, dtype=np.int64))
        except Exception as exc:
            log.exception("load_reference_and_extra_values: %s could not be read: %s", rel, exc)
        if progress_callback is not None:
            progress_callback(i + 1)

    if pooled_extra is not None:
        pooled_extra = {ch: {cl: np.concatenate(v) for cl, v in by_cl.items() if v}
                        for ch, by_cl in pooled_extra.items()}
    reference = None
    if ref_blocks:
        values = np.concatenate(ref_blocks)
        tags = np.concatenate(ref_tags)
        if len(values) > ANCHOR_MAX_EVENTS:
            keep_idx = np.sort(np.random.default_rng(seed).choice(len(values), ANCHOR_MAX_EVENTS,
                                                                   replace=False))
            values, tags = values[keep_idx], tags[keep_idx]
        if len(values):
            reference = {'values': values, 'names': names, 'labels': tags}
    log.info("load_reference_and_extra_values: reference %r: %s event(s) (%d read per sample); "
             "%d extra channel(s) from %s stored event(s)",
             anchor, 0 if reference is None else len(reference['labels']), per_sample if anchor else 0,
             len(extra_channels), 'no' if picks is None else sum(len(p[0]) for p in picks.values()))
    return pooled_extra, reference


def shared_markers(mem_scores: pd.DataFrame, threshold: float = 2.0) -> dict[str, int]:
    """
    Channels on which every cluster differs from the reference in the same
    direction by at least *threshold* (scores from calculate_mem_scores
    against the anchor population): {channel: +1 or -1}, strongest first.

    In a run gated on T cells these are the markers all its clusters share
    against live cells (CD3+, CD19-). They describe the gated population as
    a whole, so the MEM label states them once, as a prefix, and describes
    each cluster against the other clusters for everything else.
    """
    signs: dict[str, int] = {}
    strength: dict[str, float] = {}
    for ch in mem_scores.columns:
        col = mem_scores[ch].astype(float)
        if col.empty or col.isna().any():
            continue
        if (col >= threshold).all():
            signs[ch] = 1
        elif (col <= -threshold).all():
            signs[ch] = -1
        else:
            continue
        strength[ch] = float(col.abs().mean())
    return {ch: signs[ch] for ch in sorted(signs, key=lambda c: -strength[c])}


# ---------------------------------------------------------------------------
# MEM scoring
# ---------------------------------------------------------------------------

def calculate_mem_scores(pooled: dict[str, dict[int, np.ndarray]],
                          iqr_floor: float = 0.5,
                          reference: dict | None = None) -> pd.DataFrame:
    """
    Marker Enrichment Modeling score per (cluster, channel). POP = this
    cluster's pooled values for a channel; REF = every OTHER cluster's
    pooled values for that channel (MEM's auto-reference), or, with
    *reference* (the anchor population, load_reference_and_extra_values),
    the reference events on that channel outside this cluster. A channel
    the reference lacks is left NaN. This is a
    PER-CHANNEL comparison only -- POP and REF never
    mix data from other channels; the only place channels interact at all
    is the final rescale below.

        MAG       = median(POP) - median(REF)
        IQR_Ratio = IQR(REF) / max(IQR(POP), iqr_floor)
        MEM_raw   = MAG * IQR_Ratio

    Scaled to a discrete [-10, +10] scale by dividing by the matrix-wide
    max absolute value, exactly as the original. This IS a cross-channel,
    cross-cluster coupling: a single outlier (cluster, channel) cell here
    compresses every OTHER cell's scaled score once divided through, which
    can produce widespread "Uncharacterized" MEM Labels that have nothing
    to do with the threshold setting. See the logging below, which
    identifies exactly which cell produced that max.

    Returns a (cluster x channel) DataFrame; a cell is NaN if that cluster
    had no pooled data for that channel (e.g. the channel wasn't in this
    sample's PnN list). NaN cells are dropped downstream by
    generate_mem_labels() and score_cell_types(), never treated as 0.
    """
    channels = list(pooled.keys())
    clusters = sorted({cl for by_cl in pooled.values() for cl in by_cl})
    if not clusters or not channels:
        return pd.DataFrame(index=clusters, columns=channels, dtype=float)

    mem_raw = pd.DataFrame(index=clusters, columns=channels, dtype=float)
    for ch in channels:
        by_cl = pooled[ch]
        ref_values = _reference_column(reference, ch)
        if reference is not None and ref_values is None:
            log.warning("calculate_mem_scores: channel %r is not in the reference population -- left NaN", ch)
            continue
        for cl in clusters:
            pop = by_cl.get(cl)
            if pop is None or len(pop) == 0:
                continue
            if ref_values is None:
                others = [v for other, v in by_cl.items() if other != cl and len(v)]
                ref = np.concatenate(others) if others else np.array([])
            else:
                ref = ref_values[reference['labels'] != cl]
                ref = ref[np.isfinite(ref)]
            if len(ref) == 0:
                continue
            mag = float(np.median(pop) - np.median(ref))
            iqr_pop = float(np.percentile(pop, 75) - np.percentile(pop, 25))
            iqr_ref = float(np.percentile(ref, 75) - np.percentile(ref, 25))
            iqr_pop_clipped = max(iqr_pop, iqr_floor)
            mem_raw.loc[cl, ch] = mag * (iqr_ref / iqr_pop_clipped)
            log.debug(
                "  MEM raw  cluster=%s channel=%-22s mag=% .4g iqr_pop=% .4g "
                "iqr_ref=% .4g (floor=%.2g) -> raw=% .4g",
                cl, ch, mag, iqr_pop, iqr_ref, iqr_floor, mem_raw.loc[cl, ch],
            )

    arr = mem_raw.to_numpy(dtype=float)
    if np.all(np.isnan(arr)):
        log.warning("calculate_mem_scores: no non-NaN cells -- returning unscaled (all-NaN) matrix")
        return mem_raw
    n_nan = int(np.count_nonzero(np.isnan(arr)))
    global_max_abs = float(np.nanmax(np.abs(arr)))
    flat_idx = int(np.nanargmax(np.abs(arr)))
    outlier_cl, outlier_ch = np.unravel_index(flat_idx, arr.shape)
    log.info(
        "calculate_mem_scores: %d/%d cell(s) NaN, global_max_abs=%.4g "
        "(cluster=%s channel=%s) -- EVERY score is divided by this before "
        "scaling to [-10, 10], so an unusually large value here compresses "
        "every other cell's scaled score toward zero",
        n_nan, arr.size, global_max_abs,
        mem_raw.index[outlier_cl], mem_raw.columns[outlier_ch],
    )
    if global_max_abs > 0:
        mem_scaled = (mem_raw / global_max_abs * 10).round()
    else:
        mem_scaled = mem_raw
    log.info("MEM matrix: %s", mem_scaled.shape)
    return mem_scaled


def calculate_cluster_medians(pooled: dict[str, dict[int, np.ndarray]]) -> pd.DataFrame:
    """
    Per-cluster median of the TRANSFORMED marker values in
    `pooled` -- no reference cluster, no rescale, no comparison of any
    kind between clusters. This is what score_cell_types takes as input,
    combined with thresholding for positivity over the unstained sample.

    Returns a (cluster x channel) DataFrame; NaN cells follow the same
    convention as calculate_mem_scores (no pooled data for that
    cluster/channel).
    """
    channels = list(pooled.keys())
    clusters = sorted({cl for by_cl in pooled.values() for cl in by_cl})
    if not clusters or not channels:
        return pd.DataFrame(index=clusters, columns=channels, dtype=float)

    med = pd.DataFrame(index=clusters, columns=channels, dtype=float)
    for ch in channels:
        by_cl = pooled[ch]
        for cl in clusters:
            pop = by_cl.get(cl)
            if pop is None or len(pop) == 0:
                continue
            med.loc[cl, ch] = float(np.median(pop))
    arr = med.to_numpy(dtype=float)
    if np.any(~np.isnan(arr)):
        log.info(
            "cluster-median matrix: %s, value range [%.3g, %.3g], mean %.3g "
            "-- this is the ABSOLUTE scale score_cell_types compares "
            "against min_score",
            med.shape, float(np.nanmin(arr)), float(np.nanmax(arr)), float(np.nanmean(arr)),
        )
    else:
        log.warning("cluster-median matrix: %s, ALL NaN -- no pooled data at all", med.shape)
    return med


def _otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """
    Standard 1-D Otsu threshold: the cut point that maximises between-class
    variance, splitting `values` into a "low" and "high" group. Used by
    calculate_channel_thresholds() to find the negative/positive split for
    a channel -- does NOT require true bimodality to behave sensibly; a
    unimodal distribution (e.g. a marker that's uniformly positive across
    an entire pre-gated run) still gets a cutoff at the edge of that one
    population, not a nonsensical mid-population split.

    Not used unless no unstained cell sample can be located.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    vmin, vmax = float(finite.min()), float(finite.max())
    if vmax <= vmin:
        return vmin

    hist, edges = np.histogram(finite, bins=n_bins, range=(vmin, vmax))
    hist = hist.astype(float)
    bin_centers = (edges[:-1] + edges[1:]) / 2

    weight_low = np.cumsum(hist)
    weight_high = hist.sum() - weight_low
    cum_val = np.cumsum(hist * bin_centers)
    total_val = cum_val[-1]

    mean_low = np.divide(cum_val, weight_low, out=np.zeros_like(cum_val), where=weight_low > 0)
    mean_high = np.divide(total_val - cum_val, weight_high,
                           out=np.zeros_like(cum_val), where=weight_high > 0)
    between_class_var = weight_low * weight_high * (mean_low - mean_high) ** 2

    return float(bin_centers[int(np.argmax(between_class_var))])


def _resolve_unstained_cell_sample_paths(controller) -> list[str]:
    """
    Returns the rel_path of every unstained CELL sample (manually tagged via
    the sample panel, OR name/path matching "unstained", excluding Beads) --
    same resolution logic as
    autospectral_optimization_functions.py::_resolve_unstained_cell_sample_names,
    but returns rel_path keys (what training_sample_ids and
    _load_unstained_gated_transformed below expect) rather than display
    names.
    """
    from honeychrome.controller_components.particle_type import is_bead_sample

    samples = getattr(controller.experiment, 'samples', {}) or {}
    all_samples = samples.get('all_samples', {})
    manually_unstained = set(samples.get('unstained_samples', []))

    from honeychrome.controller_components.unstained_selection import is_unstained_name

    def _is_unstained(path: str, name: str) -> bool:
        return path in manually_unstained or is_unstained_name(name, path)

    return [
        path for path, name in all_samples.items()
        if _is_unstained(path, name) and not is_bead_sample(samples, path, name)
    ]


def resolve_unstained_af_states(controller, cl_run: dict) -> dict[str, tuple | None]:
    """
    MAIN-THREAD ONLY -- call this BEFORE starting a background worker,
    exactly like the existing af_state snapshot passed into
    compute_cluster_id_suggestions, and forward the result through as
    unstained_af_states. See drc_pipeline.resolve_af_state_for_profiles's
    docstring for why: this reads controller.af_precomputed_cache and
    controller.experiment.process['af_profiles'], both of which the main
    thread can reassign while a background worker is reading them.

    Each unstained sample used by calculate_unstained_channel_thresholds
    is unmixed with, in order of preference:

      0. Its own AF profile assignment on the AutoSpectral tab's Autofluorescence page, when it
         has one (e.g. from "assign to all"), as the main window unmixes it.

    An unstained sample without an assignment needs a stand-in, so that it
    is unmixed consistently with the STAINED training samples it's meant
    to set a threshold for:

      1. An AF profile whose name matches the unstained sample's OWN
         display name exactly (experiment.process['af_profiles'] keys) --
         lets you deliberately name a profile after the unstained sample
         it represents.
      2. Otherwise, the MOST-FREQUENTLY-ASSIGNED profile combination
         across cl_run['training_sample_ids'] -- exact assigned lists
         compared as tuples, so two samples combining two profiles the
         same way count as the same combination rather than splitting
         across their individual profile names.
      3. If none of the training samples have ANY AF profile assigned,
         that unstained sample is unmixed WITHOUT per-cell AF correction,
         matching the run itself having none.

    Each state is ``(UnmixSnapshot, AFState or None)``: the sample is
    unmixed by the experiment's method (noise model, spectral variants,
    spectral corrections, as the training samples are) with that AF
    library (see drc_pipeline.apply_unmixing_af_aware).

    Returns {unstained_rel_path: af_state_or_None} for every unstained
    cell sample _resolve_unstained_cell_sample_paths finds --
    calculate_unstained_channel_thresholds looks its own rel_path up in
    this dict (via .get(), so a path this somehow omitted just resolves to
    None -- AF-unaware -- rather than raising).
    """
    unstained_paths = _resolve_unstained_cell_sample_paths(controller)
    if not unstained_paths:
        return {}

    samples = getattr(controller.experiment, 'samples', {}) or {}
    all_samples_names = samples.get('all_samples', {})
    sample_af_profiles = samples.get('sample_af_profiles', {})
    af_profiles = controller.experiment.process.get('af_profiles', {})

    most_common_combo: tuple = ()
    most_common_resolved = False

    def _resolve_most_common_combo() -> tuple:
        # sample_af_profiles is keyed the same way as all_samples
        # (experiment_dir-relative); training_sample_ids are picker-relative,
        # so each is mapped back through sample_abs_path.
        assignments = []
        for rel in cl_run.get('training_sample_ids', []):
            key = str(drc_pipeline.sample_abs_path(controller, rel).relative_to(controller.experiment_dir))
            assigned = tuple(sample_af_profiles.get(key, []))
            if assigned:
                assignments.append(assigned)
        if not assignments:
            log.info(
                "resolve_unstained_af_states: no training sample in this run "
                "has an AF profile assigned -- unstained sample(s) will be "
                "unmixed without AF correction"
            )
            return ()
        combo, count = Counter(assignments).most_common(1)[0]
        log.info(
            "resolve_unstained_af_states: most common AF assignment across "
            "%d training sample(s) is %s (%d/%d sample(s) assigned)",
            len(cl_run.get('training_sample_ids', [])), combo, count, len(assignments),
        )
        return combo

    from honeychrome.controller_components.sample_loader import resolve_af_for_profiles

    snap = drc_pipeline.snapshot_af_state(controller, unstained_paths)
    result: dict[str, tuple | None] = {}
    af_state_cache: dict[tuple, tuple | None] = {}
    for rel in unstained_paths:
        display_name = all_samples_names.get(rel)
        own = tuple(n for n in sample_af_profiles.get(rel, []) or [] if n in af_profiles)
        if own:
            profile_names = own
            log.info(
                "resolve_unstained_af_states: %s -- using its own AF profile "
                "assignment %s", rel, own,
            )
        elif display_name and display_name in af_profiles:
            profile_names: tuple = (display_name,)
            log.info(
                "resolve_unstained_af_states: %s -- AF profile matching its "
                "own name (%r) found, using it", rel, display_name,
            )
        else:
            if not most_common_resolved:
                most_common_combo = _resolve_most_common_combo()
                most_common_resolved = True
            profile_names = most_common_combo

        if profile_names not in af_state_cache:
            af = resolve_af_for_profiles(controller, list(profile_names)) if profile_names else None
            af_state_cache[profile_names] = (snap, af)
        result[rel] = af_state_cache[profile_names]

    return result


# Events read from an unstained sample for its positivity thresholds: a
# seeded subsample, ample for a 98th percentile.
UNSTAINED_MAX_EVENTS = 200_000


def _load_unstained_gated_transformed(
    controller, state, rel_path, channels: list[str], af_state=None,
    min_singlets_events: int = 500, max_events: int | None = UNSTAINED_MAX_EVENTS,
) -> tuple[np.ndarray, list[str]] | None:
    """
    Load ONE unstained sample -> TRANSFORMED values for `channels`, from a
    seeded subsample of at most *max_events* of its events (only those are
    read from the file -- see sample_loader.read_raw_subsample); None
    reads every event.

    Gated on 'Singlets', NOT state.selected_gates -- an unstained sample
    carries no staining, so it will not fall inside whatever stained gate
    the training samples use; forcing it through state.selected_gates (the
    way drc_pipeline.load_sample_transformed_values does for training
    samples) would return zero events. 'Singlets' should always exist on
    the Raw Data gating hierarchy (settings.py's base_gate_priority_order
    puts it first), so it's used whenever present AND it has at least
    min_singlets_events events; otherwise falls back to 'root' (every event
    in the file, ungated) -- a near-empty or corrupt Singlets gate would
    otherwise hand back a percentile computed from a handful of events.

    Otherwise mirrors drc_pipeline.load_unmixed_gated + transform_channels:
    same AF-aware unmixing (apply_unmixing_af_aware), same per-channel
    transform (transform_channels). Deliberately NOT cached in
    state.gated_data_cache -- that cache is keyed on state.selected_gates,
    which this intentionally bypasses, and this is only called once per
    unstained sample per Cluster ID run, not a hot path.

    af_state: the sample's unmixing state, ``(UnmixSnapshot, AFState or
    None)`` from resolve_unstained_af_states, or ``(transfer_matrix,
    af_precomputed, af_spectra)`` (see apply_unmixing_af_aware()'s
    docstring). None unmixes without per-cell AF correction.

    Returns (values, channel_names) or None on error.
    """
    try:
        # rel_path comes from all_samples (experiment_dir-relative, already
        # includes raw_samples_subdirectory) -- NOT training_sample_ids'
        # picker-relative convention, so sample_abs_path() must NOT be used
        # here (it would prepend raw_samples_subdirectory a second time).
        from types import SimpleNamespace
        from honeychrome.controller_components.sample_loader import read_raw_subsample

        abs_path = controller.experiment_dir / rel_path
        raw_settings = controller.experiment.settings['raw']
        whitelisted_pnn = raw_settings.get('whitelisted_pnn') or None
        layout = SimpleNamespace(
            pnn_raw=tuple(whitelisted_pnn or raw_settings['event_channels_pnn']),
            whitelisted=whitelisted_pnn is not None,
        )
        raw, _rows, n_file, _n_kept = read_raw_subsample(abs_path, layout, str(rel_path),
                                                          max_events)
        log.debug("_load_unstained_gated_transformed: %s -- %d of %d event(s)",
                  rel_path, len(raw), n_file)

        if af_state is None:
            af_state = (controller.transfer_matrix, None, None)
        unmixed = drc_pipeline.apply_unmixing_af_aware(controller, raw, af_state=af_state,
                                                       sample_key=str(rel_path))

        # This sample's own gates: its per-sample overrides and Time range.
        from honeychrome.controller_components.per_sample_gating_functions import SampleGating
        sample_gating = SampleGating.from_controller(controller)
        gate_names = sample_gating.gate_names()

        gated = None
        if 'Singlets' in gate_names:
            pnn = list(controller.data_for_cytometry_plots_unmixed['pnn'])
            membership = sample_gating.memberships(str(rel_path), unmixed, pnn)
            singlets = unmixed[membership['Singlets']] if 'Singlets' in membership else unmixed[:0]
            if len(singlets) >= min_singlets_events:
                gated = singlets
            else:
                log.info(
                    "_load_unstained_gated_transformed: %s -- 'Singlets' has only "
                    "%d event(s) (< %d) -- falling back to 'root'",
                    rel_path, len(singlets), min_singlets_events,
                )
        else:
            log.info(
                "_load_unstained_gated_transformed: %s -- no 'Singlets' gate found "
                "-- falling back to 'root'", rel_path,
            )

        if gated is None:
            gated = unmixed  # 'root' gate membership is all-True by construction

        return drc_pipeline.transform_channels(controller, state, gated, channels)
    except Exception as exc:
        log.exception("_load_unstained_gated_transformed: could not load %s: %s", rel_path, exc)
        return None


def calculate_unstained_channel_thresholds(
    controller, state, channels: list[str], unstained_af_states: dict | None = None,
    percentile: float = 98.0, safety_factor: float = 1.2,
    min_singlets_events: int = 500,
) -> dict[str, float]:
    """
    Per-channel positivity threshold derived from the experiment's own
    unstained CELL sample(s), gated on 'Singlets' (or 'root' -- see
    _load_unstained_gated_transformed) and TRANSFORMED the same way as the
    clustering channels themselves.

    Threshold = safety_factor * the `percentile`-th percentile of the
    unstained sample's transformed values for that channel (default: 2x
    the 99th percentile). This is deliberately NOT the Otsu cut
    (_otsu_threshold / calculate_channel_thresholds) -- Otsu assumes SOME
    negative population is present to split against, which breaks down
    for a marker that's uniformly positive across the whole run (e.g. CD45)
    or has been gated to be uniformly positive (e.g. CD3 in pre-gated T
    cells): Otsu then finds a nonsensical mid-population split instead of
    "positive," and the marker is lost to Cluster ID scoring. An unstained
    sample has no such marker on it at all, so its own background spread
    gives a channel threshold that works regardless of what the STAINED
    training samples look like.

    unstained_af_states: {rel_path: af_state_or_None}, as returned by
    resolve_unstained_af_states -- each unstained sample is unmixed with
    its own AF assignment, or a STAND-IN AF state when it has none, never
    the training samples' own af_state snapshot (see
    resolve_unstained_af_states for how the state is chosen). A rel_path
    missing from this dict (or a None value) is unmixed WITHOUT per-cell
    AF correction.

    If more than one unstained cell sample is found, the per-channel
    threshold is the MEDIAN across samples (each sample's own
    percentile*safety_factor computed independently first) -- one
    atypical unstained run doesn't skew the threshold for every channel.

    Returns {channel: threshold} covering ONLY channels present in at
    least one loadable unstained sample -- callers must treat a channel
    missing from this dict as "no unstained-derived threshold available"
    and fall back to Otsu (see calculate_channel_thresholds), not assume
    0.0 here. Returns {} if no unstained cell sample is found/loadable at
    all.
    """
    unstained_paths = _resolve_unstained_cell_sample_paths(controller)
    if not unstained_paths:
        log.info("calculate_unstained_channel_thresholds: no unstained cell sample found")
        return {}

    per_sample: list[dict[str, float]] = []
    for rel in unstained_paths:
        af_state = (unstained_af_states or {}).get(rel)
        mv = _load_unstained_gated_transformed(
            controller, state, rel, channels, af_state=af_state,
            min_singlets_events=min_singlets_events,
        )
        if mv is None:
            log.warning("calculate_unstained_channel_thresholds: %s -- could not load, skipped", rel)
            continue
        values, names = mv
        if values.shape[0] == 0:
            log.warning("calculate_unstained_channel_thresholds: %s -- no events, skipped", rel)
            continue
        per_sample.append({
            ch: float(safety_factor * np.percentile(values[:, names.index(ch)], percentile))
            for ch in channels if ch in names
        })

    if not per_sample:
        log.warning(
            "calculate_unstained_channel_thresholds: found %d unstained sample(s) "
            "but none could be loaded", len(unstained_paths),
        )
        return {}

    thresholds = {
        ch: float(np.median([d[ch] for d in per_sample if ch in d]))
        for ch in channels if any(ch in d for d in per_sample)
    }
    log.info(
        "calculate_unstained_channel_thresholds: %d unstained sample(s) -> %s",
        len(per_sample), {k: round(v, 3) for k, v in thresholds.items()},
    )
    return thresholds


def calculate_channel_thresholds(controller, state, pooled: dict[str, dict[int, np.ndarray]],
                                  channels: list[str], unstained_af_states: dict | None = None,
                                  unstained_thresholds: dict | None = None,
                                  reference: dict | None = None) -> dict[str, float]:
    """
    Per-channel positivity threshold, PREFERRING the unstained-sample-derived
    threshold (calculate_unstained_channel_thresholds) and falling back to
    the Otsu cut (_otsu_threshold) per-channel wherever the former has
    nothing for that channel -- either because no unstained cell sample
    exists in the experiment at all, or because that particular channel
    wasn't present in any loadable unstained sample.

    The Otsu path (computed from EVERY pooled event across EVERY cluster
    combined -- a property of the channel's overall distribution in THIS
    run, not of any one cluster relative to another) is unchanged from
    before; it's still needed as the fallback since it doesn't require an
    unstained sample to produce a usable cut -- see _otsu_threshold's
    docstring.

    unstained_af_states: forwarded to calculate_unstained_channel_thresholds
    -- see its docstring and resolve_unstained_af_states.

    unstained_thresholds: calculate_unstained_channel_thresholds's result
    when the caller already has it; None computes it here.

    reference: the anchor population (load_reference_and_extra_values).
    When it holds a channel, that channel's Otsu cut is made on the
    reference events instead of the clustered ones: the reference contains
    cells negative for a marker every clustered cell carries, so the cut
    falls between negative and positive rather than inside the positives.

    Returns {channel: threshold}. A channel with no unstained-derived value
    AND no pooled data anywhere gets threshold 0.0 (_otsu_threshold's own
    empty-input fallback).
    """
    if unstained_thresholds is None:
        unstained_thresholds = calculate_unstained_channel_thresholds(
            controller, state, channels, unstained_af_states=unstained_af_states,
        )

    thresholds: dict[str, float] = dict(unstained_thresholds)
    otsu_channels = [ch for ch in channels if ch not in unstained_thresholds]
    on_reference = []
    for ch in otsu_channels:
        all_vals = _reference_column(reference, ch)
        if all_vals is not None:
            all_vals = all_vals[np.isfinite(all_vals)]
        if all_vals is not None and all_vals.size:
            on_reference.append(ch)
        else:
            by_cl = pooled.get(ch, {})
            all_vals = np.concatenate([v for v in by_cl.values() if len(v)]) if by_cl else np.array([])
        thresholds[ch] = _otsu_threshold(all_vals) if all_vals.size else 0.0
    if on_reference:
        log.info("calculate_channel_thresholds: Otsu cut on the reference population for %s", on_reference)

    if otsu_channels:
        log.info(
            "calculate_channel_thresholds: Otsu fallback for channel(s) without an "
            "unstained-derived threshold: %s", otsu_channels,
        )
    log.info("calculate_channel_thresholds: %s", {k: round(v, 3) for k, v in thresholds.items()})
    return thresholds


def generate_mem_labels(mem_scores: pd.DataFrame, display_labels: dict[str, str],
                         threshold: float = 2.0) -> dict[int, str]:
    """
    Human-readable label per cluster from a MEM score matrix, e.g.
    'CD4+6 CD8-5'.
    Markers with |score| < threshold are dropped as noise; a cluster with
    nothing above threshold gets 'Uncharacterized' (never blank, so it's
    still a meaningful one-click MEM Label adoption target).

    display_labels: channel -> display name (antigen if assigned, else the
    channel name itself) -- see _channel_to_antigen_map().
    """
    labels: dict[int, str] = {}
    for cl in mem_scores.index:
        row = mem_scores.loc[cl].astype(float).dropna()
        if row.empty:
            log.info("generate_mem_labels: cluster %s -- no non-NaN MEM scores at all -- Uncharacterized", cl)
            labels[int(cl)] = 'Uncharacterized'
            continue
        max_abs = float(row.abs().max())
        significant = row[row.abs() >= threshold].sort_values(
            key=lambda s: s.abs(), ascending=False
        )
        if significant.empty:
            log.info(
                "generate_mem_labels: cluster %s -- max |MEM score| = %.2g across "
                "%d channel(s), below threshold %.2g -- Uncharacterized",
                cl, max_abs, len(row), threshold,
            )
        parts = []
        for ch, score in significant.items():
            name = display_labels.get(ch, ch)
            sign = '+' if score > 0 else ''
            parts.append(f"{name}{sign}{int(score)}")
        labels[int(cl)] = ' '.join(parts) if parts else 'Uncharacterized'
    return labels


# ---------------------------------------------------------------------------
# Channel <-> canonical marker name bridging
# ---------------------------------------------------------------------------

def _channel_to_antigen_map(controller) -> dict[str, str]:
    """
    channel -> raw antigen text from the spectral model, mirroring
    dr_clustering_tab._antigen_dash_labels's own lookup but returning the
    PLAIN antigen (not the 'Antigen - Channel' display string), since this
    is fed into marker-name canonicalisation, not shown directly.
    """
    try:
        unmixed_pnn = controller.experiment.settings.get('unmixed', {}).get(
            'event_channels_pnn') or []
        spectral_model = controller.experiment.process.get('spectral_model') or []
    except (AttributeError, KeyError):
        return {}
    label_to_antigen = {c.get('label'): (c.get('antigen') or '') for c in spectral_model}
    return {ch: label_to_antigen.get(ch, '') for ch in unmixed_pnn}


def channels_missing_antigen(controller, channels: list[str]) -> list[str]:
    """
    Hard pre-condition check for the tab: which of `channels` have NO
    Antigen assigned in the Spectral Process tab's spectral model.

    Cluster ID's MEM Label is built from `_channel_to_antigen_map`'s raw
    antigen text, falling back to the channel's fluorophore Label only when
    antigen is blank (see the fallback in `compute_cluster_id_suggestions`'s
    `display_labels`). Left unchecked, that fallback silently produces MEM
    Label output that mixes marker names (e.g. "CD4") and fluorophore names
    (e.g. "BUV395") in the same run, which reads as one consistent kind of
    label but isn't. Rather than let that fallback fire, the tab calls this
    FIRST and refuses to proceed if anything comes
    back non-empty, forcing every checked channel to have an Antigen typed
    in before Cluster ID will run at all.

    Deliberately does NOT check the WHOLE spectral model, only the channels
    actually feeding this computation (the checked-channel set already
    reused from Panel 1) -- an unrelated dye you haven't checked and aren't
    using for Cluster ID shouldn't block the feature.
    """
    antigen_map = _channel_to_antigen_map(controller)
    return [ch for ch in channels if not (antigen_map.get(ch) or '').strip()]


def build_channel_marker_map(controller, channels: list[str]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """
    channel -> canonical marker name, RE-canonicalised via label_matching at
    score time (not just a read of the stored antigen text) since antigen
    labels can be freely retyped after import and may no longer match
    marker_database.csv's canonical spelling exactly.

    We NEVER overwrite what the user typed into Antigen -- this canonical
    name is used ONLY to look the marker up in cell_type_database.csv
    (score_cell_types), never written back to the spectral model and never
    shown as the MEM Label (that stays the raw antigen text, unchanged).

    Returns (channel_marker_map, unmatched):
      channel_marker_map -- channel -> canonical marker if matched, else
                            the raw antigen text unchanged (so every
                            channel still gets *some* label to carry
                            around, even though an unmatched one won't
                            actually be referenced by any
                            cell_type_database.csv row).
      unmatched          -- [(channel, antigen_text), ...] for every
                            channel whose antigen text did NOT match
                            anything in marker_database.csv. The tab
                            surfaces this as a warning rather than
                            letting it fail silently -- no
                            cell_type_database.csv row names these
                            markers, so score_cell_types() never uses
                            them.

    Callers are expected to have already run channels_missing_antigen() and
    refused to proceed if it returned anything -- this function assumes
    every channel here HAS some antigen text (it doesn't re-check for
    blank antigen itself).
    """
    try:
        from honeychrome.controller_components.label_matching import match_marker, get_marker_db
    except ImportError:
        log.warning("label_matching unavailable -- cell-type scoring will use raw antigen text only")
        antigen_map = _channel_to_antigen_map(controller)
        result = {ch: (antigen_map.get(ch) or ch) for ch in channels}
        return result, []

    antigen_map = _channel_to_antigen_map(controller)
    marker_db = get_marker_db()
    result = {}
    unmatched: list[tuple[str, str]] = []
    for ch in channels:
        antigen = antigen_map.get(ch) or ch
        canonical = match_marker(antigen, marker_db)
        result[ch] = canonical or antigen
        if not canonical:
            unmatched.append((ch, antigen))
    log.info(
        "build_channel_marker_map: %d/%d channel(s) matched a canonical "
        "marker; unmatched (raw antigen text, won't match any "
        "cell_type_database.csv row): %s",
        len(channels) - len(unmatched), len(channels),
        [antigen for _ch, antigen in unmatched],
    )
    return result, unmatched


# ---------------------------------------------------------------------------
# Cell-type database (bundled CSV -- see drc_cell_type_database.csv)
# ---------------------------------------------------------------------------

_cell_type_db_cache: list[dict] | None = None


def load_cell_type_database(path: Path | str | None = None) -> list[dict]:
    """
    Bundled cell-type marker-signature database, same convention as
    honeychrome's fluorophore_database.csv / marker_database.csv. Each row
    is a cell type plus semicolon-separated CANONICAL marker names (must
    match marker_database.csv's 'marker' column -- canonicalisation happens
    on the CHANNEL side in build_channel_marker_map(), not here).

    Ships with a starter set of common human/mouse immune populations --
    extend by editing the CSV, no code change needed to add a cell type.
    Cached at module level after first load (explicit path bypasses cache).
    """
    global _cell_type_db_cache
    if path is None and _cell_type_db_cache is not None:
        return _cell_type_db_cache

    if path is None:
        path = Path(__file__).parent / 'drc_cell_type_database.csv'
    path = Path(path)
    if not path.exists():
        log.warning("cell-type database not found at %s -- cell-type scoring will return no matches", path)
        return []

    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            pos = [m.strip() for m in (r.get('positive_markers') or '').split(';') if m.strip()]
            neg = [m.strip() for m in (r.get('negative_markers') or '').split(';') if m.strip()]
            if not pos and not neg:
                continue
            rows.append({
                'cell_type': (r.get('cell_type') or '').strip(),
                'species': (r.get('species') or '').strip(),
                'positive': pos,
                'negative': neg,
                'tissue': tissue_of_notes(r.get('notes')),
                'gate_parent': (r.get('gate_parent') or '').strip(),
            })
    log.info("loaded cell-type database: %d entries from %s", len(rows), path)
    if path == Path(__file__).parent / 'drc_cell_type_database.csv':
        _cell_type_db_cache = rows
    return rows


def filter_cell_type_db_by_species(cell_type_db: list[dict],
                                    species: str | None) -> list[dict]:
    """
    Restrict cell_type_db to entries whose species field includes
    `species`. Rows store species as a ';'-joined list (e.g. 'human;mouse'
    for the handful of entries -- Astrocyte, LSEC, Oligodendrocyte -- whose
    canonicalised marker set happens to be identical across species; see
    drc_cell_type_database.csv), so a mouse-panel run still sees those.

    species=None (or '') returns cell_type_db unchanged -- callers that
    score against every species aren't forced to pass anything.
    """
    if not species:
        log.info("filter_cell_type_db_by_species: no species set -- scoring against all %d entries", len(cell_type_db))
        return cell_type_db
    species = species.strip().lower()
    filtered = [e for e in cell_type_db if species in (e['species'] or '').lower().split(';')]
    log.info(
        "filter_cell_type_db_by_species: %d/%d entries kept for species=%r",
        len(filtered), len(cell_type_db), species,
    )
    return filtered


def filter_cell_type_db_by_tissue(cell_type_db: list[dict], tissue: str | None) -> list[dict]:
    """
    Leave out the entries that live in another tissue than *tissue*
    ('Brain', 'Liver', and so on; 'Blood' leaves out every tissue-resident
    cell). Entries without a tissue of their own stay. None or '' returns
    cell_type_db unchanged.
    """
    if not tissue:
        return cell_type_db
    filtered = [e for e in cell_type_db if offered_in(e.get('tissue') or '', tissue)]
    log.info("filter_cell_type_db_by_tissue: %d/%d entries kept for tissue=%r",
             len(filtered), len(cell_type_db), tissue)
    return filtered


def database_tissues() -> list[str]:
    """Tissues that some entries of the bundled database live in."""
    return sorted({e['tissue'] for e in load_cell_type_database()} - {'', ANY_TISSUE})


# ---------------------------------------------------------------------------
# Cell-type scoring
# ---------------------------------------------------------------------------

def _marker_value_matrix(scores: pd.DataFrame,
                         channel_marker_map: dict[str, str]) -> dict[str, np.ndarray]:
    """
    Per-marker cluster values: marker -> array over scores.index.

    A marker mapped from more than one channel uses the first of those
    channels in column order.
    """
    values = scores.to_numpy(dtype=float)
    out: dict[str, np.ndarray] = {}
    for col, channel in enumerate(scores.columns):
        marker = channel_marker_map.get(channel)
        if marker and marker not in out:
            out[marker] = values[:, col]
    return out


def _signature_term(markers: list[str], marker_values: dict[str, np.ndarray],
                    n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Sum of the markers' finite values divided by the square root of how
    many are finite, per cluster. Returns (term, n_finite); a cluster with
    no finite value for any of the markers gets term 0.

    Sums are exactly rounded (math.fsum), so two cell types whose present
    markers read the same values tie exactly whatever order they are
    listed in.
    """
    term = np.zeros(n_clusters)
    n = np.zeros(n_clusters, dtype=int)
    present = [marker_values[m] for m in dict.fromkeys(markers) if m in marker_values]
    if not present:
        return term, n
    block = np.column_stack(present)
    for i, row in enumerate(block):
        finite = row[np.isfinite(row)]
        if finite.size:
            n[i] = finite.size
            term[i] = math.fsum(finite) / math.sqrt(finite.size)
    return term, n


def score_cell_types(scores: pd.DataFrame, channel_marker_map: dict[str, str],
                      cell_type_db: list[dict],
                      min_score: float = 0.3,
                      pos_evidence_floor: float = 0.0) -> pd.DataFrame:
    """
    Suggest a cell type for each cluster from a marker-signature database.

    The score is the one published for ScType (Ianevski, Giri and
    Aittokallio 2022, Nat Commun 13:1246). For a cluster and a cell type
    with positive markers P and negative markers N present in the panel:

        score = sum(v_p for p in P) / sqrt(|P|)  -  sum(v_q for q in N) / sqrt(|N|)

    where v is the cluster's value for that marker. A side with no markers
    present contributes 0.

    scores: (cluster x channel) DataFrame of each cluster's median
        transformed value minus that channel's positivity threshold
        (calculate_cluster_medians minus calculate_channel_thresholds, done
        by compute_cluster_id_suggestions). Positive reads "on", negative
        reads "off", independently of the other clusters. NaN means no
        data for that cluster and channel; that marker is left out of
        the cluster's sums and counts.
    channel_marker_map: channel -> canonical marker name
        (build_channel_marker_map). Channels without an entry are ignored.
        A marker on several channels uses the first of them.
    cell_type_db: entries with 'cell_type', 'positive' and 'negative'
        (load_cell_type_database). Order matters: see ties below.
    min_score: a cluster whose best score is below this gets no
        suggestion.
    pos_evidence_floor: see the absence reward guard below.

    Rules:
      - Only the panel's markers have a say; a definition's markers that
        are not stained are left out of its sums and counts. A cell type
        with none of its markers in the panel is not scored. A marker
        listed twice for the same side counts once.
      - Cell types whose signs on the panel are identical cannot be told
        apart (cell_type_panel.panel_groups): they are scored once, as a
        group, and a winning group is suggested under its label, its
        single member's name or "signs: A / B / C". 'separated_by' names
        the unstained markers on which the group's members differ.
      - Absence reward guard. The negative-marker term, -sum/sqrt(|N|), is
        split into a reward (its positive part: negative markers read
        off, as expected) and a penalty (its negative part: negative
        markers read on). The penalty always counts. The reward only
        counts when at least one positive marker has a value in this
        cluster and the positive term exceeds pos_evidence_floor, so a
        cluster that reads low on every channel (debris, dead cells)
        cannot win on absent markers alone.
      - Ties between groups: an exactly equal score keeps the group whose
        first member is listed first in cell_type_db.
        drc_cell_type_database.csv lists parent populations before their
        children, so a tie resolves to the less specific type.
      - low_confidence is True when the winning cell type has no positive
        evidence in this cluster (no positive marker present, or a
        positive term not above pos_evidence_floor), so the guard
        withheld its absence reward. Such a score is at most
        max(pos_evidence_floor, 0), so with the defaults (floor 0,
        min_score 0.3) a low-confidence suggestion never survives.

    Returns a DataFrame indexed like `scores` with columns
    'suggested_type' (str), 'score' (float, rounded to 2 decimals),
    'low_confidence' (bool) and 'separated_by' (str, comma-separated
    markers). Selection and the min_score test use the unrounded score. A
    cluster with no scoreable cell type, or whose best score is below
    min_score, gets suggested_type '', score NaN, low_confidence False and
    separated_by ''.
    """
    columns = ['suggested_type', 'score', 'low_confidence', 'separated_by']
    n_clusters = len(scores.index)
    marker_values = _marker_value_matrix(scores, channel_marker_map)
    grouped = cell_type_panel.panel_groups(
        [(e.get('cell_type', ''), e.get('positive', []), e.get('negative', [])) for e in cell_type_db],
        marker_values.keys())

    best_score = np.full(n_clusters, -np.inf)
    best_entry = np.full(n_clusters, -1, dtype=int)
    best_low = np.zeros(n_clusters, dtype=bool)
    n_scoreable_types = sum(len(g.names) for g in grouped.groups)

    for k, group in enumerate(grouped.groups):
        pos_term, n_pos = _signature_term(list(group.positive), marker_values, n_clusters)
        neg_term, _n_neg = _signature_term(list(group.negative), marker_values, n_clusters)

        absence = -neg_term
        reward = np.maximum(absence, 0.0)
        penalty = np.minimum(absence, 0.0)
        reward_counts = (n_pos > 0) & (pos_term > pos_evidence_floor)
        total = pos_term + penalty + np.where(reward_counts, reward, 0.0)

        better = total > best_score
        best_score[better] = total[better]
        best_entry[better] = k
        best_low[better] = ~reward_counts[better]

    suggested: list[str] = []
    score_out: list[float] = []
    low_out: list[bool] = []
    separated: list[str] = []
    for i in range(n_clusters):
        k = best_entry[i]
        if k < 0 or best_score[i] < min_score:
            suggested.append('')
            score_out.append(np.nan)
            low_out.append(False)
            separated.append('')
        else:
            suggested.append(grouped.groups[k].label)
            score_out.append(round(float(best_score[i]), 2))
            low_out.append(bool(best_low[i]))
            separated.append(', '.join(grouped.groups[k].separated_by))

    index = pd.Index(scores.index, name='cluster')
    result = pd.DataFrame(
        {
            'suggested_type': pd.Series(suggested, index=index, dtype=object),
            'score': pd.Series(score_out, index=index, dtype=float),
            'low_confidence': pd.Series(low_out, index=index, dtype=bool),
            'separated_by': pd.Series(separated, index=index, dtype=object),
        },
        columns=columns,
    )
    n_suggested = sum(1 for s in suggested if s)
    log.info(
        "score_cell_types: %d cluster(s), %d/%d cell type(s) scoreable in this "
        "panel in %d group(s) the panel can tell apart, %d suggestion(s) at "
        "min_score=%.3g (%d low confidence)",
        n_clusters, n_scoreable_types, len(cell_type_db), len(grouped.groups), n_suggested,
        min_score, sum(low_out),
    )
    return result


# ---------------------------------------------------------------------------
# Single entry point for the tab
# ---------------------------------------------------------------------------

def total_progress_steps(cl_run: dict) -> int:
    """
    Total progress_callback ticks compute_cluster_id_suggestions will
    emit for this run: one per training sample loaded (pooling), one per
    training sample read for the added channels and the reference
    population, plus one per remaining pipeline stage (MEM scores, cluster
    medians, channel thresholds, MEM labels + marker mapping, cell-type
    scoring -- 5 stages). Call this BEFORE compute_cluster_id_suggestions to
    size a progress bar's range, so the range and the actual callback
    count can't drift apart if a stage is ever added or removed below.
    """
    n_samples = len(cl_run.get('training_sample_ids', [])) or 1
    return 2 * n_samples + 5


def compute_cluster_id_suggestions(controller, state, cl_run: dict, channels: list[str],
                                    mem_threshold: float = 2.0, iqr_floor: float = 0.5,
                                    min_score: float = 0.3,
                                    pos_evidence_floor: float = 0.0,
                                    cell_type_db_path: Path | str | None = None,
                                    species: str | None = None,
                                    tissue: str | None = None,
                                    progress_callback=None,
                                    af_state=None,
                                    unstained_af_states: dict | None = None,
                                    max_events_per_cluster: int | None = 1000,
                                    downsample_seed: int = 42,
                                    live_mode: str = drc_run_align.JOIN_NONE,
                                    anchor: str | None = None,
                                    mem_reference: str = MEM_REFERENCE_CLUSTERS,
                                    scoring: str = DEFAULT_SCORING):
    """
    One-call pipeline for the Cluster Annotation tab's controls.

    channels: the run's clustering channels (cl_run['channels']). Every
    other channel with an Antigen, viability dyes excepted, is scored too
    (scoring_channels), so MEM Label and Suggested Type also see markers
    the cells were gated on but not clustered on.

    Does NOT itself check for missing Antigen -- the tab calls
    channels_missing_antigen() on the clustering channels BEFORE this and
    refuses to proceed if anything comes back; the added channels have an
    Antigen by construction (marker MATCHING against marker_database.csv is
    a separate, non-blocking concern -- see unmatched_markers below).

    progress_callback: optional callable(n_done: int), ticking
    total_progress_steps(cl_run) times: once per training sample pooled,
    once per training sample read for the added channels and the
    reference population, then once per stage.

    species: 'human', 'mouse', or None. Restricts cell-type scoring to
    drc_cell_type_database.csv entries defined for that species (see
    filter_cell_type_db_by_species) -- has NO effect on MEM Label, which
    is purely descriptive of the data and species-agnostic. None scores
    against the whole database, human and mouse entries both.

    tissue: tissue of the samples, or None. Leaves out the cell types that
    live only in another tissue (see filter_cell_type_db_by_tissue).

    min_score, pos_evidence_floor: forwarded to score_cell_types -- see
    its docstring.

    scoring: SCORING_DEFINITIONS scores cell types with score_cell_types,
    SCORING_EXPRESSION with
    drc_expected_expression.score_expected_expression, which returns the
    same columns and does not use min_score or pos_evidence_floor.

    af_state: unmixing snapshot (drc_pipeline.snapshot_af_state) taken on
    the main thread. Pass it when calling from a background worker thread.

    unstained_af_states: {rel_path: af_state_or_None}, as returned by
    resolve_unstained_af_states -- forwarded to
    calculate_unstained_channel_thresholds. NOT the same thing as af_state
    above: the unstained sample used to derive positivity thresholds has
    no AF profile of its own, so it needs its OWN resolved stand-in, never
    the training samples' af_state. Must be resolved on the MAIN THREAD
    before this function is called from a background worker -- see
    resolve_unstained_af_states's docstring.

    max_events_per_cluster, downsample_seed: forwarded straight through
    to pool_cluster_marker_values -- see its docstring.

    anchor: the reference population, a gate name or 'root', resolved on
    the main thread (resolve_run_anchor); None reads no reference. It is
    read when MEM is scored against it, or when a channel has no
    unstained-derived threshold (that channel's Otsu cut is then made on
    the reference events; see calculate_channel_thresholds).

    mem_reference: MEM is always scored against the run's other clusters.
    With MEM_REFERENCE_ANCHOR it is also scored against the anchor
    population, and the markers every cluster shares against it
    (shared_markers) become a prefix to every MEM label and are left out of
    the per-cluster part. Without a reference there is no prefix.

    Returns (mem_labels, mem_scores, cell_type_df, unmatched_markers, details):
      mem_labels        -- dict[cluster_id -> str], ready to display/adopt
      mem_scores        -- (cluster x channel) DataFrame, in case a future
                           caller wants the raw matrix (e.g. a heatmap)
      cell_type_df      -- DataFrame indexed by cluster, columns
                           ['suggested_type', 'score', 'low_confidence',
                           'separated_by'] -- see score_cell_types for
                           cell types the panel cannot tell apart (one
                           group suggestion), how ties between groups are
                           resolved and what low_confidence means
      unmatched_markers -- [(channel, antigen_text), ...] from
                           build_channel_marker_map -- Antigen entries that
                           didn't match marker_database.csv and so will
                           NOT contribute to cell-type scoring. The tab
                           surfaces this as a warning after computing
                           rather than failing or silently dropping them.
      details           -- {'channels': every channel scored,
                           'extra_channels': those beyond the run's own,
                           'anchor': the reference population read, or
                           None, 'mem_reference': MEM_REFERENCE_ANCHOR when
                           the shared-marker prefix was computed,
                           'n_reference_events': events in the pooled
                           reference, 'shared_markers': the prefix terms,
                           e.g. ['CD3+', 'CD19-'], 'scoring': the scoring
                           used}
    """
    log_stage(log, "CLUSTER ID SUGGESTIONS")
    n_samples = len(cl_run.get('training_sample_ids', [])) or 1
    run_channels = list(channels)
    channels, extra = scoring_channels(controller, run_channels)
    log.info("compute_cluster_id_suggestions: %d clustering channel(s) plus %d other stained "
             "channel(s) %s", len(run_channels), len(extra), extra)

    pooled = pool_cluster_marker_values(
        controller, state, cl_run, run_channels,
        progress_callback=progress_callback,
        af_state=af_state,
        max_events_per_cluster=max_events_per_cluster,
        seed=downsample_seed,
        live_mode=live_mode,
    )
    unstained_thresholds = calculate_unstained_channel_thresholds(
        controller, state, channels, unstained_af_states=unstained_af_states,
    )
    wants_reference = anchor is not None and (
        mem_reference == MEM_REFERENCE_ANCHOR or any(ch not in unstained_thresholds for ch in channels))

    def sample_progress(n_done):
        if progress_callback is not None:
            progress_callback(n_samples + n_done)

    pooled_extra, reference = load_reference_and_extra_values(
        controller, state, cl_run, anchor if wants_reference else None, channels, extra,
        af_state=af_state, progress_callback=sample_progress,
        max_events_per_cluster=max_events_per_cluster, seed=downsample_seed,
    )
    if pooled_extra is not None:
        pooled.update(pooled_extra)
    elif extra:
        # No stored events to read the added channels from: every gated
        # event of each sample is read instead.
        pooled.update(pool_cluster_marker_values(
            controller, state, cl_run, extra, af_state=af_state,
            max_events_per_cluster=max_events_per_cluster, seed=downsample_seed,
            live_mode=live_mode,
        ))
    pooled = {ch: pooled.get(ch, {}) for ch in channels}
    if progress_callback is not None:
        progress_callback(2 * n_samples)

    mem_against_anchor = mem_reference == MEM_REFERENCE_ANCHOR and reference is not None
    mem_scores = calculate_mem_scores(pooled, iqr_floor=iqr_floor)
    shared = {}
    if mem_against_anchor:
        shared = shared_markers(calculate_mem_scores(pooled, iqr_floor=iqr_floor, reference=reference),
                                threshold=mem_threshold)
    if progress_callback is not None:
        progress_callback(2 * n_samples + 1)

    cluster_medians = calculate_cluster_medians(pooled)
    if progress_callback is not None:
        progress_callback(2 * n_samples + 2)

    channel_thresholds = calculate_channel_thresholds(
        controller, state, pooled, channels,
        unstained_thresholds=unstained_thresholds, reference=reference,
    )
    thresholded = cluster_medians.subtract(pd.Series(channel_thresholds), axis=1)
    if progress_callback is not None:
        progress_callback(2 * n_samples + 3)

    antigen_map = _channel_to_antigen_map(controller)
    display_labels = {ch: (antigen_map.get(ch) or ch) for ch in channels}
    mem_labels = generate_mem_labels(mem_scores.drop(columns=list(shared)), display_labels,
                                     threshold=mem_threshold)
    shared_terms = [f"{display_labels.get(ch, ch)}{'+' if sign > 0 else '-'}" for ch, sign in shared.items()]
    if shared_terms:
        prefix = ' '.join(shared_terms)
        mem_labels = {cl: f'{prefix}: {label}' for cl, label in mem_labels.items()}
    n_uncharacterized = sum(1 for v in mem_labels.values() if v == 'Uncharacterized')
    log.info(
        "compute_cluster_id_suggestions: %d/%d cluster(s) Uncharacterized (threshold=%.2g)",
        n_uncharacterized, len(mem_labels), mem_threshold,
    )
    channel_marker_map, unmatched_markers = build_channel_marker_map(controller, channels)
    cell_type_db = load_cell_type_database(cell_type_db_path)
    cell_type_db = filter_cell_type_db_by_species(cell_type_db, species)
    cell_type_db = filter_cell_type_db_by_tissue(cell_type_db, tissue)
    if progress_callback is not None:
        progress_callback(2 * n_samples + 4)

    if scoring == SCORING_EXPRESSION:
        otsu_thresholds = calculate_channel_thresholds(
            controller, state, pooled, channels, unstained_thresholds={}, reference=reference)
        fractions = drc_expected_expression.cluster_positive_fractions(
            pooled, drc_expected_expression.positivity_thresholds(pooled, unstained_thresholds, otsu_thresholds))
        cell_type_df = drc_expected_expression.score_expected_expression(
            fractions, channel_marker_map, cell_type_db, species)
    else:
        cell_type_df = score_cell_types(thresholded, channel_marker_map, cell_type_db,
                                         min_score=min_score,
                                         pos_evidence_floor=pos_evidence_floor)
    if progress_callback is not None:
        progress_callback(2 * n_samples + 5)

    details = {
        'channels': list(channels),
        'extra_channels': list(extra),
        'anchor': anchor if reference is not None else None,
        'mem_reference': MEM_REFERENCE_ANCHOR if mem_against_anchor else MEM_REFERENCE_CLUSTERS,
        'n_reference_events': 0 if reference is None else int(len(reference['labels'])),
        'shared_markers': shared_terms,
        'scoring': scoring,
    }
    return mem_labels, mem_scores, cell_type_df, unmatched_markers, details
