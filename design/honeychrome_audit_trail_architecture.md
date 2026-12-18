# Honeychrome audit trail: technical design (Tier 1)

- Date: 3 December 2026
- Requirements: Oliver, *Honeychrome for CRO and pharma workflows: audit trail and compliance plan* (2 December 2026)
- Code baseline: Cytkit `dev` at `4691a1b`; all line numbers refer to it
- Scope: Tier 1 (an audit trail for every user). Tier 2 (authentication, reason for change, signatures, locking) gets reserved fields and interfaces, nothing more
- Status: prototype. PR 1 and PR 2 (section 13) are implemented on `feature/audit-trail`; the rest is a plan. The requirements are to be confirmed with a regulated customer before this goes further

## 0. In one sentence

**A self-contained `audit` module, attached to the existing code at three choke points plus a one-line decorator on about a dozen methods; no business logic changes.**

```mermaid
flowchart LR
    subgraph existing["Existing code (hooks and decorators only)"]
        S1["ExperimentModel.save<br/>(every .kit write)"]
        S2["ExperimentStateStore.sync<br/>(every plugin state write)"]
        S3["JobGate<br/>(every long-running job)"]
        S4["~12 methods<br/>@audited(...)"]
    end
    subgraph audit["New: controller_components/audit.py"]
        SV["AuditService<br/>(one per open experiment,<br/>one writer thread)"]
        PJ["project_kit<br/>.kit → comparable view"]
        DS["diff + describe<br/>differences → named entries"]
        LG["AuditLog<br/>JSONL + hash chain + blobs<br/>+ last snapshot per document"]
    end
    PV["provenance.py<br/>user, machine, versions, file hashes"]
    VW["view_components/audit_viewer.py<br/>view, verify, export"]
    S1 --> SV
    S2 --> SV
    S3 --> SV
    S4 --> SV
    SV --> PJ --> DS --> LG
    PV --> SV
    LG --> VW
```

## 1. Goals and non-goals

**Goals**

1. Cover every Tier 1 scenario in the requirements: 2 automatic sources, 12 semantic events and 3 special entries, plus sample renaming, which this design adds (section 6).
2. **Minimal intrusion**: about 70 changed lines in existing files (42 so far, section 10); everything else lives in new modules.
3. **Saving stays as reliable as it is**: no audit error may make a save fail or slow it down.
4. Entries carry `reason` and `signature` fields from version 1, so Tier 2 does not change the format.

**Non-goals (Tiers 2 and 3)**: authentication, roles, the reason-for-change dialog, e-signatures, record locking, server storage.

## 2. Principles

| Principle | Meaning |
|---|---|
| **Record outcomes, not gestures** | Gate edits enter through about ten bus signals; instrumenting each would miss some. Instead, compare the previous and the new version at the single point where data is written to disk; no change escapes |
| **Add intent explicitly** | Actions that leave no trace in the `.kit` (open, export, deleting a file, running unmixing) are declared with a decorator on a few methods |
| **Audit never affects the work** | Every hook is wrapped in `try/except`; entries are written only after the operation succeeds; an error while recording produces an `audit.gap` entry |
| **One writer** | Entries from any thread go into a queue that one background thread writes in order, so the hash chain stays consistent |
| **Core without Qt** | `AuditLog`, `AuditService`, `project_kit`, `diff` and `describe` are plain Python and unit-testable; only the viewer uses Qt |

## 3. Choosing the approach: aspect-oriented, done explicitly

Audit is a textbook cross-cutting concern: unrelated to the business logic, yet needed in many places. The options:

| Option | Change to existing code | What it captures | Problem | Decision |
|---|---|---|---|---|
| **A. Snapshot diff at the persistence boundary** (`ExperimentModel.save`, `ExperimentStateStore.sync`) | 2 places | **Every** change written to the `.kit` and to plugin state | Knows *what* changed, not *which action* changed it | ✅ Use (backbone) |
| **B. Declarative decorators** `@audited(...)` | 1 line per event | Intent: open, export, delete, run unmixing, ... | One line per action, but each is visible and reviewable | ✅ Use |
| **C. Hook in `JobGate`** | ~3 lines in one file | Start and end of ~20 long-running jobs (plugin runs, AutoSpectral, import, export, statistics) | Job label only, no details | ✅ Use |
| D. Observe EventBus signals | 0 (connects only) | Only actions that emit a signal | Deleting and renaming samples emit none; a signal does not mean the action succeeded | ⚠️ Supplement only |
| E. Runtime weaving (monkeypatch methods at start-up) | 0 | Any method, in principle | Invisible when reading the code; Qt connections made earlier keep the original function, so weaving must precede every `connect`; silently breaks on refactors | ❌ Reject |
| F. `sys.monitoring` (PEP 669) or `sys.settrace` | 0 | Every call | Global, costly, and it sees calls, not business intent | ❌ Reject |

**Decision: A + B + C.** Python decorators are explicit AOP:

- the **aspect** is the `audit` module;
- the **join points** are the three choke points (one explicit call each, section 5) and the decorated methods;
- the **advice** runs after returning (record), after throwing (record `failed`, re-raise) or before (for example, hash a file before it is deleted).

This gives the separation AOP promises without hidden weaving. The codebase already uses the same style (`@with_busy_cursor`, `@Slot`).

### 3.1 Why all three, and what each one alone would miss

Each covers something the other two cannot. Together they cover all 18 scenarios with the fewest changes to existing code.

| | Answers | Alone, it would miss |
|---|---|---|
| **A** | *What* changed, with old and new values, for everything stored | Actions that change nothing in the `.kit`: opening an experiment, exporting, generating a report, running a plugin. Intent: a renamed gate looks like one gate deleted and another added. Raw files deleted or renamed on disk |
| **B** | *Which action*, on what, and whether it succeeded, for main-app actions | Every change not made through a decorated method, which is most gate, plot and setting edits. Plugin runs, unless every plugin is edited |
| **C** | That a plugin or long-running job ran, with zero plugin changes | Everything except the start and end of a job |

**If only one can be built first, build A.** Old and new values are what Part 11 §11.10(e) and Annex 11 §9 ask for, and A is the safety net that catches changes nobody thought to decorate. C is a few lines and is worth adding alongside. B comes last because it is the most work and adds intent rather than coverage (section 13).

## 4. Modules

| New file | Contents | Depends on |
|---|---|---|
| `controller_components/provenance.py` | Current user and machine; environment block (Honeychrome version, git commit when run from source, Python and key package versions, platform); SHA-256 of files, cached by path, size and modification time | Standard library |
| `controller_components/audit.py` | `AuditLog`; `AuditService` and the registry that finds it for a path; `project_kit`, `diff` and `describe`; the hooks `kit_written` and `state_written`; later the `@audited` decorator | Standard library, `lxml` (**already a dependency**, used by the existing GatingML code) |
| `view_components/audit_viewer.py` | Read-only dialog: filters, integrity check, CSV and PDF export | PySide6, matplotlib `PdfPages` (already used for reports) |

**No new third-party dependency.** The requirements already name `audit.py` and `provenance.py`; they go in `controller_components/`, and the viewer in `view_components/`, following the existing layering.

### 4.1 Core classes

```python
class AuditLog:
    """<experiment>/audit/: append-only audit_log.jsonl and blobs/."""
    def append(self, entry: dict) -> dict: ...     # adds seq, prev_hash and hash, writes, returns the stored entry
    def entries(self): ...                         # every complete entry, in file order
    def verify(self) -> VerifyResult: ...          # recomputes the chain and checks the blobs
    head: str                                      # hash of the last entry


class AuditService:
    """One per open experiment; Controller.audit_service is the current one."""
    def record(self, action, target, **fields): ...
    def kit_written(self, text: str, saved: bool): ...           # choke point 1
    def state_written(self, path, text: str, saved: bool): ...   # choke point 2
    def flush(self, timeout=10.0) -> bool: ...
    def close(self): ...                                         # records experiment.closed


def open_service(experiment_dir, kit_path, created=False) -> AuditService | None: ...
def service_for(path) -> AuditService | None:
    """The service for a .kit, an experiment folder or anything in it;
    ExperimentModel and the state store hold no controller."""
def kit_written(kit_path, text, saved): ...      # the hooks; they never raise
def state_written(state_path, text, saved): ...
```

The job hook (choke point 3) comes in PR 3. Every call only puts work on a queue and **returns at once**. A background writer thread takes entries in order, completes the hash chain, appends them to the file and calls `fsync`. Entries may come from the main thread, from the worker thread of a `@with_busy_cursor` method, or from a plugin's worker thread; their order is preserved either way.

## 5. The three choke points

### 5.1 `.kit` writes: `ExperimentModel.save` ([experiment_model.py](../src/honeychrome/experiment_model.py) line 221)

**Why here and not in `Controller.save_experiment`:** `dev` writes the `.kit` from **nine** places, and `Controller.save_experiment` is only one of them:

| Caller | Situation |
|---|---|
| `controller.py` line 214 | New experiment |
| `controller.py` line 339 | Open experiment |
| `controller.py` line 518 | Autosave and manual save |
| `controller.py` line 535 | Save as template (writes a **different** file) |
| `controller.py` lines 1648, 1924 | Start and stop acquisition |
| `import_fcs_controller.py` line 511 | FCS import |
| `autospectral_tab.py` line 2347 | AutoSpectral |
| `spectral_model_editor.py` line 1886 | Spectral model editor |

One hook on `ExperimentModel.save` covers all nine. A template is written to another path, for which there is no service, so it is not recorded yet; a single "saved as template" event comes with the decorators (PR 3).

**One small fix first (done):** when `safe_save` (from line 61) could not replace the file, it logged and returned; the caller could not tell the save failed, and the audit would have recorded a failed save as saved. `safe_save` now returns success or failure, and `save` passes it to the hook. A failed save is recorded as `kit.save_failed` with outcome `failed`: nothing changed on disk, so it is not a gap.

```python
# experiment_model.py, the end of save()
saved = safe_save(json_string, self.experiment_path)   # now returns success
audit.kit_written(self.experiment_path, json_string, saved)
```

```python
# audit.py
def kit_written(kit_path, text, saved=True):
    """Called by ExperimentModel.save after every .kit write, with the text written. Never raises."""
    try:
        service = service_for(kit_path)
        if service is not None:
            service.kit_written(text, saved)   # queues the text and returns
    except Exception:
        logger.exception('audit: a write of %s was not recorded', kit_path)
```

**Why a call, not a decorator** (the first plan): the hook needs the exact text that was written. A string cannot change, so the writer thread can parse it while the main thread goes on editing the model. A decorator sees only the model, which it would have to copy deeply on the main thread.

### 5.2 Plugin state: `ExperimentStateStore.sync` ([experiment_state.py](../src/honeychrome/controller_components/experiment_state.py) line 84)

Every plugin setting already goes through `setValue` and `sync`, a ready-made single exit. After writing, `sync` passes the text it wrote to `audit.state_written`, as `save` does. The service keeps the last recorded values (section 7), so the store is otherwise unchanged. Change: 2 lines. Each plugin folder is its own document, `state/<folder>`.

### 5.3 Long-running jobs: `JobGate` ([job_gate.py](../src/honeychrome/controller_components/job_gate.py) lines 90, 105, 117)

On `dev`, every long-running job first takes the `JobGate` through `acquire_job(controller, label)`. That includes:

- Automated Gating: training, gating, report;
- Honeycluster: statistics, trend test, predictive analysis, Cluster ID, immune age model, gating confirmation;
- AutoSpectral: AF extraction, AF auto-assign, noise model, spectral variants, spectral correction;
- FCS import, unmixed export, Simple Stats, the spectral model editor.

That is about 20 call sites. Planned for PR 3: one line in each of `try_acquire`, `_release` and `force_release` records start, end (with duration) and forced release for all of them, **with no plugin change**.

The limit is that only the job label is recorded. A plugin that wants more detail (input samples, output files) can call `controller.audit_service.record(...)`, but it does not have to.

## 6. Declarative decorators: recording intent

```python
def audited(action, target=None, details=None, before=None):
    """Record *action* after the method returns; record outcome='failed' and re-raise on an exception.
    target, details and before are functions of (self, *args, **kwargs). *before* runs first, for what
    is gone afterwards, such as the hash of a file about to be deleted."""
```

**Decorator order: `@audited` always goes outermost (on top).** On `dev`, `@with_busy_cursor` is outside `@Slot` (for example `refresh_spectral_process` line 2385, `on_gate_change` line 545). `with_busy_cursor` runs the function on a worker thread but **waits for it to finish** ([busy_cursor.py](../src/honeychrome/view_components/busy_cursor.py) line 41). So `@audited` on top records on the caller's thread, after the work has really finished, and sees any exception. `with_busy_cursor` already wraps `@Slot` with `functools.wraps`; `@audited` follows the same pattern, so signal connections are unaffected. A test in PR 3 confirms this.

```python
@audited('unmixing.run', details=lambda self: {'method': unmix_method.requested_method(self.experiment.process)})
@with_busy_cursor
@Slot()
def refresh_spectral_process(self):
    ...   # unchanged
```

**Scenarios and where they attach** (scenario numbers as in the requirements' Tier 1):

| # | Scenario | Where (`dev` line) | How |
|---|---|---|---|
| 1 | `.kit` changes | `ExperimentModel.save` line 221 | Choke point 5.1 (done) |
| 2 | Plugin setting changes | `ExperimentStateStore.sync` line 84 | Choke point 5.2 (done) |
| 3 | Experiment created | `Controller.new_experiment` line 203 | Done: the `AuditService` it opens records `experiment.created` |
| 4 | Experiment opened, with the environment and the `.kit`'s SHA-256 | `Controller.load_experiment` line 336 | Done: `experiment.opened`, from the service |
| 5 | Experiment closed | `AuditService.close()` when another experiment opens, and at exit (`atexit`) | Done |
| 6 | Sample imported (with file hash) | `ImportFCSController.reconfigure_experiment_from_fcs_files` line 77; acquisition writes the file in `Controller.stop_acquisition` line 1881 | `@audited` + choke point 5.3 |
| 7 | Sample deleted | `SampleWidget.delete_item` line 600. **It permanently deletes the raw FCS file**, so the hash is taken first (`before=`) | `@audited` |
| 8 | Unmixing run | `refresh_spectral_process` line 2385, `refresh_unmixing` line 1614, `reapply_fine_tuning` line 1833 | `@audited` |
| 9–10 | Plugin and job start and end | `JobGate` | Choke point 5.3 |
| 11 | Export written (with file hashes) | `UnmixedExporter.run` line 194; the exporter must note which files it wrote (about 3 lines) | `@audited` |
| 12 | Report generated | `ReportGenerator` (`exporter.py` line 112) | `@audited` |
| 13–14 | Folder set aside to `.previous`, or deleted | `_set_aside` line 122, fixed at the same time so a failed move no longer deletes the whole folder (line 132) | `@audited` + fix |
| 15 | Gap (an error while recording) | Inside `AuditService` | Done, automatic |
| 16 | Baseline (first open, or a snapshot that cannot be trusted); changes made while the experiment was closed, found on opening | `AuditService` | Done, automatic |
| 17 | FCS file changed since import, found on open | Hash re-check in `provenance` | Automatic |
| **18 (new)** | Sample renamed, which renames the raw file | `SampleWidget.rename_item` line 589 | `@audited` |

Scenario 18 is not in the requirements; it came up while reading the code. The `.kit` diff alone shows one sample gone and another added, not a rename.

## 7. Turning a `.kit` diff into readable entries

```mermaid
flowchart LR
    K["Text of the .kit<br/>just written"] --> P["project_kit<br/>parse GML into gate dicts"]
    P --> D["diff(last recorded, current)<br/>path, old, new"]
    D --> R["describe<br/>rules by path"]
    R --> E["Entry: gate.changed<br/>raw/Cells<br/>gate before and after"]
    P --> V["snapshots/kit.json<br/>(last recorded version)"]
```

1. **Projection.** Gates are stored as whole GML strings (`cytometry['raw_gating']`, `['gating']`, and the per-sample custom gates). Diffing the text says only "this long string changed". So `project_kit` parses the GML (with `lxml`, as the existing GatingML code does) into `{gate path: gate}`, e.g. `'Cells/Singlets': {type, dimensions, vertices}`. Ellipses keep mean, covariance and distance; quadrant gates keep dividers and quadrants, and a gate under a quadrant gets the quadrant in its path; any other gate type is kept attribute by attribute. Parsing is cached by the GML text, so unchanged gating is not parsed again.
2. **Ignore list.** None so far. In the trial (below), saving without a change and loading a sample recorded nothing.
3. **Diff.** A short function of our own (`diff`) rather than DeepDiff. It follows dicts key by key, and lists of dicts item by item while their length is unchanged. Anything else (a matrix, a list that grew) is one difference, and so is each gate. Each difference is `(path, old, new)`, with a path that can be applied directly.
4. **Rules.** `describe` names each difference by its path:
   - `gates/<scope>/<gate>` → `gate.added` / `gate.removed` / `gate.changed`, target `raw/Cells/Singlets`;
   - `custom_gates/<scope>/<sample>/<gate>` → `custom_gate.*`;
   - `samples/all_samples/<path>` → `sample.appeared` / `sample.disappeared` / `sample.name_changed`;
   - plots, transforms, settings and the spectral process → `plot.*`, `transform.*`, `setting.*`, `spectral_process.*`;
   - a plugin's state → `plugin_state.*`, target `<folder>/<key>`.

   Paths without a rule are recorded as `kit.*` with the path, so nothing is lost. A renamed gate shows as one removed and one added; recognising renames is left for later.
5. **Versions.** Each entry holds the path and the old and new value, and a baseline holds the whole projection, so any earlier version can be rebuilt from the baseline and the entries after it. This replaces the planned DeepDiff `Delta` files, which pickle by default. Only the last recorded version of each document is kept, in `snapshots/`, to compare the next write with. It is used only if its SHA-256 equals the `version` in the document's last entry. Otherwise a new baseline is recorded, with `why`: `first`, `snapshot_missing`, `snapshot_mismatch` or `other_experiment` (a new `.kit` in the same folder). The first comparison after opening also finds changes made while the experiment was closed; those entries have `source: open`.

**Trial** on a copy of a real experiment (415 KB `.kit`, five samples, raw and unmixed gating, custom gates), driving the controller from a script:

| Action | Entries |
|---|---|
| Open | `experiment.opened`, then one `audit.baseline` |
| Save without a change; load a sample and save | none |
| Move a gate | `gate.changed raw/Cells`, with the gate before and after |
| Customise a gate for one sample | `custom_gate.added` |
| Change a setting | `setting.changed raw/magnitude_ceiling`, 4194304 → 8388608 |
| Add a plot | `plot.changed raw` (the whole plot list, as its length changed) |
| Change a plugin setting | `plugin_state.changed`, 0.5 → 0.7 |

Recording took 15–25 ms per save on the writer thread; the main thread only queued the text. `verify()` passed. The audit folder held a 7 KB log, a 128 KB baseline blob and a 129 KB snapshot.

## 8. Storage format

```
<experiment folder>/audit/
├── audit_log.jsonl               one entry per line, append-only
├── blobs/<sha256>.json           values over 4 KB (baselines, long lists)
└── snapshots/
    ├── kit.json                  the .kit as last recorded
    └── state/<folder>.json       each plugin's state as last recorded
```

An entry (schema 1):

```json
{"schema": 1, "seq": 42, "time": "2026-12-03T10:15:02.123Z", "utc_offset": "+11:00",
 "user": "angxiaolu", "machine": "LAB-PC-07", "app": "1.0.0",
 "action": "gate.changed", "target": "raw/Cells", "path": ["gates", "raw", "Cells"],
 "document": "kit", "source": "save", "version": "5d0c…",
 "old": {"type": "RectangleGate", "dimensions": [{"channel": "FSC-A", "min": 0.2, "max": 0.8, "...": "..."}]},
 "new": {"type": "RectangleGate", "dimensions": [{"channel": "FSC-A", "min": 0.3, "max": 0.8, "...": "..."}]},
 "reason": null, "signature": null,
 "prev_hash": "9f2c…", "hash": "41ab…"}
```

- Times are ISO 8601 in UTC, plus the local UTC offset.
- `old` is absent for something added, `new` for something removed. `version` is the SHA-256 of the document after this change; entries from one save share it.
- `hash` is the SHA-256 of the entry without `hash`, as compact JSON with sorted keys.
- `reason` and `signature` are always `null` in Tier 1, reserved for Tier 2.
- **The chain head** will go to three places (PR 4):
  - a new optional top-level `.kit` key, `audit_head`, which older builds ignore;
  - the exported FCS keyword `HCAUDITHEAD`;
  - at the same time, `$LAST_MODIFIER` changes from the software name to the user name (`functions.py` line 702), and the software version is recorded separately.

## 9. Sequence: what happens after a gate is dragged

```mermaid
sequenceDiagram
    participant U as User
    participant W as Plot widget
    participant B as EventBus
    participant C as Controller
    participant M as ExperimentModel
    participant A as AuditService
    participant Q as Writer thread
    U->>W: drag a gate vertex
    W->>B: changedGatingHierarchy
    B->>C: on_gate_change (unchanged)
    C->>B: autoSaveRequested
    Note over C: 3 s debounce (view.py line 121)
    C->>M: save_experiment → save()
    M->>M: safe_save succeeds
    M->>A: audit.kit_written(path, text, saved): queues the text, returns at once
    A->>Q: enqueue
    Q->>Q: parse, project_kit, diff, describe, append (fsync), write snapshot
```

The user notices nothing: the main thread only queues the text it has already made for the file. Parsing and comparing, the slow parts, run on the writer thread (15–25 ms per save in the trial).

## 10. Changes to existing code

| File | Change | Lines |
|---|---|---|
| `experiment_model.py` | `safe_save` returns success; `save` passes its text to `audit.kit_written` (done) | 12 |
| `experiment_state.py` | `sync` passes its text to `audit.state_written` (done); `@audited` on `_set_aside` and the fix for deleting the whole folder on a failed move (PR 3) | 5 + ~8 |
| `experiment_paths.py` | `audit_dir()` (done) | 10 |
| `controller.py` | Open the `AuditService` on new or open experiment and close the previous one (done); `@audited` on about 6 methods (PR 3) | 15 + ~6 |
| `job_gate.py` | One notification each in acquire, release and forced release (PR 3) | ~3 |
| `sample_widget.py` | `@audited` on `delete_item` and `rename_item` (PR 3) | ~2 |
| `unmixed_exporter.py`, `exporter.py` | `@audited` on `run`; note the files written (PR 3) | ~6 |
| `functions.py` | `HCAUDITHEAD` FCS keyword; `$LAST_MODIFIER` becomes the user name (PR 4) | ~3 |
| `main_window.py` | "Audit trail" menu item (PR 4) | ~5 |
| Plugins | None: start and end come from `JobGate` | 0 |
| **Total** | | **42 so far, ~70 in all** |

New code so far: `audit.py` 699 lines, `provenance.py` 121, `tests/test_audit.py` 802 (64 tests). The viewer will add about 300.

## 11. Non-functional requirements

| Area | Approach |
|---|---|
| Performance | The main thread only queues the text already written; parsing and comparing run on the writer thread; GML parsing is cached. Measured on a 415 KB `.kit`: 15–25 ms per save on the writer thread. Still to measure on a large experiment (for example IMMPROVE size) |
| Reliability | Record only after success; hook exceptions are logged, never raised; an error while recording leaves an `audit.gap` entry and the next save records the change since the last good version; the writer thread catches every error, so it does not stop. Closing (also at exit) writes everything queued |
| Concurrency | One writer thread per experiment. When a second app instance appends to the same log, `AuditLog` notices and continues the chain from its last entry. A warning when two instances open the same experiment is not done yet |
| Time | UTC everywhere; `seq` gives the order, independent of the clock, which the user can change |
| Compatibility | Entries carry a `schema` number; new `.kit` keys are optional and ignored by older builds |
| Privacy | Entries contain user and machine names; an anonymise-on-export option for sharing |

## 12. Testing

Done (`tests/test_audit.py`, 64 tests, written before the code):

- **Unit tests (plain Python, no Qt):**
  - provenance: file hashes and their cache, environment, git commit, fallbacks;
  - hash chain: append, reopen, threads, a second writer; `verify` finds an edited, deleted or swapped entry, an edited blob and a torn last line;
  - `safe_save` returns success and failure;
  - projection: each gate type, gates under a quadrant, unreadable GML, the whole `.kit`;
  - diff and describe: paths, lists, gates as one value, one case per rule;
  - service: baseline, saved change, no change, failed save, reopening, changes made while closed, an edited or missing snapshot, another experiment in the folder, plugin state, closing, a gap and catching up, hooks that never raise.
- **Integration tests:** `ExperimentModel.save` with a moved gate; `ExperimentStateStore.sync`; `Controller.new_experiment` and `load_experiment` opening and closing services. Without the wiring these fail.
- **Regression:** the full suite's failures match the `dev` baseline (14 failed, 2 errors, all pre-existing).

To do with PR 3 and PR 4: `@audited` (the method succeeds; it raises; the audit itself raises and the method's result is unaffected), deleting a sample records the hash of the deleted file, the `JobGate` records a start and an end, and rebuilding an earlier version from the log.

## 13. Pull requests, in order

| PR | Content | Effect on current behaviour | Status |
|---|---|---|---|
| 0 (trial) | Measure noise, frequency and growth in one real session | None | Done as part of PR 2, on a copy of a real experiment (section 7) |
| 1 | `provenance.py` and `AuditLog` (hash chain, verification) with unit tests, **no hooks** | None | Done |
| 2 | Choke points 5.1 and 5.2, `project_kit`, `diff`, `describe`, snapshots, the `safe_save` return value; experiment created, opened and closed. This is approach A | Adds the `audit/` folder | Done |
| 3 | Approach C (`JobGate` hook), then approach B (`@audited` on the methods in section 6), and the `_set_aside` fix | Deleting or moving folders becomes safer | Planned |
| 4 | Viewer, CSV and PDF export, chain head in the `.kit` and in FCS keywords | Exported files gain two keywords | Planned |

PR 1 and PR 2 are two commits in one pull request; each can still be reverted on its own. Main-app changes need Samson's review.

## 14. Open questions (beyond the eight in the requirements)

1. ~~With no experiment open, is the service `None`, or a service that records nothing?~~ Settled: `Controller.audit_service` is `None`, and callers need no checks, because the hooks look the service up by path and do nothing when there is none.
2. Autosave runs every 3 s: one entry per save, or should the writer merge saves within N seconds into one? In the trial each save recorded only what really changed, and nothing when nothing changed, so merging may not be needed. To check in a longer real session.
3. Is one event enough for "saved as template"?
4. In Tier 1, is a warning enough when two app instances open the same experiment?
