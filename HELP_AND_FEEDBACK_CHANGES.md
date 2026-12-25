# Right-click help, problem reports and change requests

Date: 2026-12-25. Nothing is committed.

## What it does
Right-click anything: **Help**, **Report a Problem**, **Request a Change**. Items with a right-click menu of their own (gates, plots, sample browser, plugin menus) get the same three in a "Help and Feedback" submenu. The two report forms are also in the Help menu. Reports go to Sentry only, and only when the user presses Send, whether or not "Send debug data" is on.

## Files, in dependency order
1. `src/honeychrome/controller_components/user_report.py` (new): the report, the recent warnings from the log, sending, the Sentry address and the path scrubbing.
2. `src/honeychrome/main.py`: uses the Sentry address and scrubbing from `user_report.py`. Crash reporting is otherwise unchanged.
3. `src/honeychrome/view_components/side_tab_widget.py`: `tabText()`.
4. `src/honeychrome/view_components/report_dialog.py` (new): the form.
5. `src/honeychrome/view_components/context_help.py` (new): the right-click handling, the help window, the documentation page for each tab.
6. `src/honeychrome/view_components/event_bus.py`, `view.py`, `main_window.py`: Help menu entries; Discussions link now `Cytkit/honeychrome`.
7. `src/honeychrome/view_components/sample_widget.py`, `gating_hierarchy_widget.py`: names for the two trees.
8. `src/honeychrome/view_components/cytometry_plot_components.py`, `src/honeychrome/bundled_plugins/plot_3d_tab.py`: the axis transform menus ignore entries that are not transforms.
9. `src/honeychrome/view_components/splash_dialog.py`: update check asks `Cytkit/honeychrome`.
10. `README.md`, `docs/programming_plugins.md`, `honeychrome.iss`: repository links.
11. `site/docs/reference/privacy.md`, `docs/send_debug_data.md`: describe user reports.
12. Tests: `tests/test_user_report.py`, `tests/ui/test_help_and_feedback.py`. Harness: `hc_harness/scenarios/right_click_help.py`.

No plugin needs code for this; user plugins get it too.

## How the menu is added
Each window is watched for right-button presses. A press briefly switches on a filter for the whole app, which adds the submenu to the first menu that opens. If the button is released without a drag and nothing has opened, the stand-alone menu is shown. The app-wide filter is off at all other times, so it costs nothing while plotting.

## What is in a report
The user's text, the place in the app (editable), version, operating system, running job, and an email address if given. Warnings and errors from this session's log are ticked by default for problems, with user names in paths and data file names removed; routine log lines are left out because they name samples. A picture of the window is off by default. The installation ID is not sent, so an email address cannot be linked to that installation's crash reports.

## Verification (cloud harness, PySide6 offscreen on Linux)
- New tests: 23 passed. Sending was tested against a local stand-in server; nothing was sent to the real Sentry project.
- Right-clicks over a grid on nine tabs (about 540 per tab, one-sample demo): one menu each time. Two tabs each missed two clicks in a busy first run, and none when repeated with a longer wait.
- Existing tests: 1 failure, `tests/ui/test_load_fcs.py`, which also fails without these changes (below). The FlowCode tests are not in the harness package and were not run.

## Found, not changed
`src/honeychrome/settings.py` line 97 uses `str()` on the list `['FSC']` when no height channel has been saved. New experiments then expect a channel called `['FSC']-H`, and files with `FSC-H` do not load. It affects computers with no saved instrument settings.

## To check on the Mac and on Windows
- Right-click a button, a greyed-out button, a gate, a plot background, an axis label and a sample: one menu each time.
- Right-drag on a plot: no menu.
- Send one test report and check that it reaches Sentry with its screenshot.
