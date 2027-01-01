"""Errors whose message tells the user what to change."""


class AnalysisInputError(RuntimeError):
    """The chosen samples, groups or covariates cannot be analysed as set up.

    The message is shown to the user as it is. This is not a fault in the
    program, so it is left out of the automatic error reports.
    """
