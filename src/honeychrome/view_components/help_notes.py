"""
Help text for places where a tooltip or a "Show Help" button does not fit.

Right-click help (context_help.py) shows these beside the ordinary tooltips.
For a button, box or drop-down, use its tooltip. For the rest:

    widget.setWhatsThis(text)          plots, lists and tables: shown by
                                       right-click help only, so that nothing
                                       pops up over the data
    set_page_help(page, html)          a page or window with no "Show Help"
                                       button
    set_column_help(view, {title: text})
                                       the columns of a table or tree
"""
from PySide6.QtCore import Qt

_PAGE_HELP = 'pageHelp'
_COLUMN_HELP = 'columnHelp'


def set_page_help(page, html: str):
    """Give *page*, the widget that holds a whole page or window, its help text."""
    page.setProperty(_PAGE_HELP, html)


def page_help(widget) -> str:
    return widget.dynamicPropertyNames() and widget.property(_PAGE_HELP) or ''


def set_column_help(view, texts: dict):
    """Describe the columns of the table or tree *view*: {column title: text}.

    The texts become the tooltips of the column headings where the view's model
    can hold them. They are also found by title, so they stay right when columns
    are added or renamed, and apply to the controls inside the cells."""
    view.setProperty(_COLUMN_HELP, texts)
    model = view.model()
    if model is None:
        return
    for column in range(model.columnCount()):
        title = model.headerData(column, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole)
        if title in texts:
            model.setHeaderData(column, Qt.Orientation.Horizontal, texts[title], Qt.ItemDataRole.ToolTipRole)


def column_help(view, column: int) -> str:
    """The text of *column*, or '' if it has none."""
    texts = view.property(_COLUMN_HELP) if view.dynamicPropertyNames() else None
    if not texts or column < 0:
        return ''
    title = view.model().headerData(column, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole)
    return texts.get(title, '')
