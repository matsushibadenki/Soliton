"""Evidence from publication tables with merged cells and linked notes."""
from dataclasses import dataclass
from html.parser import HTMLParser
import re

RELEASE_TITLE = re.compile(
    r"^(?:Federal Reserve Board - Money Stock Measures - (H\.6)|"
    r"Federal Reserve Balance Sheet: Factors Affecting Reserve Balances - (H\.4\.1))(?= - |[ \t]*$)"
)
RELEASE_PREFIX = (
    "Federal Reserve Board - Money Stock Measures",
    "Federal Reserve Balance Sheet: Factors Affecting Reserve Balances",
)
JATS_PREFIX = ("Journal Publishing Tag Library NISO JATS Version", "Article Authoring Tag Library NISO JATS Version")
JATS_TITLE = re.compile(r"^(?:Journal Publishing|Article Authoring) Tag Library NISO (JATS) Version (1\.[0-9]+(?:d[1-9][0-9]*)?)(?=[ \t(]|$)")
BTS_PREFIX = "Bureau of Transportation Statistics - Table "
BTS_TITLE = re.compile(r"^Bureau of Transportation Statistics - Table ([0-9]+(?:-[0-9]+){1,2})(?=:|[ \t]+-[ \t]+|$)")
SECTION_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
MAX_COLUMNS = 32
COMPACT_SOURCE_BYTES = 2048
MAX_TABLE_SOURCE_BYTES = 96 * 1024
TABLE_MARKUP = re.compile(r"<table(?:\s|>)", re.I)

def structured_ids(source):
    heading = source.lstrip("\ufeff \t\r\n")
    end = heading.find("\n")
    if end >= 0:
        heading = heading[:end]
    heading = heading.rstrip()
    if heading.startswith(JATS_PREFIX):
        match = JATS_TITLE.match(heading)
        return {" ".join(match.groups())} if match else set()
    if heading.startswith(BTS_PREFIX):
        match = BTS_TITLE.match(heading)
        return {f"BTS Table {match[1]}"} if match else set()
    if not heading.startswith(RELEASE_PREFIX):
        return None
    match = RELEASE_TITLE.match(heading)
    return {match[1] or match[2]} if match else set()


def has_table_markup(source):
    return TABLE_MARKUP.search(source) is not None


def original_table_request(entries):
    return any(len(source) > COMPACT_SOURCE_BYTES or len(source.encode()) > COMPACT_SOURCE_BYTES
               for _, source in entries)


@dataclass
class Table:
    headers: list
    groups: list


@dataclass(frozen=True)
class TableFact:
    fields: tuple[str, ...]
    note: bool = False
    row_width: int = 0

    @property
    def text(self):
        return "| " + " | ".join(self.fields) + " |"


@dataclass(frozen=True)
class Cell:
    text: str
    colspan: int
    rowspan: int
    links: tuple[str, ...]
    heading: bool = False


class PublicationTables(HTMLParser):
    def __init__(self, *, jats=False):
        super().__init__()
        self.jats = jats
        self.tables = []
        self.notes = {}
        self.table = None
        self.row = None
        self.attributes = None
        self.note = None
        self.parts = []
        self.links = []
        self.link = None
        self.header = False
        self.explicit_header = False
        self.body_group = None
        self.footer = False
        self.superscript = False
        self.xref = False
        self.heading_cell = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "template"):
            raise ValueError("Unsupported content in a release excerpt")
        if tag == "table":
            if self.table is not None or self.note is not None:
                raise ValueError("Nested evidence table")
            self.table = Table([], [])
            self.explicit_header = False
            self.body_group = None
            self.footer = False
        elif self.table is not None:
            if tag == "thead":
                self.header = True
                self.explicit_header = True
            elif tag == "tbody":
                if self.row is not None:
                    raise ValueError("Unclosed row at body boundary")
                self.body_group = None
            elif tag == "tfoot":
                self.footer = True
            elif tag == "tr":
                if self.row is not None:
                    raise ValueError("Unclosed evidence row")
                self.row = []
            elif tag in ("th", "td") and self.row is not None:
                if self.attributes is not None:
                    raise ValueError("Unclosed evidence cell")
                self.attributes = dict(attrs)
                self.heading_cell = tag == "th"
                self.parts = []
                self.links = []
                self.link = None
                self.superscript = False
                self.xref = False
            elif self.attributes is not None:
                if self.jats and tag == "xref" and dict(attrs).get("ref-type") == "table-fn":
                    self.links.extend((dict(attrs).get("rid") or "").split())
                    self.xref = True
                elif tag == "a":
                    href = dict(attrs).get("href") or ""
                    self.link = href[1:] if href.startswith("#") and len(href) > 1 else None
                elif tag == "sup":
                    self.superscript = True
                    if self.link is not None:
                        self.links.append(self.link)
                elif tag == "br":
                    self.parts.append(" ")
        elif tag == ("fn" if self.jats else "li") and (identifier := dict(attrs).get("id")):
            if self.note is not None:
                raise ValueError("Nested table footnote")
            self.note = identifier
            self.parts = []

    def handle_endtag(self, tag):
        if self.table is not None:
            if tag in ("th", "td") and self.attributes is not None:
                colspan = int(self.attributes.get("colspan", "1"))
                rowspan = int(self.attributes.get("rowspan", "1"))
                if not (1 <= colspan <= MAX_COLUMNS and 1 <= rowspan <= MAX_COLUMNS):
                    raise ValueError("Unsupported evidence cell span")
                self.row.append(Cell(" ".join("".join(self.parts).split()), colspan, rowspan,
                                     tuple(self.links), self.heading_cell))
                self.attributes = None
            elif tag == "xref":
                self.xref = False
            elif tag == "sup":
                self.superscript = False
            elif tag == "a":
                self.link = None
            elif tag == "tr" and self.row is not None:
                if self.attributes is not None:
                    raise ValueError("Unclosed evidence cell")
                inferred_header = (self.jats and not self.explicit_header and not self.table.groups
                                   and all(cell.heading or not cell.text for cell in self.row))
                if self.header or inferred_header:
                    self.table.headers.append(self.row)
                elif not self.footer:
                    if self.body_group is None:
                        self.body_group = []
                        self.table.groups.append(self.body_group)
                    self.body_group.append(self.row)
                self.row = None
            elif tag == "thead":
                self.header = False
            elif tag == "tbody":
                if self.row is not None:
                    raise ValueError("Unclosed row at body boundary")
                self.body_group = None
            elif tag == "tfoot":
                if self.row is not None:
                    raise ValueError("Unclosed row at footer boundary")
                self.footer = False
            elif tag == "table":
                if self.row is not None:
                    raise ValueError("Unclosed evidence row")
                self.tables.append(self.table)
                self.table = None
                self.header = False
        elif tag == ("fn" if self.jats else "li") and self.note is not None:
            content = " ".join("".join(self.parts).split())
            self.notes[self.note] = None if self.note in self.notes else content
            self.note = None

    def handle_data(self, text):
        if self.note is not None or (self.attributes is not None and not self.superscript and not self.xref):
            self.parts.append(text)


def grid(rows):
    """Expand explicit spans without shifting a cell through an occupied slot."""
    previous = {}
    for row in rows:
        current = {col: cell for col, (_, cell) in previous.items()}
        following = {col: (remaining - 1, cell) for col, (remaining, cell) in previous.items() if remaining > 1}
        col = 0
        for cell in row:
            while col in current:
                col += 1
            end = col + cell.colspan
            if end > MAX_COLUMNS or any(i in current for i in range(col, end)):
                raise ValueError("Overlapping or oversized evidence table")
            for i in range(col, end):
                current[i] = cell
                if cell.rowspan > 1:
                    following[i] = (cell.rowspan - 1, cell)
            col = end
        yield current
        previous = following
    if previous:
        raise ValueError("Evidence span extends past its row group")


def notes_for(cell, labels, notes, *, include_missing=False):
    if not cell.text:
        return
    for link in dict.fromkeys(cell.links):
        note = notes.get(link)
        if note or include_missing:
            yield TableFact((*labels, note or ""), note=True)


def table_facts(tables, notes, *, grouped_rows=False, notes_only=False, accepts_value=None, accepts_row=None):
    # Publish facts per cell, keeping both the row label and the full column
    # heading path. Never combine values from neighboring cells.
    for table in tables:
        headings = list(grid(table.headers))
        width = max((max(row, default=-1) + 1 for row in headings), default=0)
        for group in table.groups:
            section = []
            for row in grid(group):
                label = row.get(0)
                if label is None or not label.text:
                    continue
                if grouped_rows and width > 1 and len(row) == label.colspan == width and label.rowspan == 1:
                    section = [label.text]
                    yield from notes_for(label, section, notes, include_missing=notes_only)
                    continue
                row_labels = (*section, label.text)
                if accepts_row is not None and not accepts_row(row_labels):
                    continue
                yield from notes_for(label, row_labels, notes, include_missing=notes_only)
                for column, value in sorted(row.items()):
                    if value is label or not value.text or value.colspan != 1:
                        continue
                    if notes_only and not value.links:
                        continue
                    if accepts_value is not None and not accepts_value(value.text):
                        continue
                    path = [head[column] for head in headings if column in head and head[column].text]
                    if not path:
                        continue
                    cells = [*row_labels, *dict.fromkeys(cell.text for cell in path), value.text]
                    if not notes_only:
                        yield TableFact(tuple(cells), row_width=len(section) + 1)
                    yield from notes_for(value, cells, notes, include_missing=notes_only)
        # Header notes belong to the header itself, independently of numeric cells.
        for row in table.headers:
            for cell in row:
                yield from notes_for(cell, (cell.text,), notes, include_missing=notes_only)


def publication_tables(source):
    parts = SECTION_BREAK.split(source, maxsplit=1)
    if len(parts) != 2:
        return None
    opening = parts[0].lstrip("\ufeff \t\r\n")
    parser = PublicationTables(jats=opening.startswith(JATS_PREFIX))
    parser.feed(parts[1])
    parser.close()
    if parser.table is not None or parser.note is not None or not parser.tables:
        return None
    return parser, opening.startswith((*JATS_PREFIX, BTS_PREFIX))


def structured_facts(source, *, deduplicate=True, notes_only=False, accepts_value=None, accepts_row=None):
    if structured_ids(source) is None:
        return None
    unavailable = None if notes_only or accepts_value is not None or accepts_row is not None else ()
    try:
        result = publication_tables(source)
        if result is None:
            return unavailable
        parser, grouped_rows = result
        if not notes_only and not any(table.headers and table.groups for table in parser.tables):
            return unavailable
        facts = table_facts(parser.tables, parser.notes, grouped_rows=grouped_rows,
                            notes_only=notes_only, accepts_value=accepts_value, accepts_row=accepts_row)
        return tuple(dict.fromkeys(facts) if deduplicate else facts)
    except (TypeError, ValueError):
        return unavailable


def structured_body(source):
    facts = structured_facts(source)
    return None if facts is None else "\n".join(fact.text for fact in facts)
