import json
import os
import re
from typing import Dict, List, Optional, Tuple

from citation import md_to_plain
from models import Filing, FilingChunk, Section

# Standard Item titles fixed by SEC Regulation S-K. More reliable than the
# headings in the Markdown, which edgartools often splits across lines.
TEN_K_ITEM_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities",
    "6": "[Reserved]",
    "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}
TEN_Q_PART_I_TITLES = {
    "1": "Financial Statements",
    "2": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "3": "Quantitative and Qualitative Disclosures About Market Risk",
    "4": "Controls and Procedures",
}
TEN_Q_PART_II_TITLES = {
    "1": "Legal Proceedings",
    "1A": "Risk Factors",
    "2": "Unregistered Sales of Equity Securities and Use of Proceeds",
    "3": "Defaults Upon Senior Securities",
    "4": "Mine Safety Disclosures",
    "5": "Other Information",
    "6": "Exhibits",
}

# "ITEM 7." / "Item 1A. Risk Factors" (the period after the number is required)
ITEM_RE = re.compile(r"^ITEM\s+(\d{1,2}[A-C]?)\.\s*(.*)$", re.IGNORECASE)
# Running page headers like "### Item 1 <text>" (no period after the number)
RUNNING_HEADER_RE = re.compile(
    r"^#+\s*Item\s+\d{1,2}[A-C]?(?![\dA-Z.\\])\s+", re.IGNORECASE
)
# Page numbers such as "23\." or "K-12" on a line of their own
PAGE_NUMBER_RE = re.compile(r"^(?:[A-Z]-)?\d{1,3}\\?\.?$")
# Last cell of a table-of-contents row is a page number ("3", "K-1")
TOC_PAGE_CELL_RE = re.compile(r"^(?:[A-Z]-)?\d{1,3}$")
TABLE_SEPARATOR_RE = re.compile(r"^\|?[\s:|-]+\|?$")
MAX_TABLE_TITLE_LINES = 3  # Short lines above a table kept as its title
MAX_TABLE_TITLE_WORDS = 12  # A line this short (or shorter) can be a table title
MIN_PROSE_WORDS = 8  # Prose chunks shorter than this ("Not applicable.") are dropped


class DocumentProcessor:
    """Processes SEC filings (edgartools Markdown + metadata JSON) into chunks"""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def read_file(self, file_path: str) -> str:
        """Read content from file with UTF-8 encoding"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except UnicodeDecodeError:
            # If UTF-8 fails, try with error handling
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                return file.read()

    def chunk_text(self, text: str) -> List[str]:
        """Split text into sentence-based chunks with overlap using config settings"""

        # Clean up the text
        text = re.sub(r"\s+", " ", text.strip())  # Normalize whitespace

        # Better sentence splitting that handles abbreviations
        # This regex looks for periods followed by whitespace and capital letters
        # but ignores common abbreviations
        sentence_endings = re.compile(
            r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\!|\?)\s+(?=[A-Z])"
        )
        sentences = sentence_endings.split(text)

        # Clean sentences
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        i = 0

        while i < len(sentences):
            current_chunk = []
            current_size = 0

            # Build chunk starting from sentence i
            for j in range(i, len(sentences)):
                sentence = sentences[j]

                # Calculate size with space
                space_size = 1 if current_chunk else 0
                total_addition = len(sentence) + space_size

                # Check if adding this sentence would exceed chunk size
                if current_size + total_addition > self.chunk_size and current_chunk:
                    break

                current_chunk.append(sentence)
                current_size += total_addition

            # Add chunk if we have content
            if current_chunk:
                chunks.append(" ".join(current_chunk))

                # Stop once the last sentence is in a chunk (otherwise the overlap
                # logic below emits redundant tail chunks)
                if i + len(current_chunk) >= len(sentences):
                    break

                # Calculate overlap for next chunk
                if hasattr(self, "chunk_overlap") and self.chunk_overlap > 0:
                    # Find how many sentences to overlap
                    overlap_size = 0
                    overlap_sentences = 0

                    # Count backwards from end of current chunk
                    for k in range(len(current_chunk) - 1, -1, -1):
                        sentence_len = len(current_chunk[k]) + (
                            1 if k < len(current_chunk) - 1 else 0
                        )
                        if overlap_size + sentence_len <= self.chunk_overlap:
                            overlap_size += sentence_len
                            overlap_sentences += 1
                        else:
                            break

                    # Move start position considering overlap
                    next_start = i + len(current_chunk) - overlap_sentences
                    i = max(next_start, i + 1)  # Ensure we make progress
                else:
                    # No overlap - move to next sentence after current chunk
                    i += len(current_chunk)
            else:
                # No sentences fit, move to next
                i += 1

        return chunks

    def chunk_paragraphs(self, paragraphs: List[str]) -> List[str]:
        """
        Pack whole paragraphs into chunks of up to chunk_size characters.

        Paragraph boundaries are kept (joined with blank lines) so citation
        anchors come from a single paragraph. A paragraph longer than chunk_size
        is split into sentences with chunk_text. A short last paragraph is
        carried over to the next chunk as overlap.
        """
        chunks = []
        current: List[str] = []
        current_size = 0
        only_overlap = False  # True while current holds just the carried paragraph

        def flush():
            nonlocal current, current_size, only_overlap
            if current and not only_overlap:
                chunks.append("\n\n".join(current))
                last = current[-1]
                if len(last) <= self.chunk_overlap:
                    current, current_size, only_overlap = [last], len(last), True
                    return
            current, current_size, only_overlap = [], 0, False

        for paragraph in paragraphs:
            if len(paragraph) > self.chunk_size:
                flush()
                current, current_size, only_overlap = [], 0, False
                chunks.extend(self.chunk_text(paragraph))
                continue

            if current and current_size + len(paragraph) + 2 > self.chunk_size:
                if only_overlap:
                    current, current_size, only_overlap = [], 0, False
                else:
                    flush()
                    if current_size + len(paragraph) + 2 > self.chunk_size:
                        current, current_size, only_overlap = [], 0, False

            current.append(paragraph)
            current_size += len(paragraph) + (2 if current_size else 0)
            only_overlap = False

        if current and not only_overlap:
            chunks.append("\n\n".join(current))
        return chunks

    def chunk_table(self, table_lines: List[str]) -> List[str]:
        """Split a Markdown table by rows, repeating the header row in each piece"""
        max_size = self.chunk_size * 2
        table = "\n".join(table_lines)
        if len(table) <= max_size:
            return [table]

        header = table_lines[:1]
        body = table_lines[1:]
        if body and TABLE_SEPARATOR_RE.match(body[0]):
            header.append(body[0])
            body = body[1:]
        header_size = sum(len(line) + 1 for line in header)

        pieces = []
        rows: List[str] = []
        size = header_size
        for row in body:
            if rows and size + len(row) + 1 > max_size:
                pieces.append("\n".join(header + rows))
                rows, size = [], header_size
            rows.append(row)
            size += len(row) + 1
        if rows:
            pieces.append("\n".join(header + rows))
        return pieces

    def _table_cells(self, line: str) -> List[str]:
        """Non-empty cells of a Markdown table row"""
        return [c.strip() for c in line.strip().strip("|").split("|") if c.strip()]

    def _match_item_heading(self, line: str) -> Optional[str]:
        """
        Return the Item number if this line is an Item heading in the body.

        Handles '**ITEM 1\\.** **BUSINESS**', '### ITEM 7.', '# Item 1A. Risk Factors'
        and Amazon-style table rows '| Item 1. | Business |'. Table-of-contents rows
        (whose last cell is a page number) are not headings.
        """
        stripped = line.strip()
        if len(stripped) > 250:
            return None

        if stripped.startswith("|"):
            # A heading row has at most 2 cells ('| Item 1. | Business |');
            # table-of-contents rows have more (page column, spacer columns)
            all_cells = stripped.strip("|").split("|")
            cells = self._table_cells(stripped)
            if not cells or len(all_cells) > 2:
                return None
            if len(cells) == 2 and TOC_PAGE_CELL_RE.match(cells[-1]):
                return None
            text = " ".join(cells)
        else:
            text = stripped

        text = re.sub(r"\\(.)", r"\1", text)  # \. -> .
        text = re.sub(r"\*\*|__", "", text)  # bold markers
        text = re.sub(r"^#+\s*", "", text)  # heading markers
        text = re.sub(r"\s+", " ", text).strip()

        match = ITEM_RE.match(text)
        if not match:
            return None
        return match.group(1).upper()

    def _is_noise(self, line: str) -> bool:
        """Page numbers and 'Table of Contents' running headers"""
        stripped = line.strip()
        if PAGE_NUMBER_RE.match(stripped):
            return True
        if "table of contents" in stripped.lower() and len(stripped) < 80:
            return True
        return False

    @staticmethod
    def _item_order(item_number: str) -> int:
        """Sortable key for an Item number: '1' < '1A' < '1B' < '2'"""
        match = re.match(r"(\d+)([A-C]?)", item_number)
        number, letter = match.group(1), match.group(2)
        return int(number) * 10 + (ord(letter) - ord("A") + 1 if letter else 0)

    def _section_title(self, form: str, part: int, item_number: str) -> str:
        """Standard title for an Item; 10-Q titles are prefixed with the Part"""
        if form.upper().startswith("10-Q"):
            titles = TEN_Q_PART_I_TITLES if part == 1 else TEN_Q_PART_II_TITLES
            part_name = "Part I" if part == 1 else "Part II"
            return f"{part_name}, {titles.get(item_number, f'Item {item_number}')}"
        return TEN_K_ITEM_TITLES.get(item_number, f"Item {item_number}")

    def split_into_items(
        self, content: str, form: str
    ) -> List[Tuple[Optional[Section], List[str]]]:
        """
        Split a filing into (Section, lines) pairs, one per Item.

        Lines before the first Item heading (cover page, table of contents) are
        dropped. In a 10-Q, Item numbers restart in Part II; when the Item number
        goes backwards we switch to Part II.
        """
        is_10q = form.upper().startswith("10-Q")
        items: List[Tuple[Optional[Section], List[str]]] = []
        seen = set()
        part = 1
        last_order = -1

        for line in content.split("\n"):
            # Strip running page headers ("### Item 2 # ITEM 2. MANAGEMENT...")
            # but keep the text that follows them
            while RUNNING_HEADER_RE.match(line):
                line = RUNNING_HEADER_RE.sub("", line, count=1)
                line = re.sub(r"^#+\s*", "", line)

            item_number = self._match_item_heading(line)
            if item_number:
                order = self._item_order(item_number)
                if is_10q and order <= last_order and part == 1:
                    part = 2
                key = (part, item_number)
                if key not in seen:
                    seen.add(key)
                    last_order = order
                    section = Section(
                        item_number=item_number,
                        title=self._section_title(form, part, item_number),
                    )
                    items.append((section, []))
                    continue

            if not items or self._is_noise(line):
                continue
            items[-1][1].append(line)

        # If no Items found, treat the entire content as one section
        if not items:
            lines = [l for l in content.split("\n") if not self._is_noise(l)]
            items.append((None, lines))
        return items

    def split_blocks(
        self, lines: List[str]
    ) -> Tuple[List[str], List[Tuple[List[str], List[str]]]]:
        """
        Separate prose paragraphs from Markdown tables.

        Each table comes with its title lines: the short lines right above it
        (e.g. "Consolidated Statements of Income", "(In millions)"), which say
        what the numbers are. They also stay in the prose.
        """
        paragraphs: List[str] = []
        tables: List[Tuple[List[str], List[str]]] = []
        current_table: List[str] = []
        recent_short: List[str] = []  # short lines since the last long paragraph or table

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("|"):
                if not current_table:
                    title = recent_short[-MAX_TABLE_TITLE_LINES:]
                current_table.append(stripped)
                continue
            if current_table:
                tables.append((title, current_table))
                current_table, recent_short = [], []
            if stripped:
                paragraphs.append(stripped)
                if len(md_to_plain(stripped).split()) <= MAX_TABLE_TITLE_WORDS:
                    recent_short.append(stripped)
                else:
                    recent_short = []
        if current_table:
            tables.append((title, current_table))

        # Keep only real tables: header + separator + at least one data row
        tables = [(title, t) for title, t in tables if len(t) >= 3]
        return paragraphs, tables

    def process_filing_document(self, file_path: str) -> Tuple[Filing, List[FilingChunk]]:
        """
        Process an SEC filing saved by scripts/download_filings.py:
        <FORM>_<PERIOD>_<ACCESSION>.md with a sibling .json holding the metadata
        (ticker, company, form, period_of_report, filing_date, accession_no, url).
        """
        content = self.read_file(file_path)
        metadata_path = os.path.splitext(file_path)[0] + ".json"
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata: Dict = json.load(file)

        # Create filing object with accession number as ID
        filing = Filing(
            filing_id=metadata["accession_no"],
            ticker=metadata["ticker"],
            company=metadata["company"],
            form=metadata["form"],
            period_of_report=metadata["period_of_report"],
            filing_date=metadata.get("filing_date"),
            sector=metadata.get("sector"),
            filing_link=metadata.get("url"),
        )

        filing_chunks = []
        chunk_counter = 0

        for section, lines in self.split_into_items(content, filing.form):
            if section:
                filing.sections.append(section)
            item_label = f"Item {section.item_number} {section.title}" if section else ""

            paragraphs, tables = self.split_blocks(lines)
            pieces = [(text, False) for text in self.chunk_paragraphs(paragraphs)]
            for title, table in tables:
                prefix = "\n\n".join(title) + "\n\n" if title else ""
                pieces.extend((prefix + text, True) for text in self.chunk_table(table))

            for raw_text, is_table in pieces:
                plain = re.sub(r"\s+", " ", md_to_plain(raw_text)).strip()
                if not is_table and len(plain.split()) < MIN_PROSE_WORDS:
                    continue

                # Add filing and Item context so each chunk stands on its own
                chunk_with_context = f"{filing.title} {item_label} content: {plain}"

                filing_chunk = FilingChunk(
                    content=chunk_with_context,
                    raw_text=raw_text,
                    filing_id=filing.filing_id,
                    ticker=filing.ticker,
                    company=filing.company,
                    form=filing.form,
                    period_of_report=filing.period_of_report,
                    item_number=section.item_number if section else None,
                    section_title=section.title if section else None,
                    filing_link=filing.filing_link,
                    is_table=is_table,
                    chunk_index=chunk_counter,
                )
                filing_chunks.append(filing_chunk)
                chunk_counter += 1

        return filing, filing_chunks
