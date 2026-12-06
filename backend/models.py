from typing import Dict, List, Optional

from pydantic import BaseModel


class Section(BaseModel):
    """Represents an Item (section) within a filing, e.g. Item 7"""

    item_number: str  # Item number as printed in the filing ("1", "1A", "7", ...)
    title: str  # Section title, e.g. "Management's Discussion and Analysis..."


class Filing(BaseModel):
    """Represents a complete SEC filing (10-K or 10-Q) with its sections"""

    filing_id: str  # SEC accession number (used as unique identifier)
    ticker: str  # Stock ticker, e.g. "GOOGL"
    company: str  # Company name, e.g. "Alphabet Inc. (Class A)"
    form: str  # Filing type: "10-K" or "10-Q"
    period_of_report: str  # Fiscal period end date, e.g. "2025-12-31"
    filing_date: Optional[str] = None  # Date the filing was submitted to the SEC
    sector: Optional[str] = None  # GICS sector (optional metadata)
    filing_link: Optional[str] = None  # URL of the original filing on sec.gov
    sections: List[Section] = []  # List of Items in this filing

    @property
    def title(self) -> str:
        """Human-readable filing title, e.g. 'Alphabet Inc. 10-K (2025-12-31)'"""
        return f"{self.company} {self.form} ({self.period_of_report})"


class FilingChunk(BaseModel):
    """Represents a text chunk from a filing for vector storage"""

    content: str  # Text used for search (with company / item context prefix)
    raw_text: str  # Original passage text (used to build the citation link)
    filing_id: str  # Which filing this chunk belongs to
    ticker: str  # Ticker of the filing's company
    company: str  # Company name
    form: str  # Filing type
    period_of_report: str  # Fiscal period end date
    item_number: Optional[str] = None  # Which Item this chunk is from
    section_title: Optional[str] = None  # Title of that Item
    filing_link: Optional[str] = None  # URL of the original filing
    is_table: bool = False  # True if the chunk is a table
    chunk_index: int  # Position of this chunk in the document
