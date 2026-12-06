import json
import os
import sys

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from document_processor import DocumentProcessor

SAMPLE_METADATA = {
    "ticker": "GOOGL",
    "company": "Alphabet Inc. (Class A)",
    "cik": 1652044,
    "sector": "Communication Services",
    "form": "10-K",
    "period_of_report": "2025-12-31",
    "filing_date": "2026-02-05",
    "accession_no": "0001652044-26-000018",
    "url": "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm",
}

# Mimics edgartools output: cover page, TOC table, page noise, bold / heading / table-row Item headings
SAMPLE_10K = """# UNITED STATES SECURITIES AND EXCHANGE COMMISSION

### FORM 10-K

### TABLE OF CONTENTS

|  |  | Page |
| --- | --- | --- |
| Item 1. | Business | 3 |
| Item 1A. | Risk Factors | 9 |
| Item 7. | Management's Discussion and Analysis | 28 |

2\\.

| Table of Contents | Alphabet Inc. |

# PART I

**ITEM 1\\.** **BUSINESS**

**Overview**

Google's mission is to organize the world's information and make it universally accessible and useful\\. We generate revenues primarily by delivering relevant, cost\\-effective online advertising\\.

### Item 1 Running page header text that should not start a new item because it has no period after the number and it continues the prose of the business section\\.

| Item 1A. | Risk Factors |
| --- | --- |

Our operations and financial results are subject to various risks and uncertainties, including those described below, which could adversely affect our business\\.

23\\.

| Table of Contents | Alphabet Inc. |

### ITEM 7.

**MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS**

Google Cloud revenues increased primarily driven by growth in Google Cloud Platform, including AI infrastructure and generative AI solutions\\.

| (in millions) | 2024 | 2025 |
| --- | --- | --- |
| Google Cloud | $43,229 | $58,692 |
| Google Services | $304,930 | $338,450 |
| Total revenues | $350,018 | $402,836 |
"""

SAMPLE_10Q = """# PART I

# Item 1. Financial Statements

The accompanying unaudited condensed consolidated financial statements have been prepared in accordance with GAAP for interim financial information\\.

# Item 2. Management's Discussion and Analysis

Revenues grew during the quarter compared to the same quarter of the prior fiscal year, driven by advertising and cloud\\.

# PART II

# Item 1. Legal Proceedings

For a description of our material pending legal proceedings, please see the litigation note in the financial statements\\.

# Item 1A. Risk Factors

There have been no material changes to the risk factors disclosed in our most recent annual report on Form 10\\-K\\.
"""


@pytest.fixture
def filing_files(tmp_path):
    """Write a sample filing (.md + .json) to a temp folder and return a factory"""

    def _write(markdown: str, form: str = "10-K"):
        meta = dict(SAMPLE_METADATA, form=form)
        md_path = tmp_path / f"{form}_sample.md"
        md_path.write_text(markdown, encoding="utf-8")
        (tmp_path / f"{form}_sample.json").write_text(json.dumps(meta))
        return str(md_path)

    return _write


@pytest.fixture
def processor():
    return DocumentProcessor(chunk_size=1500, chunk_overlap=200)


class TestDocumentProcessor:
    """Test cases for DocumentProcessor on SEC filings"""

    def test_filing_metadata_from_json(self, processor, filing_files):
        """Filing fields come from the sibling metadata JSON"""
        filing, _ = processor.process_filing_document(filing_files(SAMPLE_10K))

        assert filing.filing_id == "0001652044-26-000018"
        assert filing.ticker == "GOOGL"
        assert filing.form == "10-K"
        assert filing.period_of_report == "2025-12-31"
        assert filing.filing_link.startswith("https://www.sec.gov/")

    def test_detects_items_skipping_toc_and_running_headers(
        self, processor, filing_files
    ):
        """Items found once each, in order; TOC rows and 'Item 1' page headers ignored"""
        filing, _ = processor.process_filing_document(filing_files(SAMPLE_10K))

        assert [s.item_number for s in filing.sections] == ["1", "1A", "7"]
        assert filing.sections[0].title == "Business"
        assert filing.sections[2].title.startswith("Management")

    def test_cover_page_and_toc_are_dropped(self, processor, filing_files):
        """Nothing before the first Item becomes a chunk"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        all_text = " ".join(c.raw_text for c in chunks)
        assert "SECURITIES AND EXCHANGE COMMISSION" not in all_text
        assert "| Page |" not in all_text

    def test_page_noise_removed(self, processor, filing_files):
        """Page numbers and 'Table of Contents' running headers are removed"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        all_text = "\n".join(c.raw_text for c in chunks)
        assert "Table of Contents" not in all_text
        assert "\n23\\.\n" not in all_text

    def test_chunks_carry_item_and_context_prefix(self, processor, filing_files):
        """Each chunk knows its Item and its search content has company context"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        cloud = [c for c in chunks if "Google Cloud revenues increased" in c.raw_text]
        assert len(cloud) == 1
        assert cloud[0].item_number == "7"
        assert cloud[0].content.startswith("Alphabet Inc. (Class A) 10-K (2025-12-31)")
        assert "Item 7" in cloud[0].content

    def test_running_header_prefix_stripped_but_text_kept(
        self, processor, filing_files
    ):
        """'### Item 1 <text>' keeps the text in Item 1 without the header"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        item1 = " ".join(c.raw_text for c in chunks if c.item_number == "1")
        assert "Running page header text" in item1
        assert "### Item 1 Running" not in item1

    def test_tables_become_separate_chunks(self, processor, filing_files):
        """Markdown tables are their own chunks with rows intact"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        tables = [c for c in chunks if c.is_table]
        assert len(tables) == 1
        assert "| Google Cloud | $43,229 | $58,692 |" in tables[0].raw_text
        assert tables[0].item_number == "7"
        prose = [c for c in chunks if not c.is_table]
        assert all("$58,692" not in c.raw_text for c in prose)

    def test_table_keeps_its_title_lines(self, processor, filing_files):
        """Short title lines right above a table (statement name, units) stay with the table,
        so the table can be found by search and its units are known"""
        md = (
            "**ITEM 8\\.** **FINANCIAL STATEMENTS**\n\n"
            "Report of the independent auditors, which covers the consolidated financial statements listed below in full\\.\n\n"
            "**NVIDIA Corporation and Subsidiaries**\n\n"
            "**Consolidated Statements of Income**\n\n"
            "**\\(In millions, except per share data\\)**\n\n"
            "|  | Year Ended Jan 25, 2026 | Year Ended Jan 26, 2025 |\n| --- | --- | --- |\n"
            "| Revenue | $ | 215,938 | $ | 130,497 |\n"
        )
        _, chunks = processor.process_filing_document(filing_files(md))

        table = next(c for c in chunks if c.is_table)
        assert "Consolidated Statements of Income" in table.content
        assert "In millions" in table.content
        assert "Consolidated Statements of Income" in table.raw_text
        assert table.raw_text.rstrip().endswith("| Revenue | $ | 215,938 | $ | 130,497 |")
        assert "Report of the independent auditors" not in table.raw_text

    def test_table_after_long_prose_has_no_title(self, processor, filing_files):
        """A long sentence above a table is prose, not a title"""
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        table = next(c for c in chunks if c.is_table)
        assert table.raw_text.startswith("| (in millions) | 2024 | 2025 |")

    def test_long_table_split_with_header_repeated(self, processor, filing_files):
        """A table longer than the chunk size is split by rows, header repeated"""
        rows = "\n".join(f"| Line item {i} | ${i},000 | ${i},500 |" for i in range(200))
        md = (
            "**ITEM 8\\.** **FINANCIAL STATEMENTS**\n\n"
            "| (in millions) | 2024 | 2025 |\n| --- | --- | --- |\n" + rows + "\n"
        )
        _, chunks = processor.process_filing_document(filing_files(md))

        tables = [c for c in chunks if c.is_table]
        assert len(tables) > 1
        for t in tables:
            assert t.raw_text.startswith("| (in millions) | 2024 | 2025 |")
            assert len(t.raw_text) <= 1500 * 2

    def test_chunk_indexes_sequential(self, processor, filing_files):
        _, chunks = processor.process_filing_document(filing_files(SAMPLE_10K))

        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_10q_parts_infer_part_ii(self, processor, filing_files):
        """10-Q Item numbers restart in Part II; sections record the part"""
        filing, chunks = processor.process_filing_document(
            filing_files(SAMPLE_10Q, form="10-Q")
        )

        assert [s.item_number for s in filing.sections] == ["1", "2", "1", "1A"]
        assert filing.sections[2].title == "Part II, Legal Proceedings"
        legal = [c for c in chunks if "pending legal proceedings" in c.raw_text]
        assert legal[0].section_title == "Part II, Legal Proceedings"

    def test_prose_chunks_respect_size(self, processor, filing_files):
        """Long prose is split into chunks no longer than the chunk size"""
        para = "Revenue grew because demand for cloud services increased. " * 30
        md = "**ITEM 7\\.** **MD&A**\n\n" + "\n\n".join([para] * 6)
        _, chunks = processor.process_filing_document(filing_files(md))

        assert len(chunks) > 1
        assert all(len(c.raw_text) <= 1500 + 200 for c in chunks)

    def test_chunk_text_still_available(self, processor):
        """The sentence chunker from the original codebase still works"""
        chunks = processor.chunk_text("First sentence. Second sentence. Third one.")
        assert chunks == ["First sentence. Second sentence. Third one."]
