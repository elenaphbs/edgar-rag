import os
import sys

import pytest

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from citation import cite, md_to_plain, prose_lines, quote_fragment, text_fragment

ALPHABET_URL = "https://www.sec.gov/Archives/edgar/data/1652044/000165204426000018/goog-20251231.htm"


class TestTextFragment:
    """Test cases for text_fragment (Text Fragment '#:~:text=' builder)"""

    def test_short_passage_exact_match(self):
        """Test a short single-line passage is matched exactly (no start,end pair)"""
        assert text_fragment("Google Cloud revenues increased") == (
            "#:~:text=Google%20Cloud%20revenues%20increased"
        )

    def test_percent_encodes_reserved_characters(self):
        """Test '-', ',' and '&' are percent-encoded (reserved by Text Fragment syntax)"""
        fragment = text_fragment("Form 10-K, Research & Development")

        assert fragment == "#:~:text=Form%2010%2DK%2C%20Research%20%26%20Development"
        # Only the syntax characters themselves may appear unencoded
        payload = fragment[len("#:~:text=") :]
        assert "-" not in payload
        assert "," not in payload
        assert "&" not in payload

    def test_reserved_characters_in_start_end_anchors(self):
        """Test encoding also applies to both anchors of a long passage"""
        passage = (
            "Revenues from Google Services, including Search & other, increased year-over-year "
            "as advertisers increased spending on our platforms, with paid clicks up 5%-6%."
        )
        fragment = text_fragment(passage)

        start, end = fragment[len("#:~:text=") :].split(",")
        assert start == "Revenues%20from%20Google%20Services%2C%20including%20Search"
        assert end == "platforms%2C%20with%20paid%20clicks%20up%205%25%2D6%25."

    def test_returns_empty_for_table_only_passage(self):
        """Test a passage with only a table has no fragment (cells break text matching)"""
        table = (
            "| | 2024 | 2025 |\n"
            "| --- | --- | --- |\n"
            "| Google Cloud | $43,229 | $58,692 |\n"
        )
        assert prose_lines(table) == []
        assert text_fragment(table) == ""

    def test_returns_empty_for_empty_passage(self):
        """Test an empty passage has no fragment"""
        assert text_fragment("") == ""

    def test_prefers_long_lines_for_anchors(self):
        """Test lines with >= 6 words are preferred over short headings"""
        passage = (
            "## Executive Overview\n"
            "\n"
            "Alphabet's total revenues were driven by growth across Google Services and Google Cloud.\n"
            "\n"
            "| Google Cloud | $43,229 | $58,692 |\n"
            "\n"
            "Operating income increased as revenue growth outpaced the increase in costs.\n"
            "See Note 15\n"
        )
        fragment = text_fragment(passage)

        # Short heading / trailing line are skipped as anchors
        assert "Executive" not in fragment
        assert "Note%2015" not in fragment
        assert fragment == (
            "#:~:text=Alphabet%27s%20total%20revenues%20were%20driven%20by,"
            "growth%20outpaced%20the%20increase%20in%20costs."
        )

    def test_falls_back_to_short_lines_when_no_long_line(self):
        """Test short lines are still used when no line has >= 6 words"""
        passage = "## Executive Overview\n\nSee Note 15"
        fragment = text_fragment(passage)

        assert fragment == "#:~:text=Executive%20Overview,See%20Note%2015"

    def test_long_single_line_uses_start_and_end(self):
        """Test a single line longer than 12 words uses first/last 6 words"""
        passage = (
            "Google Cloud revenues increased driven by growth in AI infrastructure "
            "and Google Cloud Platform."
        )
        assert text_fragment(passage) == (
            "#:~:text=Google%20Cloud%20revenues%20increased%20driven%20by,"
            "AI%20infrastructure%20and%20Google%20Cloud%20Platform."
        )

    def test_strips_markdown_before_anchoring(self):
        """Test Markdown escapes, bold markers and links don't leak into anchors"""
        passage = "**Google Cloud** revenues were \\$58\\.7 billion, see [Note 2](#note2)"

        assert md_to_plain(passage) == (
            "Google Cloud revenues were $58.7 billion, see Note 2"
        )
        fragment = text_fragment(passage)
        assert "%2A" not in fragment  # no '*'
        assert "%5C" not in fragment  # no '\'
        assert "note2" not in fragment


class TestCite:
    """Test cases for cite (label + clickable URL for a chunk)"""

    @pytest.fixture
    def chunk(self):
        return {
            "text": "Google's mission is to organize the world's information and make it universally accessible and useful.",
            "url": ALPHABET_URL,
            "company": "Alphabet Inc. (Class A)",
            "form": "10-K",
            "period_of_report": "2025-12-31",
            "section": "Item 1",
        }

    def test_label_with_section(self, chunk):
        """Test label format 'Company FORM (period), Item N'"""
        assert cite(chunk)["label"] == "Alphabet Inc. (Class A) 10-K (2025-12-31), Item 1"

    def test_label_without_section(self, chunk):
        """Test label omits the Item when there is no section"""
        chunk["section"] = None
        assert cite(chunk)["label"] == "Alphabet Inc. (Class A) 10-K (2025-12-31)"

        del chunk["section"]
        assert cite(chunk)["label"] == "Alphabet Inc. (Class A) 10-K (2025-12-31)"

    def test_url_is_base_url_plus_fragment(self, chunk):
        """Test url = filing url + text fragment of the passage"""
        result = cite(chunk)

        assert result["url"] == ALPHABET_URL + text_fragment(chunk["text"])
        assert result["url"].startswith(ALPHABET_URL + "#:~:text=")

    def test_url_for_table_passage_is_document_link(self, chunk):
        """Test a table-only passage falls back to the plain filing link"""
        chunk["text"] = "| Google Cloud | $43,229 | $58,692 |"
        assert cite(chunk)["url"] == ALPHABET_URL

    def test_markdown_link(self, chunk):
        """Test the Markdown link combines label and url"""
        result = cite(chunk)
        assert result["markdown"] == f"[{result['label']}]({result['url']})"


class TestQuoteFragment:
    """Highlight the verifier's quote: it must appear inside one line or one table cell"""

    SIGNATURES = (
        "| Name /s/ John Ternus | Title Chief Executive Officer and Director | Date November 3, 2026 |\n"
        "| --- | --- | --- |\n| JOHN TERNUS |  |  |"
    )

    def test_quote_in_a_table_cell(self):
        assert quote_fragment("John Ternus", self.SIGNATURES) == "#:~:text=John%20Ternus"

    def test_quote_in_prose(self):
        text = "Free cash flow is cash flow from operations reduced by purchases of property\\."
        assert quote_fragment("cash flow from operations", text) == "#:~:text=cash%20flow%20from%20operations"

    def test_quote_spanning_cells_is_rejected(self):
        """A Text Fragment cannot match across table cells"""
        assert quote_fragment("John Ternus Title Chief", self.SIGNATURES) == ""

    def test_quote_not_in_text(self):
        assert quote_fragment("Tim Cook", self.SIGNATURES) == ""

    def test_whitespace_and_case_are_normalized(self):
        assert quote_fragment("john  TERNUS", self.SIGNATURES) == "#:~:text=john%20TERNUS"

    def test_markdown_escapes_are_removed(self):
        text = "Net sales were $478,834 million in 2026\\. That was up 15\\%\\."
        assert quote_fragment("$478,834 million in 2026.", text) == "#:~:text=%24478%2C834%20million%20in%202026."

    def test_empty_quote(self):
        assert quote_fragment("  ", self.SIGNATURES) == ""
