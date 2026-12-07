"""Standard financial figures from XBRL company facts (financial_facts.py)"""

from types import SimpleNamespace

import pytest

from financial_facts import (
    FinancialFactStore,
    classify_period,
    extract_facts,
    format_fact,
    pick_chunk,
    table_values,
    value_fragment,
)

ACCN = "0001326801-26-000050"  # the filing in the knowledge base
OTHER = "0001326801-25-000099"  # an earlier filing


def entry(val, end, start=None, accn=ACCN, form="10-Q", fy=2026, fp="Q3"):
    e = {"val": val, "end": end, "accn": accn, "form": form, "fy": fy, "fp": fp}
    if start:
        e["start"] = start
    return e


def companyfacts(concepts):
    """Minimal companyfacts JSON: {concept: {unit: [entries]}}"""
    return {"facts": {"us-gaap": {c: {"units": units} for c, units in concepts.items()}}}


class TestClassifyPeriod:
    def test_instant(self):
        assert classify_period(None, "2026-09-30") == "instant"

    def test_quarter(self):
        assert classify_period("2026-07-01", "2026-09-30") == "quarter"

    def test_year_to_date(self):
        assert classify_period("2026-01-01", "2026-09-30") == "ytd"
        assert classify_period("2026-01-01", "2026-06-30") == "ytd"

    def test_annual(self):
        assert classify_period("2025-09-28", "2026-09-26") == "annual"


class TestExtractFacts:
    def test_keeps_only_the_filing_accession(self):
        cf = companyfacts({"Revenues": {"USD": [
            entry(64_601_000_000, "2026-09-30", "2026-07-01"),
            entry(51_242_000_000, "2025-09-30", "2025-07-01", accn=OTHER),
        ]}})
        facts = extract_facts(cf, ACCN)
        assert [(f["metric"], f["value"]) for f in facts] == [("revenue", 64_601_000_000)]

    def test_comparative_periods_of_the_same_filing_are_kept(self):
        cf = companyfacts({"Revenues": {"USD": [
            entry(64_601_000_000, "2026-09-30", "2026-07-01"),
            entry(51_242_000_000, "2025-09-30", "2025-07-01"),
        ]}})
        assert len(extract_facts(cf, ACCN)) == 2

    def test_first_concept_with_data_wins(self):
        cf = companyfacts({
            "Revenues": {"USD": [entry(1_000_000, "2026-09-30", "2026-07-01", accn=OTHER)]},
            "RevenueFromContractWithCustomerExcludingAssessedTax": {
                "USD": [entry(64_601_000_000, "2026-09-30", "2026-07-01")]},
        })
        (fact,) = extract_facts(cf, ACCN)
        assert fact["concept"] == "RevenueFromContractWithCustomerExcludingAssessedTax"

    def test_fields(self):
        cf = companyfacts({"Revenues": {"USD": [entry(64_601_000_000, "2026-09-30", "2026-07-01")]}})
        (fact,) = extract_facts(cf, ACCN)
        assert fact == {"metric": "revenue", "concept": "Revenues", "value": 64_601_000_000,
                        "unit": "USD", "start": "2026-07-01", "end": "2026-09-30",
                        "period_type": "quarter", "fy": 2026, "fp": "Q3"}

    def test_instant_metric(self):
        cf = companyfacts({"Assets": {"USD": [entry(300_000_000_000, "2026-09-30")]}})
        (fact,) = extract_facts(cf, ACCN)
        assert (fact["metric"], fact["period_type"], fact["start"]) == ("total_assets", "instant", None)

    def test_eps_uses_per_share_unit(self):
        cf = companyfacts({"EarningsPerShareDiluted": {"USD/shares": [entry(7.25, "2026-09-30", "2026-07-01")]}})
        (fact,) = extract_facts(cf, ACCN)
        assert (fact["metric"], fact["unit"], fact["value"]) == ("eps_diluted", "USD/shares", 7.25)

    def test_duplicate_entries_collapse(self):
        e = entry(64_601_000_000, "2026-09-30", "2026-07-01")
        cf = companyfacts({"Revenues": {"USD": [e, dict(e)]}})
        assert len(extract_facts(cf, ACCN)) == 1


class TestTableValues:
    def test_millions_then_thousands(self):
        assert table_values({"value": 64_601_000_000, "unit": "USD"}) == ["64,601", "64,601,000"]

    def test_per_share(self):
        assert table_values({"value": 7.25, "unit": "USD/shares"}) == ["7.25"]

    def test_negative_uses_the_absolute_value(self):
        """Tables print losses as (1,234)"""
        assert table_values({"value": -1_234_000_000, "unit": "USD"}) == ["1,234", "1,234,000"]


def chunk(raw_text, is_table=True, item_number="1", chunk_index=0):
    return SimpleNamespace(raw_text=raw_text, is_table=is_table, item_number=item_number,
                           chunk_index=chunk_index)


class TestPickChunk:
    def test_finds_the_table_with_the_value(self):
        chunks = [chunk("| Costs | 10,000 |", chunk_index=1), chunk("| Revenue | $ | 64,601 |", chunk_index=2)]
        assert pick_chunk(["64,601"], chunks).chunk_index == 2

    def test_ignores_prose(self):
        chunks = [chunk("Revenue was $64,601 million.", is_table=False)]
        assert pick_chunk(["64,601"], chunks) is None

    def test_whole_cell_match_only(self):
        """'4,601' must not match inside '64,601'"""
        assert pick_chunk(["4,601"], [chunk("| Revenue | 64,601 |")]) is None

    def test_prefers_a_statements_table(self):
        chunks = [
            chunk("Revenue by geography\n| US | 64,601 |", item_number="2", chunk_index=5),
            chunk("CONDENSED CONSOLIDATED STATEMENTS OF INCOME\n| Revenue | 64,601 |", chunk_index=9),
        ]
        assert pick_chunk(["64,601"], chunks).chunk_index == 9

    def test_falls_back_to_the_next_scale(self):
        chunks = [chunk("(In thousands)\n| Revenue | 64,601,000 |")]
        assert pick_chunk(["64,601", "64,601,000"], chunks) is chunks[0]

    def test_prefers_a_table_outside_mdna(self):
        """An Item 7 (MD&A) table loses to the statement in Item 8, even without the word STATEMENTS"""
        chunks = [chunk("Net sales by category\n| Total | 64,601 |", item_number="7", chunk_index=1),
                  chunk("(In millions)\n| Total net sales | 64,601 |", item_number="8", chunk_index=9)]
        assert pick_chunk(["64,601"], chunks).chunk_index == 9

    def test_prefers_a_table_with_a_title(self):
        """A table without a title line gets no highlight anchor in its citation"""
        chunks = [chunk("| Revenue | 64,601 |", chunk_index=1),
                  chunk("(In millions)\n| Revenue | 64,601 |", chunk_index=9)]
        assert pick_chunk(["64,601"], chunks).chunk_index == 9

    def test_value_in_parentheses(self):
        assert pick_chunk(["1,234"], [chunk("| Net loss | $ | (1,234) |")]) is not None

    def test_earliest_chunk_breaks_ties(self):
        chunks = [chunk("| Revenue | 64,601 |", chunk_index=7), chunk("| Revenue | 64,601 |", chunk_index=3)]
        assert pick_chunk(["64,601"], chunks).chunk_index == 3


def record(metric="revenue", value=64_601_000_000, end="2026-09-30", start="2026-07-01",
           period_type="quarter", form="10-Q", ticker="META", citation=None):
    return {"ticker": ticker, "company": "Meta Platforms, Inc.", "form": form,
            "period_of_report": "2026-09-30", "accession": ACCN, "metric": metric,
            "concept": "Revenues", "value": value, "unit": "USD", "start": start, "end": end,
            "period_type": period_type, "fy": 2026, "fp": "Q3", "citation": citation}


class TestStore:
    @pytest.fixture
    def store(self):
        return FinancialFactStore([
            record(),
            record(value=51_242_000_000, end="2025-09-30", start="2025-07-01"),
            record(value=178_904_000_000, start="2026-01-01", period_type="ytd"),
            record(value=200_966_000_000, end="2025-12-31", start="2025-01-01",
                   period_type="annual", form="10-K"),
        ])

    def test_current_period_first(self, store):
        facts = store.lookup("META", "revenue", form_type="10-Q", period="quarter")
        assert [f["value"] for f in facts] == [64_601_000_000, 51_242_000_000]

    def test_period_defaults_from_form(self, store):
        assert store.lookup("META", "revenue", form_type="10-K")[0]["value"] == 200_966_000_000
        assert store.lookup("META", "revenue", form_type="10-Q")[0]["period_type"] == "quarter"

    def test_no_form_prefers_annual(self, store):
        assert store.lookup("META", "revenue")[0]["form"] == "10-K"

    def test_unknown_metric_or_company(self, store):
        assert store.lookup("META", "net_income") == []
        assert store.lookup("AAPL", "revenue") == []

    def test_at_most_three(self):
        recs = [record(end=f"20{y}-09-30", start=f"20{y}-07-01") for y in (22, 23, 24, 25, 26)]
        assert len(FinancialFactStore(recs).lookup("META", "revenue", form_type="10-Q")) == 3


class TestFormatFact:
    def test_quarter_in_millions(self):
        assert format_fact(record()) == (
            "Meta Platforms, Inc. revenue, three months ended 2026-09-30: $64,601 million "
            "(XBRL us-gaap:Revenues, 10-Q for period 2026-09-30)")

    def test_annual_and_instant(self):
        assert "fiscal year ended 2025-12-31" in format_fact(record(end="2025-12-31", start="2025-01-01", period_type="annual", form="10-K"))
        assert "as of 2026-09-30" in format_fact(record(metric="total_assets", start=None, period_type="instant"))

    def test_year_to_date(self):
        assert "nine months ended 2026-09-30" in format_fact(record(start="2026-01-01", period_type="ytd"))

    def test_per_share(self):
        r = record(metric="eps_diluted", value=7.25)
        r["unit"] = "USD/shares"
        assert "$7.25 per share" in format_fact(r)


class TestValueFragment:
    """Citation highlight: the figure as printed in the filing"""

    def test_millions(self):
        doc = "| Total net sales | 478,834 | | 416,161 |"
        assert value_fragment({"value": 478_834_000_000, "unit": "USD"}, doc) == "#:~:text=478%2C834"

    def test_thousands_when_millions_not_printed(self):
        doc = "(In thousands) | Revenue | 64,601,000 |"
        assert value_fragment({"value": 64_601_000_000, "unit": "USD"}, doc) == "#:~:text=64%2C601%2C000"

    def test_per_share(self):
        assert value_fragment({"value": 7.25, "unit": "USD/shares"}, "| Diluted | $ | 7.25 |") == "#:~:text=7.25"

    def test_not_inside_a_longer_number(self):
        """'478,834' inside '1,478,834' is not the figure"""
        assert value_fragment({"value": 478_834_000_000, "unit": "USD"}, "| Total | 1,478,834 |") == ""

    def test_not_found(self):
        assert value_fragment({"value": 478_834_000_000, "unit": "USD"}, "no numbers here") == ""

    def test_negative_value_highlights_the_digits(self):
        assert value_fragment({"value": -1_234_000_000, "unit": "USD"}, "| Net loss | (1,234) |") == "#:~:text=1%2C234"
