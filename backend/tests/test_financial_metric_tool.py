"""get_financial_metric tool and source tracking across tools"""

import os
import sys
from unittest.mock import Mock

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from financial_facts import METRICS, FinancialFactStore
from search_tools import FinancialMetricTool, ToolManager

META_URL = "https://www.sec.gov/Archives/edgar/data/1326801/000132680126000050/meta-20260930.htm"


def record(value=64_601_000_000, end="2026-09-30", start="2026-07-01", linked=True):
    return {"ticker": "META", "company": "Meta Platforms", "form": "10-Q",
            "period_of_report": "2026-09-30", "accession": "0001326801-26-000050",
            "metric": "revenue", "concept": "Revenues", "value": value, "unit": "USD",
            "start": start, "end": end, "period_type": "quarter", "fy": 2026, "fp": "Q3",
            "citation": {"label": "Meta Platforms 10-Q (2026-09-30), Item 1 (table)",
                         "url": META_URL + ("#:~:text=STATEMENTS" if linked else ""), "linked": linked}}


@pytest.fixture
def store():
    vector_store = Mock()
    vector_store._resolve_company_name.side_effect = lambda name: "META" if "meta" in name.lower() else None
    return vector_store


@pytest.fixture
def tool(store):
    facts = FinancialFactStore([record(), record(value=51_242_000_000, end="2025-09-30", start="2025-07-01")])
    return FinancialMetricTool(store, facts)


class TestDefinition:
    def test_name_and_required(self, tool):
        d = tool.get_tool_definition()
        assert d["name"] == "get_financial_metric"
        assert d["input_schema"]["required"] == ["company_name", "metric"]

    def test_metric_enum_is_the_mapping(self, tool):
        props = tool.get_tool_definition()["input_schema"]["properties"]
        assert props["metric"]["enum"] == list(METRICS)

    def test_says_revenue_is_total_revenue(self, tool):
        """Retailers' 'net sales' exclude membership fees: those go to search_filings"""
        assert "net sales" in tool.get_tool_definition()["description"]


class TestExecute:
    def test_returns_one_line_per_period_latest_first(self, tool):
        out = tool.execute(company_name="Meta", metric="revenue", form_type="10-Q")
        lines = out.splitlines()[:-1]
        assert len(lines) == 2
        assert "three months ended 2026-09-30: $64,601 million" in lines[0]
        assert "2025-09-30: $51,242 million" in lines[1]

    def test_says_other_periods_are_not_available(self, tool):
        """Qwen answered Apple's fiscal 2015 net sales from a list of 2024-2026 values"""
        out = tool.execute(company_name="Meta", metric="revenue", form_type="10-Q")
        assert out.splitlines()[-1] == ("Only these periods are available. If the question asks for "
                                        "another period, answer that it was not found in the filings.")

    def test_records_the_table_citation(self, tool):
        tool.execute(company_name="Meta", metric="revenue", form_type="10-Q")
        assert tool.last_sources == ["Meta Platforms 10-Q (2026-09-30), Item 1 (table)"]
        assert tool.last_source_links == [META_URL + "#:~:text=STATEMENTS"]

    def test_unknown_company(self, tool):
        assert "No company found matching 'Acme'" in tool.execute(company_name="Acme", metric="revenue")

    def test_company_not_in_the_knowledge_base(self, store, tool):
        """The store's resolution rejects 'Netflix' (its closest catalog match is another company)"""
        store._resolve_company_name.side_effect = lambda name: None
        out = tool.execute(company_name="Netflix", metric="revenue")
        assert "No company found matching 'Netflix'. It is not in the knowledge base." == out
        assert tool.last_sources == []

    def test_no_fact_points_to_search(self, tool):
        out = tool.execute(company_name="Meta", metric="net_income", form_type="10-Q")
        assert "search_filings" in out
        assert tool.last_sources == []

    def test_unknown_metric(self, tool):
        assert "search_filings" in tool.execute(company_name="Meta", metric="ebitda")


class TestToolManagerSources:
    def test_sources_of_all_tools_are_merged(self, tool):
        other = Mock()
        other.get_tool_definition.return_value = {"name": "search_filings"}
        other.last_sources = ["Meta Platforms 10-Q (2026-09-30), Item 2"]
        other.last_source_links = [META_URL + "#:~:text=growth"]
        manager = ToolManager()
        manager.register_tool(other)
        manager.register_tool(tool)
        tool.execute(company_name="Meta", metric="revenue", form_type="10-Q")
        assert manager.get_last_sources() == ["Meta Platforms 10-Q (2026-09-30), Item 2",
                                              "Meta Platforms 10-Q (2026-09-30), Item 1 (table)"]
        assert len(manager.get_last_source_links()) == 2


def test_records_the_fact_line_for_verification(tool):
    """The verifier reads the fact line; its link keeps highlighting the printed figure (no url to re-anchor)"""
    tool.execute(company_name="Meta", metric="revenue", form_type="10-Q")
    assert "$64,601 million" in tool.last_source_texts[0]
    assert tool.last_source_urls == [None]
