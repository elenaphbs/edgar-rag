"""
Standard financial figures from XBRL company facts.

Every number in a 10-K / 10-Q is tagged in XBRL with a concept (us-gaap:Revenues),
a period and the accession number of the filing that reports it. SEC publishes
them per company at data.sec.gov/api/xbrl/companyfacts/CIK##########.json.
For a few standard metrics we look the figure up by these fields instead of
having the LLM read it from a table, and link it to the table chunk that prints
it, so the citation highlights that table (scripts/build_facts.py builds the
records offline; FinancialFactStore serves them to the get_financial_metric tool).

Only facts without dimensions are in companyfacts: segment or geographic figures
and company-specific concepts are left to text search.
"""

import json
import re
from datetime import date
from typing import Iterable, List, Optional

from urllib.parse import quote

from citation import prose_lines

# metric -> (us-gaap concepts to try in order, unit, label). Companies tag the same
# figure with different concepts; the first concept with data in the filing wins.
METRICS = {
    "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                 "RevenuesNetOfInterestExpense", "SalesRevenueNet"], "USD", "revenue"),
    "net_income": (["NetIncomeLoss", "ProfitLoss"], "USD", "net income"),
    "operating_income": (["OperatingIncomeLoss"], "USD", "operating income"),
    "eps_diluted": (["EarningsPerShareDiluted"], "USD/shares", "diluted earnings per share"),
    "total_assets": (["Assets"], "USD", "total assets"),
    "total_liabilities": (["Liabilities"], "USD", "total liabilities"),
    "stockholders_equity": (["StockholdersEquity"], "USD", "total stockholders' equity"),
    "cash": (["CashAndCashEquivalentsAtCarryingValue"], "USD", "cash and cash equivalents"),
    "long_term_debt": (["LongTermDebtNoncurrent", "LongTermDebt"], "USD", "long-term debt"),
    "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities"], "USD",
                            "net cash provided by operating activities"),
}

PERIOD_WORDS = {"quarter": "three months ended", "annual": "fiscal year ended", "instant": "as of"}


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def classify_period(start: Optional[str], end: str) -> str:
    """'instant' (balance sheet date), 'quarter', 'ytd' (6 or 9 months), 'annual' or 'other'"""
    if not start:
        return "instant"
    days = _days(start, end)
    if 80 <= days <= 100:
        return "quarter"
    if 170 <= days <= 190 or 260 <= days <= 285:
        return "ytd"
    if 350 <= days <= 380:
        return "annual"
    return "other"


def extract_facts(companyfacts: dict, accession: str) -> List[dict]:
    """The standard metrics that one filing reports, current and comparative periods"""
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    facts = []
    for metric, (concepts, unit, _) in METRICS.items():
        for concept in concepts:
            entries = gaap.get(concept, {}).get("units", {}).get(unit, [])
            seen, found = set(), []
            for e in entries:
                key = (e.get("start"), e["end"])
                if e.get("accn") != accession or key in seen:
                    continue
                seen.add(key)
                found.append({"metric": metric, "concept": concept, "value": e["val"], "unit": unit,
                              "start": e.get("start"), "end": e["end"],
                              "period_type": classify_period(e.get("start"), e["end"]),
                              "fy": e.get("fy"), "fp": e.get("fp")})
            if found:
                facts.extend(found)
                break
    return facts


def table_values(fact: dict) -> List[str]:
    """How the figure is printed in a table: in millions, else in thousands (absolute value)"""
    value = abs(fact["value"])
    if fact["unit"] != "USD":
        return [f"{value:.2f}"]
    return [f"{round(value / 1e6):,}", f"{round(value / 1e3):,}"]


def _number_pattern(number: str) -> str:
    """Whole number: '4,601' does not match inside '64,601', '1,234,601' or '4,601.5'
    (a browser treats '1,478,834' as one word, so a Text Fragment would not match there either)"""
    return rf"(?<![\d.,]){re.escape(number)}(?![\d,]|\.\d)"


def _contains_number(text: str, number: str) -> bool:
    return re.search(_number_pattern(number), text) is not None


def value_positions(number: str, doc: str) -> List[int]:
    """Where the printed figure appears in the filing text"""
    return [m.start() for m in re.finditer(_number_pattern(number), doc)]


def value_fragment(fact: dict, doc: str) -> str:
    """Text Fragment that highlights the figure as printed in the filing ('478,834'):
    the first printed form (millions, then thousands) found in the text, else ''"""
    for number in table_values(fact):
        if value_positions(number, doc):
            return "#:~:text=" + quote(number, safe="").replace("-", "%2D")
    return ""


MDNA_ITEMS = {"7", "2"}  # MD&A: Item 7 of a 10-K, Item 2 of a 10-Q


def _rank(chunk) -> tuple:
    """Lower is better: outside MD&A (the statements), with a title line (the citation's
    highlight anchor), titled as a statement, then the earliest"""
    return (chunk.item_number in MDNA_ITEMS, not prose_lines(chunk.raw_text),
            "STATEMENTS" not in chunk.raw_text.upper(), chunk.chunk_index)


def pick_chunk(values: List[str], chunks: Iterable) -> Optional[object]:
    """The table chunk that prints the figure: try each scale in order, best-ranked chunk first"""
    tables = [c for c in chunks if c.is_table]
    for value in values:
        hits = [c for c in tables if _contains_number(c.raw_text, value)]
        if hits:
            return min(hits, key=_rank)
    return None


def format_fact(fact: dict) -> str:
    """One line for the LLM, e.g. '... revenue, three months ended 2026-09-30: $64,601 million (...)'"""
    label = METRICS[fact["metric"]][2]
    if fact["period_type"] == "ytd":
        months = round(_days(fact["start"], fact["end"]) / 30.4)
        period = f"{'six' if months <= 6 else 'nine'} months ended {fact['end']}"
    else:
        period = f"{PERIOD_WORDS.get(fact['period_type'], 'period ended')} {fact['end']}"
    if fact["unit"] == "USD":
        amount = f"${fact['value'] / 1e6:,.0f} million"
    else:
        amount = f"${fact['value']:.2f} per share"
    return (f"{fact['company']} {label}, {period}: {amount} "
            f"(XBRL us-gaap:{fact['concept']}, {fact['form']} for period {fact['period_of_report']})")


class FinancialFactStore:
    """Fact records (see scripts/build_facts.py) looked up by company, metric, form and period"""

    def __init__(self, records: List[dict]):
        self.records = records

    @classmethod
    def from_file(cls, path: str) -> "FinancialFactStore":
        with open(path) as f:
            return cls(json.load(f))

    def company_name(self, ticker: str) -> str:
        """Company name of a ticker, '' if it has no facts"""
        return next((r["company"] for r in self.records if r["ticker"] == ticker), "")

    def lookup(self, ticker: str, metric: str, form_type: Optional[str] = None,
               period: Optional[str] = None, limit: int = 3) -> List[dict]:
        """The latest period first, then up to limit-1 comparative periods"""
        facts = [r for r in self.records if r["ticker"] == ticker and r["metric"] == metric]
        if form_type:
            facts = [r for r in facts if r["form"] == form_type]
        elif any(r["form"] == "10-K" for r in facts):
            facts = [r for r in facts if r["form"] == "10-K"]
        if not period and facts:
            types = {r["period_type"] for r in facts}
            for candidate in ("instant", "annual" if facts[0]["form"] == "10-K" else "quarter"):
                if candidate in types:
                    period = candidate
                    break
        if period:
            facts = [r for r in facts if r["period_type"] == period]
        return sorted(facts, key=lambda r: r["end"], reverse=True)[:limit]
