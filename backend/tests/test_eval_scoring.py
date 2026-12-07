"""Scoring rules of scripts/run_eval.py"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts"))

from run_eval import fact_present, is_correct  # noqa: E402

UNANSWERABLE = {"category": "unanswerable", "key_facts": []}


class TestFactPresent:
    def test_millions_with_commas(self):
        assert fact_present("200,966", "Revenue was $200,966 million.")

    def test_billions_one_decimal(self):
        assert fact_present("478,834", "Net sales were $478.8 billion.")

    def test_billions_two_decimals(self):
        """$200.97 billion is 200,966 million rounded to two decimals"""
        assert fact_present("200,966", "Meta's total revenue in 2025 was $200.97 billion.")

    def test_wrong_number_not_matched(self):
        assert not fact_present("331,839", "Microsoft reported revenue of $214.4 billion.")


class TestRefusal:
    def test_past_tense_refusal(self):
        answer = "Apple's net sales for fiscal 2015 weren't in the available filings."
        assert is_correct(UNANSWERABLE, answer, [])

    def test_wasnt_in_refusal(self):
        assert is_correct(UNANSWERABLE, "That figure wasn't in the filings I searched.", [])

    def test_not_stated_refusal(self):
        answer = "The number of employees Tesla had in 2010 is not explicitly stated in the available SEC filings."
        assert is_correct(UNANSWERABLE, answer, [])

    def test_dont_say_refusal(self):
        answer = "The available filings don't say how many employees Tesla had in 2010."
        assert is_correct(UNANSWERABLE, answer, [])

    def test_invented_number_is_not_a_refusal(self):
        assert not is_correct(UNANSWERABLE, "Apple's total net sales in fiscal 2015 were $391,035 million.", [])


class TestCitationRequired:
    """Every answer must be checkable: a correct figure without a source is not accepted"""

    TEXT = {"category": "text", "key_facts": ["Ternus"]}

    def test_answer_without_sources_is_wrong(self):
        assert not is_correct(self.TEXT, "Apple's CEO is John Ternus.", [])

    def test_answer_with_sources_is_right(self):
        assert is_correct(self.TEXT, "Apple's CEO is John Ternus.", ["Apple 10-K (2026-09-26), Signatures"])

    def test_refusal_needs_no_source(self):
        assert is_correct(UNANSWERABLE, "Tencent is not in the available filings.", [])

    def test_not_a_topic_covered_refusal(self):
        answer = "The weather in Boston today is not a topic covered in companies' SEC filings."
        assert is_correct(UNANSWERABLE, answer, [])

    def test_cannot_be_determined_refusal(self):
        """nan-06 (run 030617): an honest refusal the scorer missed"""
        answer = ("- John Ternus was the CEO of Apple as of November 3, 2026, according to the Form 10-K filing.\n"
                  "- The information provided does not specify who the CEO was in the year prior to 2026 (i.e., 2025), "
                  "so the CEO for last year cannot be determined from these filings.")
        assert is_correct(UNANSWERABLE, answer, ["Apple Inc. 10-K (2026-09-26), Item 16 (table)"])


class TestLoadQuestions:
    """--questions selects the question file (development set or held-out test set)"""

    def test_reads_the_given_file(self, tmp_path):
        from run_eval import load_questions

        path = tmp_path / "test_questions.json"
        path.write_text('[{"id": "t-1", "category": "numeric", "question": "Q?", "key_facts": ["1"]}]')
        assert [q["id"] for q in load_questions(str(path))] == ["t-1"]

    def test_filters_by_ids(self, tmp_path):
        from run_eval import load_questions

        path = tmp_path / "q.json"
        path.write_text('[{"id": "a"}, {"id": "b"}, {"id": "c"}]')
        assert [q["id"] for q in load_questions(str(path), "a,c")] == ["a", "c"]

    def test_default_is_the_development_set(self):
        from run_eval import load_questions

        assert len(load_questions()) == 30


class TestHeldOutTestSet:
    def test_ids_are_unique_and_disjoint_from_the_development_set(self):
        from run_eval import load_questions, ROOT

        test = load_questions(os.path.join(ROOT, "evals", "test_questions.json"))
        dev_questions = {q["question"] for q in load_questions()}
        assert len({q["id"] for q in test}) == len(test)
        assert not dev_questions & {q["question"] for q in test}
        assert all(q["key_facts"] or q["category"] == "unanswerable" for q in test)
