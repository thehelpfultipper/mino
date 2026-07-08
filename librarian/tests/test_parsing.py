import os
import sys
import types
import unittest
from unittest.mock import MagicMock

# Stub redis and heavy deps so ingest can be imported without Docker services.
redis_stub = types.ModuleType("redis")
redis_stub.Redis = MagicMock
commands_search = types.ModuleType("redis.commands.search")
commands_field = types.ModuleType("redis.commands.search.field")
commands_field.TextField = MagicMock
commands_field.TagField = MagicMock
commands_field.VectorField = MagicMock
commands_index_def = types.ModuleType("redis.commands.search.indexDefinition")
commands_index_def.IndexDefinition = MagicMock
commands_index_def.IndexType = MagicMock
sys.modules.setdefault("redis", redis_stub)
sys.modules.setdefault("redis.commands.search", commands_search)
sys.modules.setdefault("redis.commands.search.field", commands_field)
sys.modules.setdefault("redis.commands.search.indexDefinition", commands_index_def)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ingest  # noqa: E402


class ParseValueSideTests(unittest.TestCase):
    def test_strips_line_reference_before_amount(self):
        self.assertEqual(ingest.parse_value_side("9 4,094"), "$4,094")

    def test_accepts_zero(self):
        self.assertEqual(ingest.parse_value_side("0"), "$0")

    def test_accepts_three_digit_amount(self):
        self.assertEqual(ingest.parse_value_side("500"), "500")

    def test_keeps_text_value(self):
        self.assertEqual(ingest.parse_value_side("Acme Corporation"), "Acme Corporation")


class PairLabelValuesTests(unittest.TestCase):
    def test_pairs_left_and_right_columns(self):
        spans = [
            (100.0, 100.0, "Total"),
            (100.0, 500.0, "$4,094"),
            (120.0, 100.0, "Taxable income"),
            (120.0, 500.0, "$0"),
        ]
        text = ingest.pair_label_values(spans, page_width=612.0)
        self.assertIn("Total => $4,094", text)
        self.assertIn("Taxable income => $0", text)

    def test_layout_has_pairs_detects_parseable_rows(self):
        text = "9 total income => 9 4,094"
        self.assertTrue(ingest.layout_has_pairs(text))
        self.assertEqual(ingest.parse_value_side("9 4,094"), "$4,094")


class SummaryThresholdTests(unittest.TestCase):
    def test_doc_summary_threshold_lowered(self):
        self.assertEqual(ingest.DOC_SUMMARY_MIN_FIELDS, 3)
        self.assertEqual(ingest.PARSER_VERSION, "7")


class LowSignalFilterTests(unittest.TestCase):
    def test_rejects_junk_values(self):
        self.assertTrue(ingest.is_junk_value("$,"))
        self.assertTrue(ingest.is_junk_value(". . Yes No"))
        self.assertFalse(ingest.is_junk_value("$4,094"))

    def test_rejects_boilerplate_labels(self):
        label = "Form 1040 Department of the Treasury Internal Revenue Service"
        self.assertTrue(ingest.is_boilerplate_label(label))

    def test_rejects_mispaired_name_and_ssn_row(self):
        label = "Your first name and middle initial Last name"
        parsed = "Your social security number"
        self.assertTrue(ingest.is_mispaired_row(label, parsed))

    def test_keeps_income_amount_rows(self):
        label = "9 Add lines 1z. This is your total income"
        parsed = "$4,094"
        self.assertTrue(ingest.is_high_signal_field(label, parsed))

    def test_rank_document_summary_prefers_amounts(self):
        lines = [
            "- Form 1040 Department of the Treasury: IRS Use Only",
            "- 9 total income: $4,094",
            "- W-2 box 1 wages: $4,094",
        ]
        ranked = ingest.rank_document_summary_lines(lines)
        self.assertEqual(len(ranked), 2)
        self.assertTrue(all("4,094" in line for line in ranked))


if __name__ == "__main__":
    unittest.main()
