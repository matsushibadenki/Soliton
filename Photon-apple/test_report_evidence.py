import unittest

from numeric_evidence import read_number


class ReportEvidenceTests(unittest.TestCase):
    def test_table_offsets_with_empty_cells_and_crlf(self):
        doc = "🗒\r\n| Site | Yield (%) | Delay (s) |\r\n|---|---|---|\r\n| Vine | | ０．２６ |\r\n"
        result = read_number(doc, "Vine delay?", "seconds")
        self.assertEqual(result.value, "０．２６")
        self.assertEqual(doc[result.start : result.end], result.value)
        self.assertIn("Delay (s)", result.passage)
        self.assertIsNone(read_number(doc, "Vine yield?", "percent"))

    def test_ambiguous_columns_and_proposed_revision(self):
        table = "Depot\tMorning (%)\tEvening (%)\nMetro\t11.2\t12.3"
        self.assertIsNone(read_number(table, "Metro?", "percent"))
        doc = "Original audit loss: 7%. Proposed audit loss: 5%."
        self.assertIsNone(read_number(doc, "Audit loss?", "percent"))
        self.assertEqual(read_number(doc, "Original audit loss?", "percent").value, "7")

    def test_supersession_is_local_to_metric(self):
        doc = "Drying: 31 seconds. Cooling: 16 seconds. Revised cooling: 18 seconds."
        self.assertEqual(read_number(doc, "Cooling?", "seconds").value, "18")
        self.assertEqual(read_number(doc, "Drying?", "seconds").value, "31")
