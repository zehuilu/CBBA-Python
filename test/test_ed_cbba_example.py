"""Check the broadcast counts that the seeded ED-CBBA example reports."""

import unittest

from test.run_ed_cbba_example import compare_broadcasts


class SeededExampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = compare_broadcasts()

    def test_both_modes_reach_the_same_assignment(self):
        self.assertTrue(self.result["same_assignment"])

    def test_total_broadcasts_match_the_published_run(self):
        self.assertEqual(self.result["cbba"]["total"], 160)
        self.assertEqual(self.result["ed_cbba"]["total"], 60)

    def test_ed_cbba_sends_nothing_after_settling(self):
        self.assertEqual(self.result["ed_cbba"]["settled"], 60)

    def test_standard_cbba_settled_count_excludes_idle_rounds(self):
        cbba = self.result["cbba"]
        self.assertEqual(cbba["settled"], 10 * cbba["settled_round"])
        self.assertLess(cbba["settled"], cbba["total"])


if __name__ == "__main__":
    unittest.main()
