"""Runs the fault matrix on both robots and holds the table in the docs to it."""
import unittest

from pipeline.training import policy_bundle as B
from pipeline.training.bundle_receiver import REASONS
from pipeline.training.grasp_model import ModelMissing
from tests import bundle_faults as F
from tests.bundle_fixtures import profile


class Matrix(unittest.TestCase):
    def rows_hold(self, rows):
        for group,title,expected,answer,passed,active in rows:
            with self.subTest(fault=title):
                self.assertEqual(answer,expected)
                self.assertEqual(passed,0,"commands passed after the fault")
                self.assertEqual(active,F.expected_version(group,title,answer))

    def test_every_refusal_and_every_stop_reason_is_in_the_matrix(self):
        stops = {e for g,_,e,_ in F.CASES if g=="stop"}
        others = {e for g,_,e,_ in F.CASES if g!="stop"}-{"accepted"}
        self.assertEqual(stops,set(REASONS)-{"activated"})
        self.assertEqual(others|{"limit"},set(B.REFUSALS))

    def test_the_matrix_on_simple_receivers(self):
        for robot in ("g1","so101"):
            self.rows_hold(F.run(profile(robot)))

    def test_the_matrix_on_the_real_rigs_matches_the_docs(self):
        try:
            facts = F.real_facts()
        except (ModelMissing,OSError) as exc:
            self.skipTest(str(exc))
        results = {name:F.run(f) for name,f in facts.items()}
        for rows in results.values():
            self.rows_hold(rows)
        written = F.DOC.read_text().split(F.START)[1].split(F.END)[0]
        self.assertEqual(written.strip(),F.table(results).strip(),"run python -m tests.bundle_faults --write")


if __name__=="__main__":
    unittest.main()
