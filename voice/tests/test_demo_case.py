"""The scripted headache demo must play exactly as written."""
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from demo_scenarios import SCENARIOS, run  # noqa: E402
from patient import load_cases  # noqa: E402

A, B, C = SCENARIOS.values()


class DemoCase(unittest.TestCase):
    def test_only_the_demo_patient_is_scripted(self):
        cases = load_cases(VOICE / "page_cases.json")
        self.assertEqual([k for k, c in cases.items() if c.scripted], ["lena"])

    def test_rushed_doctor_learns_little(self):
        turns = [t for _, t, _ in run(A)]
        self.assertEqual(turns[1].kind, "jargon")
        self.assertEqual([f.id for f in turns[2].hold], ["meds"])
        self.assertIn("not an addict", turns[3].scripted)
        self.assertEqual([f.id for f in turns[4].hold], ["ice"])

    def test_good_consultation_uncovers_the_hidden_facts(self):
        done = list(run(B))
        told = {f.id for _, t, _ in done for f in t.share}
        self.assertLessEqual({"complaint", "onset", "site", "redflags", "family", "caffeine", "stress", "meds", "ice"}, told)
        self.assertEqual([f.id for f in done[5][1].hold], ["meds"])          # guarded first ...
        self.assertEqual([f.id for f in done[11][1].share], ["meds"])        # ... honest once trust is earned
        self.assertEqual(done[7][1].kind, "warm")
        self.assertIn("send me away", done[-1][1].scripted)

    def test_open_questions_get_real_answers(self):
        replies = [t.scripted for _, t, _ in run(C)]
        self.assertEqual(replies[0], "Lena. Lena Hoffmann.")
        self.assertEqual(len(set(replies)), len(replies))

    def test_same_questions_same_answers(self):
        for questions in SCENARIOS.values():
            self.assertEqual([t.scripted for _, t, _ in run(questions)], [t.scripted for _, t, _ in run(questions)])


if __name__ == "__main__":
    unittest.main()
