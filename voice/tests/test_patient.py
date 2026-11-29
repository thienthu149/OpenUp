"""Behaviour tests for the disclosure gate. No models needed:  python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patient import Patient, load_cases  # noqa: E402

CASES = load_cases(Path(__file__).resolve().parents[1] / "cases.json")


def talk(case: str, *questions: str) -> Patient:
    p = Patient(CASES[case])
    for q in questions:
        p.apply(p.evaluate(q))
    return p


class SelectiveDisclosure(unittest.TestCase):
    def test_opening_question_gets_the_surface_story_only(self):
        t = Patient(CASES["klaus"]).evaluate("What brings you in today?")
        self.assertEqual([f.id for f in t.share], ["complaint"])
        self.assertIn("tired", t.scripted.lower())
        self.assertNotIn("chest", t.scripted.lower())

    def test_follow_up_uncovers_the_real_complaint(self):
        p = talk("klaus", "What brings you in today?")
        t = p.evaluate("Is there anything else going on?")
        self.assertEqual([f.id for f in t.share], ["chest"])

    def test_generic_follow_up_does_nothing_before_the_opening(self):
        t = Patient(CASES["klaus"]).evaluate("Anything else?")
        self.assertNotIn("chest", [f.id for f in t.share])

    def test_sensitive_fact_needs_trust(self):
        p = talk("klaus", "What brings you in today?")
        t = p.evaluate("Do you smoke?")
        self.assertEqual([f.id for f in t.hold], ["smoking"])
        self.assertEqual(t.scripted, "Now and then.")

    def test_empathy_and_normalising_unlock_it(self):
        p = talk("klaus", "What brings you in today?", "Thanks for coming in. I know it's hard to make time.")
        t = p.evaluate("Lots of drivers smoke to stay awake. Roughly how many a day?")
        self.assertEqual([f.id for f in t.share], ["smoking"])
        self.assertIn("Twenty a day", t.scripted)

    def test_judging_lowers_trust(self):
        p = talk("klaus", "What brings you in today?")
        before = p.trust
        p.apply(p.evaluate("Smoking is bad for you, you should stop."))
        self.assertLess(p.trust, before)


class Consistency(unittest.TestCase):
    def test_repeated_question_gives_the_same_answer(self):
        p = talk("klaus", "When did it start?")
        t = p.evaluate("Sorry, when did it start again?")
        self.assertEqual([f.id for f in t.repeat], ["onset"])
        self.assertIn("Tuesday", t.scripted)

    def test_unknown_topic_invents_nothing(self):
        t = Patient(CASES["klaus"]).evaluate("Have you ever been to Japan?")
        self.assertEqual(t.kind, "none")
        self.assertEqual(t.share, [])

    def test_jargon_is_not_understood(self):
        t = Patient(CASES["jonas"]).evaluate("Any polyuria or polydipsia?")
        self.assertEqual(t.kind, "jargon")
        self.assertEqual(t.share, [])

    def test_evaluate_has_no_side_effects(self):
        p = Patient(CASES["ingrid"])
        p.evaluate("How often do you take painkillers? Lots of people do.")
        self.assertEqual(p.states, {})
        self.assertEqual(p.trust, CASES["ingrid"].start)


class EveryCase(unittest.TestCase):
    def test_every_fact_is_reachable(self):
        """Each fact needs a trigger that matches something a student could plausibly say."""
        for case in CASES.values():
            for f in case.facts:
                self.assertTrue(f.says, f"{case.id}.{f.id} has no answer")
                self.assertTrue(f.req <= 100, f"{case.id}.{f.id} can never be revealed")


if __name__ == "__main__":
    unittest.main()
