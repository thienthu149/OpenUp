"""The model may chat; only the case file may state anything medical."""
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from patient import UNSURE, Patient, load_cases  # noqa: E402

CASES = load_cases(VOICE / "page_cases.json")


def ask(case: str, text: str):
    p = Patient(CASES[case])
    return p, p.evaluate(text)


class Grounding(unittest.TestCase):
    def test_unanswerable_medical_question_never_reaches_the_model(self):
        for case, q in (("klaus", "Have you been abroad recently?"), ("jonas", "Have you had any blood in your urine?"),
                        ("klaus", "Is there any history of diabetes?")):
            p, turn = ask(case, q)
            if turn.kind != "facts":
                self.assertEqual((turn.kind, turn.exact), ("unsure", True), q)
                self.assertIn(turn.scripted, UNSURE)

    def test_a_problem_with_something_else_is_not_the_main_complaint(self):
        _, turn = ask("jonas", "Have you ever had any problems with your kidneys?")
        self.assertEqual(turn.kind, "unsure")
        _, turn = ask("jonas", "What seems to be the problem?")
        self.assertEqual([f.id for f in turn.share], ["complaint"])

    def test_the_main_complaint_is_not_repeated_in_passing(self):
        p = Patient(CASES["lena"])
        p.apply(p.evaluate("What brings you in today?"))
        for text in ("I get that, but do you have any other problems?", "It's okay, that's not a big problem."):
            turn = p.evaluate(text)
            self.assertNotIn("complaint", [f.id for f in turn.share], text)
            p.apply(turn)
        self.assertIn("complaint", [f.id for f in p.evaluate("Sorry, what is the problem again?").share])

    def test_small_talk_and_plans_still_use_the_model(self):
        for q in ("What did you have for breakfast?", "We will get you a new inhaler."):
            _, turn = ask("jonas", q)
            self.assertEqual(turn.kind, "none", q)

    def test_invented_claims_are_blocked(self):
        p, turn = ask("klaus", "How was your morning?")
        for s in ("I had a stroke last year.", "My knees ache a bit.", "I take aspirin.", "About three weeks.",
                  "No, I've never had diabetes."):
            self.assertFalse(p.grounded(s, turn), s)

    def test_harmless_chat_passes(self):
        p, turn = ask("klaus", "How was your morning?")
        for s in ("Oh, not bad.", "Right then.", "Can't complain, doc."):
            self.assertTrue(p.grounded(s, turn), s)

    def test_doctors_word_may_be_asked_back_but_not_claimed(self):
        p, turn = ask("klaus", "I will get you a new inhaler.")
        self.assertTrue(p.grounded("An inhaler?", turn))
        self.assertFalse(p.grounded("I need my inhaler.", turn))

    def test_expression_follows_the_conversation(self):
        p = Patient(CASES["lena"])
        feels = []
        for q in ("Any photophobia?", "Do you take any painkillers?", "That sounds really hard. Thank you for telling me.",
                  "You need to stop that."):
            turn = p.evaluate(q)
            p.apply(turn)
            feels.append(turn.feel)
        self.assertEqual(feels, ["confused", "guarded", "touched", "judged"])

    def test_what_the_case_says_is_allowed(self):
        p, turn = ask("klaus", "When did it start?")
        self.assertTrue(p.grounded("Since Tuesday, I hoped it would sort itself out.", turn))


if __name__ == "__main__":
    unittest.main()
