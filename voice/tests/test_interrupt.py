"""Cutting in: a redirect hands the floor back, and a redirect with a question gets the answer."""
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from patient import Patient, load_cases  # noqa: E402

CASES = load_cases(VOICE / "page_cases.json")


def ask(case: str, text: str):
    return Patient(CASES[case]).evaluate(text)


class Interrupting(unittest.TestCase):
    def test_redirect_with_a_question_answers_the_question(self):
        for text in ("That's okay, but can you tell me when it started instead?",
                     "Sorry to interrupt, when did it start?", "Hold on, when did this start?"):
            self.assertIn("onset", [f.id for f in ask("klaus", text).share], text)

    def test_redirect_alone_hands_back_the_floor(self):
        for case in CASES:
            turn = ask(case, "Sorry to interrupt you there.")
            self.assertEqual((turn.kind, turn.exact), ("hello", True), case)
            self.assertIn(turn.scripted, ("Oh. Sure, go ahead.", "Fine. What?"))


if __name__ == "__main__":
    unittest.main()
