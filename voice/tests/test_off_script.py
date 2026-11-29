"""Questions the case does not cover, taken from a spoken session where the patient sounded stuck."""
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from patient import Patient, load_cases  # noqa: E402

CASES = load_cases(VOICE / "page_cases.json")


def ask(case: str, text: str):
    p = Patient(CASES[case])
    return p, p.evaluate(text)


def facts(case: str, text: str) -> list[str]:
    return [f.id for f in ask(case, text)[1].share]


class OffScript(unittest.TestCase):
    def test_model_is_not_given_a_stock_line_to_copy(self):
        for text in ("What did you have for breakfast?", "That must have been tough."):
            p, turn = ask("jonas", text)
            note = p.turn_message(turn).split("[NOTE:")[1]
            self.assertNotIn(turn.line, note)

    def test_plans_are_recognised(self):
        p, turn = ask("jonas", "Okay, we will get back to you with a new inhaler.")
        self.assertIn("wrapping up", p.turn_message(turn))

    def test_unrelated_questions_do_not_trigger_facts(self):
        self.assertNotIn("relief", facts("klaus", "Did you watch the football last night?"))
        self.assertNotIn("complaint", facts("jonas", "How are your exams going?"))
        self.assertNotIn("social", facts("jonas", "Do you have any pets at home?"))

    def test_real_questions_still_match(self):
        self.assertIn("relief", facts("klaus", "How long does it last?"))
        self.assertIn("complaint", facts("klaus", "How are you today?"))
        self.assertIn("reliever", facts("jonas", "So often do you use your inhaler?"))
        self.assertIn("social", facts("jonas", "How are your exams going?"))


if __name__ == "__main__":
    unittest.main()
