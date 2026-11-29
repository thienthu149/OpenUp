"""The patient notices how the student comes across, says so, and it changes what they tell."""
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from patient import HOSTILE, SENSED, Patient, load_cases  # noqa: E402

try:
    import numpy as np
    import tone
except ImportError:
    tone = None

CASES = load_cases(VOICE / "page_cases.json")


def say(p, text, how=""):
    turn = p.evaluate(text, how)
    p.apply(turn)
    return turn


class Manner(unittest.TestCase):
    def test_every_patient_has_their_own_reaction(self):
        for how in ("sharp", "raised"):
            replies = [say(Patient(c), "When did it start?", how).remark for c in CASES.values()]
            self.assertEqual(len(set(replies)), len(CASES), replies)

    def test_angry_tone_lowers_trust_and_is_mentioned_before_the_answer(self):
        p = Patient(CASES["klaus"])
        before = p.trust
        turn = say(p, "When did it start?", "sharp")
        self.assertLess(p.trust, before)
        self.assertTrue(turn.scripted.startswith("You sound angry, doc."))
        self.assertIn("Since Tuesday", turn.scripted)
        self.assertEqual((turn.feel, turn.voice), ("judged", "upset"))

    def test_the_same_question_asked_angrily_is_not_answered_honestly(self):
        for how, told in (("", True), ("sharp", False)):
            p = Patient(CASES["klaus"])
            p.trust = 50
            self.assertEqual(bool(say(p, "Do you smoke?", how).share), told)

    def test_repeated_aggression_ends_the_answers_until_an_apology(self):
        p = Patient(CASES["lena"])
        say(p, "Just answer, when did they start?")
        refused = say(p, "I don't have time for this, where is the pain?")
        self.assertEqual((refused.kind, refused.exact, refused.share), ("react", True, []))
        self.assertNotIn("site", p.states)
        sorry = say(p, "I'm sorry, that was rude of me.")
        self.assertIn("Thank you for saying that", sorry.scripted)
        self.assertEqual(p.hostility, 0)
        self.assertEqual([f.id for f in say(p, "Where is the pain?").share], ["site"])

    def test_looking_away_is_mentioned_once_in_a_while(self):
        p = Patient(CASES["marco"])
        p.cue("away")
        self.assertIn("Look at me", say(p, "Has he had anything for the pain?").scripted)
        p.cue("away")
        self.assertEqual(say(p, "How long have you waited?").remark, "")

    def test_ordinary_consultation_gets_no_remarks(self):
        p = Patient(CASES["lena"])
        for q in ("Hello, my name is Sam.", "What brings you in today?", "Can you tell me what's wrong with you?",
                  "Sorry, when did it start?", "Are you worried about anything?", "How long do they last?"):
            turn = say(p, q)
            self.assertEqual((turn.manner, turn.remark), ("", ""), q)

    def test_polite_phrases_are_not_hostile(self):
        for t in ("Could you answer a few questions?", "What is wrong with your head?", "I care about this.",
                  "Do you get out much?", "Let's listen to your chest.", "Are you listening to music when it starts?"):
            self.assertIsNone(HOSTILE.search(t), t)

    def test_what_was_sensed_never_reaches_the_language_model(self):
        p = Patient(CASES["klaus"])
        p.cue("tense")
        msg = p.turn_message(p.evaluate("How was your morning?", "sharp"))
        for note in SENSED:
            self.assertNotIn(note, msg)


@unittest.skipIf(tone is None, "numpy not installed")
class HowItSounds(unittest.TestCase):
    @staticmethod
    def voice(gain=0.05, hz=120, seconds=2.0):
        t = np.arange(int(tone.SR * seconds)) / tone.SR
        x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6))
        return (gain * x * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)

    def learned(self):
        tn = tone.Tone()
        for _ in range(3):
            tn.learn(tone.measure(self.voice(), "when did the pain start"), "")
        return tn

    def test_usual_voice_is_fine(self):
        self.assertEqual(self.learned().label(tone.measure(self.voice(0.065, 126), "does it spread anywhere else")), "")

    def test_louder_and_higher_is_sharp(self):
        self.assertEqual(self.learned().label(tone.measure(self.voice(0.15, 160), "does it spread anywhere else")), "sharp")

    def test_only_louder_is_raised(self):
        self.assertEqual(self.learned().label(tone.measure(self.voice(0.16, 120), "does it spread anywhere else")), "raised")

    def test_says_nothing_before_it_knows_the_voice(self):
        self.assertEqual(tone.Tone().label(tone.measure(self.voice(0.3, 200), "answer the question right now")), "")

    def test_shouting_does_not_become_normal(self):
        tn = self.learned()
        loud = tone.measure(self.voice(0.2, 170), "does it spread anywhere else")
        for _ in range(10):
            label = tn.label(loud)
            tn.learn(loud, label)
        self.assertEqual(label, "sharp")


if __name__ == "__main__":
    unittest.main()
