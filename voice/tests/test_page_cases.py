"""Behaviour checks on the cases the web page actually sends (voice/page_cases.json). No models needed."""
import random
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
from patient import Patient, load_cases  # noqa: E402

CASES = load_cases(VOICE / "page_cases.json")
CHEST = ("klaus", "weber")
QUESTIONS = [
    "What brings you in today?", "When did it start?", "Where exactly is the pain?", "How bad is it out of ten?",
    "Does it spread anywhere?", "Have you been sweating or short of breath?", "Does anything make it better?",
    "Have you had any surgery?", "Do you take any medication?", "Any allergies?", "Any heart problems in the family?",
    "Do you smoke?", "Do you drink alcohol?", "What do you do for work?", "What do you think is going on?",
]
EXPECT = dict(zip(QUESTIONS, [
    "complaint", "onset", "site", "severity", "radiation", "assoc", "relief", "surgery", "meds", "allergy",
    "family", "smoking", "alcohol", "social", "ice"]))


class PageCases(unittest.TestCase):
    def test_every_standard_question_finds_its_fact(self):
        for pid in CHEST:
            for q, want in EXPECT.items():
                t = Patient(CASES[pid]).evaluate(q)
                got = [f.id for f in t.share + t.hold]
                self.assertIn(want, got, f"{pid}: {q} -> {got}")

    def test_sensitive_facts_are_held_at_first(self):
        for pid in CHEST:
            for q in ("Do you smoke?", "Do you take any medication?"):
                t = Patient(CASES[pid]).evaluate(q)
                self.assertTrue(t.hold and not t.share, f"{pid}: {q}")

    def test_exercise_question_is_not_the_exertion_symptom(self):
        t = Patient(CASES["klaus"]).evaluate("Do you do any exercise?")
        self.assertNotIn("trigger", [f.id for f in t.share])

    def test_telling_the_patient_to_calm_down_backfires(self):
        p = Patient(CASES["marco"])
        self.assertTrue(p.evaluate("Please calm down, sir.").judge)

    def test_long_consultation_never_contradicts_itself(self):
        """300 turns, shuffled and kind or rude at random: a fact once told is always told in the same words."""
        extras = ["I'm sorry, that sounds hard.", "You should stop that, it's bad for you.", "Any angina?", "Um, right."]
        for seed in range(20):
            rng = random.Random(seed)
            for pid, case in CASES.items():
                p, told = Patient(case), set()
                allowed = {s for f in case.facts for s in (f.says, f.hides)}
                for _ in range(300):
                    t = p.evaluate(rng.choice(QUESTIONS + extras))
                    p.apply(t)
                    for f in t.share:
                        self.assertIn(f.says, allowed)
                        told.add(f.id)
                    for f in t.hold:                    # once told, never taken back
                        self.assertNotIn(f.id, told, f"{pid} seed {seed}: {f.id} told, then held back")

    def test_family_history_is_not_confused_with_past_history(self):
        for pid in ("klaus", "weber", "jonas"):
            p = Patient(CASES[pid])
            for _ in range(2):                        # also when it was already told
                t = p.evaluate("Do you have a family history of heart problems?")
                p.apply(t)
                self.assertEqual([f.id for f in t.share], ["family"], pid)

    def test_words_that_merely_contain_a_keyword_do_not_match(self):
        t = Patient(CASES["klaus"]).evaluate("Oh, we're guarded, apparently.")
        self.assertNotIn("family", [f.id for f in t.share + t.hold])

    def test_past_history_questions_still_work(self):
        for q in ("Any past illnesses?", "Have you been diagnosed with anything before?", "Any medical history?"):
            t = Patient(CASES["klaus"]).evaluate(q)
            self.assertIn("pmh", [f.id for f in t.share], q)

    def test_visible_behaviour_changes_trust(self):
        p = Patient(CASES["klaus"])
        start = p.trust
        self.assertLess(p.cue("tense"), 0)
        self.assertGreater(p.cue("composed"), 0)
        self.assertEqual(p.cue("nonsense"), 0)
        self.assertEqual(p.trust, start - 1)

    def test_a_cue_during_a_reply_is_not_lost(self):
        p = Patient(CASES["klaus"])
        turn = p.evaluate("When did it start?")      # prepared while the student was still talking
        p.cue("tense")
        p.apply(turn)
        self.assertEqual(p.trust, turn.trust - 4)
        self.assertTrue(any("looks angry" in n for n in p.evaluate("Any allergies?").notes))

    def test_an_introduction_gets_a_hello(self):
        intros = ("Hello, my name is Sam, I'm a medical student. Is it okay if I ask you some questions?",
                  "Good morning.", "I’m one of the doctors, nice to meet you.")
        for pid, case in CASES.items():
            for q in intros:
                t = Patient(case).evaluate(q)
                self.assertEqual((t.kind, t.scripted, t.exact), ("hello", case.lines["hello"], True), f"{pid}: {q}")

    def test_a_hello_with_a_question_still_answers_the_question(self):
        t = Patient(CASES["klaus"]).evaluate("Hello, I'm Sam. What brings you in today?")
        self.assertEqual([f.id for f in t.share], ["complaint"])

    def test_guarded_answers_are_said_word_for_word(self):
        t = Patient(CASES["klaus"]).evaluate("Do you smoke?")
        self.assertTrue(t.exact)
        self.assertEqual(t.scripted, "Now and then.")

    def test_voice_changes_with_the_situation(self):
        p = Patient(CASES["klaus"])
        self.assertEqual(p.evaluate("Do you smoke?").voice, "guarded")
        self.assertEqual(p.evaluate("You should stop, it's bad for you.").voice, "upset")
        self.assertEqual(Patient(CASES["weber"]).evaluate("Does it spread anywhere?").voice, "anxious")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_exported_file_matches_the_page(self):
        path = VOICE / "page_cases.json"
        before = path.read_text(encoding="utf-8")
        subprocess.run(["node", str(VOICE / "tools" / "export_page_cases.js")], check=True, capture_output=True)
        self.assertEqual(before, path.read_text(encoding="utf-8"), "page_cases.json was out of date (now rewritten)")


if __name__ == "__main__":
    unittest.main()
