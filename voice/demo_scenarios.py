"""Print the headache demo scenarios with the replies the patient will give.  Run:  python demo_scenarios.py"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patient import Patient, load_cases  # noqa: E402

SCENARIOS = {
    "A. The rushed doctor": [
        "Hi, I'm Sam, a medical student.",
        "Any photophobia?",
        "Do you take any painkillers?",
        "You need to stop that.",
        "What are you worried about?",
    ],
    "B. The good consultation": [
        "Hello, my name is Sam, I'm a medical student. Is it okay if I ask you some questions?",
        "What brings you in today?",
        "When did they start?",
        "Where exactly is the pain?",
        "Any sudden onset, weakness or vision problems?",
        "Do you take any painkillers?",
        "How are you coping with it all?",
        "That sounds really hard. Thank you for telling me.",
        "Does anyone in your family have anything similar?",
        "How much coffee do you drink?",
        "Is there any stress or pressure at work?",
        "Lots of people take painkillers most days, no judgement. What medication are you taking?",
        "What are you most worried about?",
        "We will look after you and make a plan together.",
    ],
    "C. Ask anything": [
        "What's your name?",
        "How old are you?",
        "Do you have any hobbies?",
        "Have you been abroad recently?",
        "Have you hit your head?",
        "Could you be pregnant?",
        "What is your favourite colour?",
    ],
}


def run(questions):
    patient = Patient(load_cases(HERE / "page_cases.json")["lena"])
    for q in questions:
        turn = patient.evaluate(q)
        patient.apply(turn)
        yield q, turn, patient.trust


if __name__ == "__main__":
    for title, questions in SCENARIOS.items():
        print(f"\n{title}")
        for q, turn, trust in run(questions):
            shown = f"{[f.id for f in turn.share]}{' held ' + str([f.id for f in turn.hold]) if turn.hold else ''}"
            print(f"  [{trust:3}] {q}\n        {turn.scripted}   ({turn.kind} {shown if turn.kind == 'facts' else ''})")
