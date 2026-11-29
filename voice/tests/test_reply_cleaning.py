"""Hidden instructions must never reach the student. Needs the engine's packages (skipped without them)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import main
except ImportError:                      # numpy and friends are not installed
    main = None


@unittest.skipIf(main is None, "engine packages not installed")
class NoLeakedNotes(unittest.TestCase):
    def say(self, reply: str) -> str:
        ch, out = main.Chunker("Marco"), []
        for i in range(0, len(reply), 3):            # arrives in small pieces, like the model's stream
            out += ch.feed(reply[i:i + 3])
        return " ".join(out + ch.flush())

    def test_real_leaks_seen_in_the_log(self):
        for said, note in (("What do you want to know?", "[NOTE: The doctor is probing. You feel uncomfortable.]"),
                           ("It’s a waste of time.", "[NOTE: The doctor is persistent. You feel frustrated.]"),
                           ("I don’t care how I feel.", "[NOTE: The doctor is attempting to reassure you. You remain suspicious.]")):
            self.assertEqual(self.say(f"{said} {note}"), said)

    def test_note_without_brackets_and_reply_that_is_only_a_note(self):
        self.assertEqual(self.say("Fine. NOTE: you are cross."), "Fine.")
        self.assertEqual(self.say("[NOTE: The doctor is confusing you.]"), "")

    def test_ordinary_speech_is_untouched(self):
        for s in ("Nothing to note, really.", "My doctor said it was fine."):
            self.assertEqual(self.say(s), s)


if __name__ == "__main__":
    unittest.main()
