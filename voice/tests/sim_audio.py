"""End-to-end test of the real-time loop without a microphone or speakers.

A synthetic student (a Piper voice) talks to the engine through a fake mic at real-time speed, and the patient's audio
is drained by a fake speaker on the same clock. The script includes a pause mid-sentence ("let me finish") and a
barge-in while the patient is speaking. Run:  python tests/sim_audio.py [--case klaus] [--mode llm]
"""
import argparse
import asyncio
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402

BLOCK = 0.02


def to16k(audio: np.ndarray, rate: int) -> np.ndarray:
    n = int(len(audio) * main.SR / rate)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


class FakePlayer(main.Player):
    def __init__(self, device, rate, on_chunk, on_drained, agent_audio):
        import collections
        self.rate, self.on_chunk, self.on_drained, self.agent_audio = rate, on_chunk, on_drained, agent_audio
        self.q, self.lock, self.cur, self.pos, self.active = collections.deque(), threading.Lock(), None, 0, False
        self.played = 0.0
        threading.Thread(target=self._clock, daemon=True).start()

    def _clock(self):
        n = int(self.rate * BLOCK)
        buf = np.zeros((n, 1), np.float32)
        while True:
            self._cb(buf, n, None, None)
            if self.active:
                self.played += BLOCK
            time.sleep(BLOCK)

    def close(self):
        pass


class Student:
    """Plays a list of steps into the engine's frame queue in real time."""

    def __init__(self, steps):
        self.steps = steps
        self.tts = main.PiperTTS("en_GB-alan-medium", 1.0)
        self.cache = {}

    def audio(self, text):
        if text not in self.cache:
            self.cache[text] = to16k(self.tts(text), self.tts.rate)
        return self.cache[text]

    def run(self, frames, engine, done):
        def feed(x):
            for i in range(0, len(x) - main.FRAME + 1, main.FRAME):
                frames.put_nowait(x[i:i + main.FRAME] + np.random.normal(0, 0.002, main.FRAME).astype(np.float32))
                time.sleep(main.FRAME / main.SR)

        silence = lambda s: feed(np.zeros(int(main.SR * s), np.float32))
        for kind, arg in self.steps:
            if kind == "say":
                print(f"\n>>> student says: {arg}", flush=True)
                feed(self.audio(arg))
            elif kind == "pause":
                silence(arg)
            elif kind == "press":                    # the Interrupt button, for open speakers
                print("\n>>> student presses Interrupt", flush=True)
                engine.loop.call_soon_threadsafe(engine.interrupt)
                silence(arg)
            elif kind == "until_patient_speaks":     # wait until audio is playing, then `arg` seconds more
                t0 = time.time()
                while not engine.agent_audio.is_set() and time.time() - t0 < 30:
                    silence(0.064)
                silence(arg)
            elif kind == "until_quiet":              # wait for the patient to finish the reply
                t0 = time.time()
                silence(1.2)                         # longer than the end-of-turn silence, so the turn is committed
                busy = lambda: (engine.agent_audio.is_set() or engine.spec is not None or
                                (engine.reply is not None and engine.reply.task is not None and not engine.reply.task.done()))
                while busy() and time.time() - t0 < 40:
                    silence(0.064)
                silence(arg)
        done.set()


class FakeMic:
    def __init__(self, device, out):
        self.out = out

    def start(self):
        pass

    def close(self):
        pass


STEPS = [
    ("until_quiet", 0.6),
    ("say", "What brings you in today?"), ("until_quiet", 0.8),
    # pause mid-sentence for 600 ms: the patient must wait, not jump in
    ("say", "Is there anything else"), ("pause", 0.6), ("say", "going on at the moment?"), ("until_quiet", 0.8),
    ("say", "Can you tell me more about the tightness?"),
    ("until_patient_speaks", 0.7),                       # barge in while Klaus is talking
    ("say", "Sorry, when did it start?"), ("until_quiet", 0.8),
    ("say", "Um"), ("pause", 1.6),                       # thinking aloud: no reply expected
    ("say", "Do you smoke?"), ("until_quiet", 0.5),
]


async def amain(args):
    main.Player, main.Mic = FakePlayer, FakeMic
    ns = argparse.Namespace(case=args.case, text=False, script=None, mode=args.mode, model=args.model,
                            ollama="http://127.0.0.1:11434", cpu_only=args.cpu_only, num_ctx=4096, max_tokens=90,
                            history_turns=24, whisper=args.whisper, stt_threads=6, voice="en_GB-alan-medium",
                            silence_ms=900, pause_ms=250, hold_ms=700, no_barge_in=False, barge_in=True, input_device=None,
                            output_device=None, host="127.0.0.1", port=8765, no_web=True, verbose=False,
                            local=True, openai_model="gpt-4o-mini",
                            cases=args.cases)
    eng = main.Engine(ns)
    student = Student(STEPS)
    student.audio("warm up")
    done = threading.Event()
    run = asyncio.create_task(eng.run())
    while not getattr(eng, "vad_worker", None) or not eng.listening:
        if run.done():
            run.result()                      # surface a start-up error instead of waiting forever
        await asyncio.sleep(0.1)
    threading.Thread(target=student.run, args=(eng.vad_worker.frames, eng, done), daemon=True).start()
    while not done.is_set():
        await asyncio.sleep(0.2)
    await asyncio.sleep(1.0)
    tot = [m["total_ms"] for m in eng.metrics]
    print("\n==== summary ====")
    print(f"patient replies: {len(eng.metrics)} · interruptions: {sum('(interrupted' in h['content'] or h['content'].endswith('—') for h in eng.history if h['role'] == 'assistant')}")
    if tot:
        print(f"end of student speech → first patient audio: median {np.median(tot):.0f} ms, max {max(tot):.0f} ms")
    for m in eng.metrics:
        print("  ", m)
    print("history roles:", [h["role"] for h in eng.history])
    run.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="klaus")
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--whisper", default="tiny.en")
    ap.add_argument("--cases", default=str(Path(main.HERE) / "cases.json"))
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    asyncio.run(amain(a))
