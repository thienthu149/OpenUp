"""How the student sounds, compared with how they usually sound: raised voice, sharp, rushed.

Only used when the student switched coaching on. Works on this computer from loudness, pitch and pace; no model, and
neither the audio nor the measurements are stored or sent anywhere. It hears delivery, not feelings.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 640               # 40 ms
MIN_VOICED_S = 0.5        # shorter than this says nothing reliable
LEARN = 2                 # ordinary utterances needed before judging anything


@dataclass
class Sound:
    loud: float           # dB, voiced parts only
    pitch: float          # Hz, 0 if unclear
    pace: float           # words per second, 0 for very short answers


def _pitch(frame: np.ndarray) -> float:
    x = frame - frame.mean()
    e = float(np.dot(x, x))
    if e <= 0:
        return 0.0
    lo, hi = SR // 400, SR // 75
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lag = lo + int(np.argmax(ac[lo:hi]))
    return SR / lag if ac[lag] > 0.45 * e else 0.0


def measure(audio: np.ndarray, text: str) -> Sound | None:
    n = len(audio) // FRAME
    if n < 5:
        return None
    frames = audio[:n * FRAME].reshape(n, FRAME).astype(np.float64)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-7)
    voiced = db > db.max() - 22          # ignore the silence around and between words
    if voiced.sum() * FRAME / SR < MIN_VOICED_S:
        return None
    pitches = [p for p in (_pitch(f) for f in frames[voiced]) if p]
    words = len(text.split())
    seconds = (np.flatnonzero(voiced)[-1] - np.flatnonzero(voiced)[0] + 1) * FRAME / SR
    return Sound(float(db[voiced].mean()), float(np.median(pitches)) if len(pitches) >= 5 else 0.0,
                 words / seconds if words >= 5 else 0.0)


class Tone:
    """Learns the student's ordinary voice during the consultation and notices clear departures from it."""

    def __init__(self) -> None:
        self.usual: collections.deque[Sound] = collections.deque(maxlen=8)

    def label(self, s: Sound | None) -> str:
        if s is None or len(self.usual) < LEARN:
            return ""
        louder = s.loud - float(np.median([u.loud for u in self.usual]))
        pitches = [u.pitch for u in self.usual if u.pitch]
        paces = [u.pace for u in self.usual if u.pace]
        higher = s.pitch / float(np.median(pitches)) if pitches and s.pitch else 1.0
        faster = s.pace / float(np.median(paces)) if paces and s.pace else 1.0
        if louder >= 6 and (higher >= 1.2 or faster >= 1.25):
            return "sharp"
        if louder >= 8:
            return "raised"
        if faster >= 1.6 and s.pace >= 4.5:
            return "rushed"
        return ""

    def learn(self, s: Sound | None, label: str) -> None:
        if s is not None and not label:          # a raised voice must not become the new normal
            self.usual.append(s)
