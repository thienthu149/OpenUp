"""Spending limits and fallbacks for the cloud services, with fake servers: no keys, network or money."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

VOICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VOICE))
try:
    import httpx
    import numpy as np
    import cloud
except ImportError:                       # needs the engine's packages
    cloud = None


class Local:
    rate = 22050

    def __init__(self):
        self.asked = 0

    def __call__(self, text, mood="neutral"):
        self.asked += 1
        return np.zeros(10, np.float32)

    async def stream(self, messages, num_predict=90):
        self.asked += 1
        yield "local reply."


def sse(*words):
    lines = [f'data: {json.dumps({"choices": [{"delta": {"content": w}}]})}\n\n' for w in words]
    return "".join(lines) + 'data: {"choices": [], "usage": {"total_tokens": 120}}\n\ndata: [DONE]\n\n'


@unittest.skipIf(cloud is None, "engine packages not installed")
class Cloud(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.budget = cloud.Budget(self.dir / "usage.json")
        self.seen = []

    def tearDown(self):
        self.tmp.cleanup()

    def llm(self, status=200):
        def answer(req):
            self.seen.append(json.loads(req.content))
            return httpx.Response(status, text=sse("Cloud ", "reply."))
        self.backup = Local()
        client = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(answer))
        return cloud.CloudLLM("k", "test-model", self.backup, self.budget, client)

    def say(self, llm, history=1):
        messages = [{"role": "system", "content": "s"}] + [{"role": "user", "content": str(i)} for i in range(history)]

        async def run():
            return "".join([d async for d in llm.stream(messages, 500)])
        return asyncio.run(run())

    def test_reply_is_short_and_history_trimmed(self):
        self.assertEqual(self.say(self.llm(), history=40), "Cloud reply.")
        self.assertEqual(self.seen[0]["max_completion_tokens"], 70)
        self.assertEqual(len(self.seen[0]["messages"]), 1 + cloud.HISTORY_MESSAGES)
        self.assertEqual(self.budget.day["openai_tokens"], 120)

    def test_session_limit_switches_to_the_local_model(self):
        llm = self.llm()
        replies = [self.say(llm) for _ in range(42)]
        self.assertEqual(len(self.seen), 40)
        self.assertEqual(replies[-1], "local reply.")
        self.budget.new_session()
        self.assertEqual(self.say(llm), "Cloud reply.")

    def test_daily_count_survives_a_restart(self):
        self.say(self.llm())
        self.assertEqual(cloud.Budget(self.dir / "usage.json")._day()["openai_calls"], 1)

    def test_bad_key_falls_back_and_is_not_retried(self):
        llm = self.llm(status=401)
        self.assertEqual([self.say(llm), self.say(llm)], ["local reply."] * 2)
        self.assertEqual(len(self.seen), 1)

    def voice(self, status=200, patient="klaus"):
        pcm = (np.ones(100, np.int16) * 1000).tobytes()

        def answer(req):
            if req.url.path.endswith("/voices"):
                return httpx.Response(200, json={"voices": cloud.STANDARD})
            self.seen.append(json.loads(req.content))
            return httpx.Response(status, content=pcm)
        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(answer))
        service = cloud.ElevenLabs("k", self.budget, client, self.dir / "tts")
        self.local = Local()
        return cloud.ElevenVoice(service, service.voice_for(patient, "m", "58"), self.local, patient)

    def test_a_line_is_paid_for_once(self):
        v = self.voice()
        first, second = v("Hello there.", "neutral"), v("Hello there.", "neutral")
        self.assertEqual(len(self.seen), 1)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(self.budget.day["eleven_chars"], len("[dry] Hello there."))
        self.assertTrue(v.cached("Hello there.", "neutral"))

    def test_character_limit_uses_the_local_voice(self):
        v = self.voice()
        for i in range(30):
            v(f"{i:02d} " + "x" * 200, "neutral")
        self.assertLessEqual(self.budget.day["eleven_chars"], 2500)
        self.assertEqual(len(self.seen) + self.local.asked, 30)
        self.assertGreater(self.local.asked, 0)

    def test_service_error_uses_the_local_voice(self):
        v = self.voice(status=401)
        v("One."), v("Two.")
        self.assertEqual((len(self.seen), self.local.asked), (1, 2))

    def test_expression_depends_on_the_patient_and_mood(self):
        self.voice(patient="klaus")("It hurts.", "grave")
        self.voice(patient="weber")("It hurts.", "grave")
        self.assertEqual([r["text"] for r in self.seen], ["[quietly serious] It hurts.", "[frightened] It hurts."])
        self.assertEqual({r["model_id"] for r in self.seen}, {"eleven_v4_turbo"})

    def test_older_models_never_get_tags(self):
        self.assertEqual(cloud.tagged("Hello.", "klaus", "upset", "eleven_flash_v2_5"), "Hello.")

    def test_refused_model_falls_back_to_the_cheap_one_without_tags(self):
        def answer(req):
            if req.url.path.endswith("/voices"):
                return httpx.Response(200, json={"voices": cloud.STANDARD})
            body = json.loads(req.content)
            self.seen.append(body)
            return httpx.Response(422 if body["model_id"] == "eleven_v4_turbo" else 200, content=b"\0\0" * 50)
        client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(answer))
        service = cloud.ElevenLabs("k", self.budget, client, self.dir / "tts")
        cloud.ElevenVoice(service, cloud.STANDARD[0], Local(), "klaus")("Hello.", "upset")
        self.assertEqual((self.seen[-1]["model_id"], self.seen[-1]["text"]), (cloud.CHEAP_MODEL, "Hello."))

    def test_each_patient_gets_a_different_fitting_voice(self):
        chosen = cloud.assign_voices(cloud.STANDARD)
        self.assertEqual(len({v["voice_id"] for v in chosen.values()}), 5)
        for pid, (gender, _) in cloud.PROFILES.items():
            self.assertEqual(chosen[pid]["labels"]["gender"], gender, pid)


if __name__ == "__main__":
    unittest.main()
