"""
Token accounting of the text-to-speech requests, with the model server and
the vocoder faked - needs neither running. For figures from the real model
see examples/test_tts_tokens.py.

    docker exec ai-server python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Config import Config
from RawCompletionClient import RawCompletionClient, TokenUsage
from text_to_voice import CODEBOOK_SIZE, FIRST_AUDIO_TOKEN, ChunkUsage, TextToVoice, TextToVoiceError

FRAME = "".join(f"<custom_token_{FIRST_AUDIO_TOKEN + slot * CODEBOOK_SIZE}>" for slot in range(7))


def llama_reply(content: str, generated: int, stop: str = "eos") -> dict:
    return {
        "content": content, "tokens_evaluated": 11, "tokens_predicted": generated, "stop_type": stop,
        # prompt_n below tokens_evaluated, as when part of the prompt was cached.
        "timings": {"prompt_n": 4, "prompt_ms": 50.0, "predicted_ms": 2000.0},
    }


class ClientUsage(unittest.TestCase):
    def ask(self, backend: str, body: dict) -> tuple[str, TokenUsage]:
        with patch("RawCompletionClient.requests.post") as post:
            post.return_value.json.return_value = body
            return RawCompletionClient("http://x", "m", backend=backend).generate_with_usage("p")

    def test_llama_server(self):
        text, usage = self.ask("llama-server", llama_reply("hi", 200))
        self.assertEqual(text, "hi")
        self.assertEqual(usage, TokenUsage(11, 200, 0.05, 2.0, "eos", 4))
        self.assertEqual(usage.tokens_per_second, 100)
        self.assertEqual(usage.prompt_tokens_per_second, 80)  # 4 processed, not 11
        self.assertFalse(usage.cut_off)

    def test_ollama(self):
        text, usage = self.ask("ollama", {
            "response": "hi", "prompt_eval_count": 11, "eval_count": 200,
            "prompt_eval_duration": 50_000_000, "eval_duration": 2_000_000_000, "done_reason": "length",
        })
        self.assertEqual(text, "hi")
        self.assertEqual(usage, TokenUsage(11, 200, 0.05, 2.0, "length", 11))
        self.assertTrue(usage.cut_off)

    def test_missing_counts(self):
        _, usage = self.ask("ollama", {"response": "hi"})
        self.assertEqual(usage, TokenUsage())
        self.assertEqual(usage.tokens_per_second, 0)


class SamplingOptions(unittest.TestCase):
    def sent(self, backend: str) -> dict:
        with patch.dict(os.environ, {"VOICE_TEMPERATURE": "0.5", "VOICE_TOP_P": "", "VOICE_REPEAT_PENALTY": "1.3"}):
            options = Config.from_env().voice_options
        with patch("RawCompletionClient.requests.post") as post:
            post.return_value.json.return_value = {}
            RawCompletionClient("http://x", "m", backend=backend, options=options).generate("p")
            return post.call_args.kwargs["json"]

    def test_reach_both_backends(self):
        # VOICE_TOP_P is blank, so it falls back to the default.
        expected = {"temperature": 0.5, "top_p": 0.9, "repeat_penalty": 1.3}
        self.assertEqual(self.sent("ollama")["options"], expected)
        body = self.sent("llama-server")
        self.assertEqual({k: body[k] for k in expected}, expected)


class RequestTiming(unittest.TestCase):
    def test_wait_is_what_the_server_did_not_compute(self):
        usage = TokenUsage(11, 200, 0.5, 2.0)
        self.assertAlmostEqual(ChunkUsage("x", usage, 7, 3.0).wait_seconds, 0.5)
        self.assertEqual(ChunkUsage("x", usage, 7, 2.4).wait_seconds, 0)


class SynthesizeStats(unittest.TestCase):
    def synthesize(self, text: str, replies: dict[str, dict], stats: dict) -> None:
        def post(url, json, timeout):
            reply = next(body for key, body in replies.items() if key in json["prompt"])
            return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: reply})()

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("RawCompletionClient.requests.post", post),
            patch("text_to_voice._vocoder", return_value=(None, "cpu")),
            patch.object(TextToVoice, "_decode", return_value=np.zeros(2400, dtype=np.float32)),
        ):
            TextToVoice("http://x", "m", output_dir=folder, backend="llama-server").synthesize(text, stats=stats)

    def test_totals_and_order(self):
        stats: dict = {}
        self.synthesize("One. Two.", {
            "One": llama_reply(FRAME, 9),
            "Two": llama_reply(FRAME * 2 + "Then some prose.", 20),
        }, stats)
        self.assertEqual([r.text for r in stats["requests"]], ["One.", "Two."])
        self.assertEqual([r.audio_tokens for r in stats["requests"]], [7, 14])
        self.assertEqual(stats["prompt_tokens"], 22)
        self.assertEqual(stats["completion_tokens"], 29)
        self.assertEqual(stats["tokens"], 21)

    def test_failed_request_is_still_counted(self):
        stats: dict = {}
        with self.assertRaises(TextToVoiceError):
            self.synthesize("One.", {"One": llama_reply("Only prose.", 30)}, stats)
        self.assertEqual(stats["requests"][0].usage.completion_tokens, 30)
        self.assertEqual(stats["requests"][0].audio_tokens, 0)


if __name__ == "__main__":
    unittest.main()
