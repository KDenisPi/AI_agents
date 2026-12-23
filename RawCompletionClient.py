"""
Raw, template-free single-shot text completion against either an Ollama or
a bare llama-server instance. "Raw" means the prompt is sent exactly as
given - no chat template applied - and nothing is kept between calls: no
history, no session. That's what a model trained on its own from-scratch
prompt format (e.g. Orpheus's SNAC-token format, see text_to_voice.py)
needs, and it's the one place Ollama and llama-server genuinely diverge -
unlike the OpenAI-compatible /v1/chat/completions endpoint (OllamaClient),
which is identical on both, raw completion is a different, backend-specific
endpoint on each:
    Ollama:       POST /api/generate   {"raw": true, ...}
    llama-server: POST /completion     (never applies a chat template at all)

Usage:
    client = RawCompletionClient("http://192.168.1.57:11434", "sematre/orpheus:en-3b")
    text = client.generate(prompt)

    client = RawCompletionClient("http://192.168.1.57:8080", backend="llama-server")
    text = client.generate(prompt)

    # Same call, with the token counts the server reported:
    text, usage = client.generate_with_usage(prompt)
    usage.prompt_tokens, usage.completion_tokens, usage.tokens_per_second
"""

import logging
import time
from dataclasses import dataclass

import requests

logger = logging.getLogger("raw-completion")

BACKENDS = ("ollama", "llama-server")


@dataclass(frozen=True)
class TokenUsage:
    """What one completion cost, as counted by the server itself. The same
    fields whichever backend answered; seconds are the server's own compute
    time, so they exclude the network and any wait for a free slot."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_seconds: float = 0.0
    completion_seconds: float = 0.0
    # Why generation ended, in the backend's own words. "limit" (llama-server)
    # or "length" (Ollama) means it was cut off rather than finished.
    stop_reason: str = ""
    # The part of prompt_tokens actually computed; llama-server reuses what
    # a slot still has cached, and prompt_seconds only covers the rest.
    prompt_processed: int = 0

    @property
    def prompt_tokens_per_second(self) -> float:
        return self.prompt_processed / self.prompt_seconds if self.prompt_seconds else 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.completion_seconds if self.completion_seconds else 0.0

    @property
    def cut_off(self) -> bool:
        return self.stop_reason in ("limit", "length")


class RawCompletionClient:
    def __init__(
        self,
        url: str,
        model: str | None = None,
        backend: str = "ollama",
        options: dict | None = None,
        timeout: float = 180,
        # -1 keeps the model loaded indefinitely between calls - Ollama only,
        # since a llama-server process has exactly one model loaded for its
        # whole lifetime and there is nothing to keep alive.
        keep_alive: str | int = -1,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.url = url.rstrip("/")
        # llama-server serves the one model it was started with and ignores
        # any name given to it - model only matters for the "ollama" backend.
        self.model = model
        self.backend = backend
        self.options = options or {}
        self.timeout = timeout
        self.keep_alive = keep_alive

    def generate(self, prompt: str) -> str:
        return self.generate_with_usage(prompt)[0]

    def generate_with_usage(self, prompt: str) -> tuple[str, TokenUsage]:
        start = time.perf_counter()
        ok = False
        try:
            if self.backend == "llama-server":
                result = self._generate_llama_server(prompt)
            else:
                result = self._generate_ollama(prompt)
            ok = True
            return result
        finally:
            logger.log(
                logging.INFO if ok else logging.WARNING,
                "generate(%s/%s) %s in %.2fs",
                self.backend, self.model, "ok" if ok else "failed",
                time.perf_counter() - start,
            )

    def _generate_ollama(self, prompt: str) -> tuple[str, TokenUsage]:
        response = requests.post(
            f"{self.url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                # Without this Ollama applies the model's chat template and
                # a from-scratch prompt format never reaches the model.
                "raw": True,
                "stream": False,
                "options": self.options,
                "keep_alive": self.keep_alive,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        # Durations are in nanoseconds.
        return body.get("response", ""), TokenUsage(
            prompt_tokens=body.get("prompt_eval_count", 0),
            completion_tokens=body.get("eval_count", 0),
            prompt_seconds=body.get("prompt_eval_duration", 0) / 1e9,
            completion_seconds=body.get("eval_duration", 0) / 1e9,
            stop_reason=body.get("done_reason", ""),
            prompt_processed=body.get("prompt_eval_count", 0),
        )

    def _generate_llama_server(self, prompt: str) -> tuple[str, TokenUsage]:
        # llama.cpp's own /completion, not the OpenAI-compatible
        # /v1/completions - it never applies a chat template (there is no
        # "raw" flag to set because there is nothing to opt out of).
        response = requests.post(
            f"{self.url}/completion",
            json={"prompt": prompt, "stream": False, **self.options},
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        timings = body.get("timings", {})
        # tokens_evaluated is the whole prompt; timings.prompt_n would leave
        # out whatever the slot still had cached from an earlier request.
        return body.get("content", ""), TokenUsage(
            prompt_tokens=body.get("tokens_evaluated", 0),
            completion_tokens=body.get("tokens_predicted", 0),
            prompt_seconds=timings.get("prompt_ms", 0) / 1e3,
            completion_seconds=timings.get("predicted_ms", 0) / 1e3,
            stop_reason=body.get("stop_type", ""),
            prompt_processed=timings.get("prompt_n", 0),
        )
