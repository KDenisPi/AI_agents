"""
Token and timing statistics for live requests to the text-to-speech model.

Speaks each text through TextToVoice with the settings from .env and prints
what every model request cost. One request is one chunk - synthesize() cuts
an answer up at its punctuation.

    prompt   tokens sent (the text, the voice name and the format markers)
    gen      tokens the model generated
    audio    how many of those became sound
    unused   the rest: a few control markers are normal, more means the
             model wrote prose after the speech, which costs time
    wait s   request time the server wasn't computing: queue and network
    prompt s time the server spent reading the prompt
    gen s    time the server spent generating
    total s  the whole request, as seen from here
    p tok/s  prompt reading speed
    g tok/s  generation speed of this one request
    stop     why it ended; "limit"/"length" means it was cut off

Run it in the ai-server container, which has torch and snac:
    docker exec ai-server python examples/test_tts_tokens.py
    docker exec ai-server python examples/test_tts_tokens.py "Some text." --repeat 5
    docker exec ai-server python examples/test_tts_tokens.py --parallel 4
    docker exec ai-server python examples/test_tts_tokens.py --json logs/tts_tokens.json
"""

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import text_to_voice
from Config import Config
from text_to_voice import TextToVoice

# One chunk each, so --parallel 4 is exactly four model requests at a time.
TEXTS = [
    "The outside temperature is 27 degrees.",
    "The living room is five degrees warmer than the garden.",
    "The washing machine used two kilowatt hours of energy today.",
    "Humidity in the bedroom has been stable since this morning.",
]

ROW = "{:<26.26} {:>6} {:>5} {:>5} {:>6} {:>6} {:>8} {:>6} {:>7} {:>7} {:>7}  {}"
HEADER = ROW.format(
    "request", "prompt", "gen", "audio", "unused",
    "wait s", "prompt s", "gen s", "total s", "p tok/s", "g tok/s", "stop",
)


def print_request(request) -> None:
    if request is None:
        print(ROW.format("(no answer)", *["-"] * 11))
        return
    usage = request.usage
    print(ROW.format(
        request.text, usage.prompt_tokens, usage.completion_tokens, request.audio_tokens,
        usage.completion_tokens - request.audio_tokens,
        f"{request.wait_seconds:.2f}", f"{usage.prompt_seconds:.3f}",
        f"{usage.completion_seconds:.2f}", f"{request.seconds:.2f}",
        f"{usage.prompt_tokens_per_second:.0f}", f"{usage.tokens_per_second:.1f}", usage.stop_reason,
    ))


def spread(label: str, values: list[float], unit: str) -> None:
    mean = sum(values) / len(values)
    print(f"  {label:<18}{mean:.2f} {unit} average ({min(values):.2f} - {max(values):.2f})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Token statistics for the text-to-speech model")
    parser.add_argument("texts", nargs="*", help="what to speak (default: four samples)")
    parser.add_argument("--repeat", type=int, default=1, help="speak each text this many times")
    parser.add_argument("--parallel", type=int, default=1, help="speak this many texts at the same time")
    parser.add_argument("--voice", help="voice to use (default: OLLAMA_VOICE)")
    parser.add_argument("--json", type=Path, help="also write the per-request figures here")
    args = parser.parse_args()
    if args.repeat < 1 or args.parallel < 1:
        parser.error("--repeat and --parallel must be at least 1")

    config = Config.from_env()
    # Not config.configure_logging(): that would write into the server's log.
    logging.basicConfig(level=logging.WARNING)

    tts = TextToVoice(
        config.ollama_url_text_to_voice,
        config.ollama_model_text_to_voice,
        voice=args.voice or config.ollama_voice,
        output_dir=config.voice_output_dir,
        options=config.voice_options,
        retention_hours=config.voice_retention_hours,
        max_workers=config.voice_max_workers,
        backend=config.ollama_backend_text_to_voice,
    )
    text_to_voice._vocoder()  # load it now, so the first text isn't charged for it

    def speak(job: tuple[int, str]) -> tuple[str, dict, str | None]:
        number, text = job
        stats: dict = {}
        path = Path(config.voice_output_dir) / f"token-test-{number}.wav"
        try:
            tts.synthesize(text, path=path, stats=stats)
        except Exception as e:  # noqa: BLE001 - one failure shouldn't lose the other figures
            return text, stats, str(e)
        return text, stats, None

    print(f"{tts.model} at {config.ollama_url_text_to_voice}, voice {tts.voice}, {args.parallel} at a time")
    print(", ".join(f"{name} {value}" for name, value in config.voice_options.items()))
    jobs = list(enumerate((args.texts or TEXTS) * args.repeat, 1))
    requests, runs, failed = [], [], 0
    audio_seconds = vocoding = wall = 0.0
    # Whole batches rather than a rolling pool, so every request in a full
    # batch starts alongside the others.
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for first in range(0, len(jobs), args.parallel):
            started = time.perf_counter()
            results = list(pool.map(speak, jobs[first : first + args.parallel]))
            batch = time.perf_counter() - started
            wall += batch

            print(f"\nBatch {first // args.parallel + 1}: {len(results)} text(s) in {batch:.2f}s\n{HEADER}")
            for text, stats, error in results:
                for request in stats.get("requests", []):
                    print_request(request)
                if error:
                    failed += 1
                    print(f"FAILED: {error}")
                audio_seconds += stats.get("audio_seconds", 0)
                vocoding += stats.get("vocoding", 0)
                answered = [r for r in stats.get("requests", []) if r]
                requests += answered
                runs.append({
                    "text": text,
                    "error": error,
                    "audio_seconds": stats.get("audio_seconds"),
                    "elapsed": stats.get("elapsed"),
                    "vocoding": stats.get("vocoding"),
                    "requests": [
                        asdict(r) | {
                            "wait_seconds": r.wait_seconds,
                            "prompt_tokens_per_second": r.usage.prompt_tokens_per_second,
                            "tokens_per_second": r.usage.tokens_per_second,
                        }
                        for r in answered
                    ],
                })

    prompt = sum(r.usage.prompt_tokens for r in requests)
    generated = sum(r.usage.completion_tokens for r in requests)
    audio = sum(r.audio_tokens for r in requests)
    print(f"\nTotal: {len(runs)} text(s), {failed} failed, {len(requests)} model request(s), {args.parallel} text(s) at a time")
    print(f"  prompt tokens     {prompt}")
    print(f"  generated tokens  {generated}")
    if generated:
        print(f"    became audio    {audio} ({audio / generated:.0%})")
        print(f"    unused          {generated - audio} ({(generated - audio) / generated:.0%})")
    print(f"  cut off           {sum(r.usage.cut_off for r in requests)} request(s)")
    if requests:
        spread("request time", [r.seconds for r in requests], "s")
        spread("  waiting", [r.wait_seconds for r in requests], "s")
        spread("  reading prompt", [r.usage.prompt_seconds for r in requests], "s")
        spread("  generating", [r.usage.completion_seconds for r in requests], "s")
        spread("speed per request", [r.usage.tokens_per_second for r in requests], "tok/s")
    print(f"  vocoding          {vocoding:.2f} s in all")
    print(f"  wall time         {wall:.2f} s")
    print(f"  throughput        {generated / wall:.1f} tok/s over all requests")
    print(f"  audio             {audio_seconds:.1f} s ({audio_seconds / wall:.2f}x realtime)")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {"parallel": args.parallel, "wall_seconds": wall, "texts": runs}, indent=2, ensure_ascii=False
        ))
        print(f"Wrote {args.json}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
