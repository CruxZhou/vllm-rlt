"""Record and compare full-depth greedy completions from SenseNova servers."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = {
    "single_token": "Hello",
    "english": "The capital city of France is",
    "chinese": "北京是中国的首都。上海位于",
    "chunked": "A fox crossed the river while the village slept. " * 160 + "The animal was a",
}
OUTPUT_TOKENS = 16


def complete(base_url, token_ids):
    body = {
        "model": "sensenova",
        "prompt": token_ids,
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "logprobs": 1,
    }
    request = Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        choice = json.load(response)["choices"][0]
    output = choice["token_ids"]
    logprobs = choice["logprobs"]["token_logprobs"]
    if len(output) != OUTPUT_TOKENS or len(logprobs) != OUTPUT_TOKENS:
        raise RuntimeError(f"Expected {OUTPUT_TOKENS} output tokens and corresponding logprobs")
    return {"token_ids": output, "token_logprobs": logprobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("checkpoint", help="Local SenseNova checkpoint directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Previously recorded reference results")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False
    )
    prompts = {
        name: tokenizer.encode(prompt, add_special_tokens=False) for name, prompt in PROMPTS.items()
    }
    prompts["single_token"] = prompts["single_token"][:1]
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if reference["prompts"] != prompts:
            raise SystemExit("Reference and candidate use different input token IDs")

    serial = [complete(args.base_url, token_ids) for token_ids in prompts.values()]
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        concurrent = list(pool.map(lambda ids: complete(args.base_url, ids), prompts.values()))
    results = {
        "prompts": prompts,
        "serial": dict(zip(prompts, serial, strict=True)),
        "concurrent": dict(zip(prompts, concurrent, strict=True)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")

    failures = []
    expected = reference["serial"] if args.reference else results["serial"]
    for mode in ("serial", "concurrent"):
        for name, actual in results[mode].items():
            target = expected[name]
            if actual["token_ids"] != target["token_ids"]:
                failures.append(f"{mode}/{name}")
                continue
            delta = max(
                abs(x - y)
                for x, y in zip(actual["token_logprobs"], target["token_logprobs"], strict=True)
            )
            print(f"{mode}/{name} max absolute logprob difference = {delta:.6g}")
    if failures:
        raise SystemExit(f"Greedy token mismatch for {', '.join(failures)}. See {args.output}")


if __name__ == "__main__":
    main()
