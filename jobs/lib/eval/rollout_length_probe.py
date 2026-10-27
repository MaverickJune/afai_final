"""Response lengths of a model on GRPO training prompts, sampled like the GRPO rollouts, for choosing the maximum
response length. Talks to a running SGLang server (native /generate API).

usage: python rollout_length_probe.py --server URL --tokenizer HF_DIR --data GRPO_JSONL --out JSON
                                      [--n 384] [--max-new 16384] [--n-stop-check 32] [--seed 0]
                                      [--temperature 1.0] [--top-p 1.0] [--samples SAMPLES_JSONL]
Part 1: --n random prompts, temperature 1, top-p 1, top-k -1 (the rollout settings), up to --max-new tokens,
        stop at <|endoftext|> or <|im_end|> (the SFT -> GRPO config). Reports the length distribution, the share that
        would be cut off at 8192 / 16384 tokens, and the mean `math` reward (slime's grade_answer_verl, as in training)
        with each cap (a response cut off at the cap scores 0, as it would in training).
Part 2: --n-stop-check of those prompts again, stopping at <|endoftext|> only (slime's default for this checkpoint):
        how often the model writes on after <|im_end|>.
Runs inside the slime container.
"""

import argparse
import json
import random
import signal
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
from transformers import AutoTokenizer

ENDOFTEXT, IM_END = 151643, 151645
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "skip_special_tokens": False, "no_stop_trim": True,
            "spaces_between_special_tokens": False}  # = slime's rollout sampling params
CHUNK, WORKERS = 16, 32


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=4 * 3600) as r:
        return json.loads(r.read())


def generate(server, prompts, max_new, stop_ids, temperature=1.0, top_p=1.0):
    sp = {**SAMPLING, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new,
          "stop_token_ids": stop_ids}
    chunks = [prompts[i:i + CHUNK] for i in range(0, len(prompts), CHUNK)]
    with ThreadPoolExecutor(WORKERS) as ex:
        res = ex.map(lambda c: post(f"{server}/generate", {"text": c, "sampling_params": [sp] * len(c)}), chunks)
        out = [r for rs in res for r in rs]
    return [{"text": r["text"], "tokens": r["meta_info"]["completion_tokens"],
             "finish": r["meta_info"]["finish_reason"]["type"]} for r in out]


def _timeout(signum, frame):
    raise TimeoutError


def grade(args):
    from slime.rollout.rm_hub.math_utils import grade_answer_verl
    response, label = args
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(10)
    try:
        return int(bool(grade_answer_verl(response, label)))
    except Exception:
        return 0
    finally:
        signal.alarm(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=384)
    p.add_argument("--max-new", type=int, default=16384)
    p.add_argument("--n-stop-check", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--samples", default="", help="also write every part-1 response here (jsonl)")
    a = p.parse_args()

    rows = [json.loads(l) for l in open(a.data)]
    rows = random.Random(a.seed).sample(rows, a.n)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]

    print(f"=== part 1: {a.n} prompts, max_new {a.max_new}, stop {[ENDOFTEXT, IM_END]}, "
          f"temperature {a.temperature}, top-p {a.top_p}", flush=True)
    res = generate(a.server, prompts, a.max_new, [ENDOFTEXT, IM_END], a.temperature, a.top_p)
    lens = np.array([r["tokens"] for r in res])
    with Pool(8) as pool:
        rewards = np.array(pool.map(grade, [(r["text"], row["label"]) for r, row in zip(res, rows)]))
    caps = {}
    for cap in (4096, 8192, 12288, 16384):
        cut = lens >= cap if cap == a.max_new else lens > cap
        caps[cap] = {"cut_off": round(float(cut.mean()), 4), "mean_reward": round(float((rewards * ~cut).mean()), 4)}
    ended_im_end = sum(r["finish"] == "stop" and r["text"].endswith("<|im_end|>") for r in res)
    # Turn structure: did the response close its reasoning (</think>) before it ended?
    closed = np.array(["</think>" in r["text"] for r in res])
    stopped = np.array([r["finish"] == "stop" for r in res])
    summary = {
        "n": a.n, "max_new": a.max_new, "seed": a.seed, "temperature": a.temperature, "top_p": a.top_p,
        "think_closed": int(closed.sum()),
        "stopped_without_think_close": int((stopped & ~closed).sum()),
        "mean_reward_stopped_closed": round(float(rewards[stopped & closed].mean()), 4) if (stopped & closed).any() else None,
        "mean_reward_stopped_unclosed": round(float(rewards[stopped & ~closed].mean()), 4) if (stopped & ~closed).any() else None,
        "length": {"mean": float(lens.mean()), **{f"p{q}": float(np.percentile(lens, q)) for q in (50, 75, 90, 95, 99)},
                   "max": int(lens.max())},
        "by_cap": caps,
        "finish_length": int(sum(r["finish"] == "length" for r in res)),
        "ended_with_im_end": int(ended_im_end),
    }
    print(json.dumps(summary, indent=1), flush=True)
    if a.samples:
        with open(a.samples, "w") as f:
            for r, row, rw in zip(res, rows, rewards):
                f.write(json.dumps({"row_index": row["row_index"], "label": row["label"], "reward": int(rw), **r},
                                   ensure_ascii=False) + "\n")
    unclosed = [r["text"] for r in res if r["finish"] == "stop" and "</think>" not in r["text"]]
    for t in unclosed[:3]:
        print("--- stopped without </think>, tail:", repr(t[-400:]), flush=True)

    k = a.n_stop_check
    print(f"=== part 2: {k} prompts, stop {[ENDOFTEXT]} only (slime default for this checkpoint)", flush=True)
    res2 = generate(a.server, prompts[:k], a.max_new, [ENDOFTEXT], a.temperature, a.top_p) if k else []
    after = [r["text"].split("<|im_end|>", 1)[1] if "<|im_end|>" in r["text"] else None for r in res2]
    ran_on = [x for x in after if x is not None and x.replace("<|endoftext|>", "").strip()]
    summary["stop_check"] = {
        "n": k,
        "has_im_end": sum(x is not None for x in after),
        "text_after_im_end": len(ran_on),
        "mean_tokens_after_im_end": float(np.mean([len(tok(x, add_special_tokens=False).input_ids) for x in ran_on]))
        if ran_on else 0.0,
        "examples_after_im_end": [x[:300] for x in ran_on[:3]],
        "examples_before_im_end_tail": [r["text"].split("<|im_end|>", 1)[0][-300:] for r in res2
                                        if "<|im_end|>" in r["text"]][:3],
        "finish_length": sum(r["finish"] == "length" for r in res2),
    }
    print(json.dumps(summary["stop_check"], indent=1, ensure_ascii=False), flush=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
