#!/usr/bin/env python3
"""Build a curated SFT pair for Vertyshka_AI using the exact MorphBPE v6 vocabulary.

Install: python -m pip install "datasets>=3,<5" datasketch tqdm
Run: python build_sft.py --tokenizer-dir ./data --output-dir ./data --max-samples 40000

Output: sft_train.jsonl, sft_val.jsonl, sft_dataset_stats.json.
The Rust loader masks every non-assistant message from the loss.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from clean_pretrain import MorphBPEv6, load_stream, make_minhash

SOURCES = {
    "rus": [
        {"id": "Lev384501/russian_instructions_2_cleaned", "config": None, "split": "train", "license": "MIT", "adapter": "messages"},
        {"id": "attn-signs/ru-instructions", "config": None, "split": "train", "license": "Apache-2.0", "adapter": "prompt_answer"},
    ],
    "rust": [
        {"id": "Convence/Rust-Coder", "config": None, "split": "train", "license": "Apache-2.0", "adapter": "rust_coder"},
        {"id": "Fortytwo-Network/Strandset-Rust-v1", "config": None, "split": "train", "license": "Apache-2.0", "adapter": "strandset"},
    ],
    "math": [
        {"id": "AI-MO/NuminaMath-CoT", "config": None, "split": "train", "license": "Apache-2.0", "adapter": "math"},
        {"id": "openai/gsm8k", "config": "main", "split": "train", "license": "MIT", "adapter": "gsm8k"},
    ],
    "agent": [
        {"id": "local:quality_feedback_sft.jsonl", "config": None, "split": "local", "license": "user-approved", "adapter": "messages", "local_feedback": True},
    ],
}
ALLOW_LICENSES = {"MIT", "Apache-2.0", "user-approved"}


def parse_object(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def normalize_messages(raw: Any) -> list[dict[str, str]]:
    raw = parse_object(raw)
    if not isinstance(raw, list):
        return []
    role_map = {
        "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
        "system": "system", "developer": "developer", "tool": "tool",
        "function": "tool", "observation": "tool",
    }
    out: list[dict[str, str]] = []
    for item in raw:
        item = parse_object(item)
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "").lower()
        role = role_map.get(role, role)
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            continue
        body = item.get("content", item.get("value", item.get("text", "")))
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, sort_keys=True)
        body = str(body or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if body:
            out.append({"role": role, "content": body})
    system = [m for m in out if m["role"] == "system"][:1]
    rest = [m for m in out if m["role"] != "system"]
    while rest and rest[0]["role"] != "user":
        rest.pop(0)
    return system + rest


def adapt(category: str, adapter: str, row: dict[str, Any]) -> list[dict[str, str]]:
    if adapter in {"messages", "toolbench"}:
        return normalize_messages(row.get("messages") or row.get("conversations"))
    if adapter == "prompt_answer":
        user = str(row.get("prompt") or "").strip()
        assistant = str(row.get("answer") or "").strip()
    elif adapter == "rust_coder":
        user = str(row.get("instruction") or "").strip()
        code = str(row.get("code") or "").strip()
        explanation = str(row.get("explanation") or "").strip()
        if not user or not code:
            return []
        assistant = "Решение на Rust:\n" + code
        if explanation:
            assistant += "\n\nОбъяснение:\n" + explanation
    elif adapter == "strandset":
        inputs = parse_object(row.get("input_data"))
        outputs = parse_object(row.get("output_data"))
        inputs = inputs if isinstance(inputs, dict) else {}
        outputs = outputs if isinstance(outputs, dict) else {}
        user = str(inputs.get("description") or inputs.get("instruction") or inputs.get("title") or "").strip()
        context = str(inputs.get("code_context") or inputs.get("context") or "").strip()
        code = str(outputs.get("code") or outputs.get("solution") or outputs.get("output") or "").strip()
        tests = str(outputs.get("tests") or outputs.get("test") or "").strip()
        if not user or not code:
            return []
        if context:
            user += "\n\nКонтекст Rust:\n" + context
        assistant = "Решение на Rust:\n" + code
        if tests:
            assistant += "\n\nТесты:\n" + tests
    elif adapter == "math":
        user = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
        assistant = str(row.get("solution") or row.get("response") or row.get("answer") or "").strip()
    elif adapter == "gsm8k":
        user = "Реши задачу пошагово:\n" + str(row.get("question") or "").strip()
        assistant = str(row.get("answer") or "").strip()
    else:
        return []
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}] if user and assistant else []


def token_count(messages: list[dict[str, str]], tokenizer: MorphBPEv6) -> int:
    total = 0
    for message in messages:
        total += tokenizer.count("### " + message["role"] + ":\n")
        total += tokenizer.count(message["content"])
        total += 1
    return total


def trim_context(messages: list[dict[str, str]], tokenizer: MorphBPEv6, limit: int):
    """Drop oldest complete turns; never truncate the final assistant target."""
    messages = [dict(m) for m in messages]
    if not messages or messages[-1]["role"] != "assistant":
        return None
    if tokenizer.count(messages[-1]["content"]) + tokenizer.count("### assistant:\n") + 1 > limit:
        return None

    while token_count(messages, tokenizer) > limit:
        start = 1 if messages and messages[0]["role"] == "system" else 0
        if len(messages) - start <= 2:
            return None
        # Remove the oldest user message and the assistant/tool turn that answered it.
        if messages[start]["role"] != "user":
            del messages[start]
            continue
        end = start + 1
        while end < len(messages) - 1:
            role = messages[end]["role"]
            end += 1
            if role == "assistant":
                break
        del messages[start:end]
        while start < len(messages) - 1 and messages[start]["role"] not in {"user", "system"}:
            del messages[start]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    if not any(m["role"] == "user" for m in messages):
        return None
    return messages if token_count(messages, tokenizer) <= limit else None


def canonical(messages: list[dict[str, str]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(category: str, messages: list[dict[str, str]]) -> str:
    return hashlib.sha256((category + "\0" + canonical(messages)).encode("utf-8")).hexdigest()


def load_hash_tools():
    try:
        from datasketch import MinHash, MinHashLSH
        return MinHash, MinHashLSH
    except ImportError as exc:
        raise RuntimeError("Установи datasketch: pip install datasketch") from exc


def load_feedback_stream(path: Path):
    """Read only Candy-approved SFT examples; malformed JSONL fails with its exact line number."""
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed feedback JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            yield row


def collect(category: str, quota: int, tokenizer: MorphBPEv6, args, MinHash, MinHashLSH):
    rows = []
    stats = collections.Counter()
    seen = set()
    lsh = MinHashLSH(threshold=args.fuzzy_threshold, num_perm=64)
    sources = SOURCES[category]
    for source_index, source in enumerate(sources):
        if source["license"] not in ALLOW_LICENSES:
            raise RuntimeError("License not allowed: " + source["id"])
        remaining_sources = len(sources) - source_index
        remaining_quota = quota - len(rows)
        if remaining_quota <= 0:
            break
        # Redistribute quota when an earlier streaming source yields fewer valid samples.
        source_limit = max(1, (remaining_quota + remaining_sources - 1) // remaining_sources)
        if source.get("local_feedback"):
            if not args.feedback_path.is_file():
                stats["feedback_file_missing"] += 1
                print(
                    f"INFO: Candy feedback file not found; agent quota skipped: {args.feedback_path}",
                    file=sys.stderr,
                )
                continue
            dataset = load_feedback_stream(args.feedback_path)
        else:
            dataset = load_stream(source, args.seed + source_index, args.shuffle_buffer)
        accepted_from_source = 0
        for row in dataset:
            if len(rows) >= quota or accepted_from_source >= source_limit:
                break
            stats["rows_seen"] += 1
            if not isinstance(row, dict):
                stats["bad_row"] += 1
                continue
            messages = adapt(category, source["adapter"], row)
            messages = trim_context(messages, tokenizer, args.max_context)
            if not messages:
                stats["reject_context_or_schema"] += 1
                continue
            if not any(m["role"] == "user" for m in messages) or messages[-1]["role"] != "assistant":
                stats["reject_roles"] += 1
                continue
            length = token_count(messages, tokenizer)
            key = digest(category, messages)
            if key in seen:
                stats["duplicate_exact"] += 1
                continue
            seen.add(key)
            mh = make_minhash(canonical(messages), MinHash)
            if lsh.query(mh):
                stats["duplicate_fuzzy"] += 1
                continue
            lsh.insert(key, mh)
            rows.append({
                "category": category,
                "messages": messages,
                "tokens": length,
                "source": source["id"],
                "license": source["license"],
                "source_id": str(
                    row.get("id") or row.get("url")
                    or (row.get("metadata") or {}).get("sha256") or key
                ),
                "hash": key,
            })
            stats["accepted"] += 1
            accepted_from_source += 1
        stats["sources_processed"] += 1
        if len(rows) >= quota:
            break
    if len(rows) < quota:
        print(f"WARNING: {category} collected {len(rows)}/{quota}", file=sys.stderr)
    return rows, stats


def split_stratified(rows, fraction, cap, seed, MinHash, MinHashLSH):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    target = min(cap, max(1, round(len(rows) * fraction)))
    exact = {key: len(items) * target / max(1, len(rows)) for key, items in groups.items()}
    quota = {key: min(len(items)-1, int(value)) for key, value in exact.items()}
    remaining = target - sum(quota.values())
    for key in sorted(groups, key=lambda x: (-(exact[x] - int(exact[x])), x)):
        if remaining <= 0:
            break
        if quota[key] < len(groups[key]) - 1:
            quota[key] += 1
            remaining -= 1

    train, val = [], []
    for category, items in groups.items():
        items.sort(key=lambda row: hashlib.sha256((str(seed) + row["hash"]).encode()).digest())
        count = quota.get(category, 0)
        val.extend(items[:count])
        train.extend(items[count:])

    train_lsh = MinHashLSH(threshold=0.80, num_perm=64)
    for index, row in enumerate(train):
        train_lsh.insert(str(index), make_minhash(canonical(row["messages"]), MinHash))
    filtered_val = []
    leakage = 0
    for row in val:
        mh = make_minhash(canonical(row["messages"]), MinHash)
        if train_lsh.query(mh):
            leakage += 1
        else:
            filtered_val.append(row)
    return train, filtered_val, leakage


def write_jsonl(path: Path, rows):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            payload = {
                "messages": row["messages"],
                "metadata": {
                    "category": row["category"],
                    "source_dataset": row["source"],
                    "source_license": row["license"],
                    "source_id": row["source_id"],
                    "sha256": row["hash"],
                    "morphbpe_v6_tokens": row["tokens"],
                },
            }
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Build Vertyshka assistant-only SFT datasets.")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--max-samples", type=int, default=40000)
    parser.add_argument("--max-context", type=int, default=2048)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--val-max", type=int, default=500)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.80)
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--feedback-path", type=Path, default=Path("quality_feedback_sft.jsonl"),
                        help="User-approved Candy examples in SFT JSONL format.")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.max_samples < 100 or args.max_context < 32 or args.val_max < 1:
        parser.error("max-samples >=100, max-context >=32, val-max >=1")
    if not 0.01 <= args.val_fraction <= 0.20:
        parser.error("val-fraction must be in [0.01, 0.20]")
    if not 0.5 <= args.fuzzy_threshold <= 1.0:
        parser.error("fuzzy-threshold must be in [0.5, 1.0]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        if (args.output_dir / name).exists() and not args.replace:
            parser.error(f"{args.output_dir / name} exists; use --replace")
    return args


def main():
    args = parse_args()
    tokenizer = MorphBPEv6(args.tokenizer_dir / "tokens_v6.txt", args.tokenizer_dir / "vocab_v6.txt")
    MinHash, MinHashLSH = load_hash_tools()
    ratios = {"rus": 0.35, "rust": 0.30, "math": 0.20, "agent": 0.15}
    quotas = {key: int(args.max_samples * ratio) for key, ratio in ratios.items()}
    quotas["agent"] = args.max_samples - sum(quotas[k] for k in ("rus", "rust", "math"))

    all_rows = []
    stats = {}
    for category in ("rus", "rust", "math", "agent"):
        print(f"[{category}] target={quotas[category]}")
        rows, category_stats = collect(category, quotas[category], tokenizer, args, MinHash, MinHashLSH)
        all_rows.extend(rows)
        stats[category] = dict(category_stats)
        print(f"[{category}] accepted={len(rows)} tokens={sum(x['tokens'] for x in rows):,}")
    if len(all_rows) < 100:
        raise RuntimeError("Too few SFT dialogues survived schema and 2048-token checks.")

    train, val, leakage = split_stratified(
        all_rows, args.val_fraction, args.val_max, args.seed, MinHash, MinHashLSH
    )
    if not train or not val:
        raise RuntimeError("Empty train or validation split.")
    write_jsonl(args.output_dir / "sft_train.jsonl", train)
    write_jsonl(args.output_dir / "sft_val.jsonl", val)

    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed, "max_context": args.max_context,
        "max_samples_target": args.max_samples, "actual_total": len(all_rows),
        "train": len(train), "validation": len(val),
        "actual_validation_fraction": len(val) / len(all_rows),
        "train_category_counts": dict(collections.Counter(x["category"] for x in train)),
        "validation_category_counts": dict(collections.Counter(x["category"] for x in val)),
        "fuzzy_leakage_removed": leakage,
        "tokenizer": {"name": "MorphBPE v6", "vocab_size": 8192},
        "sources": SOURCES, "stats": stats,
        "feedback_path": str(args.feedback_path),
        "feedback_examples": stats.get("agent", {}).get("accepted", 0),
        "loss_mask": "Rust loader masks user/system/developer/tool; assistant targets only.",
    }
    tmp = args.output_dir / "sft_dataset_stats.json.tmp"
    output = args.output_dir / "sft_dataset_stats.json"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, output)
    print(json.dumps({
        "train": len(train), "validation": len(val),
        "train_categories": report["train_category_counts"],
        "validation_categories": report["validation_category_counts"],
        "fuzzy_leakage_removed": leakage, "stats": str(output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
