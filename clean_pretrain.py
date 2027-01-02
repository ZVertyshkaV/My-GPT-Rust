#!/usr/bin/env python3
"""Streaming and license-tracked pretraining corpus builder for Vertyshka_AI.

Install:
  python -m pip install "datasets>=3,<5" datasketch tqdm

Examples:
  python clean_pretrain.py --domains rus rust agent math eng --output-dir ./data --tokenizer-dir ./tokenizer --require-tokenizer
  python clean_pretrain.py --domains rus math --output-dir ./data --tokenizer-dir ./tokenizer --append
  python clean_pretrain.py --domains agent math eng --output-dir ./data --no-bpe-filter

Existing corpus files are never overwritten unless --append or --replace is explicitly passed.
The builder keeps UTF-8 text for the current Rust trainer and optionally emits .u32
MorphBPE token shards plus per-document token offsets in the manifest.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import struct
import sys
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

DATASETS: dict[str, list[dict[str, Any]]] = {
    "rus": [
        {"id": "nyuuzyou/edutexts", "config": "presentations", "split": "train",
         "license": "CC0-1.0", "adapter": "ru_slides",
         "description": "Russian educational presentations; title and slide text."},
        {"id": "nyuuzyou/edutexts", "config": "documents", "split": "train",
         "license": "CC0-1.0", "adapter": "ru_documents",
         "description": "Russian educational documents; title and document text."},
        {"id": "deepvk/cultura_ru_edu", "config": None, "split": "train",
         "license": "Apache-2.0", "adapter": "text",
         "description": "Russian educational/web stream, quality-filtered before output."},
        {"id": "wikimedia/wikipedia", "config": "20231101.ru", "split": "train",
         "revision": "ec52a81a5f1fcd86daee3b05d6f39d2d6d849288",
         "license": "CC-BY-SA-3.0 + GFDL", "adapter": "wikipedia",
         "description": "Russian Wikipedia; pinned Wikimedia snapshot. Preserve attribution and share-alike terms."},
    ],
    "rust": [
        {"id": "Fortytwo-Network/Strandset-Rust-v1", "config": None, "split": "train",
         "license": "Apache-2.0", "adapter": "strandset",
         "description": "Validated synthetic Rust tasks and code."},
        {"id": "Convence/Rust-Coder", "config": None, "split": "train",
         "license": "Apache-2.0", "adapter": "rust_coder",
         "description": "Rust instruction, code and explanation samples."},
    ],
    "agent": [
        {"id": "OpenAssistant/oasst1", "config": None, "split": "train",
         "revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
         "license": "Apache-2.0", "adapter": "oasst_message",
         "description": "OpenAssistant human-rated multilingual messages; reviewed, non-deleted Russian/English prompts and answers only."},
    ],
    "math": [
        {"id": "AI-MO/NuminaMath-CoT", "config": None, "split": "train",
         "license": "Apache-2.0", "adapter": "math_pair",
         "description": "Mathematical problems and worked solution traces."},
        {"id": "openai/gsm8k", "config": "main", "split": "train",
         "license": "MIT", "adapter": "gsm8k",
         "description": "Grade-school math word problems with solutions."},
    ],
    "eng": [
        {"id": "wikimedia/wikipedia", "config": "20231101.en", "split": "train",
         "license": "CC-BY-SA-3.0 + GFDL", "adapter": "wikipedia",
         "description": "English Wikipedia; title and URL attribution kept in manifest."},
    ],
}
ALLOWED_LICENSES = {
    "MIT", "Apache-2.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0", "CC0-1.0",
    "CC-BY-SA-3.0 + GFDL",
}
VOCAB_SIZE, BYTE_BASE, MERGE_BASE = 8192, 6, 262
MAX_PRETOKEN_BYTES, MAX_WHITESPACE_PRETOKEN_BYTES = 64, 8


def optional_progress(iterable: Iterable[Any], **kwargs: Any):
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return value
    return value


def strings_from(value: Any) -> list[str]:
    value = parse_jsonish(value)
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        out: list[str] = []
        order = (
            "title", "description", "instruction", "prompt", "question", "problem",
            "code_context", "code", "solution", "explanation", "answer", "response",
            "output", "content", "text",
        )
        keys = [k for k in order if k in value] + [k for k in value if k not in order]
        for key in keys:
            out.extend(strings_from(value[key]))
        return out
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for child in value:
            out.extend(strings_from(child))
        return out
    return []


def render_conversation(row: dict[str, Any]) -> str:
    turns = parse_jsonish(row.get("conversations") or row.get("messages") or [])
    if not isinstance(turns, list):
        return ""
    role_map = {
        "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
        "function": "tool", "tool": "tool", "observation": "tool", "system": "system",
    }
    rendered: list[str] = []
    for turn in turns:
        turn = parse_jsonish(turn)
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "assistant").lower()
        role = role_map.get(role, role)
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        body = turn.get("value", turn.get("content", turn.get("text", "")))
        content = "\n".join(strings_from(body))
        if content:
            rendered.append(f"### {role}\n{content}")
    tools = row.get("tools")
    if tools:
        tool_text = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False, sort_keys=True)
        if len(tool_text) <= 12000:
            rendered.insert(0, "### tool_schema\n" + tool_text)
    return "\n\n".join(rendered)


def render_row(domain: str, adapter: str, row: dict[str, Any]) -> str:
    title = str(row.get("title") or "").strip()
    if adapter in {"ru_slides", "ru_documents"}:
        key = "slide_text" if adapter == "ru_slides" else "document_text"
        body = "\n\n".join(strings_from(row.get(key)))
        return (f"# {title}\n\n" if title else "") + body
    if adapter == "text":
        return "\n".join(strings_from(row.get("text") or row.get("content") or row.get("document")))
    if adapter == "rust_coder":
        instruction = str(row.get("instruction") or "").strip()
        code = str(row.get("code") or "").strip()
        explanation = str(row.get("explanation") or "").strip()
        topic = str(row.get("topic") or row.get("category") or "").strip()
        parts = []
        if topic:
            parts.append("Тема Rust: " + topic)
        if instruction:
            parts.append("Задача: " + instruction)
        if code:
            parts.append("Решение:\n" + code)
        if explanation:
            parts.append("Объяснение:\n" + explanation)
        return "\n\n".join(parts)
    if adapter == "strandset":
        inputs = parse_jsonish(row.get("input_data"))
        outputs = parse_jsonish(row.get("output_data"))
        inp = inputs if isinstance(inputs, dict) else {}
        out = outputs if isinstance(outputs, dict) else {}
        task = str(row.get("task_category") or "").strip()
        title = str(inp.get("title") or "").strip()
        description = str(inp.get("description") or inp.get("instruction") or "").strip()
        context = str(inp.get("code_context") or inp.get("context") or "").strip()
        code = str(out.get("code") or out.get("solution") or out.get("output") or "").strip()
        parts = []
        if task:
            parts.append("Категория задачи Rust: " + task)
        if title:
            parts.append("Заголовок: " + title)
        if description:
            parts.append("Задача: " + description)
        if context:
            parts.append("Контекст Rust:\n" + context)
        if code:
            parts.append("Решение Rust:\n" + code)
        return "\n\n".join(parts)
    if adapter == "toolbench":
        return render_conversation(row)
    if adapter == "oasst_message":
        language = str(row.get("lang") or "").split("_")[0].lower()
        role = str(row.get("role") or "").lower()
        if language not in {"ru", "en"} or role not in {"prompter", "assistant"}:
            return ""
        if bool(row.get("deleted")) or row.get("review_result") is not True:
            return ""
        if int(row.get("review_count") or 0) < 1:
            return ""
        body = normalize_text(str(row.get("text") or ""), preserve_indent=False)
        if not body:
            return ""
        normalized_role = "user" if role == "prompter" else "assistant"
        return f"### {normalized_role}\n{body}"
    if adapter == "math_pair":
        question = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
        answer = str(row.get("solution") or row.get("response") or row.get("answer") or "").strip()
        return ("Задача:\n" + question + "\n\nРешение:\n" + answer) if question and answer else ""
    if adapter == "gsm8k":
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        return ("Задача:\n" + question + "\n\nПошаговое решение:\n" + answer) if question and answer else ""
    if adapter == "wikipedia":
        body = str(row.get("text") or "").strip()
        url = str(row.get("url") or "").strip()
        return "\n\n".join(x for x in (
            "# " + title if title else "", body, "Источник: " + url if url else ""
        ) if x)
    preferred = (
        "title", "instruction", "prompt", "question", "problem", "description",
        "content", "text", "code", "explanation", "solution", "answer", "response",
    )
    return "\n\n".join(
        "\n".join(strings_from(row.get(key))) for key in preferred
        if isinstance(row.get(key), (str, list, tuple)) and strings_from(row.get(key))
    )


def normalize_text(text: str, preserve_indent: bool) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", ""))
    chars = []
    for ch in text:
        if ch in "\n\t":
            chars.append(ch)
        elif unicodedata.category(ch) not in {"Cc", "Cf", "Cs"}:
            chars.append(ch)
    lines = []
    blank_run = 0
    for line in "".join(chars).split("\n"):
        line = line.rstrip()
        if preserve_indent:
            line = line.expandtabs(4)
        else:
            line = re.sub(r"[ \t]+", " ", line).strip()
        if not line.strip():
            blank_run += 1
            if blank_run <= 1:
                lines.append("")
        else:
            blank_run = 0
            lines.append(line)
    return "\n".join(lines).strip()


def repeated_ngram_ratio(text: str, n: int = 5) -> float:
    words = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    if len(words) < n * 3:
        return 0.0
    counts = collections.Counter(tuple(words[i:i+n]) for i in range(len(words)-n+1))
    repeated = sum(count-1 for count in counts.values() if count > 1)
    return repeated / max(1, len(words)-n+1)


def rust_char_literal_end(text: str, start: int) -> int | None:
    """Return the index after a Rust char literal, without mistaking lifetimes for chars."""
    if start >= len(text) or text[start] != "'":
        return None
    i = start + 1
    if i >= len(text) or text[i] in "\\r\\n'":
        return None
    if text[i] == "\\\\":
        i += 1
        if i >= len(text):
            return None
        escape = text[i]
        if escape == "u":
            if i + 1 >= len(text) or text[i + 1] != "{":
                return None
            end = text.find("}", i + 2)
            if end < 0:
                return None
            digits = text[i + 2:end].replace("_", "")
            if not (1 <= len(digits) <= 6) or any(ch not in "0123456789abcdefABCDEF" for ch in digits):
                return None
            i = end + 1
        elif escape == "x":
            digits = text[i + 1:i + 3]
            if len(digits) != 2 or any(ch not in "0123456789abcdefABCDEF" for ch in digits):
                return None
            i += 3
        elif escape in {"\\\\", "'", '"', "n", "r", "t", "0"}:
            i += 1
        else:
            return None
    else:
        i += 1
    return i + 1 if i < len(text) and text[i] == "'" else None


def rust_delimiters_balanced(text: str) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i, n, state, depth = 0, len(text), "code", 0
    while i < n:
        ch = text[i]
        nxt = text[i+1] if i+1 < n else ""
        if state == "line":
            if ch == "\n":
                state = "code"
            i += 1
            continue
        if state == "block":
            if ch == "/" and nxt == "*":
                depth += 1
                i += 2
                continue
            if ch == "*" and nxt == "/":
                depth -= 1
                i += 2
                if depth == 0:
                    state = "code"
                continue
            i += 1
            continue
        if state in {"string", "char"}:
            if ch == "\\":
                i += 2
                continue
            if (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            state = "line"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state, depth = "block", 1
            i += 2
            continue
        # Rust raw strings: r#"..."#, r##"..."## and byte variants br#"..."#.
        # Braces and quotes inside the body are literal and must not affect delimiter depth.
        if ch == "r" or (ch == "b" and nxt == "r"):
            hash_start = i + (2 if ch == "b" else 1)
            quote = hash_start
            while quote < n and text[quote] == "#":
                quote += 1
            if quote < n and text[quote] == '"':
                closing = '"' + text[hash_start:quote]
                end = text.find(closing, quote + 1)
                if end < 0:
                    return False
                i = end + len(closing)
                continue
        if ch == "'":
            char_end = rust_char_literal_end(text, i)
            if char_end is not None:
                i = char_end
                continue
        if ch == '"':
            state = "string"
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != pairs[ch]:
                return False
        i += 1
    return not stack and state not in {"string", "char", "block"}


def quality_reason(text: str, domain: str, min_chars: int, max_chars: int) -> str | None:
    if len(text) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    if "\ufffd" in text:
        return "replacement_character"
    letters = sum(ch.isalpha() for ch in text)
    if letters / max(1, len(text)) < (0.18 if domain == "rust" else 0.32):
        return "low_alpha_ratio"
    uppercase = sum(ch.isupper() for ch in text if ch.isalpha())
    if letters and uppercase / letters > 0.48:
        return "caps_spam"
    words = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    if len(words) >= 20:
        average = sum(map(len, words)) / len(words)
        if average < 2.0 or average > 20.0:
            return "abnormal_word_length"
    if repeated_ngram_ratio(text) > 0.18:
        return "repeated_ngrams"
    if re.search(r"[A-Za-z0-9+/]{400,}={0,2}", text):
        return "base64_blob"
    if domain == "rust":
        if re.search(r"Cargo\.lock|target/debug|\.rlib", text, re.I):
            return "generated_rust_artifact"
        if re.search(r"(?:\b\d{1,6}\s*,\s*){100,}", text):
            return "numeric_array"
        if not re.search(r"\b(fn|struct|enum|trait|impl|use|mod|macro_rules!)\b", text):
            return "no_rust_construct"
        if not rust_delimiters_balanced(text):
            return "unbalanced_rust_delimiters"
    return None


def clean_worker(item: tuple[str, str, int, int]) -> tuple[str | None, str | None]:
    raw, domain, minimum, maximum = item
    cleaned = normalize_text(raw, preserve_indent=(domain == "rust"))
    reason = quality_reason(cleaned, domain, minimum, maximum)
    return (None, reason) if reason else (cleaned, None)


class MorphBPEv6:
    """Reference encoder mirroring the repo's byte-level MorphBPE v6 pre-tokenizer and merges."""
    def __init__(self, tokens_path: Path, vocab_path: Path):
        self.pieces = [b""] * VOCAB_SIZE
        for line in tokens_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                idx, hex_value = line.split(" ", 1)
                self.pieces[int(idx)] = bytes.fromhex(hex_value)
        self.ranks: dict[tuple[int, int], int] = {}
        for line in vocab_path.read_text(encoding="utf-8").splitlines():
            values = [int(value) for value in line.split()]
            if len(values) != 3:
                raise ValueError("Malformed MorphBPE merge line")
            left, right, new_id = values
            rank = len(self.ranks)
            if new_id != MERGE_BASE + rank or new_id >= VOCAB_SIZE:
                raise ValueError("MorphBPE merge IDs are not contiguous")
            self.ranks[(left, right)] = rank
        if len(self.ranks) != VOCAB_SIZE - MERGE_BASE:
            raise ValueError(f"Expected {VOCAB_SIZE-MERGE_BASE} merges, found {len(self.ranks)}")
        for value in range(256):
            if self.pieces[BYTE_BASE+value] != bytes([value]):
                raise ValueError("MorphBPE byte IDs 6..261 do not match UTF-8 bytes")

    @staticmethod
    def push_bounded(text: str, chars: list[tuple[int, str]], start: int,
                     end: int, max_bytes: int, out: list[str]) -> None:
        i = start
        while i < end:
            byte_start = chars[i][0]
            j = i + 1
            while j < end and chars[j][0] + len(chars[j][1].encode("utf-8")) - byte_start <= max_bytes:
                j += 1
            byte_end = chars[j][0] if j < len(chars) else len(text)
            out.append(text[byte_start:byte_end])
            i = j

    @classmethod
    def split_words(cls, text: str) -> list[str]:
        chars: list[tuple[int, str]] = []
        offset = 0
        for ch in text:
            chars.append((offset, ch))
            offset += len(ch.encode("utf-8"))
        out: list[str] = []
        i, n = 0, len(chars)
        def char_class(ch: str) -> int:
            if ch.isspace():
                return 0
            if ch.isalpha():
                return 1
            if ch.isnumeric():
                return 2
            return 3
        suffixes = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
        while i < n:
            rest = text[chars[i][0]:]
            suffix = next((s for s in suffixes if rest.startswith(s)), None)
            if suffix is not None:
                out.append(suffix)
                i += len(suffix)
                continue
            leading_space = chars[i][1] == " " and i+1 < n and not chars[i+1][1].isspace()
            if chars[i][1].isspace() and not leading_space:
                end = i+1
                while end < n and chars[end][1].isspace():
                    end += 1
                attach_last = end-i > 1 and end < n and chars[end-1][1] == " "
                emit_end = end-1 if attach_last else end
                cls.push_bounded(text, chars, i, emit_end, MAX_WHITESPACE_PRETOKEN_BYTES, out)
                i = emit_end
                continue
            run_start = i+1 if leading_space else i
            run_class = char_class(chars[run_start][1])
            end = run_start+1
            while end < n and char_class(chars[end][1]) == run_class:
                end += 1
            cls.push_bounded(text, chars, i, end, MAX_PRETOKEN_BYTES, out)
            i = end
        return out

    @lru_cache(maxsize=200_000)
    def encode_word(self, word: str) -> tuple[int, ...]:
        ids = [BYTE_BASE + value for value in word.encode("utf-8")]
        while len(ids) > 1:
            best_rank, best_pair = None, None
            for pair in zip(ids, ids[1:]):
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged = []
            j = 0
            new_id = MERGE_BASE + best_rank
            while j < len(ids):
                if j+1 < len(ids) and (ids[j], ids[j+1]) == best_pair:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        """Encode text as exact MorphBPE v6 token IDs."""
        ids: list[int] = []
        for word in self.split_words(text):
            ids.extend(self.encode_word(word))
        return ids

    def count(self, text: str) -> int:
        return sum(len(self.encode_word(word)) for word in self.split_words(text))


def make_minhash(text: str, minhash_cls: Any, num_perm: int = 64):
    words = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    if len(words) >= 5:
        shingles = (" ".join(words[i:i+5]) for i in range(len(words)-4))
    else:
        compact = re.sub(r"\s+", " ", text.lower())
        shingles = (compact[i:i+5] for i in range(max(1, len(compact)-4)))
    mh = minhash_cls(num_perm=num_perm)
    for shingle in shingles:
        mh.update(shingle.encode("utf-8", errors="ignore"))
    return mh


def load_stream(source: dict[str, Any], seed: int, shuffle_buffer: int):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Установи datasets: pip install 'datasets>=3,<5'") from exc
    kwargs = {"split": source["split"], "streaming": True}
    if source.get("revision"):
        kwargs["revision"] = source["revision"]
    dataset = (
        load_dataset(source["id"], source["config"], **kwargs)
        if source.get("config") else load_dataset(source["id"], **kwargs)
    )
    if hasattr(dataset, "shuffle") and shuffle_buffer > 1:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return dataset


def load_existing_doc_hashes(output_dir: Path, exclude_domains: set[str] | None = None) -> set[bytes]:
    """Load exact document hashes from previous manifests for cross-run deduplication."""
    excluded = exclude_domains or set()
    seen: set[bytes] = set()
    for manifest in sorted(output_dir.glob("*_corpus.manifest.jsonl")):
        domain = manifest.name.split("_corpus.manifest.jsonl", 1)[0]
        if domain in excluded:
            continue
        with manifest.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                    digest = bytes.fromhex(str(record.get("blake2b", "")))
                    if len(digest) == 20:
                        seen.add(digest)
                except (json.JSONDecodeError, ValueError, TypeError):
                    continue
    return seen


def load_existing_paragraph_hashes(output_dir: Path, exclude_domains: set[str] | None = None) -> set[bytes]:
    """Stream legacy text corpora and seed paragraph hashes for incremental deduplication."""
    excluded = exclude_domains or set()
    seen: set[bytes] = set()
    for corpus in sorted(output_dir.glob("*_corpus.txt")):
        domain = corpus.name.split("_corpus.txt", 1)[0]
        if domain in excluded:
            continue
        preserve_indent = domain == "rust"
        parts: list[str] = []
        chars = 0

        def flush_paragraph() -> None:
            nonlocal parts, chars
            if not parts:
                return
            value = normalize_text("".join(parts), preserve_indent=preserve_indent)
            if 100 <= len(value) <= 60000:
                seen.add(hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest())
            parts = []
            chars = 0

        with corpus.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.strip():
                    parts.append(line)
                    chars += len(line)
                    if chars > 60000:
                        flush_paragraph()
                else:
                    flush_paragraph()
        flush_paragraph()
    return seen


def run_domain(domain: str, args: argparse.Namespace, tokenizer: MorphBPEv6 | None,
               minhash_cls: Any, lsh_cls: Any, seen_docs: set[bytes],
               seen_paragraphs: set[bytes], lsh: Any) -> dict[str, Any]:
    output = args.output_dir / f"{domain}_corpus.txt"
    manifest = args.output_dir / f"{domain}_corpus.manifest.jsonl"
    token_output = args.output_dir / f"{domain}_corpus.u32"
    outputs_exist = output.exists() or manifest.exists() or token_output.exists()
    if outputs_exist and not (args.replace or args.append):
        raise FileExistsError(f"{output} существует. Используй --append для дозагрузки или --replace для пересборки.")

    limit = int(args.max_mib_per_domain * 1024 * 1024)
    temporary = output.with_name(output.name + ".tmp")
    manifest_tmp = manifest.with_name(manifest.name + ".tmp")
    token_tmp = token_output.with_name(token_output.name + ".tmp")
    for path in (temporary, manifest_tmp, token_tmp):
        path.unlink(missing_ok=True)

    write_binary = tokenizer is not None and not args.no_binary_shards
    if args.append and output.exists() and write_binary and not token_output.exists():
        # Avoid publishing a .u32 file containing only appended rows as if it covered the full corpus.
        write_binary = False
    if args.append and output.exists() and write_binary and token_output.stat().st_size % 4:
        raise RuntimeError(f"Existing token shard has invalid u32 length: {token_output}")

    append_mode = args.append and output.exists()
    if append_mode:
        shutil.copyfile(output, temporary)
        if manifest.exists():
            shutil.copyfile(manifest, manifest_tmp)
        else:
            manifest_tmp.touch()
        if write_binary and token_output.exists():
            shutil.copyfile(token_output, token_tmp)
    token_offset = token_tmp.stat().st_size // 4 if write_binary and token_tmp.exists() else 0

    stats: collections.Counter[str] = collections.Counter()
    bytes_written = accepted = tokens_written = 0
    fuzzy_id = len(seen_docs)
    sources = DATASETS[domain]
    pool = None

    try:
        if args.workers > 0:
            ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
            pool = ctx.Pool(args.workers)
        out_mode = "a" if append_mode else "w"
        meta_mode = "a" if append_mode else "w"
        with temporary.open(out_mode, encoding="utf-8", newline="\n") as out, \
             manifest_tmp.open(meta_mode, encoding="utf-8", newline="\n") as meta_out:
            token_context = token_tmp.open("ab") if write_binary else None
            try:
                for source_number, source in enumerate(sources):
                    if source["license"] not in ALLOWED_LICENSES:
                        raise RuntimeError("License not in allowlist: " + source["id"])
                    if bytes_written >= limit or accepted >= args.max_docs:
                        break
                    remaining = limit - bytes_written
                    remaining_sources = len(sources) - source_number
                    per_source_limit = min(
                        remaining,
                        (remaining + remaining_sources - 1) // max(1, remaining_sources),
                    )
                    source_bytes = 0
                    iterator = iter(load_stream(source, args.seed + source_number, args.shuffle_buffer))
                    stats[f"{domain}.sources_started"] += 1
                    progress = optional_progress(
                        range(args.max_docs - accepted), desc=f"{domain}: {source['id']}", unit="rows", leave=False
                    )
                    try:
                        for _ in progress:
                            try:
                                row = next(iterator)
                            except StopIteration:
                                break
                            stats[f"{domain}.rows_seen"] += 1
                            if not isinstance(row, dict):
                                stats[f"{domain}.bad_row"] += 1
                                continue
                            raw = render_row(domain, source["adapter"], row)
                            if not raw:
                                stats[f"{domain}.empty_adapter"] += 1
                                continue
                            minimum = min(args.min_chars, 60) if domain == "agent" else args.min_chars
                            candidate = (raw, domain, minimum, args.max_chars)
                            if pool is None:
                                cleaned, reason = clean_worker(candidate)
                            else:
                                cleaned, reason = pool.map(clean_worker, [candidate])[0]
                            if reason:
                                stats[f"{domain}.reject.{reason}"] += 1
                                continue

                            paragraphs, local_hashes = [], set()
                            for paragraph in re.split(r"\n\s*\n", cleaned):
                                if not paragraph.strip():
                                    continue
                                digest = hashlib.blake2b(paragraph.encode("utf-8"), digest_size=16).digest()
                                if digest in local_hashes or (len(paragraph) >= 100 and digest in seen_paragraphs):
                                    stats[f"{domain}.duplicate_paragraphs"] += 1
                                    continue
                                local_hashes.add(digest)
                                paragraphs.append(paragraph)
                            cleaned = "\n\n".join(paragraphs).strip()
                            if len(cleaned) < minimum:
                                stats[f"{domain}.reject.empty_after_paragraph_dedupe"] += 1
                                continue
                            doc_hash = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=20).digest()
                            if doc_hash in seen_docs:
                                stats[f"{domain}.duplicate_exact_documents"] += 1
                                continue

                            payload = cleaned + "\n\n"
                            token_ids = tokenizer.encode(payload) if write_binary and tokenizer is not None else None
                            token_count = len(token_ids) if token_ids is not None else (
                                tokenizer.count(cleaned) if tokenizer is not None else 0
                            )
                            if tokenizer is not None and domain in {"rus", "rust"}:
                                ratio = len(cleaned.encode("utf-8")) / max(1, token_count)
                                floor = args.min_rus_bytes_per_token if domain == "rus" else args.min_code_bytes_per_token
                                if ratio < floor:
                                    stats[f"{domain}.reject.low_bytes_per_token"] += 1
                                    continue
                                stats[f"{domain}.bpe_checked"] += 1

                            if lsh is not None:
                                mh = make_minhash(cleaned, minhash_cls)
                                if lsh.query(mh):
                                    stats[f"{domain}.duplicate_fuzzy_documents"] += 1
                                    continue
                                lsh.insert(str(fuzzy_id), mh)
                                fuzzy_id += 1

                            size = len(payload.encode("utf-8"))
                            if size > limit - bytes_written or source_bytes + size > per_source_limit:
                                stats[f"{domain}.byte_limit_reached"] += 1
                                break

                            out.write(payload)
                            row_meta = {
                                "domain": domain,
                                "source_dataset": source["id"],
                                "source_revision": source.get("revision", "unresolved"),
                                "license": source["license"],
                                "source_description": source["description"],
                                "adapter": source["adapter"],
                                "row_id": str(row.get("message_id") or row.get("id") or row.get("url") or ""),
                                "title": str(row.get("title") or ""),
                                "url": str(row.get("url") or ""),
                                "language": str(row.get("lang") or ""),
                                "blake2b": doc_hash.hex(),
                                "tokenizer": "MorphBPE-v6" if token_ids is not None else None,
                                "token_offset": token_offset if token_ids is not None else None,
                                "token_count": token_count if token_ids is not None else None,
                            }
                            meta_out.write(json.dumps(row_meta, ensure_ascii=False) + "\n")
                            if token_context is not None and token_ids:
                                token_context.write(struct.pack("<" + "I" * len(token_ids), *token_ids))
                                token_offset += len(token_ids)
                                tokens_written += len(token_ids)
                            seen_docs.add(doc_hash)
                            for digest in local_hashes:
                                seen_paragraphs.add(digest)
                            bytes_written += size
                            source_bytes += size
                            accepted += 1
                            stats[f"{domain}.accepted"] += 1
                            if accepted >= args.max_docs or bytes_written >= limit:
                                break
                    finally:
                        close = getattr(progress, "close", None)
                        if callable(close):
                            close()
                    stats[f"{domain}.source_bytes"] += source_bytes
            finally:
                if token_context is not None:
                    token_context.flush()
                    os.fsync(token_context.fileno())
                    token_context.close()
            out.flush()
            os.fsync(out.fileno())
            meta_out.flush()
            os.fsync(meta_out.fileno())

        if accepted == 0 and not append_mode:
            raise RuntimeError(f"No new documents survived filters for domain {domain}.")
        os.replace(temporary, output)
        os.replace(manifest_tmp, manifest)
        if write_binary and token_tmp.exists() and token_tmp.stat().st_size > 0:
            os.replace(token_tmp, token_output)
        elif write_binary and token_tmp.exists():
            token_tmp.unlink(missing_ok=True)
        elif args.replace:
            token_output.unlink(missing_ok=True)
    except Exception:
        if pool is not None:
            pool.terminate()
            pool.join()
            pool = None
        for path in (temporary, manifest_tmp, token_tmp):
            path.unlink(missing_ok=True)
        raise
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    report = {
        "domain": domain, "output": str(output), "manifest": str(manifest),
        "token_shard": str(token_output) if token_output.exists() else None,
        "token_shard_dtype": "uint32 little-endian" if token_output.exists() else None,
        "new_documents": accepted, "new_bytes": bytes_written,
        "new_tokens": tokens_written, "MiB_added": round(bytes_written / (1024*1024), 2),
        "stats": dict(stats), "sources": sources,
        "license_allowlist": sorted(ALLOWED_LICENSES),
        "tokenizer_filter": "MorphBPE v6 exact count" if tokenizer else "disabled",
        "binary_shards": "MorphBPE v6 uint32 little-endian" if token_output.exists() else "not emitted",
        "fuzzy_dedup": "off" if args.no_fuzzy else f"MinHash LSH Jaccard {args.fuzzy_threshold}",
        "mode": "replace" if args.replace else ("append" if args.append else "new"),
    }
    stats_tmp = args.output_dir / f"{domain}_corpus.stats.json.tmp"
    stats_path = args.output_dir / f"{domain}_corpus.stats.json"
    stats_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(stats_tmp, stats_path)
    return report


def print_report(reports: list[dict[str, Any]]) -> None:
    print("\n" + "="*88)
    print(f"{'DOMAIN':<10} {'DOCS':>10} {'MiB':>10} {'FUZZY':>10}")
    print("-"*88)
    for report in reports:
        print(
            f"{report['domain']:<10} {report['new_documents']:>10} {report['MiB_added']:>10.2f} "
            f"{('on' if report['fuzzy_dedup'] != 'off' else 'off'):>10}"
        )
        if report.get("token_shard"):
            print("  tokens:", report["new_tokens"], "new; shard:", report["token_shard"])
        stats = report["stats"]
        rejected = {
            k.split(".reject.",1)[1]: v for k,v in stats.items() if ".reject." in k
        }
        print("  rejected:", json.dumps(rejected, ensure_ascii=False, sort_keys=True))
        print(
            "  exact_doc_dupes:", stats.get(f"{report['domain']}.duplicate_exact_documents", 0),
            "fuzzy_doc_dupes:", stats.get(f"{report['domain']}.duplicate_fuzzy_documents", 0),
            "duplicate_paragraphs:", stats.get(f"{report['domain']}.duplicate_paragraphs", 0),
        )
        print("  file:", report["output"])
        print("  manifest:", report["manifest"])
    print("="*88)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build filtered, license-tracked Vertyshka pretraining corpora.")
    parser.add_argument("--domains", nargs="+", choices=sorted(DATASETS), default=list(DATASETS))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("."))
    parser.add_argument("--max-mib-per-domain", type=float, default=128.0)
    parser.add_argument("--max-docs", type=int, default=50000)
    parser.add_argument("--min-chars", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=60000)
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.80)
    parser.add_argument("--min-rus-bytes-per-token", type=float, default=1.80)
    parser.add_argument("--min-code-bytes-per-token", type=float, default=2.00)
    parser.add_argument("--no-fuzzy", action="store_true")
    parser.add_argument("--no-bpe-filter", action="store_true")
    parser.add_argument("--require-tokenizer", action="store_true")
    parser.add_argument("--no-binary-shards", action="store_true",
                        help="Do not emit optional MorphBPE uint32 little-endian token shards.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--append", action="store_true",
                      help="Append new unique documents; prior manifests are loaded for exact cross-run deduplication.")
    mode.add_argument("--replace", action="store_true",
                      help="Rebuild selected domain outputs from scratch.")
    args = parser.parse_args()
    if args.max_mib_per_domain <= 0 or args.max_docs <= 0:
        parser.error("--max-mib-per-domain and --max-docs must be > 0")
    if args.min_chars < 1 or args.max_chars <= args.min_chars:
        parser.error("Invalid --min-chars/--max-chars")
    if not 0.5 <= args.fuzzy_threshold <= 1.0:
        parser.error("--fuzzy-threshold must be in 0.5..1.0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def main() -> int:
    args = parse_args()
    tokenizer = None
    if not args.no_bpe_filter:
        tokens = args.tokenizer_dir / "tokens_v6.txt"
        vocab = args.tokenizer_dir / "vocab_v6.txt"
        if tokens.is_file() and vocab.is_file():
            tokenizer = MorphBPEv6(tokens, vocab)
        elif args.require_tokenizer:
            raise FileNotFoundError(f"Exact tokenizer filter requires {tokens} and {vocab}")
        else:
            print("WARNING: MorphBPE v6 not found; bytes/token filter is disabled.", file=sys.stderr)
    if args.no_fuzzy:
        minhash_cls = lsh_cls = None
    else:
        try:
            from datasketch import MinHash, MinHashLSH
        except ImportError as exc:
            raise RuntimeError("Install datasketch: pip install datasketch") from exc
        minhash_cls, lsh_cls = MinHash, MinHashLSH

    exclude = set(args.domains) if args.replace else set()
    seen_docs = load_existing_doc_hashes(args.output_dir, exclude_domains=exclude)
    seen_paragraphs = load_existing_paragraph_hashes(args.output_dir, exclude_domains=exclude)
    lsh = lsh_cls(threshold=args.fuzzy_threshold, num_perm=64) if lsh_cls is not None else None

    reports = []
    for domain in args.domains:
        print(f"\n[{domain}] stream → normalize → quality → cross-corpus dedup → MorphBPE → write")
        reports.append(run_domain(
            domain, args, tokenizer, minhash_cls, lsh_cls,
            seen_docs, seen_paragraphs, lsh
        ))
    aggregate = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed, "mode": "replace" if args.replace else ("append" if args.append else "new"),
        "existing_exact_documents_loaded": len(seen_docs), "reports": reports,
    }
    stats_path = args.output_dir / "pretrain_dataset_stats.json"
    temporary = stats_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, stats_path)
    print_report(reports)
    print("Stats:", stats_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
