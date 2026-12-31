#!/usr/bin/env python3
"""Run a small, reproducible smoke-evaluation against the local Vertyshka_AI API.

The script only connects to loopback. It records raw answers for human review;
keyword/exact checks are deliberately limited and do not claim to measure intelligence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evals" / "ru_rust_smoke.jsonl"


def local_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("Разрешён только локальный HTTP API на 127.0.0.1 или localhost.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("URL API должен быть корнем loopback-сервера без credentials, query или fragment.")
    if not parsed.port or not (1 <= parsed.port <= 65535):
        raise ValueError("Укажи порт локального API, например http://127.0.0.1:8000.")
    return value.rstrip("/")


def read_dataset(path: Path) -> list[dict]:
    cases = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
            if not isinstance(item, dict) or not item.get("id") or not item.get("prompt"):
                raise ValueError(f"{path}:{line_no}: нужны поля id и prompt.")
            cases.append(item)
            if len(cases) > 100:
                raise ValueError("Лимит датасета — 100 тестов за один запуск.")
    if not cases:
        raise ValueError("Датасет пуст.")
    return cases


def request_json(url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": "Vertyshka_AI-Eval/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:1000]}") from exc
    except URLError as exc:
        raise RuntimeError(f"Не удалось подключиться к локальному API: {exc.reason}") from exc


def check_response(case: dict, answer: str) -> str:
    checks = case.get("checks")
    if not isinstance(checks, dict):
        return "manual_review"
    if "equals" in checks:
        return "pass" if answer.strip() == str(checks["equals"]) else "fail"
    if "contains_any" in checks:
        options = [str(x).casefold() for x in checks["contains_any"]]
        return "pass" if any(x in answer.casefold() for x in options) else "fail"
    return "manual_review"


def main() -> int:
    parser = argparse.ArgumentParser(description="Смоук-оценка Vertyshka_AI через loopback API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Только localhost / 127.0.0.1.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=100, help="Сколько тестов запускать (1..100).")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()
    if not (1 <= args.limit <= 100) or not (1 <= args.max_tokens <= 1024):
        parser.error("--limit: 1..100; --max-tokens: 1..1024")

    base = local_url(args.url)
    cases = read_dataset(args.dataset)[:args.limit]
    health = request_json(base + "/health")
    print("API:", health)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    results_dir = ROOT / "eval-results"
    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / f"smoke-{stamp}.jsonl"
    counts = {"pass": 0, "fail": 0, "manual_review": 0, "error": 0}
    total_ms = 0.0

    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for index, case in enumerate(cases, 1):
            started = time.perf_counter()
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "prompt": case["prompt"],
                "criteria": case.get("criteria", []),
            }
            try:
                response = request_json(base + "/v1/chat/completions", {
                    "model": "Vertyshka_AI",
                    "messages": [{"role": "user", "content": case["prompt"]}],
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "stream": False,
                })
                answer = response["choices"][0]["message"]["content"]
                if not isinstance(answer, str):
                    raise RuntimeError("API вернул нестроковое поле message.content.")
                latency_ms = round((time.perf_counter() - started) * 1000, 1)
                result = check_response(case, answer)
                record.update({
                    "answer": answer,
                    "latency_ms": latency_ms,
                    "result": result,
                    "tool_call_leak": "<tool_call>" in answer,
                    "usage": response.get("usage", {}),
                })
                counts[result] += 1
                total_ms += latency_ms
                print(f"[{index}/{len(cases)}] {case['id']}: {result} · {latency_ms} ms")
            except Exception as exc:  # retain failures in the artifact instead of losing the run
                record.update({"error": str(exc), "result": "error"})
                counts["error"] += 1
                print(f"[{index}/{len(cases)}] {case['id']}: ERROR · {exc}")
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nРезультат:", counts)
    print("Средняя задержка успешных ответов:", round(total_ms / max(1, len(cases) - counts["error"]), 1), "ms")
    print("Файл с ответами для ручной проверки:", output)
    print("Автоматические проверки — только точное совпадение/ключевые слова; они не оценивают качество рассуждений.")
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
