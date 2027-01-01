#!/usr/bin/env python3
"""Audit training corpora for UTF-8 validity, duplicates, size and source attribution.

This tool does not download data, assume a license, or alter source corpora.
With --deduplicate-to it writes cleaned copies to a separate directory and
preserves the first occurrence of each normalized non-empty line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


DEFAULT_CORPORA = (
    "rus_corpus.txt",
    "rust_corpus.txt",
    "agent_corpus.txt",
    "math_corpus.txt",
    "eng_corpus.txt",
)
LICENSE_NAMES = {
    "LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.txt",
    "NOTICE", "NOTICE.txt",
}


def normalize_line(line: str) -> str:
    value = unicodedata.normalize("NFKC", line).casefold()
    return re.sub(r"\s+", " ", value).strip()


def audit_one(path: Path, dedupe_path: Path | None) -> dict[str, Any]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig", errors="strict")
        utf8_valid = True
        decode_error = None
    except UnicodeDecodeError as exc:
        utf8_valid = False
        decode_error = str(exc)
        text = raw.decode("utf-8-sig", errors="replace")

    lines = text.splitlines()
    seen: set[str] = set()
    duplicates = 0
    blank = 0
    kept: list[str] = []
    for line in lines:
        key = normalize_line(line)
        if not key:
            blank += 1
            kept.append(line)
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(line)

    dedupe_info = None
    if dedupe_path is not None:
        dedupe_path.parent.mkdir(parents=True, exist_ok=True)
        if dedupe_path.exists():
            raise FileExistsError(f"refusing to overwrite deduplicated output: {dedupe_path}")
        dedupe_path.write_text("\n".join(kept) + ("\n" if text.endswith("\n") else ""),
                                encoding="utf-8", newline="\n")
        dedupe_info = str(dedupe_path)

    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": digest,
        "utf8_valid": utf8_valid,
        "utf8_error": decode_error,
        "lines": len(lines),
        "blank_lines": blank,
        "normalized_duplicate_lines": duplicates,
        "unique_nonempty_lines": len(seen),
        "size_below_1_mib": len(raw) < 1024 * 1024,
        "deduplicated_copy": dedupe_info,
    }


def audit_license_manifest(manifest_path: Path | None, repo_root: Path) -> dict[str, Any]:
    if manifest_path is None:
        return {
            "provided": False,
            "status": "NOT_CHECKED",
            "message": "No source/license manifest supplied; no claim of third-party license verification is made.",
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for corpus, sources in manifest.items():
        if not isinstance(sources, list) or not sources:
            results.append({"corpus": corpus, "valid": False, "reason": "source list is empty or invalid"})
            continue
        for item in sources:
            source_url = str(item.get("source_url", ""))
            spdx = str(item.get("spdx", "")).strip()
            license_file = str(item.get("license_file", "")).strip()
            license_path = (repo_root / license_file).resolve() if license_file else None
            try:
                license_path.relative_to(repo_root.resolve())
                contained = True
            except (ValueError, AttributeError):
                contained = False
            license_exists = bool(contained and license_path and license_path.is_file())
            results.append({
                "corpus": corpus,
                "source": item.get("source", ""),
                "source_url_https": source_url.startswith("https://"),
                "spdx_present": bool(spdx),
                "license_file_present": license_exists,
                "valid_metadata": source_url.startswith("https://") and bool(spdx) and license_exists,
            })
    return {
        "provided": True,
        "status": "METADATA_PRESENCE_ONLY",
        "warning": "This checks that attribution fields and a license file exist; it does not decide legal compatibility or prove every line came from that source.",
        "sources": results,
        "all_metadata_present": all(item.get("valid_metadata", False) for item in results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--corpora", nargs="*", default=list(DEFAULT_CORPORA))
    parser.add_argument("--deduplicate-to", type=Path,
                        help="optional separate output directory; originals are never changed")
    parser.add_argument("--license-manifest", type=Path,
                        help="JSON mapping corpus names to source_url, spdx and license_file records")
    parser.add_argument("--report", type=Path, help="write JSON report to this path")
    args = parser.parse_args()

    root = args.root.resolve()
    reports = []
    missing = []
    for name in args.corpora:
        path = (root / name).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            parser.error(f"corpus path escapes --root: {name}")
        if not path.is_file():
            missing.append(name)
            continue
        output_path = None
        if args.deduplicate_to:
            output_path = args.deduplicate_to.resolve() / path.name
        reports.append(audit_one(path, output_path))

    license_info = audit_license_manifest(
        args.license_manifest.resolve() if args.license_manifest else None, root
    )
    result = {
        "corpora": reports,
        "missing_corpora": missing,
        "license_audit": license_info,
        "deduplication_policy": "NFKC + casefold + collapsed whitespace; first line retained; originals untouched",
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 1 if missing or any(not item["utf8_valid"] for item in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
