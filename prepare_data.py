"""Build UTF-8 pretraining corpora (capped below the Rust engine's 500 MiB limit)
from public Rust repositories and RusLit.

Examples:
  python prepare_data.py --only both --output-dir /content/corpus --work-dir /content/repos
  python prepare_data.py --only rus --output-dir /content/corpus --work-dir /content/repos

This is a modest starter corpus, not a substitute for a curated large-scale dataset.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

RUST_REPOS = [
    "TheAlgorithms/Rust",
    "BurntSushi/ripgrep",
    "tokio-rs/tokio",
    "tokio-rs/axum",
    "serde-rs/serde",
    "clap-rs/clap",
    "hyperium/hyper",
    "rayon-rs/rayon",
    "sharkdp/bat",
    "sharkdp/fd",
    "rust-lang/rust",
]
RUSSIAN_REPOS = ["d0rj/RusLit"]
SKIP_DIRS = {
    ".git", "target", "tests", "test", "fixtures", "node_modules",
    ".github", ".idea", ".vscode", "vendor",
}
MIN_CORPUS_BYTES = 1024 * 1024
DEFAULT_MAX_BYTES = 450 * 1024 * 1024  # Stay below Rust's 500 MiB input limit.


def _find_clean_clone(target: Path) -> Path | None:
    """Reuse only a clean clone; never delete or overwrite an existing directory."""
    candidates = [target]
    candidates.extend(target.with_name(f"{target.name}.preserved_{index}") for index in range(1, 1000))
    for candidate in candidates:
        if not candidate.exists():
            return candidate
        if not (candidate / ".git").is_dir():
            print(
                f"Сохраняю существующую папку без .git: {candidate}; "
                "для загрузки выберу отдельный путь.",
                flush=True,
            )
            continue
        check = subprocess.run(
            ["git", "-C", str(candidate), "status", "--porcelain", "--untracked-files=all"],
            text=True,
            capture_output=True,
        )
        if check.returncode == 0 and not check.stdout.strip():
            print(f"Использую чистый репозиторий: {candidate}", flush=True)
            return candidate
        print(
            f"Сохраняю изменённый/неполный клон: {candidate}; "
            "для загрузки выберу отдельный путь.",
            flush=True,
        )
    raise RuntimeError(f"Не найден свободный безопасный путь клонирования для {target}")


def clone(repo: str, work_dir: Path) -> Path | None:
    preferred = work_dir / repo.replace("/", "_")
    work_dir.mkdir(parents=True, exist_ok=True)
    target = _find_clean_clone(preferred)
    if (target / ".git").is_dir():
        return target

    # Clone into a unique staging path. A failed/interrupted clone never damages
    # an existing checkout, and only this process's staging directory is removed.
    staging = work_dir / (
        f".{target.name}.pending-{os.getpid()}-{__import__('time').time_ns()}"
    )
    print(f"Скачиваю {repo} в отдельную папку {target.name} ...", flush=True)
    try:
        result = subprocess.run(
            ["git", "-c", "core.longpaths=true", "clone", "--depth", "1",
             f"https://github.com/{repo}.git", str(staging)],
            text=True,
            capture_output=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"Тайм-аут при скачивании {repo}; пропускаю.", flush=True)
        return None

    if result.returncode != 0:
        shutil.rmtree(staging, ignore_errors=True)
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        print(f"Не удалось скачать {repo}: {detail[-1] if detail else 'ошибка Git'}", flush=True)
        return None

    try:
        # target was chosen only after checking that it did not exist.
        os.replace(staging, target)
    except OSError:
        # Preserve the completed clone for manual inspection if another process
        # created the destination after our initial check.
        print(
            f"Не удалось переместить временный клон {staging} в {target}; "
            "временный каталог сохранён.",
            flush=True,
        )
        return None
    return target

def collect(
    repos: list[str],
    extension: str,
    target: Path,
    work_dir: Path,
    max_bytes: int,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.unlink(missing_ok=True)

    seen: set[bytes] = set()
    total_bytes = 0
    file_count = 0
    downloaded = 0

    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as out:
            for repo in repos:
                root = clone(repo, work_dir)
                if root is None:
                    continue
                downloaded += 1

                tops = (
                    [root / "library", root / "compiler"]
                    if repo == "rust-lang/rust"
                    else [root]
                )

                for top in tops:
                    if not top.is_dir():
                        continue

                    for folder, dirs, files in os.walk(top):
                        dirs[:] = sorted(
                            name for name in dirs
                            if name not in SKIP_DIRS
                        )
                        for name in sorted(files):
                            if not name.endswith(extension):
                                continue

                            file_path = Path(folder) / name
                            try:
                                if extension == ".rs" and file_path.stat().st_size > 200_000:
                                    continue
                                text = file_path.read_text(encoding="utf-8")
                            except (OSError, UnicodeDecodeError):
                                continue

                            text = text.strip()
                            if len(text) < 200 or "@generated" in text[:500]:
                                continue

                            encoded = (text + "\n\n").encode("utf-8")
                            if total_bytes + len(encoded) > max_bytes:
                                continue

                            digest = hashlib.sha256(encoded).digest()
                            if digest in seen:
                                continue

                            seen.add(digest)
                            out.write(text + "\n\n")
                            total_bytes += len(encoded)
                            file_count += 1

                        if total_bytes >= max_bytes:
                            break
                    if total_bytes >= max_bytes:
                        break
                print(
                    f"  {repo}: собрано {total_bytes:,} байт всего",
                    flush=True,
                )
                if total_bytes >= max_bytes:
                    print("Достигнут лимит размера корпуса.", flush=True)
                    break
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    if downloaded == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "Не удалось скачать ни один источник. Проверь интернет-доступ Colab и GitHub."
        )

    actual_size = tmp.stat().st_size if tmp.exists() else 0
    if actual_size < MIN_CORPUS_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Для {target.name} собрано только {actual_size:,} байт; "
            f"требуется минимум {MIN_CORPUS_BYTES:,}. Старый файл не изменён."
        )

    if target.exists():
        index = 0
        while target.with_name(f"{target.name}.old{index}").exists():
            index += 1
        backup = target.with_name(f"{target.name}.old{index}")
        os.replace(target, backup)
        print(f"Старый файл сохранён: {backup}", flush=True)

    os.replace(tmp, target)
    print(
        f"ГОТОВО: {target} — {target.stat().st_size:,} байт, "
        f"{file_count:,} уникальных файлов.",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Сборка русских и Rust корпусов.")
    parser.add_argument("--only", choices=("rus", "rust", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--work-dir", type=Path, default=Path("data_repos"))
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = parser.parse_args()

    if args.max_bytes < MIN_CORPUS_BYTES or args.max_bytes > 500 * 1024 * 1024:
        parser.error("--max-bytes должен быть от 1 MiB до 500 MiB.")

    if shutil.which("git") is None:
        raise RuntimeError(
            "Git не найден. В Colab проверь установку Git или выполни: "
            "!apt-get update -qq && apt-get install -y -qq git"
        )

    output_dir = args.output_dir.resolve()
    work_dir = args.work_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    errors = []
    jobs = []
    if args.only in ("rust", "both"):
        jobs.append(("Rust", RUST_REPOS, ".rs", output_dir / "rust_corpus.txt"))
    if args.only in ("rus", "both"):
        jobs.append(("русский", RUSSIAN_REPOS, ".txt", output_dir / "rus_corpus.txt"))

    # Try both corpora independently: one unavailable source must not prevent
    # saving the other corpus that was successfully collected.
    for label, repos, extension, target in jobs:
        try:
            collect(repos, extension, target, work_dir, args.max_bytes)
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            print(f"ОШИБКА {label}: {exc}", file=sys.stderr, flush=True)

    if errors:
        raise RuntimeError("Не все корпуса подготовлены: " + " | ".join(errors))

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ОШИБКА ПОДГОТОВКИ ДАННЫХ: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
