"""Скачивает хороший Rust-код и русские тексты: python prepare_data.py (нужен git)."""
import hashlib, os, subprocess, sys

RUST = ["TheAlgorithms/Rust", "BurntSushi/ripgrep", "tokio-rs/tokio", "tokio-rs/axum", "serde-rs/serde",
        "clap-rs/clap", "hyperium/hyper", "rayon-rs/rayon", "sharkdp/bat", "sharkdp/fd", "rust-lang/rust"]
RUSSIAN = ["d0rj/RusLit"]
# из самого компилятора берём только библиотеку и исходники: его тесты полны намеренных ошибок
SKIP = {"tests", "test", "target", ".git"}

def clone(repo):
    path = os.path.join("data_repos", repo.replace("/", "_"))
    if not os.path.exists(path):
        print("Скачиваю", repo, flush=True)
        r = subprocess.run(["git", "-c", "core.longpaths=true", "clone", "--depth", "1",
                            f"https://github.com/{repo}", path])
        if r.returncode:
            print("не скачался:", repo)
            return None
    return path

def collect(repos, ext, target):
    seen, total = set(), 0
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as out:
        for repo in repos:
            root = clone(repo)
            if not root:
                continue
            tops = [os.path.join(root, d) for d in ("library", "compiler")] if repo == "rust-lang/rust" else [root]
            for top in tops:
                for folder, dirs, files in os.walk(top):
                    dirs[:] = sorted(d for d in dirs if d not in SKIP)
                    for name in sorted(files):
                        if not name.endswith(ext):
                            continue
                        try:
                            with open(os.path.join(folder, name), encoding="utf-8") as f:
                                text = f.read()
                        except (OSError, UnicodeDecodeError):
                            continue
                        key = hashlib.md5(text.encode()).digest()
                        if key in seen or len(text) < 200 or "@generated" in text[:500]:
                            continue
                        if ext == ".rs" and len(text) > 200_000:
                            continue
                        seen.add(key)
                        out.write(text.rstrip() + "\n\n")
                        total += len(text)
    if total < 1_000_000:
        os.remove(tmp)
        sys.exit(f"Мало данных для {target}, старый файл не тронут")
    if os.path.exists(target):
        n = 0
        while os.path.exists(f"{target}.old{n}"):
            n += 1
        os.rename(target, f"{target}.old{n}")
    os.replace(tmp, target)
    print(f"{target}: {os.path.getsize(target) / 1e6:.0f} МБ из {len(seen)} файлов")

collect(RUST, ".rs", "rust_corpus.txt")
collect(RUSSIAN, ".txt", "rus_corpus.txt")
