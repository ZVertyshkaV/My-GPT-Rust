"""Автомат: сам ищет Rust-репозитории и статьи, скачивает и обучает по кругу.
  python auto.py      (Ctrl+C: сохранить и выйти)"""
import json, os, signal, subprocess, sys, tempfile, time, urllib.request

STEPS = int(os.environ.get("ROUND_STEPS", "3000"))   # шагов между пополнениями
REPOS = int(os.environ.get("ROUND_REPOS", "5"))
LIMIT = 1_500_000_000                                # больше не качать, байт
DATA, DONE = "auto_data", "auto_done.txt"
AGENT = {"User-Agent": "my-gpt-auto/1.0 (hobby project)"}

def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return json.load(r)

def new_repos(done):
    """Популярные Rust-проекты с лицензией MIT или Apache, ещё не взятые."""
    found = []
    for lic in ("mit", "apache-2.0"):
        for page in range(1, 11):
            url = ("https://api.github.com/search/repositories?q=language:rust+stars:%3E300+license:"
                   f"{lic}&sort=stars&per_page=50&page={page}")
            for r in get_json(url)["items"]:
                if r["full_name"] not in done and r["size"] < 100_000 and r["full_name"] not in found:
                    found.append(r["full_name"])
            if len(found) >= REPOS:
                return found[:REPOS]
            time.sleep(7)  # лимит GitHub без ключа
    return found

def rust_code(repo):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run(["git", "-c", "core.longpaths=true", "clone", "-q", "--depth", "1",
                        f"https://github.com/{repo}", tmp], check=True, timeout=600)
        parts = []
        for folder, dirs, files in os.walk(tmp):
            dirs[:] = sorted(d for d in dirs if d not in (".git", "target", "tests", "vendor"))
            for name in sorted(files):
                path = os.path.join(folder, name)
                if name.endswith(".rs") and not os.path.islink(path) and os.path.getsize(path) < 200_000:
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    if "@generated" not in text[:500]:
                        parts.append(text.rstrip())
        return "\n\n".join(parts)

def wiki(requests=15):
    """Вступления случайных статей русской Википедии."""
    url = ("https://ru.wikipedia.org/w/api.php?action=query&format=json&generator=random&grnnamespace=0"
           "&grnlimit=20&prop=extracts&exintro=1&explaintext=1&exlimit=20")
    out = []
    for _ in range(requests):
        pages = get_json(url)["query"]["pages"].values()
        out += [p["extract"].strip() for p in pages if len(p.get("extract", "")) > 200]
        time.sleep(1)
    return "\n\n".join(out)

def put(kind, text):
    if len(text) < 500:
        return
    path = os.path.join(DATA, f"{kind}_{time.time_ns()}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n\n")
    print(f"  +{len(text):,} символов ({kind})", flush=True)

def collect():
    os.makedirs(DATA, exist_ok=True)
    if sum(e.stat().st_size for e in os.scandir(DATA)) > LIMIT:
        print("Данных достаточно, новое не качаю")
        return
    done = set(open(DONE, encoding="utf-8").read().split()) if os.path.exists(DONE) else set()
    # уже есть в основном корпусе от prepare_data.py: не брать повторно, чтобы «проверка» осталась честной
    done |= {"TheAlgorithms/Rust", "BurntSushi/ripgrep", "tokio-rs/tokio", "tokio-rs/axum", "serde-rs/serde",
             "clap-rs/clap", "hyperium/hyper", "rayon-rs/rayon", "sharkdp/bat", "sharkdp/fd", "rust-lang/rust"}
    try:
        repos = new_repos(done)
    except Exception as e:
        print("поиск GitHub не удался:", e)
        repos = []
    for repo in repos:
        if os.path.exists("stop.flag"):
            return
        print("Скачиваю", repo, flush=True)
        try:
            put("rust", rust_code(repo))
        except Exception as e:
            print("  пропуск:", e)
            continue
        with open(DONE, "a", encoding="utf-8") as f:
            f.write(repo + "\n")
    try:
        put("rus", wiki())
    except Exception as e:
        print("Википедия недоступна:", e)

def main():
    if os.path.exists("stop.flag"):
        os.remove("stop.flag")
    os.environ["AUTO"] = "1"
    rounds = int(os.environ.get("ROUNDS", "1000000"))
    for n in range(rounds):
        print(f"\n=== круг {n + 1}: пополняю данные ===", flush=True)
        collect()
        if os.path.exists("stop.flag"):
            break
        child = subprocess.Popen([sys.executable, "train.py", "train", str(STEPS)])
        stopped = False
        while True:
            try:
                code = child.wait()
                break
            except KeyboardInterrupt:
                stopped = True  # train.py сам получил Ctrl+C и сохраняется
        if stopped or code or os.path.exists("stop.flag"):
            break

if __name__ == "__main__":
    main()
