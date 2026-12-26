"""Берёт ссылки из links.txt (по одной в строке) и складывает тексты в web_corpus.txt.
Ссылка на репозиторий GitHub: берутся .rs и .md. Остальное: текст страницы."""
import os, subprocess, tempfile, urllib.request
from html.parser import HTMLParser

SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg"}
BLOCKS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "pre", "tr"}

class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip, self.out = 0, []

    def handle_starttag(self, tag, attrs):
        self.skip += tag in SKIP_TAGS
        if tag in BLOCKS:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)

def github(url):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", url, tmp], check=True, timeout=600)
        parts = []
        for folder, dirs, files in os.walk(tmp):
            dirs[:] = sorted(d for d in dirs if d not in (".git", "target", "tests"))
            for name in sorted(files):
                if name.endswith((".rs", ".md")):
                    with open(os.path.join(folder, name), encoding="utf-8", errors="ignore") as f:
                        parts.append(f.read(200_000))
        return "\n\n".join(parts)

def page(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (learn_links)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        kind, charset = r.headers.get_content_type(), r.headers.get_content_charset() or "utf-8"
        if not (kind.startswith("text/") or kind == "application/xhtml+xml"):
            raise ValueError(f"это не текст ({kind})")
        raw = r.read(20_000_000).decode(charset, "replace")
    if kind != "text/plain" or raw.lstrip()[:15].lower().startswith("<!doctype html"):
        p = Text()
        p.feed(raw)
        raw = "".join(p.out)
        # короткие строки на страницах это в основном меню и кнопки
        raw = "\n".join(s for s in (x.strip() for x in raw.splitlines()) if len(s) > 30)
    return raw

if not os.path.exists("links.txt"):
    raise SystemExit("Создай links.txt и впиши туда ссылки, по одной в строке")
done = set(open("web_done.txt", encoding="utf-8").read().split()) if os.path.exists("web_done.txt") else set()
for url in open("links.txt", encoding="utf-8-sig").read().split():
    if url in done or not url.startswith(("https://", "http://")):
        continue
    try:
        repo = url.startswith("https://github.com/") and len(url.rstrip("/").split("/")) == 5
        text = github(url) if repo else page(url)
        if len(text) < 500:
            raise ValueError("слишком мало текста")
    except Exception as e:
        print("пропуск", url, "->", e)
        continue
    with open("web_corpus.txt", "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n\n")
    with open("web_done.txt", "a", encoding="utf-8") as f:
        f.write(url + "\n")
    print(f"взял {url}: {len(text):,} символов")
