"""Берёт ссылки из links.txt (по одной в строке) и складывает тексты в web_corpus.txt.
Ссылка на репозиторий GitHub: берутся .rs и .md. Остальное: текст страницы."""
import ipaddress
import os
import socket
import subprocess
import tempfile
import urllib.parse
import urllib.request
from html.parser import HTMLParser

def validate_public_https(url):
    """Reject non-HTTPS, local/private hosts and redirects into private networks."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError("разрешены только HTTPS-ссылки")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL должен содержать публичный hostname без userinfo")
    if parsed.port not in (None, 443):
        raise ValueError("разрешён только стандартный HTTPS-порт 443")

    host = parsed.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")):
        raise ValueError("локальные и внутренние имена запрещены")

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError("не удалось разрешить публичный hostname") from exc
        addresses = []
        for record in records:
            raw = record[4][0].split("%", 1)[0]
            try:
                addresses.append(ipaddress.ip_address(raw))
            except ValueError:
                continue

    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("hostname разрешается не только в публичные IP-адреса")
    return parsed


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


SAFE_OPENER = urllib.request.build_opener(SafeRedirectHandler)


def github_repo_path(url):
    parsed = validate_public_https(url)
    if parsed.hostname.lower() != "github.com":
        return None
    if parsed.query or parsed.fragment:
        raise ValueError("GitHub repository URL не должен содержать query/fragment")
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2 or any(part in {".", ".."} for part in parts):
        return None
    parts[1] = parts[1].removesuffix(".git")
    return parts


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
    parts = github_repo_path(url)
    if parts is None:
        raise ValueError("ожидается публичный репозиторий https://github.com/owner/repo")
    safe_url = "https://github.com/" + "/".join(parts) + ".git"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", safe_url, tmp], check=True, timeout=600)
        parts = []
        for folder, dirs, files in os.walk(tmp):
            dirs[:] = sorted(d for d in dirs if d not in (".git", "target", "tests"))
            for name in sorted(files):
                if name.endswith((".rs", ".md")):
                    with open(os.path.join(folder, name), encoding="utf-8", errors="ignore") as f:
                        parts.append(f.read(200_000))
        return "\n\n".join(parts)

def page(url):
    validate_public_https(url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (learn_links)"})
    with SAFE_OPENER.open(req, timeout=60) as r:
        validate_public_https(r.geturl())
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

def main():
    if not os.path.exists("links.txt"):
        raise SystemExit("Создай links.txt и впиши туда ссылки, по одной в строке")
    done = set(open("web_done.txt", encoding="utf-8").read().split()) if os.path.exists("web_done.txt") else set()
    for url in open("links.txt", encoding="utf-8-sig").read().split():
        if url in done or not url.startswith("https://"):
            continue
        try:
            repo = github_repo_path(url) is not None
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


if __name__ == "__main__":
    main()
