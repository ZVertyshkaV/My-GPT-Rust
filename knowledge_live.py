"""Thematic Russian Wikipedia sampling with persistent attribution."""
import hashlib
import json
import random
import threading
import urllib.parse
import urllib.request
from pathlib import Path

THEMES = {
    "math": "Математика",
    "physics": "Физика",
    "biology": "Биология",
    "history": "История",
    "geography": "География",
    "programming": "Программирование",
    "ai": "Искусственный интеллект",
    "chemistry": "Химия",
}
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def query(**params):
    params.update(action="query", format="json", formatversion=2)
    url = "https://ru.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "VertyshkaKnowledge/1.0 (educational corpus)"})
    with urllib.request.urlopen(req, timeout=20) as response:
        return json.load(response)["query"]


def download(folder, theme):
    folder = Path(folder) / theme
    folder.mkdir(parents=True, exist_ok=True)
    members = query(list="categorymembers", cmtitle="Категория:" + THEMES[theme],
                    cmnamespace=0, cmtype="page", cmlimit=50)["categorymembers"]
    random.shuffle(members)
    for member in members:
        dest = folder / (str(member["pageid"]) + ".json")
        if dest.exists() or any(folder.parent.glob("*/" + dest.name)):
            continue
        page = query(pageids=member["pageid"], prop="extracts|revisions|pageprops",
                     explaintext=1, exsectionformat="wiki", rvprop="ids|timestamp")["pages"][0]
        if "disambiguation" in page.get("pageprops", {}):
            continue
        text = page.get("extract", "").strip()
        if len(text) < 1200 or "\ufffd" in text:
            continue
        import re
        text = re.split(r"(?m)^={2,}\s*(?:Примечания|Литература|См\. также|Ссылки|Источники)\s*={2,}", text)[0].strip()
        rev = page["revisions"][0]
        record = dict(theme=theme, title=page["title"], page_id=page["pageid"],
                      revision_id=rev["revid"], timestamp=rev["timestamp"],
                      source=f'https://ru.wikipedia.org/w/index.php?oldid={rev["revid"]}',
                      authors=f'https://ru.wikipedia.org/w/index.php?curid={page["pageid"]}&action=history',
                      license=LICENSE, text=text,
                      sha256=hashlib.sha256(text.encode()).hexdigest())
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dest)
        return dest
    return None


class LiveKnowledge:
    def __init__(self, folder, themes):
        self.folder = Path(folder)
        self.themes = [x for x in themes if x in THEMES]
        if not self.themes:
            raise ValueError("No valid knowledge themes")
        self.index = 0
        self.thread = None
        self.ready = []
        self.lock = threading.Lock()

    def request(self):
        if self.thread and self.thread.is_alive():
            return
        theme = self.themes[self.index % len(self.themes)]
        self.index += 1
        def worker():
            try:
                path = download(self.folder, theme)
                if path:
                    with self.lock:
                        self.ready.append(path)
                    print(f"knowledge: {theme} сохранён {path.name}", flush=True)
            except Exception as exc:
                print(f"knowledge: {theme} загрузка не удалась: {exc}", flush=True)
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def drain(self):
        with self.lock:
            paths, self.ready = self.ready, []
        return paths

    @staticmethod
    def read(path):
        row = json.loads(Path(path).read_text(encoding="utf-8"))
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["sha256"]:
            raise ValueError("knowledge checksum mismatch")
        return row
