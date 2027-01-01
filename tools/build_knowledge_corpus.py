"""Build the attributed Russian Wikipedia knowledge corpus using MediaWiki API."""
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPICS = [
    "Алгоритм", "Структура данных", "Сложность вычислений", "Двоичный поиск",
    "Хеш-таблица", "Граф (математика)", "Дерево (теория графов)",
    "Сортировка слиянием", "Теория множеств", "Математическая логика",
    "Линейная алгебра", "Матрица (математика)", "Производная",
    "Интеграл", "Теория вероятностей", "Математическая статистика",
    "Теория чисел", "Дифференциальное уравнение", "Градиент",
    "Оптимизация (математика)", "Теорема Байеса", "Энтропия (теория информации)",
    "Физика", "Механика", "Термодинамика", "Электромагнитная индукция",
    "Квантовая механика", "Теория относительности", "Электрическое сопротивление",
    "Закон сохранения энергии", "Химическая связь", "Периодическая система химических элементов",
    "Кислоты и основания", "Химическая реакция", "Клетка (биология)",
    "Фотосинтез", "Эволюция", "Экосистема", "Генетика",
    "Земная атмосфера", "Тектоника плит", "Круговорот воды",
    "Солнечная система", "Звезда", "Галактика", "География",
    "История письменности", "Промышленная революция", "Научный метод",
    "Теория познания", "Экономика", "Инфляция", "Культурология",
    "Операционная система", "Процесс (информатика)", "Поток (информатика)",
    "Виртуальная память", "Транзакция базы данных", "Реляционная база данных",
    "Компьютерная сеть", "Протокол Интернета", "HTTP", "DNS",
    "Компилятор", "Язык программирования Rust", "Система контроля версий",
    "Машинное обучение", "Искусственная нейронная сеть", "Обучение с учителем",
    "Градиентный спуск", "Переобучение", "Трансформер (архитектура нейронной сети)",
    "Токенизация", "Искусственный интеллект",
]
API = "https://ru.wikipedia.org/w/api.php?"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def fetch(title):
    params = dict(action="query", format="json", formatversion=2, redirects=1,
                  prop="extracts|revisions", explaintext=1, exsectionformat="wiki",
                  rvprop="ids|timestamp", titles=title)
    url = API + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "VertyshkaCorpus/1.0 (educational corpus; Wikimedia API reuse)"})
            with urllib.request.urlopen(req, timeout=45) as response:
                page = json.load(response)["query"]["pages"][0]
            if "missing" in page or not page.get("extract") or not page.get("revisions"):
                return None
            return page
        except (OSError, ValueError, KeyError) as exc:
            if attempt == 3:
                print("FAILED", title, repr(exc), flush=True)
                return None
            time.sleep(2 ** attempt)


def clean(text):
    # Omit bibliographies, navigation and external links.
    text = re.split(r"(?m)^={2,}\s*(?:Примечания|Литература|См\. также|Ссылки|Источники|Внешние ссылки)\s*={2,}\s*$", text)[0]
    text = re.sub(r"(?m)^={2,}\s*(.*?)\s*={2,}\s*$", r"\1", text)
    text = re.sub(r"\[[0-9]+\]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    docs, entries, seen = [], [], set()
    for title in TOPICS:
        page = fetch(title)
        time.sleep(0.35)
        if not page or page["pageid"] in seen:
            print("SKIP", title, flush=True)
            continue
        body = clean(page["extract"])
        if len(body) < 800:
            continue
        seen.add(page["pageid"])
        rev = page["revisions"][0]
        text = page["title"] + "\n\n" + body
        docs.append(text)
        entries.append(dict(title=page["title"], page_id=page["pageid"],
                            revision_id=rev["revid"], timestamp=rev["timestamp"],
                            source=f'https://ru.wikipedia.org/w/index.php?oldid={rev["revid"]}',
                            authors=f'https://ru.wikipedia.org/w/index.php?curid={page["pageid"]}&action=history',
                            license=LICENSE, characters=len(text),
                            sha256=hashlib.sha256(text.encode()).hexdigest()))
        print("OK", page["title"], len(text), flush=True)
    if not docs:
        raise SystemExit("No documents downloaded")
    raw = ("\n\n".join(docs) + "\n").encode("utf-8")
    (ROOT / "knowledge_corpus.txt").write_bytes(raw)
    manifest = dict(source="Русская Википедия, авторы указаны в истории каждой статьи",
                    license=LICENSE, changes="Извлечение простого текста, удаление библиографии и разметки заголовков, объединение статей.",
                    file="knowledge_corpus.txt", bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), documents=entries)
    (ROOT / "knowledge_sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
