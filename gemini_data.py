"""Google Gemini пишет учебные примеры в gemini_corpus.txt.
PowerShell:  $env:GEMINI_API_KEY="твой ключ"; python gemini_data.py 200"""
import json, os, random, sys, time, urllib.error, urllib.request

KEY = os.environ.get("GEMINI_API_KEY") or sys.exit("Задай GEMINI_API_KEY (ключ: aistudio.google.com)")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
TOPICS = ["владение и заимствование", "Vec и итераторы", "обработка ошибок", "трейты", "структуры и enum",
          "строки", "HashMap", "потоки", "файлы", "дженерики", "lifetimes", "приветствия и обычная беседа",
          "бытовые вопросы", "учёба и работа", "объяснение простых вещей"]
PROMPT = ("Напиши 10 коротких разных примеров на тему «{}» для обучения маленькой языковой модели. "
          "Каждый пример: строка «Вопрос: ...», затем «Ответ: ...». Простой русский язык. Если тема про "
          "программирование, в ответе дай короткий компилируемый код на Rust. Без markdown и без нумерации. "
          "Между примерами пустая строка.")

count, done = int(sys.argv[1]) if len(sys.argv) > 1 else 100, 0
while done < count:
    body = {"contents": [{"parts": [{"text": PROMPT.format(random.choice(TOPICS))}]}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": KEY})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            parts = json.load(r)["candidates"][0]["content"]["parts"]
        with open("gemini_corpus.txt", "a", encoding="utf-8") as f:
            f.write("".join(p.get("text", "") for p in parts).strip() + "\n\n")
        done += 1
        print(f"{done}/{count}", flush=True)
        time.sleep(5)
    except urllib.error.HTTPError as e:
        if e.code != 429:
            sys.exit(f"Ошибка {e.code}: {e.read().decode(errors='replace')[:300]}")
        print("Лимит запросов, жду минуту (если повторяется долго, кончился дневной лимит: Ctrl+C)")
        time.sleep(60)
    except (KeyError, IndexError, urllib.error.URLError, TimeoutError) as e:
        print("пропуск:", e)
        time.sleep(10)
