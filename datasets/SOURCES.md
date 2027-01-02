# Источники обучающих данных Vertyshka_AI

Этот файл отделяет **уже используемые источники** от **рекомендованных внешних наборов**. Наличие ссылки в списке не означает, что данные уже скачаны или входят в текущий корпус.

## 1. Какие файлы получает движок

| Файл | Назначение | Формат |
|---|---|---|
| `rus_corpus.txt` | Русский continued pretraining | UTF-8, обычный текст |
| `rust_corpus.txt` | Rust continued pretraining | UTF-8, обычный текст |
| `sft.jsonl` | Диалоговое instruction/SFT обучение | JSONL, объект с массивом `messages` |
| `datasets/sft.ru-rust.seed.jsonl` | Маленький встроенный smoke-test SFT | JSONL; 22 диалога, не полноценный датасет |

Raw corpus и SFT — разные конвейеры. Не превращайте JSONL в обычный текст, если требуется сохранить роли и assistant-only loss mask.

## 2. Источники, которые реально использует текущий prepare_data.py

Скрипт `prepare_data.py` сейчас клонирует перечисленные ниже GitHub-репозитории и собирает из них стартовые корпуса:

### Русский корпус

- [d0rj/RusLit](https://github.com/d0rj/RusLit) — текстовые произведения из репозитория, расширение `.txt`.
- Выход: `rus_corpus.txt`.

### Rust-корпус

- [TheAlgorithms/Rust](https://github.com/TheAlgorithms/Rust)
- [BurntSushi/ripgrep](https://github.com/BurntSushi/ripgrep)
- [tokio-rs/tokio](https://github.com/tokio-rs/tokio)
- [tokio-rs/axum](https://github.com/tokio-rs/axum)
- [serde-rs/serde](https://github.com/serde-rs/serde)
- [clap-rs/clap](https://github.com/clap-rs/clap)
- [hyperium/hyper](https://github.com/hyperium/hyper)
- [rayon-rs/rayon](https://github.com/rayon-rs/rayon)
- [sharkdp/bat](https://github.com/sharkdp/bat)
- [sharkdp/fd](https://github.com/sharkdp/fd)
- [rust-lang/rust](https://github.com/rust-lang/rust) — скрипт выбирает каталоги `library` и `compiler`.

Выход: `rust_corpus.txt`.

Запуск:
```powershell
python .\\prepare_data.py --only both
```

Можно собирать по отдельности:
```powershell
python .\\prepare_data.py --only rus
python .\\prepare_data.py --only rust
```

По умолчанию каждый выход ограничен примерно 450 MiB, чтобы оставаться ниже лимита чтения Rust-движка. Скрипт пропускает часть тестовых/служебных каталогов и дублирующиеся файлы. Это стартовая выборка, а не большой очищенный web-корпус.

**Ограничение:** текущий `prepare_data.py` не скачивает FineWeb2, Wikipedia dumps, The Stack Rust Clean или перечисленные ниже SFT-наборы. Не следует считать, что эти датасеты уже присутствуют в `rus_corpus.txt`, `rust_corpus.txt` или `sft.jsonl`.

## 3. Data Engine: безопасное расширение корпусов

Сборщик реализован в `clean_pretrain.py`. Он сохраняет совместимые с текущим Rust-тренером UTF-8 файлы `{domain}_corpus.txt`, provenance-манифесты и, если доступны точные `tokens_v6.txt` + `vocab_v6.txt`, companion MorphBPE-шарды `.u32` (uint32 little-endian) при первичной сборке или `--replace`. При `--append` к legacy `.txt` без соответствующего полного `.u32` бинарный экспорт намеренно не создаётся частично: такой файл нельзя выдавать за шард всего корпуса. **Текущий Rust trainer пока читает текстовые корпуса; `.u32` — отдельный токенизированный экспорт, не вход тренера.**

Установка:
```bash
python -m pip install "datasets>=3,<5" datasketch tqdm
```

Кнопка `🍬 Конфетка` в настольном чате пишет одобренную пару в `quality_feedback_sft.jsonl`. Сборщик SFT читает её как отдельную категорию `agent` через `--feedback-path`; ToolBench больше не загружается автоматически. Примеры попадают в train/validation split только при следующем запуске сборщика, с общими проверками контекста и дедупликации. Оценка не запускает обучение автоматически и не считается внешней проверкой фактов.

Первичная сборка в отдельную папку:
```bash
python clean_pretrain.py --domains rus rust agent math eng --output-dir ./data_engine --tokenizer-dir /path/to/morphbpe-v6 --require-tokenizer --max-mib-per-domain 64
```

Дозагрузка в имеющиеся корпуса (предварительно сделай резервную копию папки данных):
```bash
python clean_pretrain.py --domains rus rust agent math eng --output-dir ./data --tokenizer-dir /path/to/morphbpe-v6 --require-tokenizer --append --max-mib-per-domain 64
```

`--append` сохраняет старые тексты и манифесты. Он загружает точные document hashes из существующих manifest-файлов и потоково сканирует старые legacy-корпуса для поиска совпадающих абзацев. Если legacy-корпус не имеет manifest, его исходная лицензия/происхождение остаются неизвестными; новые источники не присваивают ему фиктивную лицензию. `--replace` пересобирает только выбранные домены. FineWeb2/Common Crawl/DCLM/The Stack нельзя скачивать целиком без отдельной проверки прав и происхождения.

## 4. Рекомендуемые дополнительные источники

### Русский raw pretraining

| Источник | Ссылка | Рекомендуемое применение |
|---|---|---|
| FineWeb2, конфигурация `rus_Cyrl` | [Hugging Face](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Большая выборка современного web-текста. Выбирать ограниченные shards, не скачивать весь корпус |
| Wikimedia Wikipedia 2023-11-01, ru | [Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia) | Используется в `clean_pretrain.py` с закреплённой версией; энциклопедические тексты по истории, науке, географии и другим темам; обязательны атрибуция и CC BY-SA/GFDL условия |
| RusLit | [GitHub](https://github.com/d0rj/RusLit) | Литературное дополнение; проверять права на каждое произведение и метаданные |

### Agent/dialogue raw pretraining

| Источник | Ссылка | Рекомендуемое применение |
|---|---|---|
| OpenAssistant OASST1 | [Hugging Face](https://huggingface.co/datasets/OpenAssistant/oasst1) | Проверенные русские и английские сообщения пользователя/ассистента; pinned revision, удалённые и отрицательно оценённые сообщения исключаются. Это raw-text дополнение, не готовый thread-aware SFT |

### Rust raw pretraining

| Источник | Ссылка | Рекомендуемое применение |
|---|---|---|
| The Stack Rust Clean | [Hugging Face](https://huggingface.co/datasets/ammarnasr/the-stack-rust-clean) | Большой корпус исходников; фильтровать по лицензии и качеству |
| Официальные проекты Rust | Список выше | Документация, исходники, тесты и примеры с контролируемым происхождением |

### Русский и технический SFT

| Источник | Ссылка | Применение |
|---|---|---|
| Strandset-Rust-v1 | [Hugging Face](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1) | Rust: генерация, исправление, рефакторинг, тесты и объяснение кода |
| ru-instruct-conversation-v1 | [Hugging Face](https://huggingface.co/datasets/ZeroAgency/ru-instruct-conversation-v1) | Русскоязычные диалоги; проверять происхождение записей и системные промпты |
| ru-instructions-deep | [Hugging Face](https://huggingface.co/datasets/agcs-development/ru-instructions-deep) | Дополнительные русские инструкции; проверять синтетические ответы |
| ru-dataset-small | [Hugging Face](https://huggingface.co/datasets/ru-dataset/ru-dataset-small) | Небольшая выборка для тестирования конвертера и качества |
| Aya Dataset | [Hugging Face](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Мультиязычные инструкции; перед экспортом фильтровать русский язык |

Карточки наборов и лицензии могут меняться. Перед загрузкой зафиксируйте revision/commit, дату, лицензию, исходный URL и применённые фильтры. Лицензия агрегатора не обязательно отменяет условия исходных документов или репозиториев.

## 4. Обязательная фиксация происхождения данных

Для каждой загруженной версии корпуса сохраняйте рядом JSON-файл с такими полями:

```json
{
  "corpus_file": "rus_corpus.txt",
  "source_name": "example-dataset",
  "source_url": "https://example.org/dataset",
  "source_revision": "фиксированный commit или revision",
  "downloaded_at_utc": "2026-12-31T00:00:00Z",
  "license": "проверенная лицензия",
  "license_url": "https://example.org/license",
  "language": "ru",
  "records_before_filter": 0,
  "records_after_filter": 0,
  "deduplication": "описание метода",
  "sha256": "SHA256 итогового файла"
}
```

Не заполняйте неизвестные поля догадками. Если условия лицензии неясны, не включайте источник в публикуемый корпус до проверки.

## 5. Минимальный процесс подготовки

1. Скачивать только выбранные shards/revisions; не загружать многотерабайтные наборы целиком.
2. Сохранять исходные метаданные, лицензию и revision.
3. Удалять HTML/навигацию, пустые и повреждённые записи, секреты, персональные данные и точные дубликаты.
4. Делить train/validation/test по документам или репозиториям до обучения; не допускать пересечения.
5. Экспортировать русский и Rust raw-текст в отдельные UTF-8 файлы.
6. Экспортировать SFT в JSONL с `messages`, сохраняя роли. Проверять, что loss применяется только к ответам assistant.
7. Считать SHA-256 каждого готового файла и сохранять manifest.
8. Не коммитить большие корпуса, приватные данные или файлы с неясными правами в Git.

Подробные рекомендации по выборкам и размерам находятся в [TRAINING_DATASETS.md](../TRAINING_DATASETS.md).
