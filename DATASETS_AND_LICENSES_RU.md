# Подготовка данных Vertyshka_AI: источники, лицензии и запуск

## Принцип

Корпус для модели 100M должен состоять из завершённых документов и объяснений, а не случайных обрывков веб-страниц. Генератор пишет source manifest для каждого принятого документа, сохраняет лицензию/URL и делает дедупликацию. Он не меняет существующие корпуса без явного параметра --replace.

## Pretraining: пять доменов

| Домен | HF dataset / config | Заявленная лицензия карточки | Адаптер |
|---|---|---|---|
| RUS | nyuuzyou/edutexts / presentations | CC0-1.0 | title, slide_text |
| RUS | nyuuzyou/edutexts / documents | CC0-1.0 | title, document_text |
| RUS | deepvk/cultura_ru_edu | Apache-2.0 | text |
| RUST | Fortytwo-Network/Strandset-Rust-v1 | Apache-2.0 | input_data, output_data |
| RUST | Convence/Rust-Coder | Apache-2.0 | instruction, code, explanation |
| AGENT | tuandunghcmut/toolbench-v1 | Apache-2.0 | messages / conversations |
| MATH | AI-MO/NuminaMath-CoT | Apache-2.0 | problem, solution |
| MATH | openai/gsm8k / main | MIT | question, answer |
| ENG | wikimedia/wikipedia / 20231101.en | CC-BY-SA-3.0 + GFDL | title, text, url |

**Важное по лицензиям:** CC0 — более разрешительная лицензия, добавлена как дополнительный источник. Английская Wikipedia имеет двойное лицензирование CC-BY-SA-3.0/GFDL; сохраняйте атрибуцию и share-alike условия. Перед публичной перепубликацией объединённого корпуса проверьте актуальные карточки источников и совместимость лицензий вашего способа распространения. Каталог скрипта не является юридическим заключением.

Не добавлял автоматически FineWeb-Edu: его ODC-By не входит в заданный allowlist MIT/Apache/CC-BY-SA. Не включал CC-BY-NC-датасеты: NonCommercial несовместим с обычным коммерческим распространением.

## Сборка pretraining

В Colab или локальном Python 3.10+:

    python -m pip install "datasets>=3,<5" datasketch tqdm
    python clean_pretrain.py --domains rus rust agent math eng --output-dir ./data --max-mib-per-domain 128

Для фильтра по реальному MorphBPE v6 положи tokens_v6.txt и vocab_v6.txt в ./data:

    python clean_pretrain.py --domains rus rust agent math eng --output-dir ./data --tokenizer-dir ./data --require-tokenizer --max-mib-per-domain 128

Скрипт:
- загружает источники через Hugging Face streaming;
- нормализует Unicode NFC, очищает управляющие символы, сохраняет Rust-отступы;
- фильтрует короткие/аномально длинные/шумные/повторяющиеся документы;
- проверяет Rust delimiter balance, артефакты сборки, base64 и длинные числовые массивы;
- считает число токенов через Python reference encoder MorphBPE v6, если словарь найден;
- выполняет exact-дедуп документов и абзацев, MinHash LSH по 5-граммам;
- записывает *_corpus.txt, *.manifest.jsonl, *.stats.json и общий pretrain_dataset_stats.json.

Ограничение BPE-фильтра: точность зависит от совпадения Python pre-tokenizer с Rust split_words. Перед промышленным запуском сравните token count нескольких сотен строк Python/Rust. Фильтр выключается при отсутствии словаря, если не указан --require-tokenizer.

Для замены существующего корпуса обязательно добавляй --replace. Перед заменой сделай собственную резервную копию. Скрипт создаёт временные файлы и атомарно заменяет каждый корпус только после успешного завершения его потока; пакет из пяти файлов не является одной транзакцией.

## SFT: источники и пропорции

| Домен | Источники | Доля |
|---|---|---:|
| Русские инструкции | Lev384501/russian_instructions_2_cleaned (MIT), attn-signs/ru-instructions (Apache-2.0) | 35% |
| Rust | Convence/Rust-Coder, Fortytwo-Network/Strandset-Rust-v1 (Apache-2.0) | 30% |
| Математика | AI-MO/NuminaMath-CoT (Apache-2.0), openai/gsm8k (MIT) | 20% |
| Агентские сценарии | tuandunghcmut/toolbench-v1 (Apache-2.0) | 15% |

Собрать 40 000 примеров:

    python -m pip install "datasets>=3,<5" datasketch tqdm
    python build_sft.py --tokenizer-dir ./data --output-dir ./data --max-samples 40000 --max-context 2048

Результат: sft_train.jsonl, sft_val.jsonl, sft_dataset_stats.json. Существующие файлы не перезаписываются без --replace.

messages совместим с Rust loader. Роль assistant маркируется как target, а user/system/developer/tool остаются контекстом. Примеры с последним ответом assistant длиннее контекста не обрезаются: они отбрасываются. В многоходовых диалогах удаляются только старые полные ходы. Validation split стратифицирован по доменам, не превышает 500 примеров, затем проходит cross-split MinHash-проверку.

Запуск нового Rust SFT loader:

    ./gpt_cuda_100m --sft sft_train.jsonl 1000 --sft-val sft_val.jsonl

Для продолжения существующей SFT-сессии добавь --sft-resume. Без этого сохранено прежнее поведение loader/backup.

## Рекомендуемое смешивание

Сейчас Rust sampler печатает текущие веса Rust/RU/Agent/Math/EN в логе; существующая конфигурация 20/20/8/8/8 соответствует 31.25/31.25/12.5/12.5/12.5%. Для модели, которой не хватает связного русского объяснительного языка, разумный следующий эксперимент — 35/25/15/15/10, но менять веса следует только вместе с отдельным validation loss по каждому домену. Не судите качество только по train loss.

Для SFT оставляйте 35/30/20/15, а validation набор не используйте для обучения или подбора prompt-ов.
