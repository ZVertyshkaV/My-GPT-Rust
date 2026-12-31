# Vertyshka_AI

Экспериментальная локальная языковая модель и Rust/CUDA-движок для обучения и генерации текста. Проект ориентирован на русский язык и Rust, поддерживает MorphBPE v5, raw next-token pretraining, диалоговое SFT с assistant-only loss mask, KV-cache при генерации, локальный OpenAI-compatible HTTP API и Windows GUI.

**Основная ветка проекта: `main`.** В ней основной профиль — FULL 100M. Colab с NVIDIA T4 — рекомендуемый сценарий обучения; Windows поддерживает FULL 100M и два совместимых режима 50M.

> Vertyshka_AI — исследовательский проект, а не готовая коммерческая LLM. Само количество параметров не гарантирует качество ответов. Оно зависит от обучающих данных, продолжительности pretraining, качества SFT и оценки на независимых задачах.

## Содержание

- [Возможности](#возможности)
- [Архитектуры модели](#архитектуры-модели)
- [Вычисления и точность](#вычисления-и-точность)
- [Обучение в Google Colab](#обучение-в-google-colab)
- [Запуск Windows](#запуск-windows)
- [Корпуса и токенизатор](#корпуса-и-токенизатор)
- [Диалоговое обучение SFT](#диалоговое-обучение-sft)
- [Локальный HTTP API](#локальный-http-api)
- [Консольные команды](#консольные-команды)
- [Checkpoint, совместимость и восстановление](#checkpoint-совместимость-и-восстановление)
- [Сборка и тесты](#сборка-и-тесты)
- [Структура репозитория](#структура-репозитория)
- [Ограничения и известные особенности](#ограничения-и-известные-особенности)
- [Лицензии и происхождение данных](#лицензии-и-происхождение-данных)

## Возможности

- Rust decoder-only языковая модель с собственным обучающим и inference-путём.
- MorphBPE v5: словарь из 8 192 токенов.
- POCKET 50M, FULL 50M и FULL 100M — отдельные конфигурации с собственными форматами checkpoint.
- GQA, RoPE, RMSNorm, QK-Norm, SwiGLU и Multi-Token Prediction (MTP).
- FULL использует сочетание локального attention-окна и глобального attention; размер локального окна — 32 токена.
- Raw next-token pretraining на текстовых корпусах.
- SFT на диалогах JSONL; loss применяется к ответам assistant, а не к входным репликам.
- Инкрементальная генерация с KV-cache.
- CUDA/cuBLAS для крупных матричных операций и native CUDA kernels для поддерживаемых операций.
- Google Colab notebook с кнопками START/STOP, синхронизацией checkpoint с Drive и возобновлением обучения.
- Windows GUI и локальный HTTP API, совместимый с базовой формой OpenAI Chat Completions.
- Ограниченный Windows tool runner с рабочей папкой `workspace`.

## Архитектуры модели

Текущие значения закреплены в `gpt_v3_cuda.rs`, в том числе unit-тестом подсчёта параметров (`parameter_count`).

| Профиль | Обучаемые параметры | Размерности | Checkpoint | Назначение |
|---|---:|---|---|---|
| POCKET 50M | 49 163 136 | D=768, F=1856, 6 слоёв | `brain_v6.bin` | Компактная совместимая конфигурация |
| FULL 50M | 50 342 784 | D=768, F=1856, 6 слоёв | `brain_v6_full.bin` | Предыдущая FULL-модель |
| FULL 100M | 99 605 184 | D=768, F=2048, 13 слоёв | `brain_v7_100m.bin` | Основной профиль проекта и Colab |

Общие характеристики:

| Параметр | Значение |
|---|---:|
| Vocabulary | 8 192 |
| Context / production block | 2 048 токенов |
| Query heads | 8 |
| Key/Value heads | 4 |
| Head dimension | 96 |
| Loop passes | 2 |
| Local attention window (FULL) | 32 |
| MTP | Дополнительный прогноз следующего токена |

`LOOP=2` повторно прогоняет те же слои с общими весами. Это не удваивает количество обучаемых параметров. В 100M профиле используются 13 уникальных слоёв, а не 13 × 2 независимых наборов весов.

### Как выбрать профиль

- **Colab notebook:** по умолчанию выбирает FULL 100M.
- **Colab FULL 50M:** перед выполнением основной ячейки установить `VERTYSHKA_MODEL_SIZE=50m`.
- **Windows FULL 100M:** стандартная сборка без дополнительных флагов.
- **Windows FULL 50M:** выбрать `-Full`.
- **Windows POCKET 50M:** выбрать `-Pocket`.

100M собирается только вместе с FULL (`--cfg full --cfg model_100m`). Это самостоятельная архитектура, а не просто другое название старой модели.

### Перенос 50M → 100M

Colab notebook поддерживает явный warm-start из `brain_v6_full.bin`, если `brain_v7_100m.bin` ещё не существует. Механизм переноса сохраняет совместимые части модели (embedding, первые шесть слоёв, выходную голову и MTP), расширяет FFN и добавляет новые слои. Исходный checkpoint 50M не перезаписывается.

При таком переносе optimizer moments и global step сбрасываются: это инициализация новой архитектуры весами прежней модели, а не точное продолжение прежней оптимизационной траектории. Checkpoint POCKET `brain_v6.bin` не является заменой FULL checkpoint для такого импорта.

## Вычисления и точность

### FP32 и Tensor Cores

В текущем движке основное хранение параметров, master weights, градиентов, состояний Adam и checkpoint — **FP32**.

На GPU, которые движок положительно распознаёт как совместимые с Tensor Cores, cuBLAS может использовать режим `CUBLAS_COMPUTE_32F_FAST_16F`: умножение матриц с внутренним FP16 Tensor Core path и FP32 accumulation. Это **не означает, что вся модель хранится в FP16**, и не гарантирует ускорение каждой операции.

- NVIDIA Tesla T4 входит в список распознаваемых Tensor Core GPU.
- GTX 1650 и другие GTX 16xx намеренно используют точный FP32 SGEMM: у них нет Tensor Cores.
- Неизвестная модель GPU по умолчанию не считается Tensor Core GPU.
- Фактический путь нужно подтверждать логами и профилированием на конкретном runtime.

### Гибридный GPU/CPU путь

CUDA/cuBLAS ускоряют крупные матричные операции и часть специализированных операций. Но текущая реализация не является полностью GPU-resident training:

- часть промежуточных активаций и градиентов проходит через host RAM;
- для ряда операций остаются H2D/D2H копирования и синхронизации;
- embedding lookup, часть обработки тензоров и gradient accumulation выполняются на CPU;
- Adam и weight decay выполняются на CPU;
- после обновления host-весов GPU-кэш весов может потребовать повторной синхронизации.

В коде также остаются CPU reference/fallback paths для отдельных операций и проверок. Наличие CUDA runtime не означает, что каждый оператор и весь training state постоянно находятся в VRAM. Именно поэтому производительность нужно измерять на целевом GPU, а не выводить из одного значения GPU utilization.

**Измеренных универсальных значений steps/sec или tokens/sec в этом README нет.** Скорость зависит от GPU, драйвера, PCIe, системной RAM, набора данных, режима модели и окружения.

## Обучение в Google Colab

Основной ноутбук:

[Открыть Vertyshka_AI_Colab.ipynb в Google Colab](https://colab.research.google.com/github/ZVertyshkaV/My-GPT-Rust/blob/main/Vertyshka_AI_Colab.ipynb)

[Посмотреть ноутбук в основной ветке main на GitHub](https://github.com/ZVertyshkaV/My-GPT-Rust/blob/main/Vertyshka_AI_Colab.ipynb)

### Быстрый запуск

1. Открой ноутбук по ссылке выше.
2. В Colab выбери **Среда выполнения → Сменить тип среды выполнения → GPU**. NVIDIA Tesla T4 подходит; TPU не поддерживается этим CUDA-путём.
3. Запусти основную ячейку и разреши подключение Google Drive.
4. Нажми **СТАРТ ОБУЧЕНИЯ**.
5. Наблюдай за этапами сборки, self-test, raw pretraining, SFT и сохранением checkpoint.
6. Для штатной остановки нажми **ОСТАНОВИТЬ И СОХРАНИТЬ**. Тренер завершает текущий шаг и сохраняет состояние.

Репозиторий публичный: для обычного клонирования из notebook `GITHUB_TOKEN` не требуется.

### Выбор 100M или 50M

По умолчанию ноутбук выбирает 100M. Чтобы выбрать прежнюю FULL 50M, до выполнения основной ячейки добавь отдельную ячейку:

```python
import os
os.environ["VERTYSHKA_MODEL_SIZE"] = "50m"
```

Допустимые значения: `100m` и `50m`.

### Что делает notebook

- Получает актуальные исходники из ветки `main`.
- Подключает Google Drive и проверяет возможность записи.
- Проверяет NVIDIA GPU, CUDA runtime и cuBLAS; при отсутствии CUDA не должен молча превращать запуск в CPU-обучение.
- Проверяет `rus_corpus.txt` и `rust_corpus.txt`: UTF-8, непустое содержимое, допустимый размер и отсутствие неподдерживаемых данных.
- Если корпуса отсутствуют или непригодны, пытается подготовить стартовые корпуса через `prepare_data.py`.
- Проверяет совместимость MorphBPE-файлов с существующим checkpoint и не подменяет токенизатор при наличии весов.
- Собирает Rust/CUDA binary и запускает CUDA self-test.
- По умолчанию обучает FULL 100M до общего global step 50 000.
- Сохраняет checkpoint вместе с состоянием optimizer; период сохранения в Rust-движке — каждые 25 шагов.
- После raw pretraining запускает небольшой assistant-only SFT проход по seed-датасету из `datasets/sft.ru-rust.seed.jsonl`.
- Хранит журналы, checkpoint, SFT backup и служебные маркеры в Google Drive.

Путь к данным Drive: `MyDrive/Vertyshka_AI/`.

Основные файлы результата:
- 100M: `brain_v7_100m.bin`
- FULL 50M: `brain_v6_full.bin`
- логи запуска и обучения: `logs/` и `training.log` в папке проекта на Drive.

### Возобновление и ограничение Colab

После отключения runtime открой тот же notebook, выбери GPU, выполни ячейку и нажми START. Обучение продолжится с последнего checkpoint выбранного профиля, который успел синхронизироваться с Google Drive.

Обычный Colab runtime нельзя удерживать включённым бесконечно программным кодом. Если Google уничтожил сессию, notebook не может самостоятельно её воскресить: требуется подключить новую среду и снова нажать START. Продолжение возможно только с последнего сохранённого checkpoint; последние несохранённые шаги могут быть потеряны.

## Запуск Windows

Windows-сборка предназначена для Windows 10/11 x64 и PowerShell 7.

### Требования

- Rust stable для target `x86_64-pc-windows-msvc`.
- NVIDIA GPU и совместимый драйвер.
- CUDA Toolkit с `nvcc`, CUDA Runtime (`cudart`) и cuBLAS.
- Visual Studio 2022 Build Tools с MSVC C++ x64 toolset — нужен для компиляции native CUDA kernels.
- `csc.exe` из .NET Framework Developer Pack / Visual Studio Build Tools — нужен для сборки WinForms GUI.

`nvidia-smi` сам по себе не подтверждает наличие CUDA Toolkit, `nvcc` или cuBLAS DLL. Сборочные скрипты проверяют эти компоненты и сообщают об ошибке, если обязательных файлов нет.

### Скачать исходники

Открой PowerShell:

```powershell
Set-Location "$env:USERPROFILE\Downloads"
git clone --branch main https://github.com/ZVertyshkaV/My-GPT-Rust.git Vertyshka_AI
Set-Location .\Vertyshka_AI
```

Если репозиторий уже клонирован, перейди в его папку и обнови ветку:

```powershell
git switch main
git pull --ff-only origin main
```

Перед обновлением локальных изменений сначала сохрани свои незакоммиченные правки.

В Windows-артефактах GitHub Actions профиль FULL 100M обозначен суффиксом `-100M`.
Артефакт с суффиксом `-FULL` — это совместимая FULL 50M сборка, а не 100M.
Основной пакет для обычной установки — `Vertyshka_AI-Windows-x64-DEFAULT-100M`.

### Сборка и запуск

Из корня репозитория:

```powershell
# FULL 100M (профиль по умолчанию)
.\Start_Vertyshka_AI.ps1 -Model100M -Rebuild

# POCKET 50M
.\Start_Vertyshka_AI.ps1 -Pocket -Rebuild

# FULL 50M
.\Start_Vertyshka_AI.ps1 -Full -Rebuild

# FULL 100M
.\Start_Vertyshka_AI.ps1 -Model100M -Rebuild
```

Если приложение уже собрано в нужном режиме, запусти его без принудительной пересборки:

```powershell
.\Start_Vertyshka_AI.ps1
```

Скрипт учитывает режим упакованного артефакта по `vertyshka-build-mode.txt`. В чистом исходном checkout без такого файла профиль по умолчанию — 100M. Для смены режима передай `-Pocket`, `-Full` или `-Model100M`.

### Автоматический поиск весов

При запуске `Start_Vertyshka_AI.ps1` пакет автоматически ищет checkpoint в папке
приложения, рядом с ней, в `Downloads`, `Desktop` и `Documents`. Дополнительную папку
можно передать через `VERTYSHKA_WEIGHTS_DIR`. Импортёр `Import_Vertyshka_Weights.ps1`
сначала ищет точные веса выбранного профиля; для FULL 100M он также находит
`brain_v6_full.bin` и оставляет его рядом с приложением для штатного warm-start.
Копирование проверяется по размеру, оригинал по умолчанию сохраняется, существующие
веса не перезаписываются. Для ручного поиска используй:

```powershell
$env:VERTYSHKA_WEIGHTS_DIR = 'D:\\MyModels'
.\\Start_Vertyshka_AI.ps1
# или отдельно:
.\\Import_Vertyshka_Weights.ps1 -Mode 100M -SearchRoot 'D:\\MyModels'
```

Параметр `-MoveSource` у ручного импортера удаляет оригинал только после успешного
копирования и проверки; автоматический запуск его не использует.

### Обновление прямо из GUI

В разделе «Диагностика» есть кнопка «Обновить приложение → 100M». Она скачивает
последний Windows Release, проверяет SHA-256 ZIP, сохраняет резервную копию файлов
приложения и обновляет программу до FULL 100M. Checkpoint, корпуса, `sft.jsonl`,
`memory.txt` и `workspace` не заменяются. После установки приложение запускается
повторно. Публикация Windows Release выполняется CI для `main`; если релиз ещё не
опубликован, updater сообщит об этом.

Можно отдельно собрать GUI без автоматического запуска:

```powershell
.\build_desktop.ps1 -NoLaunch
.\build_desktop.ps1 -Full -NoLaunch
.\build_desktop.ps1 -Pocket -NoLaunch
.\build_desktop.ps1 -Model100M -NoLaunch
```

`build_desktop.ps1` собирает Rust/CUDA engine, native CUDA kernels и WinForms GUI `Vertyshka_AI.exe`. Engine, kernels, словарь, токенизатор, пример SFT и скрипт обновления встраиваются как ресурсы EXE; при запуске приложение извлекает требуемые файлы с проверкой SHA-256. Рядом не нужны `gpt_cuda.exe`, `vert_cuda_kernels.dll`, `vocab_v5.txt`, `tokens_v5.txt` и `Update_Vertyshka_AI.ps1`. Пользовательские checkpoint/корпуса и CUDA Runtime/cuBLAS остаются внешними.

### Данные Windows

Корпуса и веса не поставляются в Git. Для raw pretraining движку нужны UTF-8 файлы:

- `rus_corpus.txt`
- `rust_corpus.txt`

Токенизатор хранится в:

- `tokens_v5.txt`
- `vocab_v5.txt`

Не заменяй эти файлы произвольными версиями при наличии checkpoint: словарь и разбиение на токены должны соответствовать весам. Checkpoint нельзя переносить между POCKET, FULL 50M и FULL 100M простым переименованием.

GTX 1650 с 4 GB VRAM может использовать CUDA/cuBLAS для FP32 GEMM, но Tensor Cores на ней нет. Полный training workload не помещается целиком в VRAM: часть состояний остаётся в RAM. Для основной 100M тренировки рекомендуется использовать Colab GPU с большим объёмом видеопамяти.

## Корпуса и токенизатор

### Raw pretraining

Основные входы для Rust engine:

- `rus_corpus.txt` — русский текст;
- `rust_corpus.txt` — Rust-код, документация и подходящие технические материалы;
- `memory.txt` — дополнительный пользовательский материал, если он задан.

Корпуса должны быть обычным UTF-8 текстом. Минимальный размер корпуса для построения словаря — 1 MiB. Движок ограничивает размер одного входного файла 500 MiB; автоматический `prepare_data.py` использует более низкий лимит (по умолчанию до 450 MiB).

`prepare_data.py` формирует умеренный стартовый набор из открытых Rust-репозиториев и источника RusLit. Это не полный web-scale корпус, не тысячи книг и не гарантия прав на каждую запись. Перед дальнейшим использованием проверь источник и лицензию каждого набора.

### MorphBPE v5

- Размер словаря: 8 192 токена.
- 6 служебных токенов.
- 256 byte tokens.
- 7 930 BPE merges.
- Словарь и таблица токенов: `vocab_v5.txt` и `tokens_v5.txt`.

Python legacy-модель имеет отдельный pre-tokenizer и собственный token cache. Не используй её `.py.u16` кэш как Rust token cache и не считай две реализации токенизатора полностью взаимозаменяемыми.

### Цель по библиотеке книг

`datasets/corpus_sources_manifest.ru.json` содержит целевой каталог на **1 000 книг** и правила проверки источников. Это плановая цель, а не доказательство того, что 1 000 книг уже скачаны, проверены или включены в обучение. Каждый текст должен иметь запись о произведении, авторе, издании, источнике, лицензии/правовом основании и дате получения.

Подробные рекомендации и статусы источников см. в [TRAINING_DATASETS.md](TRAINING_DATASETS.md) и [manifest источников](datasets/corpus_sources_manifest.ru.json).

## Диалоговое обучение SFT

SFT обучает модель формату диалога и поведению ассистента после базового raw pretraining. Оно не заменяет pretraining и не превращает небольшую модель в сильного ассистента автоматически.

### Формат JSONL

Одна строка — один диалог, содержащий массив `messages`:

```json
{"messages":[{"role":"system","content":"Отвечай по-русски."},{"role":"user","content":"Что такое Rust?"},{"role":"assistant","content":"Rust — системный язык программирования."}]}
```

Поддерживаются роли `system`, `developer`, `user`, `assistant` и `tool`; `content` должен быть строкой.

Loss mask:
- `assistant` content и завершающий EOS участвуют в loss;
- сообщения `system`, `developer`, `user` и `tool` остаются в контексте, но не являются целевыми ответами для loss.

Validation split выполняется по целым диалогам, чтобы не разрывать одну беседу между train и validation. При недостаточном числе корректных диалогов validation может быть отключён.

### Запуск SFT вручную

Сначала обучи базовую модель и убедись, что checkpoint существует. Затем создай `sft.jsonl` на основе примера:

```powershell
Copy-Item .\sft.example.jsonl .\sft.jsonl
```

Интерактивная команда:

```text
sft sft.jsonl 1000
```

По умолчанию команда использует `sft.jsonl` и 1 000 шагов, если аргументы не переданы. Для SFT используется `SFT_LR=0.00005` и warmup 50 шагов.

Перед началом SFT создаётся резервная копия исходного checkpoint. Команда `/откат-sft` восстанавливает последнюю копию до SFT. После fine-tuning основная модель сохраняется в обычный checkpoint своего профиля; отдельный независимый `brain_sft.bin` в текущем формате не является основным workflow.

### Автоматический SFT в Colab

После raw pretraining notebook использует `datasets/sft.ru-rust.seed.jsonl`. На момент обновления README файл содержит 22 коротких диалога и notebook настроен на 25 начальных SFT steps. Это небольшой seed для проверки пайплайна и формирования первых шаблонов, а не достаточный instruction dataset для широкого качества.

Notebook считает SHA-256 версии датасета и хранит маркер выполнения для каждого профиля. При возобновлении он должен продолжить оставшиеся SFT-шаги, а не повторять тот же набор целиком. Новая версия seed-файла распознаётся по изменённому хэшу.

`sft.example.jsonl` содержит шесть демонстрационных записей формата, включая примеры ограниченных tool calls. Не используй эти шесть примеров как полноценную обучающую выборку.

## Локальный HTTP API

Rust engine предоставляет локальный OpenAI-compatible API. Запусти приложение и введи:

```text
api 8000
```

Адрес:

`http://127.0.0.1:8000`

Поддерживаемые маршруты:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /admin/shutdown`

Пример PowerShell-запроса:

```powershell
$body = @{
    model = "Vertyshka_AI"
    messages = @(
        @{ role = "user"; content = "Привет! Представься." }
    )
    max_tokens = 128
    temperature = 0.6
} | ConvertTo-Json -Depth 10

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body
```

Завершить API-сервер:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/admin/shutdown" -Method Post
```

### Границы API и встроенных инструментов

- Сервер привязывается только к `127.0.0.1`, а не ко всем сетевым интерфейсам.
- Проверяется локальный Host; запросы с `Origin` отклоняются.
- Это базовая совместимость с Chat Completions, а не полная реализация OpenAI API.
- Streaming/SSE, embeddings, image input и произвольные пользовательские function schemas не заявлены как поддерживаемые.
- Запросы обрабатываются последовательно.
- Windows tool runner ограничен небольшой рабочей папкой `./workspace`.

Доступные встроенные инструменты: `get_system_info`, `list_workspace`, `read_workspace_file`, `write_workspace_file` и Windows-only `open_in_notepad`. Файловые операции ограничены рабочей папкой и короткими именами файлов; произвольный PowerShell/CMD, полный доступ к диску и универсальное управление системой через API не предоставляются.

Не открывай этот локальный API наружу через port forwarding или публичный reverse proxy: в текущей конфигурации нет полноценной API-key аутентификации.

## Консольные команды

Основные команды Rust engine:

| Команда | Назначение |
|---|---|
| `обучи [шагов]` | Raw next-token pretraining; по умолчанию до 50 000 шагов |
| `обучи <файл> [шагов]` | Обучение на указанном файле |
| `/переучи [шагов]` | Продолжить обучение; по умолчанию 200 шагов |
| `sft [jsonl] [шагов]` | Диалоговое assistant-only SFT |
| `/откат-sft` | Восстановить checkpoint до последнего SFT |
| `чат <текст>` | Генерация с role-template |
| `сгенерируй <текст>` | Raw completion без chat-template |
| `запомни <текст>` | Добавить материал в `memory.txt` |
| `не так <ответ>` | Сохранить исправление последнего запроса |
| `api [порт]` | Запустить локальный HTTP API; по умолчанию порт 8000 |
| `тест` | Запустить встроенные проверки |
| `тест русский` | Проверить короткие русские запросы |
| `/статистика` | Показать шаги и последнее значение loss |
| `/сохранить` | Сохранить checkpoint |
| `стоп` | Остановить обучение и сохранить состояние |
| `выход` | Сохранить состояние и завершить работу |

Обычный текст в окне приложения отправляется на генерацию.

## Checkpoint, совместимость и восстановление

Основные checkpoint-файлы:

| Файл | Архитектура |
|---|---|
| `brain_v6.bin` | POCKET 50M |
| `brain_v6_full.bin` | FULL 50M |
| `brain_v7_100m.bin` | FULL 100M |

Checkpoint хранит параметры модели и состояние обучения/optimizer. Не переименовывай файл одного профиля в имя другого: несовпадающий layout не становится совместимым от смены имени.

Правила безопасности:
- не удаляй старый checkpoint перед проверкой нового;
- сохраняй исходный FULL 50M перед переносом в 100M;
- храни родную пару MorphBPE-файлов вместе с checkpoint;
- после прерывания продолжай только с checkpoint выбранной архитектуры;
- не клади крупные веса, token caches и корпуса в Git.

В Colab Drive — постоянное хранилище для checkpoint между runtime-сессиями; `/content` используется как рабочий локальный диск текущей сессии. Если Drive не успел получить последний checkpoint до отключения runtime, последние шаги могут не восстановиться.

## Сборка и тесты

В проекте используется прямой `rustc` build, не Cargo workspace. Для Windows-компиляции запускать команды следует из PowerShell 7 в корне репозитория.

Unit tests собираются с `cfg(test)`, где `BLOCK` уменьшен до 64 токенов для экономии памяти.

```powershell
# POCKET
rustc -O --edition 2021 --cfg cuda --test gpt_v3_cuda.rs -o gpt_tests.exe
if ($LASTEXITCODE -ne 0) { throw "POCKET test build failed" }
.\gpt_tests.exe --nocapture
if ($LASTEXITCODE -ne 0) { throw "POCKET tests failed" }

# FULL 50M
rustc -O --edition 2021 --cfg cuda --cfg full --test gpt_v3_cuda.rs -o gpt_tests_full.exe
if ($LASTEXITCODE -ne 0) { throw "FULL test build failed" }
.\gpt_tests_full.exe --nocapture
if ($LASTEXITCODE -ne 0) { throw "FULL tests failed" }

# FULL 100M
rustc -O --edition 2021 --cfg cuda --cfg full --cfg model_100m --test gpt_v3_cuda.rs -o gpt_tests_100m.exe
if ($LASTEXITCODE -ne 0) { throw "100M test build failed" }
.\gpt_tests_100m.exe --nocapture
if ($LASTEXITCODE -ne 0) { throw "100M tests failed" }
```

Эти команды показывают, как запустить компонентные тесты, но не заменяют полноценный benchmark или проверку обучения на целевой NVIDIA GPU. Для проверки реального CUDA пути нужен runtime с доступными CUDA Runtime/cuBLAS и native kernels. Colab notebook дополнительно запускает CUDA self-test перед тренировкой.

CI workflows находятся в `.github/workflows/`. Успешная компиляция или unit tests сами по себе не доказывают качество модели или скорость обучения.

## Структура репозитория

| Путь | Назначение |
|---|---|
| `gpt_v3_cuda.rs` | Основной Rust engine: модель, обучение, генерация, SFT, API и checkpoint |
| `cuda_kernels.cu` | Native CUDA kernels |
| `build_cuda.ps1` | Сборка Rust/CUDA engine в Windows |
| `build_desktop.ps1` | Сборка GUI и встраивание engine |
| `Start_Vertyshka_AI.ps1` | Проверка окружения, выбор режима, сборка/запуск приложения |
| `GPT_Desktop.cs` | Windows GUI |
| `Vertyshka_AI_Colab.ipynb` | Обучение в Google Colab |
| `prepare_data.py` | Подготовка стартовых UTF-8 корпусов |
| `TRAINING_DATASETS.md` | Источники и рекомендации по обучающим данным |
| `datasets/` | Manifest источников и SFT seed |
| `sft.example.jsonl` | Пример формата диалогового датасета |
| `train.py` | Отдельная legacy PyTorch-модель |
| `tools/` | Вспомогательные инструменты проекта |
| `tests/` | Дополнительные тестовые материалы |
| `docs/` | Документация проекта |

## Ограничения и известные особенности

1. **Небольшой размер модели.** 50M/100M параметров значительно меньше современных крупных LLM. Не ожидай поведения или общего качества GPT-класса только от увеличения числа параметров.
2. **Данные важнее числа книг в плане.** Нужны разнообразные, проверенные и законно используемые тексты, дедупликация, удержанный validation/test и контроль загрязнения данных.
3. **SFT seed очень мал.** 22 диалога — проверка конвейера и начальные примеры, а не полноценное обучение агента.
4. **Тренировка гибридная.** Не все вычисления находятся на GPU; CPU↔GPU transfers и CPU optimizer остаются областями дальнейшей оптимизации.
5. **FP16 не равен FP16 storage.** Сейчас это быстрый матричный compute path на поддерживаемых GPU при FP32 master weights/optimizer state.
6. **GTX 1650 не имеет Tensor Cores.** На ней используется FP32 GEMM; Colab T4 — более подходящая платформа для Tensor Core экспериментов.
7. **Colab не гарантирует постоянную сессию.** Сохранение в Drive снижает риск потери обучения, но не предотвращает отключение runtime.
8. **Python и Rust модели независимы.** Их checkpoint и внутренние представления не взаимозаменяемы.
9. **Windows tool runner ограничен.** Он не является универсальным агентом с произвольным выполнением команд.
10. **Скорость не гарантируется.** Сравнивай конфигурации на одинаковых корпусах, батчах, длине контекста и checkpoint.

### Python/PyTorch legacy-модель

`train.py` запускает отдельную экспериментальную модель с другой архитектурой и checkpoint `brain50.pt` (DIM=512, 14 независимых блоков, контекст 256 согласно текущей документации проекта). Она не является backend Rust/CUDA-модели и не может загружать `brain_v6.bin`, `brain_v6_full.bin` или `brain_v7_100m.bin`.

`auto.py` относится к Python training workflow. Для основной Rust/CUDA-модели используй Colab notebook или Windows build scripts.

## Лицензии и происхождение данных

Не считай общедоступный URL автоматическим разрешением на скачивание, распространение или обучение на всём содержимом. Dataset-level license не всегда покрывает upstream документы, репозитории, переводы, комментарии, изображения и пользовательские данные.

Для каждого источника/произведения сохраняй:
- название, автора и точное издание/версию;
- исходный URL и дату получения;
- лицензию или конкретное правовое основание;
- обязательные атрибуции и NOTICE;
- идентификатор записи и SHA-256;
- сведения об исключении персональных данных и дубликатов.

Manifest использует политику `deny_until_verified`: неподтверждённый источник нельзя автоматически считать одобренным. Материалы с ограничениями NonCommercial/ShareAlike держи отдельно и не объединяй с общим набором без явного решения о лицензировании.

Перед публикацией изменений проверь `git status --short`, не добавляй checkpoint, секреты, личные данные и неаудированные корпуса.

---

## Ссылки проекта

- [GitHub repository](https://github.com/ZVertyshkaV/My-GPT-Rust)
- [Основная ветка main](https://github.com/ZVertyshkaV/My-GPT-Rust/tree/main)
- [Colab notebook](https://colab.research.google.com/github/ZVertyshkaV/My-GPT-Rust/blob/main/Vertyshka_AI_Colab.ipynb)
- [Руководство по датасетам](TRAINING_DATASETS.md)
- [Manifest источников данных](datasets/corpus_sources_manifest.ru.json)
- [Руководство по Colab](COLAB_RUST_SETUP.md)
- [Аудит GPU](GPU_AUDIT_RU.md)
- [Аудит производительности](PERFORMANCE_AUDIT_RU.md)
