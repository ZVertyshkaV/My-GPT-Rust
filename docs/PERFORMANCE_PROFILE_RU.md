# Профилирование и оптимизация обучения Vertyshka_AI

## Что проверено по исходному коду

Основной граф не является ни полностью CPU, ни полностью GPU.

- Крупные forward GEMM проходят через cuBLAS. Матрицы модели остаются в VRAM; входные активации подаются с host, результаты необходимых операций возвращаются на host.
- Линейный backward использует пары cuBLAS GEMM. `dY` и `X` передаются на устройство; `dW` накапливается в постоянном GPU gradient buffer, а `dX` скачивается для оставшегося host-backward.
- Embedding lookup выполняется CUDA-ядром: H2D передаёт token IDs, D2H возвращает только выбранные embedding-векторы. Embedding backward scatter-add накапливает градиенты напрямую в device optimizer buffer.
- FFN и attention имеют CUDA-пути с пакетированием операций, но вокруг них остаются CPU-подготовка, разбиение/сборка QKV и residual.
- Некоторые GPU-вызовы намеренно отказываются от маленьких GEMM, и `linear()` / `linear_back()` продолжают на CPU. Это не означает, что вся итерация перешла на CPU.
- До GPU Adam: global gradient norm, clipping, Adam, weight decay и gradient accumulation выполнялись в host RAM.
- GPU Adam использует FP64 reduction для global norm, clipping и fused Adam+decay на устройстве. Параметры и моменты остаются в VRAM между шагами; CPU получает только RMSNorm scale-векторы. Полный набор весов и moments выгружается только для checkpoint/best-checkpoint.
- LM head, masked cross-entropy и его backward объединены в device-side pipeline на одном CUDA stream. Logits и dLogits не копируются в host RAM; на host возвращается только dX и scalar loss. Применяется как к основному head, так и к MTP.
- Моменты Adam остаются в VRAM между шагами и скачиваются только при создании checkpoint или best-checkpoint. При resume они инициализируются из checkpoint. Если свободной VRAM недостаточно, строгий CUDA-режим завершает шаг с понятной ошибкой вместо скрытого CPU fallback.
- Градиенты крупных линейных матриц dW накапливаются в постоянном GPU buffer на протяжении четырёх microbatch. На CPU остаются только небольшие RMSNorm gradients; embedding-gradient scatter-add сразу накапливается в GPU buffer через atomicAdd. Плотный 100M host-gradient не очищается и не суммируется целиком в GPU accumulation mode.

## Почему CPU заметно загружен

При FP32 FULL 100M только три основных массива `p + m + v` занимают около 1.19 GB (десятичные единицы) в host RAM. Сюда не входят градиенты, рабочие активации, токенизированные корпуса, кэши, ОС и память графического драйвера.

Для GTX 1650 с 4 GB важно не путать «CUDA включена» с «весь шаг выполняется на GPU». Устройство выполняет крупные матричные операции, embedding lookup, накопление основных dW и Adam. CPU всё ещё подготавливает batch, выполняет часть backward/residual и считает embedding/RMSNorm gradients. Частые H2D/D2H и синхронизации остаются значимым ограничением до перевода всего activation graph на device pointers.

Tensor Cores для GTX 1650 отключены намеренно: этот GPU не имеет Tensor Cores. Профиль должен использовать FP32 SGEMM. Не следует включать FP16/TF32 режим вслепую.

## Воспроизводимый локальный профиль

Запускайте из корня репозитория после установки Rust stable, CUDA Toolkit с nvcc/cuBLAS и драйвера NVIDIA.

Windows PowerShell:

```powershell
py -3 .\tools\benchmark_cuda.py --repo-root . --profile full100 --steps 30
```

Linux / Colab:

```bash
python3 tools/benchmark_cuda.py --repo-root . --profile full100 --steps 30
```

Допустимые профили: `pocket`, `full50`, `full100`; шагов от 1 до 50. Результаты записываются в `benchmark-results/`: JSON-отчёт, лог CUDA self-test и тренировочный лог.

Benchmark копирует исходник, пять корпусов и существующий BPE в отдельный временный каталог. Новый checkpoint создаётся только там. Рабочие корпуса, словарь и checkpoint пользователя не перезаписываются.

По умолчанию запуск обучения блокируется, если CUDA self-test не прошёл. Известная старая ошибка RoPE не считается исправленной. Для диагностического профиля, когда требуется получить замеры несмотря на известный self-test failure, предусмотрен явный флаг:

```powershell
py -3 .\tools\benchmark_cuda.py --repo-root . --profile full100 --steps 30 --skip-cuda-self-test
```

В отчёте такая проверка будет обозначена как `skipped_by_user`, а не как успешная. Не используйте этот режим для подтверждения корректности CUDA.

Память процесса и VRAM собираются выборкой примерно раз в секунду. Это измерение пиковых наблюдавшихся значений, не точная аппаратная трассировка: короткий пик между выборками может быть пропущен. Для более точного профиля используйте Nsight Systems/Compute на целевой машине.

## Качество данных

### Веса sampler

Базовые веса при корпусах не меньше 1 MiB дают цикл на 64 окна:
- Rust: 20
- русский: 20
- agent: 8
- math: 8
- English: 8

Корпус меньше 1 MiB получает вес 1 вместо базового. Поэтому текущие небольшие Agent/Math/English seed-корпуса (8–15 KiB) дают эффективные веса 20/20/1/1/1: цикл без памяти содержит 43 окна, а при подключённом непустом `memory.txt` с весом 1 — 44 окна. После расширения доменного корпуса выше 1 MiB его базовый вес автоматически возвращается к 8. Точное расписание можно прочитать в стартовом логе `Sampler domains/weights`.

Позиция цикла выводится из global optimizer step и числа окон на шаг. Непустой `memory.txt` повторяется до минимального окна и получает вес 1 даже если короче контекста. SFT использует свой прежний путь выбора данных и assistant-only mask.

### Validation

Каждый raw-домен получает отдельный holdout. Если 2% корпуса меньше одного контекстного окна, размер validation увеличивается до одного окна, при условии что в train остаётся ещё одно полное окно. Если корпус не может обеспечить оба окна, validation для него явно отключается с записью требуемого минимального размера. Это особенно важно для крошечных seed-корпусов: их существование не означает достаточного качества или разнообразия.

### Проверка MorphBPE без смены словаря

```powershell
.\gpt_cuda.exe --tokenizer-report
```

Команда печатает по пяти доменам bytes/token, долю токенов-слияний и число реально используемых merge IDs. Она не пересобирает BPE, не меняет tokens/vocab и не меняет fingerprint чекпоинта.

Текущий BPE v6 по-прежнему обучается по русскому и Rust корпусам. Отчёт показывает, насколько хорошо получившийся словарь обслуживает English и Math; он не доказывает, что нужен новый tokenizer. Смена словаря требует отдельного решения, потому что fingerprints делают старые checkpoint несовместимыми.

## Проверка, дедупликация и лицензии

Аудит UTF-8/дубликатов пяти корпусов:

```powershell
py -3 .\tools\audit_corpora.py --root . --report .\benchmark-results\corpus-audit.json
```

Необязательная дедупликация записывает копии в отдельный каталог и не изменяет исходные файлы:

```powershell
py -3 .\tools\audit_corpora.py --root . --deduplicate-to .\corpora-deduplicated
```

Для проверки атрибуции подготовьте JSON-манифест с полями `source_url`, `spdx` и `license_file` для каждого источника:

```powershell
py -3 .\tools\audit_corpora.py --root . --license-manifest .\corpus-sources.json
```

Манифест-проверка подтверждает наличие метаданных и файлов лицензий; она не является юридическим заключением и не может доказать происхождение каждой строки. Новые внешние корпуса не добавлены, пока не подтверждены реальные источники и их условия.

## Объединение веток

Основной и безопасный сценарий — продолжить обучение последовательно с одного checkpoint и global step. Усреднение checkpoint двух веток не равно последовательному resume.

Утилита `tools/average_checkpoints.py`:
- проверяет совпадение VERSION, TOTAL и tokenizer fingerprint;
- требует checkpoint общего предка и явное подтверждение оператора;
- по умолчанию усредняет только `p`, сбрасывает Adam moments `m/v` и global step в 0;
- требует фактический validation loss для записываемого заголовка;
- не перезаписывает входные файлы.

Checkpoint текущего формата не содержит hash/parent ID. Поэтому факт общего предка нельзя доказать по одним checkpoint-файлам; оператор должен проверить историю веток. Усреднённые веса надо оценить на одном и том же held-out validation до использования.

## Что пока не заявляется как оптимизированное

- GPU Adam перенесён в CUDA backend, но реальный прирост скорости пока не подтверждён на GTX 1650/T4. Для 100M FULL два FP32 moment arrays требуют около 0.8 GB VRAM; вместе с градиентным буфером и текущими CUDA-буферами важна проверка свободной памяти.
- После Adam на host синхронизируются только RMSNorm scale-векторы; embedding и крупные матрицы остаются актуальными в VRAM. Backward, residual и accumulation также ещё частично используют host RAM. Это промежуточный этап, а не полная GPU-resident модель.
- Не удалены все stream synchronizations и host-device transfers. Следующий этап — перенос normalization/residual, QKV split/merge и backward accumulation на постоянные device pointers.
- Fused multi-op kernels и mixed precision не включались в основную архитектуру без численного сравнения.
- Эксперименты window 32/128/256, Loop on/off и tied embeddings не переносились в production. Их следует проверять только на отдельной уменьшенной модели, по одному фактору, с фиксированными seeds и validation.
- CUDA self-test, старое расхождение RoPE, численная эквивалентность KV-cache и benchmark на GTX 1650 считаются проверенными только после фактического запуска на соответствующем железе.


## Строгий режим CUDA training

Во время активного GPU gradient-accumulation любой fallback критических training kernels (linear forward/backward, RMSNorm, RoPE, attention, cross entropy или SwiGLU) помечает optimizer step как неуспешный. Этот шаг отменяется до Adam update вместо скрытого CPU-расчёта. CPU-only build и generation/evaluation вне training сохраняют reference fallback.
