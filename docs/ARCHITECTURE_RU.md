# Техническая архитектура Vertyshka_AI

Документ описывает фактическую реализацию ветки `main`, а не желаемую архитектуру. Основной источник истины — `gpt_v3_cuda.rs`; параметры дополнительно проверяются unit-тестом `parameter_count`.

## 1. Основной профиль: FULL 100M

| Параметр | FULL 100M |
|---|---:|
| Обучаемые параметры | **99 605 184** |
| Уникальные Transformer-слои | **13** |
| Повторных проходов по тем же слоям | **2** |
| Hidden size (D) | **768** |
| FFN size (F) | **2 048** |
| Vocabulary | **8 192** |
| Максимальный контекст / train block | **2 048 токенов** |
| Query heads | **8** |
| Key/Value heads | **4** |
| Head dimension | **96** |
| GQA sharing | **2 Q-head на 1 KV-head** |
| Локальное окно | **32 токена** |
| RoPE base | **10 000** |
| MTP auxiliary loss weight | **0.3** |

В репозитории также остаются два профиля 50M:

| Профиль | Параметры | D / F | Слои | Checkpoint |
|---|---:|---|---:|---|
| POCKET 50M | 49 163 136 | 768 / 1 856 | 6 | `brain_v6.bin` |
| FULL 50M | 50 342 784 | 768 / 1 856 | 6 | `brain_v6_full.bin` |
| FULL 100M | 99 605 184 | 768 / 2 048 | 13 | `brain_v7_100m.bin` |

FULL 100M собирается с `--cfg full --cfg model_100m`. Это отдельная конфигурация, не просто переименование 50M.

### Состав 99 605 184 параметров FULL 100M

| Часть | Расчёт | Параметры |
|---|---:|---:|
| Token embedding | 8 192 × 768 | 6 291 456 |
| 13 Transformer-слоёв | с учётом gated global слоёв и общей K=V матрицы последнего слоя | 86 431 680 |
| Final RMSNorm | 768 | 768 |
| LM output head | 768 × 8 192 | 6 291 456 |
| MTP projection | 768 × 768 | 589 824 |
| **Итого** | | **99 605 184** |

Embedding и основной output head — отдельные матрицы, веса не tied. MTP использует отдельную проекцию, но переиспользует основной output head.

## 2. Схема одного Transformer-слоя

Упрощённый путь данных:

```text
Token IDs
   │
   ▼
Token Embedding [8192 × 768]
   │
   ▼
13 уникальных слоёв × 2 прохода с общими весами
   │
   ├─ Attention RMSNorm
   ├─ Q / K / V projections
   ├─ QK-Norm для каждой головы
   ├─ RoPE для Q и K
   ├─ Causal GQA attention (local или global)
   ├─ Output projection
   ├─ Gated Attention на выбранных слоях
   ├─ Attention Residual + residual add
   ├─ FFN RMSNorm
   ├─ Clamped SwiGLU: gate × sigmoid(gate) × up
   └─ Down projection + residual add
   │
   ▼
Final RMSNorm
   │
   ▼
LM Head [768 × 8192]
   │
   ▼
Next-token logits
```

`LOOP=2` означает, что те же 13 наборов весов выполняются повторно. В вычислительном графе получается 26 layer executions, но **не 26 независимых слоёв и не удвоение числа параметров**.

### Attention и GQA

- Q имеет размерность 8 × 96 = 768.
- K и V имеют размерность 4 × 96 = 384.
- Каждая KV-head обслуживает две Query-head. Соответствие: `kv_head = q_head / 2`.
- Attention causal: позиция не видит будущие токены.
- Масштаб QK scores — `1 / sqrt(96)`.
- Q и K отдельно проходят RMSNorm по размерности головы 96, затем RoPE. Векторы scale QK-нормализации применяются к головам соответствующего типа.
- RoPE использует базу 10 000 и half-split layout: вращаются пары `(x[i], x[i + HD/2])`. Это стандартный RoPE, не p-RoPE.

### Порядок local/global слоёв

Для FULL 100M схема — два local-слоя, затем один global-слой:

| Индексы слоёв | Тип внимания | Gated Attention |
|---|---|---|
| 0, 1 | Local | Нет |
| 2 | Global | Да |
| 3, 4 | Local | Нет |
| 5 | Global | Да |
| 6, 7 | Local | Нет |
| 8 | Global | Да |
| 9, 10 | Local | Нет |
| 11 | Global | Да |
| 12 | Local | Нет |

Итого: 9 local-слоёв и 4 global-слоя на один проход. Последний слой с индексом 12 — **локальный**, не глобальный.

На последнем слое K и V используют одну общую проекцию: вычисленный K-вектор одновременно используется как V. Это экономит отдельную V-матрицу. Эта общая проекция **не** означает общий KV-cache между проходами Loop: у первого и второго прохода собственные cache entries.

### Gated Attention и Attention Residual

На global-слоях вычисляется дополнительный gate:

```text
gate = sigmoid(Wg × attention_input)
attention_output = Wo × attention_result
attn_state = gate × attention_output + 0.1 × previous_attn_state
x = x + attn_state
```

На local-слоях gate-проекция не используется; коэффициент предыдущего attention state в FULL равен 0.1. У POCKET эти FULL-специфичные механизмы отключены.

### FFN

После attention выполняются RMSNorm и SwiGLU:

```text
gate = W_gate × normalized_x
up   = W_up   × normalized_x
act  = clamp(gate, -10, 10) × sigmoid(clamp(gate, -10, 10))
       × clamp(up, -10, 10)
ffn  = W_down × act
x    = x + ffn
```

Для FULL 100M внутренний размер FFN — 2 048. Для 50M — 1 856. Линейные слои реализованы без отдельного bias-параметра в указанном layout.

## 3. KV-cache: точная схема

При autoregressive generation создаётся массив:

```text
cache: Vec<KvLayer>  // N_LAYER × LOOP = 13 × 2 = 26 entries
KvLayer {
    k: Vec<f32>,
    v: Vec<f32>
}
```

То есть **26 отдельных cache entries**: по одной на каждый слой в каждом проходе Loop. K и V хранятся как FP32.

### Что хранит каждый cache entry

- KV width = 4 heads × 96 = 384 float values на токен.
- Global entry сохраняет все позиции текущего контекста — до 2 048 токенов.
- Local entry хранит только последние 32 позиции.
- Для local attention при prefill сразу копируется только хвост длиной до 32 токенов.
- После каждого decode-token local cache обрезается до 32 позиций.
- Global cache не обрезается, пока не достигнут предел контекста.

Для FULL 100M это означает:

| Тип | Entries с учётом двух Loop-проходов | Позиции на entry |
|---|---:|---:|
| Local | 9 × 2 = 18 | до 32 |
| Global | 4 × 2 = 8 | до 2 048 |
| Всего | **26** | — |

### Приблизительный объём KV-cache

При полном контексте 2 048, FP32 и без учёта allocator overhead:

- Global: 8 × 2 048 × 384 × 2 (K и V) × 4 bytes = 48 MiB.
- Local: 18 × 32 × 384 × 2 × 4 bytes = 1.6875 MiB.
- Итого: **около 49.69 MiB** только под K/V.

Важная деталь реализации: эти cache vectors — обычные Rust `Vec<f32>`, то есть cache хранится в **системной RAM**, а не постоянно в VRAM. Decode attention читает сохранённые K/V и считает scores/softmax/weighted sum в CPU-коде. Поэтому наличие KV-cache снижает повторные вычисления, но само по себе не означает GPU-resident inference.

### Контекст при генерации

- Prompt prefill использует только последние 2 048 токенов входного prompt.
- Новые токены обрабатываются инкрементально через `forward_token`.
- Когда контекст достигает 2 048 токенов, код сдвигает окно: оставляет последние 2 048 токенов и строит KV-cache заново.
- Старые токены за пределами скользящего окна больше не влияют на последующие ответы.

KV-cache — это ускоритель текущей генерации, а не долговременная память диалогов.

## 4. Embedding, output head и MTP

- Token embedding — матрица 8 192 × 768.
- Final RMSNorm применяется перед выходной проекцией.
- Основной LM head — отдельная матрица 768 × 8 192; входные embedding и output head в текущем layout не tied.
- MTP использует дополнительную обучаемую проекцию 768 × 768, после которой переиспользуется тот же LM head.
- Основная задача предсказывает следующий токен (i+1).
- Вспомогательная MTP-задача на позиции (i) предсказывает токен (i+2); её loss имеет вес 0.3.
- В обычной генерации используется стандартный LM head. MTP — дополнительная обучающая цель, а не второй обязательный decode-поток.

## 5. MorphBPE v6

- Размер словаря — 8 192.
- 6 зарезервированных специальных ID.
- 256 базовых byte tokens.
- 7 930 BPE merges.
- Обычные pre-tokenized pieces ограничены 64 байтами; whitespace-only pieces — 8 байтами.
- Пара файлов: `tokens_v6.txt` и `vocab_v6.txt`.
- Словарь строится из русского и Rust-корпусов; для каждого исходного файла берётся до 8 MiB равномерно распределённых фрагментов.

ID 3 используется как завершающий токен генерации. Роли диалога в SFT текущий парсер записывает текстовыми заголовками вида `### user:`, `### assistant:`, `### system:`; это не отдельные специальные токены `<|user|>` или `<|assistant|>`.

## 6. Обучение

### Raw pretraining

Loader требует пять файлов в рабочей директории:

1. `rust_corpus.txt`
2. `rus_corpus.txt`
3. `agent_corpus.txt`
4. `math_corpus.txt`
5. `eng_corpus.txt`

Каждый файл кодируется тем же MorphBPE, получает отдельную validation-часть (если достаточно большой) и превращается в поток для next-token prediction. Маленькие seed-файлы повторяются до минимального размера окна. Дополнительно loader может прочитать `memory.txt`.

**Обнаруженное ограничение текущего sampler в `train()`:** порядок потоков — Rust (индекс 0), русский (1), агент (2), математика (3), английский (4). Но выбор источника в optimizer loop сейчас использует только индексы 0, 1 и 2. Поэтому math и English токены загружаются, но в текущем расписании не выбираются; optional `memory.txt` тоже не выбирается. По 64 слотам расписание фактически отдаёт 48 окон русскому, 15 Rust и 1 агенту. До исправления sampler нельзя считать, что pretraining уже учит модель математике и английскому.

### Параметры optimizer

| Параметр | Значение |
|---|---:|
| Micro-batch | 1 |
| Gradient accumulation | 4 |
| Tokens per optimizer step | 4 × 2 048 = 8 192 input positions |
| Base pretraining LR | 0.0003 |
| Warmup | 500 шагов |
| LR schedule | cosine decay, план 50 000 шагов |
| Optimizer | Adam |
| Betas | 0.9 / 0.999 |
| Epsilon | 1e-8 |
| Global gradient norm clip | 1.0 |
| Weight decay | 0.05 |
| Periodic checkpoint | каждые 25 шагов |

Это конфигурация кода, не обещание времени тренировки. Фактическая скорость определяется GPU, host RAM, передачами PCIe, сборкой CUDA и корпусом.

### SFT и поведение ассистента

SFT принимает JSONL с `messages[]` и ролями system, developer, user, assistant, tool. В loss включаются только токены содержимого сообщений assistant и завершающий ID 3; заголовки ролей, system/developer/user/tool сообщения остаются контекстом, но не являются целевым ответом.

Каждый пятый корректный диалог помещается в validation целиком. В коде SFT LR равен 0.00005, warmup — 50 шагов. Colab notebook сейчас использует небольшой seed из 22 диалогов и 25 SFT steps: это smoke/start seed, а не масштабный instruction corpus.

`agent_corpus.txt` — обычный текст для raw pretraining. Он не эквивалентен размеченным примерам tool use и не гарантирует, что модель правильно научится вызывать инструменты.

## 7. CUDA и CPU: где что выполняется

Это гибридный Rust/CUDA движок, а не полностью GPU-resident trainer:

- CUDA/cuBLAS ускоряют крупные матричные умножения и часть native kernels.
- Основные параметры, градиенты и состояния Adam хранятся в FP32.
- Adam и weight decay выполняются на CPU.
- Часть промежуточных тензоров и градиентов проходит через host RAM.
- Есть H2D/D2H transfers и stream synchronization.
- В decode KV-cache размещён в системной RAM.
- На GPU с Tensor Cores cuBLAS может применить быстрый FP16 compute path с FP32 accumulation; это не означает FP16 storage.
- GTX 1650 не имеет Tensor Cores и использует FP32 SGEMM.

Strict CUDA mode означает, что ошибка критического CUDA-пути должна остановить optimizer step, а не молча сохранить испорченные веса. Это не означает, что каждая операция программы исполняется на GPU.

## 8. Локальный tool runner

Rust engine имеет локальный parser формата `<tool_call>{...}</tool_call>` и allowlist инструментов:

- `get_system_info`
- `list_workspace`
- `search_workspace`
- `read_workspace_file`
- `write_workspace_file`
- Windows-only `open_in_notepad`

Цикл ограничен тремя последовательными вызовами. Доступ ограничен `./workspace`; произвольный PowerShell/CMD и полный доступ к файловой системе не предоставляются. Способность модели корректно формировать tool calls зависит от SFT-данных и проверки, а не только от наличия parser/runner в коде.

## 9. Что архитектура не гарантирует

- 2 048 токенов контекста не равны долговременной памяти.
- Наличие математического корпуса не означает математическую точность.
- Наличие agent corpus и tool runner не означает надёжный агент.
- 99.6M параметров не гарантируют качество уровня больших LLM.
- KV-cache не гарантирует быстрый inference на GTX 1650.
- Сборка и unit tests не заменяют benchmark генерации и оценки на независимых данных.

Перед большим запуском исправь sampling всех пяти корпусов, проверь CUDA self-test и замерь скорость на конкретном GPU.
