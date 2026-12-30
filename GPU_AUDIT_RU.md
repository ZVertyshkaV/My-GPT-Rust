# Vertyshka_AI — GPU/CPU audit (linux branch)

Дата аудита: 2026-12-30  
Ветка: `linux`  
Файлы, проверенные в исходниках: `gpt_v3_cuda.rs`, `cuda_kernels.cu`  
Цель: перевести обучение на GPU-resident pipeline без изменения архитектуры, численной семантики, tokenizer и checkpoint format.

## Краткий вывод

Текущая реализация **не является GPU-resident trainer**. Это гибридная система:

- Параметры модели копируются в постоянный CUDA-буфер `weights`, но после каждого optimizer step CPU Adam меняет host-веса, затем кэш инвалидируется и весь массив весов снова загружается в VRAM при следующем forward.
- Основной cuBLAS GEMM использует постоянную копию весов, но для каждого вызова копирует вход `A` H2D, а результат `C` D2H и синхронизирует stream.
- Native CUDA операции RMSNorm, RoPE, SwiGLU, local attention и часть backward вызываются через host API, которое делает H2D/D2H и `finish()` (синхронизацию).
- Есть специальные device-pointer pipelines для global attention и fused FFN; они сохраняют часть промежуточных значений в VRAM, но выгружают host-кэши, необходимые текущему CPU backward.
- Embedding lookup, QKV packing/unpacking, residual, значительная часть backward, накопление градиентов, gradient validation/clipping, Adam и weight decay работают с CPU `Vec<f32>`.
- Веса и буферы GPU не охватывают все активации/градиенты модели.

Следовательно, 763 MiB VRAM и 10% GPU-util из одного снимка не доказывают неисправность CUDA. Они согласуются с текущей архитектурой, в которой на GPU выделены несколько крупных scratch-буферов и копия весов, а между GPU kernels есть частые round-trip и синхронизации.

## Фактическая карта по коду

| Узел | Где сейчас | Доказательство / поведение |
|---|---|---|
| Host master weights `p` | CPU RAM | Модель и optimizer state хранятся в host vectors. |
| GPU weights cache | VRAM | `Gpu.weights`; `sync_weights()` копирует весь `p` H2D и синхронизирует stream. |
| cuBLAS GEMM | GPU | `gpu::mm()` / `launch_gemm()`; весовой срез может браться из persistent VRAM cache. |
| GEMM input activation | CPU → VRAM | Каждый `mm()` загружает `a` H2D. |
| GEMM output | VRAM → CPU | Каждый `mm()` скачивает `c` D2H и synchronizes. |
| Global attention forward | Смешанный, GPU pipeline | Q/K H2D; QK, causal softmax, PV на GPU; probabilities/result D2H. |
| Global attention backward | Смешанный, GPU pipeline | Q/K/V/probabilities/dout загружаются; dQ/dK/dV выгружаются. |
| Local attention forward/backward | GPU kernel с host staging | `cuda_kernels.cu` явно делает H2D входов и D2H результатов, затем `finish()`. |
| Fused FFN forward | GPU pipeline с host staging | RMSNorm/GEMM/SwiGLU/GEMM в device pipeline; cache для backward скачивается в host vectors. |
| RMSNorm / QK-Norm | GPU kernel, host round-trip | `vk_rmsnorm` делает H2D входа/гаммы, D2H hat/rstd/y. |
| RoPE | GPU kernel, host round-trip | `vk_rope` H2D x/table и D2H x. |
| SwiGLU | GPU kernel, host round-trip | `vk_swiglu_forward/backward` копируют входы и результаты. |
| Cross entropy | GPU kernel, host round-trip | logits/mask/targets H2D, dlogits/loss D2H. |
| Embedding lookup | CPU | Цикл в `forward()` копирует строки embedding из `p` в `w.x`. |
| QKV split/packing | CPU | Цикл после fused QKV GEMM копирует Q/K/V по строкам. |
| Residual / gated attention | CPU | `sigmoid`, attention residual и `axpy` на host slices. |
| Backward residual / norms / projections | В основном CPU orchestration и host vectors | GPU linear/attention subroutines возвращают результаты в host buffers; прочие операции идут на CPU. |
| Gradient accumulation | CPU RAM | `optimizer_axpy(..., &w.grad, &mut total)`. |
| Adam + weight decay | CPU RAM | `adam(&mut self.p, &total, &mut self.m, &mut self.v, ...)` и `decay(&mut self.p, ...)`. |
| Checkpoint I/O | CPU RAM / disk / Drive | Сериализация host vectors `p,m,v`. |

### Важные точные детали

1. `sync_weights()` не загружает веса на каждом GEMM. Она копирует модель, если host pointer/length изменились или cache invalidated. Но после CPU Adam вызывается `gpu::invalidate_weights()`, поэтому на следующем forward веса копируются снова.
2. `gpu::mm()` использует persistent VRAM weights, если B — срез `p`, но всё равно каждый вызов копирует A H2D, скачивает C D2H и вызывает stream synchronize.
3. `linear_back()` копирует dY и X H2D, выполняет два GEMM, скачивает dW и dX, затем synchronizes. После этого CPU добавляет dW/dX в host gradient buffers.
4. `cuda_kernels.cu` local attention, RMSNorm, RoPE, SwiGLU и cross entropy API используют host staging helpers `h2d`/`d2h` и `finish()`. Это GPU computation, но не device-resident dataflow.
5. Fused FFN и global attention уже являются полезными частичными device pipelines. Их нужно расширять, а не переписывать заново.
6. В CUDA build есть CPU fallback branches: например, `linear()` выполняет CPU dot loops, если `gpu::mm()` возвращает false; attention также имеет CPU reference path. Условия малых размеров/ошибок могут выбрать fallback. Нужно добавить явный счётчик fallback по каждой операции и сделать строгий режим действительно fail-fast для обязательных GPU путей.

## Почему занято примерно 763 MiB VRAM

При `BLOCK=2048`, `VOCAB=8192`:

- `MAX = BLOCK * VOCAB = 16,777,216` FP32 = 64 MiB.
- GPU scratch A/B/C = 3 × 64 = 192 MiB.
- `MAX_ATTN = (N_HEAD/N_KV) * BLOCK * BLOCK = 8,388,608` FP32 = 32 MiB на буфер.
- `attn_probs + attn_scores` = 64 MiB.
- `weights` = `TOTAL * 4` байт (примерно 192 MiB для 50,342,784 параметров; точное значение определяется `TOTAL` в текущем compile configuration).
- `norm_rstd` пренебрежимо мал.

Известные большие CUDA allocations суммарно дают около **448 MiB** при 50.34M параметров, ещё до CUDA context, cuBLAS и внутренних runtime/kernel allocations. Поэтому снимок около 763 MiB выглядит правдоподобно. Это не означает, что все веса, градиенты и состояния Adam находятся на GPU: фактически gradient и Adam vectors остаются в RAM.


## Отдельная архитектура FULL 100M

В текущем Rust-коде 100M включается только совместно с FULL через `--cfg full --cfg model_100m`. Её точная конфигурация: **99 605 184** параметра, 13 уникальных слоёв, `D=768`, `F=2048`, GQA 8/4, `HD=96`, `KV=384`, контекст 2048 и два общих loop-прохода. Checkpoint `brain_v7_100m.bin` имеет отдельную версию и не заменяет 50M `brain_v6_full.bin`.

Известные крупные VRAM allocations при `BLOCK=2048`:
- scratch A/B/C: около 192 MiB (три буфера по 64 MiB);
- attention probabilities/scores: около 64 MiB;
- FP32 weights cache: около 380 MiB для 99,605,184 параметров (против примерно 192 MiB у 50M);
- итого известных крупных allocations — примерно **636 MiB**, без CUDA context, cuBLAS, runtime и временных буферов.

Это оценка по размеру массивов, а не фактический peak VRAM. При D=768 неизменный scratch `BLOCK × VOCAB` не растёт, но 13 слоёв увеличивают объём CPU-side activations/work buffers и число вычислительных проходов. На T4 надо измерить peak VRAM и время шага; на GTX 1650 100M не является рекомендованным профилем. Реального 100M T4 benchmark пока нет.

## Приоритетный план реализации

### P0 — измеримость и запрет незаметного fallback

До большой миграции добавить в Rust телеметрию:

- счётчики bytes H2D и D2H;
- число и длительность stream synchronizations;
- количество вызовов каждого GPU op;
- число CPU fallback для GEMM, attention, norm, RoPE, SwiGLU, CE;
- число повторных weight uploads и размер;
- измерение CPU wall time отдельно от GPU event time (host enqueue time нельзя выдавать за kernel time).

Выводить агрегат за optimizer step и итоговый профиль каждые N шагов. Не считать CPU wall time вокруг asynchronous launch истинным GPU kernel duration без CUDA events.

Строгий CUDA режим должен завершать шаг ошибкой, если обязательный CUDA op недоступен/вернул false. Не менять текущие CPU reference tests: они нужны для проверки точности.

### P1 — единый persistent device workspace

Создать GPU workspace, принадлежащий тренеру, с постоянными буферами:

- token IDs / targets / masks;
- hidden states и residuals;
- Q/K/V, attention output/probabilities;
- norm intermediates;
- FFN gate/up/activation;
- logits и loss scratch;
- backward activations и gradients;
- parameter gradients;
- optimizer m/v.

Память выделять один раз при старте и переиспользовать. Размеры вычислять checked arithmetic; не выделять новые CUDA буферы на каждом шаге. Для T4 15 GiB оставить безопасный резерв VRAM и учитывать peak allocations.

### P2 — device-resident forward

Перевести интерфейсы с host slices `&[f32]` на device-buffer handles/offsets для последовательности:

1. token IDs → embedding gather kernel;
2. RMSNorm/QK-Norm;
3. QKV projection и split;
4. RoPE;
5. local/global attention;
6. output projection, gate и residual;
7. FFN fused path;
8. final norm, LM head, MTP.

Host должен отправлять только token IDs/masks, не каждый activation. Не выгружать hidden state между слоями.

### P3 — device-resident backward и loss

Перевести на GPU:

- CE loss и dlogits;
- norm backward;
- RoPE backward;
- attention backward;
- linear dW/dX;
- SwiGLU backward;
- residual/gating backward;
- gradient accumulation.

Хранить `w.grad` и общий accumulator в VRAM. Учитывать GQA shared KV gradient reduction. Сохранять текущую математическую семантику и порядок масштабирования accumulation.

### P4 — AdamW на GPU

Перенести `m`, `v`, gradient clipping/norm и Adam/decay update в CUDA. Сохранить ровно текущие beta1/beta2/epsilon, bias correction, LR schedule, weight decay и clipping. Master weights остаются FP32. После update GPU weights cache не инвалидировать/перезаливать: оптимизатор обновляет тот же device weights buffer.

### P5 — data path

Первый этап — оставить большие текстовые корпуса в RAM/Drive, а токенизированные окна передавать на GPU пачкой. После P0 измерить H2D bytes/time. Если подготовка окон/копирование заметно тормозят, загрузить token arrays в VRAM (у двух текущих корпусов u16/u32 представление должно занимать сравнительно немного) и сделать GPU sampler. Не держать сырой текст в VRAM.

## Критические риски / инварианты

- Не менять модельные размеры, число слоёв/LOOP, GQA, WINDOW, tokenizer, checkpoint header/fingerprint, LR schedule или dataset mixing в рамках GPU migration.
- Не менять порядок суммирования gradients без численной проверки: возможны небольшие FP32 расхождения.
- Сохранить CPU reference implementation и сравнение GPU vs CPU для каждого kernel.
- Проверить forward outputs, loss, dW/dX, dQ/dK/dV, optimizer update и checkpoint round-trip.
- На каждой фазе выполнить CUDA self-test, finite checks, validation loss comparison и короткий контрольный прогон.
- Не удалять и не перезаписывать существующие checkpoint/backups; сначала создавать новый build и тестовый checkpoint с отдельным именем.
- Не пытаться искусственно занять всю VRAM. Цель — меньше host-device transfers и более высокая полезная GPU utilization, а не максимальная цифра memory usage.

## Definition of done

GPU-resident trainer считается готовым, когда:

1. Веса, активации, градиенты, Adam states и scratch buffers живут в VRAM на протяжении optimizer step.
2. Внутри слоя нет D2H/H2D activation round-trip; выгрузки разрешены только для logging/validation/checkpoint и необходимой host orchestration.
3. CPU fallback counter равен нулю для всех обязательных training ops в strict CUDA mode.
4. H2D/D2H bytes per step измеряются и ограничены в основном входными token IDs/masks.
5. CUDA events показывают kernel timings, а не время ожидания/host enqueue.
6. CPU reference tests и CUDA self-tests проходят; validation loss не ухудшается сверх заранее установленного допуска.
7. Есть benchmark до/после на одной и той же T4, том же checkpoint, одинаковых токенах и настройках.

## Source map (linux branch)

- GPU workspace / allocations: `gpt_v3_cuda.rs#L718-L759`, `#L880-L1015`
- strict CUDA and fallback flag: `gpt_v3_cuda.rs#L748-L760`, `#L925-L955`
- weight cache upload/invalidation: `gpt_v3_cuda.rs#L1205-L1258`
- GEMM H2D/D2H/sync: `gpt_v3_cuda.rs#L1263-L1368`
- linear backward staging: `gpt_v3_cuda.rs#L1391-L1460`
- global attention pipelines: `gpt_v3_cuda.rs#L1462-L1600`
- fused FFN pipeline: `gpt_v3_cuda.rs#L1605-L1705`
- host Work buffers: `gpt_v3_cuda.rs#L2046-L2105`
- CPU embedding/QKV/residual/FFN orchestration: `gpt_v3_cuda.rs#L2280-L2390`
- optimizer accumulation and CPU Adam/decay call: `gpt_v3_cuda.rs#L3020-L3090`
- CUDA host staging for RMSNorm/RoPE/CE/SwiGLU/local attention: `cuda_kernels.cu#L424-L562`
- device-pointer attention/FFN kernels: `cuda_kernels.cu#L564-L640`

