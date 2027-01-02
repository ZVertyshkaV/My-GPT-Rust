# CUDA: устранение лишних передач CPU ↔ GPU для T4 и GTX 1650

Дата аудита: 2027-01-02  
Проверенная ветка: `main`  
Проверенные файлы: `gpt_v3_cuda.rs`, `cuda_kernels.cu`, `Vertyshka_AI_Colab.ipynb`.

## 1. Главный вывод

Проблема не в том, что AdamW каждый шаг переносит все веса с CPU на GPU. Эта часть уже сделана правильно:

- веса модели остаются в постоянном CUDA-буфере;
- матричные `dW` накапливаются прямо в device gradient buffer;
- AdamW, global-norm clipping и decoupled weight decay выполняются на GPU;
- моменты Adam `m/v` остаются в VRAM после первоначальной загрузки;
- весь массив весов и моменты возвращаются на CPU при сохранении checkpoint, а не после каждого GEMM.

Основная проблема находится в **активациях**. Forward/backward пока разделены между CPU и GPU: Rust хранит активации в обычных host `Vec<f32>`, GPU выполняет отдельную операцию, затем результат скачивается на CPU и следующая операция снова загружает данные на GPU. На многих таких границах вызывается `cudaStreamSynchronize`.

Из-за этого GPU используется как ускоритель отдельных блоков, а не как место выполнения всего Transformer. Именно это нужно менять. Переносить optimizer обратно на CPU или просто добавлять ещё CUDA-ядер недостаточно.

## 2. Что подтверждено в исходниках

| Участок | Текущее поведение | Что уходит через PCIe |
|---|---|---|
| `gpu::mm()` | Весовая матрица берётся из кэшированных device weights, но вход `A` загружается, результат `C` скачивается; затем stream sync | Активация H2D и выход GEMM D2H на каждом вызове |
| `gpu::linear_back()` | `X` и `dY` загружаются; `dW` накапливается в GPU Adam buffer; `dX` скачивается; stream sync | Две входные активации H2D и градиент входа D2H на каждом вызове |
| `gpu::ffn_forward()` | RMSNorm, gate/up GEMM, SwiGLU и down GEMM идут на GPU, но необходимые для backward кэши копируются на CPU | Один вход H2D и шесть тензоров/кэшей D2H на каждый слой и проход |
| `gpu::rmsnorm()` | Rust вызывает legacy `vk_rmsnorm`, а не `vk_rmsnorm_device` | `X/gamma` H2D; `hat/rstd/Y` D2H; sync |
| `gpu::rmsnorm_back()` | Используется legacy host-pointer wrapper | `gamma/grad/hat/rstd/dY/dX` H2D; `dX/grad` D2H; sync |
| `gpu::rope()` | Legacy `vk_rope` | Q или K и таблица RoPE H2D; результат D2H; sync |
| `gpu::swiglu_backward()` | Legacy host-pointer wrapper | `dAct/gate/up` H2D; `dGate/dUp` D2H; sync |
| Local attention | Legacy `vk_local_attention_forward/backward` | Q/K/V/attention/dO H2D; attention outputs или dQ/dK/dV D2H; sync |
| Global attention | GEMM/softmax уже объединены в device pipeline, но входы всё ещё host-side | Q/K/V и backward inputs H2D; probabilities/result или dQ/dK/dV D2H |
| Embedding | Lookup скачивает embeddings обратно на CPU; backward повторно загружает token IDs и dX | Небольшие ID, но большой activation `dX`; backward синхронизирует stream на каждом microbatch |

В `cuda_kernels.cu` уже имеются device-pointer функции для causal softmax, attention softmax backward, RMSNorm forward, split gate/up, SwiGLU forward и cross entropy. Но аналогичные device-pointer пути ещё отсутствуют для ряда операций, которые вызываются из Rust через старые host wrappers: RMSNorm backward, RoPE, SwiGLU backward, local attention и другие pointwise/reshape операции.

## 3. Сколько сейчас гоняется данных: расчёт из текущего кода

Расчёт для FULL 100M без изменения конфигурации:

- `N_LAYER=13`, `LOOP=2` → 26 layer-pass на один forward/backward;
- `BLOCK=2048`, `D=768`, `F=2048`;
- `BATCH=1`, `ACCUM_STEPS=4` → 4 microbatch на один optimizer step;
- FP32 activations, 1 MiB = 1,048,576 bytes.

Размеры одной активации:
- `BLOCK × D` = 6 MiB;
- `BLOCK × F` = 16 MiB.

### 3.1. Только FFN forward

`ffn_forward()` вызывается 13 × 2 × 4 = **104 раза на optimizer step**.

На один вызов:
- H2D: вход `X` — 6 MiB;
- D2H: `gate`, `up`, `act` — 3 × 16 MiB; `hat`, `norm_out`, `output` — 3 × 6 MiB; `rstd` — ещё 8 KiB.

Итого только FFN forward: **0.609 GiB H2D + 6.704 GiB D2H на optimizer step**.

### 3.2. Только linear backward

На каждый layer-pass приходится четыре основных `linear_back()`: down, gate/up, attention output projection и QKV projection. На gated layers добавляется ещё projection gate. Последний слой использует объединённую K=V матрицу, поэтому его QKV-выход немного меньше.

Для текущих 13 слоёв, двух проходов и четырёх accumulation microbatch это даёт:
- 96 обычных layer-pass: примерно 90 MiB H2D каждый;
- 8 объединённых QKV layer-pass: примерно 87 MiB H2D каждый;
- 32 дополнительных gated projection: примерно 12 MiB H2D каждый;
- скачивание `dX`: около 3.641 GiB D2H за optimizer step.

Итого только linear backward: **9.492 GiB H2D + 3.641 GiB D2H на optimizer step**. `dW` в этом режиме не скачивается: он сразу накапливается в VRAM.

### 3.3. Нижняя граница только по этим двум участкам

| Участок | H2D за optimizer step | D2H за optimizer step |
|---|---:|---:|
| FFN forward | 0.609 GiB | 6.704 GiB |
| Linear backward | 9.492 GiB | 3.641 GiB |
| **Итого** | **10.101 GiB** | **10.345 GiB** |

Это уже около **20.45 GiB обмена CPU ↔ GPU на один optimizer step**, и это ещё не полный итог. Здесь не учтены все остальные линейные forward, RMSNorm forward/backward, RoPE, local/global attention, cross entropy, embedding и сохранение checkpoint. Расчёт следует использовать как проверяемую исходную точку, а не как замену Nsight-профилю.

Главное следствие: прежняя оценка около 24 MiB для embedding backward была верной только для этого одного участка и не отражала общий трафик обучения.

## 4. Целевая архитектура: один device-resident training step

### 4.1. Данные, которые остаются на CPU

На CPU оставить только то, что действительно является host-side работой:
- чтение и очистка корпусов;
- выбор корпуса и окна по global step;
- подготовка небольшого массива token IDs, targets и mask;
- управление обучением, логами, checkpoint и GUI.

Не передавать на GPU весь текстовый корпус. На GPU отправлять только текущий microbatch: token IDs, targets и маску. Это маленькие массивы по сравнению с активациями Transformer.

### 4.2. Данные, которые остаются в VRAM

После первой загрузки держать на GPU:
- веса модели;
- Adam `m/v` и gradient accumulation buffer;
- embeddings и все промежуточные forward activations, которые нужны backward;
- Q/K/V, attention probabilities либо минимальные данные для их recompute;
- FFN gate/up/act, RMSNorm statistics и residual activations;
- градиенты и промежуточные backward buffers.

В Rust вместо обычных `&[f32]` для внутренних вычислений ввести GPU-side handle/view с указателем, длиной и смещением. Не копировать этот массив в host `Vec` только для того, чтобы следующая функция снова загрузила его на GPU.

### 4.3. Полный forward на одном compute stream

Перевести в device-pointer путь и связать одним потоком:
1. Embedding lookup: token IDs H2D → embedding output остаётся на GPU.
2. RMSNorm и QKV GEMM.
3. Split Q/K/V, QK-Norm и RoPE.
4. Local/global GQA attention, softmax и output projection.
5. Gated attention и residual add.
6. FFN RMSNorm → gate/up GEMM → SwiGLU → down GEMM.
7. FFN residual add и переход к следующему loop pass.
8. Final RMSNorm, MTP и LM head.

Не скачивать промежуточные Q/K/V, norm outputs, FFN caches или residual outputs на CPU.

### 4.4. Полный backward на GPU

Перевести на device pointers:
- LM-head/MTP cross entropy и `dX`;
- RMSNorm backward и накопление norm gradients;
- SwiGLU backward;
- local/global attention backward;
- все `dW` GEMM и `dX` GEMM;
- residual/gate derivatives, QKV split/merge и embedding backward.

`dW` продолжает сразу накапливаться в существующем GPU `adam_grad`. Нормировки, RoPE, attention и прочие промежуточные операции не должны возвращаться на CPU.

### 4.5. Синхронизация

- Убрать `cudaStreamSynchronize` из каждой primitive-функции. Внутри одного stream порядок kernel launches уже задаёт зависимости.
- Ошибки запуска проверять сразу через `cudaGetLastError`; завершение работы измерять event-ами.
- Синхронизировать CPU только на границах, когда действительно нужны scalar loss/grad norm, пользовательский STOP или checkpoint.
- Оставить один основной compute stream. Отдельный prefetch stream добавлять только для входного microbatch/checkpoint после устранения активационных round-trip.
- Для оставшихся асинхронных H2D/D2H использовать ограниченные pinned staging buffers. Не pin-ить весь корпус или весь host RAM: pinned memory нужна только для небольших входов и checkpoint chunks.

## 5. Отдельный профиль для NVIDIA T4

<badge>Приоритет: максимальная производительность при контексте 2048</badge>

T4 имеет 16 GB GDDR6, до 320 GB/s bandwidth и 320 Turing Tensor Cores. Он поддерживает FP16 multiply с FP32 accumulation; NVIDIA указывает до 65 FP16 TFLOPS. Это подходящий вариант для полного GPU-resident FULL 100M.

План для T4:
1. Сначала добиться полной device residency в FP32 и сравнить loss/gradients с текущим кодом.
2. После корректности включить FP16 activation/weight cache для GEMM и FP32 master weights, Adam moments, gradient accumulation и sensitive reductions.
3. Проверить, что cuBLAS реально запускает Tensor Core kernels через Nsight Compute, а не только сообщает, что режим FAST_16F включён.
4. Сохранить FP32 для softmax reductions, RMSNorm statistics, loss accumulation, global-norm и проверки NaN/Inf, пока точечные тесты не подтвердят иной режим.
5. Оставить activation checkpointing на границах выбранных блоков, если полный набор caches приближается к доступной VRAM.
6. После стабилизации добавить CUDA Graph для повторяющегося train-step с фиксированными размерами, чтобы сократить CPU launch overhead.

**Профиль T4:** context 2048, microbatch 1, accumulation 4; FP16 Tensor Core GEMM + FP32 accumulation/master/Adam; device-resident activations; selective recompute; one compute stream.

## 6. Отдельный профиль для GTX 1650 4 GB

<badge color="warning">Ограничение: 4 GB VRAM и отсутствие Tensor Cores</badge>

GTX 1650 — не уменьшенная T4. Обычные GTX 1650 G5/G6 имеют 4 GB памяти и пропускную способность соответственно 128/192 GB/s. У GTX 16-й серии нет Tensor Cores; текущая проверка `supports_tensor_cores()` уже правильно исключает GTX 1650 и оставляет FP32 SGEMM.

По текущим константам FULL 100M, только видимые persistent allocations составляют ориентировочно:
- модель weights: ~380 MiB;
- Adam `m/v/grad`: ~1,140 MiB;
- GEMM buffers A/B/C: 192 MiB;
- global-attention probabilities/scores: 64 MiB.

Это около **1.73 GiB до CUDA context, legacy kernel scratch buffers, рабочего набора активаций и системного использования VRAM**. Полное хранение всех forward caches в FP32 для 26 layer-pass не является разумным исходным профилем: только три FFN arrays gate/up/act плюс три D-sized FFN caches составили бы около 66 MiB на layer-pass, то есть около 1.68 GiB для всех 26 layer-pass одного microbatch.

План для GTX 1650:
1. Сохранить веса и GPU Adam state в VRAM, но сделать компактный reusable activation arena.
2. Включить activation checkpointing/recompute: хранить границы блоков, а gate/up/attention intermediates пересчитывать во время backward. Не отправлять их туда-сюда по PCIe ради экономии VRAM.
3. Оставить microbatch 1 и accumulation 4. Не пытаться увеличить batch ради загрузки GPU.
4. Если после arena + recompute свободной VRAM недостаточно, добавить отдельный training-window preset 512/1024 tokens при неизменной архитектуре модели и контексте inference 2048. Это отдельный режим данных обучения, а не изменение checkpoint-формата.
5. Сначала использовать FP32 cuBLAS как эталон. FP16 storage для отдельных activation buffers тестировать только ради уменьшения памяти/трафика; не ожидать Tensor Core ускорения на GTX 1650.
6. Не делать весь GPU training одним длинным kernel. Разбивать kernels на ограниченные tiles, контролировать memory headroom и время выполнения на Windows WDDM.

**Профиль GTX 1650:** веса + Adam state в VRAM; FP32 GEMM; microbatch 1; accumulation 4; компактная arena; обязательный recompute; при OOM — training window 512/1024; no activation offload через PCIe.

## 7. Что не даст нужного результата само по себе

- **Pinned memory вместо обычной RAM:** ускоряет/разрешает реальное async overlap, но не устраняет объём передачи. Нельзя оставлять 20+ GiB round-trip и считать проблему решённой.
- **Больше CUDA streams:** если каждая операция ждёт CPU D2H результат, streams не исправят зависимость. Сначала убрать host round-trip, потом добавлять overlap.
- **Ещё один GEMM API:** weights уже кэшируются на GPU; основной трафик — активации и градиенты входов.
- **Снижение CPU thread count:** не заменяет GPU-resident forward/backward.
- **Глобальный `--use_fast_math`:** может изменить softmax/RMSNorm/loss и не решает PCIe transfers.
- **Переписывание AdamW:** он уже работает на GPU; сначала следует убрать H2D/D2H между слоями.

## 8. План внедрения по этапам

| Этап | Изменение | Критерий завершения |
|---|---|---|
| P0. Диагностика | Разбить H2D/D2H counters и sync count по primitive: mm, linear_back, FFN, norm, RoPE, attention, CE, embedding, checkpoint. Добавить NVTX ranges и CUDA event timings | Отчёт bytes/call, bytes/step, syncs/step, kernel time; Nsight Systems подтверждает реальные границы копирования |
| P1. Device API | Ввести device buffer/view и расширить device-pointer kernels: RMSNorm back, RoPE, SwiGLU back, local attention, residual/gating и reshape | Unit tests против CPU reference; никакого скачивания результата для следующего CUDA op |
| P2. Forward residency | Переписать forward на device buffers от embedding до final norm/LM head | Нет activation D2H внутри forward; loss на фиксированном batch совпадает с reference |
| P3. Backward residency | Переписать backward, включая `linear_back`, attention, norm, SwiGLU и embedding accumulation | Нет activation H2D/D2H между слоями; `dW`, `dX`, loss и optimizer update сходятся с reference в допуске |
| P4. Memory profiles | T4: mixed precision + selective checkpointing. GTX 1650: arena + recompute + memory-tier window | Обе карты проходят полный train step без OOM/NaN; checkpoint resume сохраняет optimizer state |
| P5. Benchmark | 500 warm-up/measurement steps на T4 и 200 на GTX 1650 с одинаковыми sample IDs/seed; Nsight Systems/Compute | Публикуются sec/step, tokens/s, H2D/D2H MiB, sync count, peak VRAM, GPU utilization, validation loss |

## 9. Целевые критерии

После полной device residency, вне checkpoint:
- H2D ограничен token IDs/targets/mask текущего microbatch;
- D2H ограничен scalar loss/metrics и редкими диагностическими данными;
- **ни одна активация слоя не передаётся на CPU между forward/backward операциями**;
- нет `cudaStreamSynchronize` внутри layer primitive;
- checkpoint transfer отделён от обычного training step и измеряется отдельно.

Порог приёмки: activation H2D/D2H должны упасть как минимум на 99% относительно рассчитанного baseline этого документа. Не заявлять ускорение в разах до реального benchmark на обеих картах.

## 10. Проверки корректности

Для каждого этапа:
1. Сравнить CPU reference и CUDA на одном фиксированном token window: forward loss, logits/sample outputs, gradients и weight delta.
2. Проверить оба shared LOOP passes и все 13 уникальных слоёв, включая unified Q=8/KV=4 слой и gated layers.
3. Проверить accumulation четырёх microbatch: масштаб градиентов ровно 1/4 на microbatch, clipping после суммирования, один Adam update на optimizer step.
4. Проверить finite values и отсутствие NaN/Inf в activations, gradients, weights и Adam moments.
5. Сохранить checkpoint → перезапустить → продолжить следующий шаг; проверить global step, sampler position и optimizer state.
6. Проверить, что strict CUDA mode не допускает скрытого CPU fallback в середине шага.

## Источники аппаратных ограничений

- [NVIDIA T4 product brief](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/T4%20Product%20Brief.pdf): 16 GB GDDR6, up to 320 GB/s.
- [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/): 320 Turing Tensor Cores, FP16 mixed precision.
- [NVIDIA GeForce GTX 1650 specifications](https://www.nvidia.com/content/nvidiaGDC/my/en_MY/geforce/graphics-cards/gtx-1650.html): G5/G6 4 GB variants, 128/192 GB/s.
- [NVIDIA GeForce comparison](https://www.nvidia.com/en-eu/geforce/graphics-cards/compare/): GTX 1650 G5/G6 listed without Tensor Cores.
- [CUDA C++ Best Practices Guide — memory transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/): minimize host/device transfers; pinned memory is required for useful asynchronous transfer overlap and should be used selectively.
