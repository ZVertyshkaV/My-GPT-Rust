# CUDA/T4: фактический аудит и план оптимизации

## Статус исходного кода

Профиль FULL 100M: 99 605 184 параметра; D=768, F=2048; 13 уникальных слоёв × 2 прохода с общими весами; GQA 8/4, head_dim=96; контекст 2048; локальное окно 32; MorphBPE v6 vocab=8192.

В текущем Rust/CUDA коде уже реализованы persistent GPU weights, GPU accumulation матричных dW, GPU AdamW с моментами m/v в VRAM и fused decoupled weight decay. Поэтому утверждение, что optimizer state/update остаются на CPU, неверно. Полный training pipeline всё ещё гибридный: embedding backward передаёт с CPU на GPU `dX` и token IDs для каждого microbatch и синхронизирует stream; градиенты RMSNorm/QK-Norm накапливаются на CPU и перед AdamW загружаются sparse ranges; обновлённые norm scales копируются обратно на CPU, поскольку текущий RMSNorm использует host slices. При BATCH=1, ACCUM_STEPS=4, BLOCK=2048, D=768 embedding backward передаёт около 24.03 MiB H2D за optimizer step и выполняет 4 stream sync. Sparse norm gradients составляют около 90.75 KiB H2D на шаг; обновлённые norm weights — около 90.75 KiB D2H. Полная модель возвращается на CPU для checkpoint serialization, а не после каждого GEMM. Поэтому bottleneck — оставшиеся CPU backward/activation paths, embedding-gradient staging и частые sync, а не CPU AdamW. Простая смена GEMM API на cublasGemmEx не гарантирует 2–3×. Целевой результат <1.0 s/step и VRAM 6–7 GB **не реализован и не подтверждён**.

## Подтверждённая карта передач данных (по текущему `gpt_v3_cuda.rs`)

- `begin_gradient_accumulation()` очищает persistent `adam_grad` на GPU; матричные градиенты слоёв накапливаются в VRAM.
- `adam_with_decay()` выполняет global-norm reduction, clipping, AdamW и decay на GPU. Моменты `m/v` остаются в device buffers между шагами.
- `accumulate_embedding_gradient()` пока делает H2D token IDs + `dX` и `cudaStreamSynchronize` на каждом microbatch. При текущих размерах это примерно 24.03 MiB и 4 синхронизации на optimizer step.
- `accumulate_host_grad()` складывает только `host_gradient_ranges()` (RMSNorm/QK-Norm/LNF), затем эти sparse ranges загружаются перед AdamW.
- После AdamW на CPU копируются только host-consumed norm ranges; полный массив весов нужен на CPU при сохранении checkpoint.

Это baseline для следующего изменения. Сначала оптимизировать embedding-gradient staging (пакетировать четыре microbatch и сократить stream sync), затем измерить CPU fallback/activation transfers. Не менять семантику backward и не заявлять ускорение без GPU benchmark и сравнения градиентов с reference.

## Приоритет внедрения

### 0. Снять профилирование до переписывания kernels

Добавить измерения по этапам:
- H2D/D2H байты и длительность на каждый optimizer step;
- число cudaDeviceSynchronize, синхронных cudaMemcpy, kernel launches;
- GPU utilization, Tensor Core utilization, peak VRAM;
- отдельные времена forward, backward, clipping, AdamW, save;
- одинаковая фиксированная последовательность данных и сравнение loss.

Профилировать через Nsight Systems/Compute на T4, а не ориентироваться только на общее время шага.

### 1. Убрать постоянные пересылки и оставить параметры на GPU

Это наиболее приоритетный рефакторинг. Выделить долговременные device buffers для весов, градиентов, моментов Adam, промежуточных активаций. Переносить веса на GPU один раз после загрузки checkpoint; обновления выполнять на device; на host возвращать только метрики и копии для сохранения.

Синхронизацию оставить только там, где CPU действительно использует результат. Использовать отдельный compute stream и prefetch stream для следующего batch, pinned host staging и events для зависимостей. Не добавлять cudaDeviceSynchronize после каждой операции.

Критерий готовности: в профиле один запланированный H2D для batch, отсутствие параметрических H2D/D2H в каждом слое, корректная проверка resume/checkpoint.

### 2. Device-side AdamW, global norm и clipping

Хранить m, v, FP32 master weights и gradient accumulation buffers на GPU. Global L2 norm делать в два этапа reduction (partials + final reduction), clipping multiplier вычислять на GPU, обновление AdamW применять kernel-ом к параметрам. На CPU отправлять scalar loss и norm периодически, а не каждый параметр.

Переходить на это только после теста одного шага против CPU reference: loss, gradients, weight delta и moments в заданном допуске.

### 3. Mixed precision на Tensor Cores T4

FP32 master weights, m, v, gradient accumulators; FP16 копии весов/активаций для GEMM; FP32 accumulation в cuBLAS; dynamic loss scaling, finite-check и skip optimizer update при overflow. Веса FP16 должны обновляться после AdamW из FP32 master.

Не переводить сразу все операции в FP16: softmax, RMSNorm, reductions, loss accumulation и критические нормировки оставлять в FP32, пока тесты не подтвердят устойчивость. Для T4 нужно отдельно проверить форму/выравнивание матриц и реально ли cuBLAS выбирает Tensor Core kernels.

Критерий: сравнение FP32 и mixed precision на фиксированной пачке, отсутствие NaN/Inf, стабильность validation loss и измеренный Tensor Core utilization.

### 4. Fused kernels

После device-resident pipeline сливать:
- residual add + RMSNorm;
- RoPE + Q/K norm только если текущая семантика/порядок операций сохранены;
- SwiGLU forward/backward;
- AdamW update + cast FP16 weight copy.

Каждый fused kernel требует backward/reference тестов и измерения launch overhead. Не объединять kernels только ради сокращения числа запусков: регистровое давление и occupancy могут ухудшить T4 throughput.

### 5. Attention без материализации нулей

Для GQA 8/4 KV heads не расширять KV физически до 8 Q heads: маппинг query head → KV head должен быть индексным. Для local window 32 вычислять только допустимые позиции. Сначала проверить, что текущий путь не материализует полную маску/матрицу 2048×2048 для локальных слоёв; менять только подтверждённое узкое место.

Tiling в shared memory имеет смысл после оценки размера head, sequence tile, register usage и occupancy. Глобальный attention оставить отдельным kernel path.

### 6. Memory arena и activation recompute

Сначала построить карту lifetime активаций. Буферы, время жизни которых не пересекается, переиспользовать через arena; освобождать после последнего backward consumer. Затем включать checkpoint/recompute на границах loop passes и сравнивать дополнительный FLOP cost с выигрышем VRAM. Не считать, что хранение только одной границы автоматически достаточно: backward второго прохода может потребовать внутренние активации обоих проходов.

## Компиляция и тесты

Текущая Colab сборка использует:

    nvcc -O3 -std=c++14 -arch=sm_75 --shared -Xcompiler -fPIC cuda_kernels.cu -o libvert_cuda_kernels.so
    rustc -O --edition 2021 --cfg cuda --cfg full --cfg model_100m gpt_v3_cuda.rs -o gpt_cuda_100m

--use_fast_math не следует включать глобально до проверки softmax, RMSNorm, RoPE и loss: быстрые приближения меняют численный результат. Применять точечно к kernel-ам, где допустима ошибка и это подтверждено бенчмарком.

Обязательные gates для каждого этапа:
1. CPU reference vs CUDA forward/backward;
2. finite-check всех параметров/градиентов/моментов;
3. checkpoint save → reload → следующий шаг без расхождения optimizer state;
4. одинаковый seed и batch при A/B сравнении;
5. не менее 500 измерительных шагов после warm-up на Tesla T4;
6. отчёт sec/step, tokens/sec, peak VRAM, GPU utilization, validation loss.

Не заявлять ускорение, пока CI compile/unit checks и фактический GPU benchmark не прошли. Цель 2–3× остаётся гипотезой до измерений.
