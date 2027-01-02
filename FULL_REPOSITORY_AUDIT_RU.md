# Аудит Vertyshka_AI, main @ 0e430e8

## Границы аудита
Выполнено: инвентаризация, сборки и тесты без GPU, компиляция CUDA, чтение критических путей обучения.
Это НЕ построчный аудит всех файлов. GPU, Windows и Nsight недоступны, замеров скорости и памяти нет.

## Архитектура
| Часть | Файлы |
|---|---|
| Ядро: модель, обучение, генерация, API, MorphBPE v6 | gpt_v3_cuda.rs (8147 строк) |
| CUDA-ядра | cuda_kernels.cu |
| Второй тренер (PyTorch) | train_torch.py, TRAIN_PyTorch.ipynb, train.py (токенизатор v5) |
| Основной Colab | Vertyshka_AI_Colab.ipynb (берёт main, Rust-тренер) |
| Windows | GPT_Desktop.cs, *.ps1, installer/Vertyshka_AI.iss |
| Данные | prepare_data.py, clean_pretrain.py, build_sft.py, learn_links.py, knowledge_live.py |
| CI | .github/workflows (4 файла) |

## Найденные проблемы
### Critical
**C1. PyTorch-тренер смешивал словари v5 и v6.** Rust использует tokens_v6/vocab_v6 (gpt_v3_cuda.rs:109-110), а train.py Tokenizer читает только v5, и train_torch.py брал его для knowledge, auto_data, SFT и Wikipedia, не сверяя отпечаток checkpoint. С checkpoint v6 и файлами v5 в папке веса учились бы на неверных token ID без ошибки. **Исправлено защитой:** SFT и live останавливаются с сообщением, knowledge и auto_data пропускаются. Поддержка v6 в Python не сделана.

### High
**H1. Закоммиченный stop.flag.** train_torch.py проверял stop.flag в текущей папке: запуск из корня репозитория делал 0 шагов. **Исправлено:** файл удалён из git, путь берётся из --dir. train.py по-прежнему читает stop.flag из текущей папки.
**H2. TRAIN_PyTorch.ipynb клонирует colab-gpu-diagnostics, а не main.** Он запускает старый код со словарём v5. Не исправлено: простая смена ветки не сработает, потому что в main нет команды --tokenize. Не используйте этот ноутбук с checkpoint от основного Colab.
**H3. Обучение не GPU-resident.** Расчёт ниже.

### Medium
- M1. train_torch.py требует `--tokenize` (строки 3 и 196+), такой команды в main нет. .tok появляются только при обучении Rust.
- M2. tests/torch_parity.py не запускается: теста dump_torch_parity в main нет.
- M3. pytorch-smoke.yml работает только для ветки colab-gpu-diagnostics, тренер в main этим не проверяется.
- M4. windows-build.yml на каждый push в main публикует Release (уже номер 478), включая коммиты документации.
- M5. Маленькие seed-корпуса не имеют validation (нужно больше 4098 токенов) и получают вес 1.

### Low
- В PyTorch нет early stopping и best-checkpoint; LR для SFT отличается от Rust.
- Rust собирается с 10 предупреждениями.
- Два тренера используют одно имя brain_v7_100m.bin: легко перепутать checkpoint.

## Что в порядке
- Sampler Rust берёт все пять корпусов (weighted round-robin от global step).
- NaN/Inf в GPU Adam пропускает обновление и возвращает ошибку.
- Embedding читается из VRAM, устаревших host-весов в расчётах обучения не найдено (по коду).
- Все импортируемые CUDA-символы экспортируются.
- API слушает только 127.0.0.1 и отклоняет чужой Origin (есть тесты).
- Открытых PR нет.

## Передачи CPU↔GPU: расчёт для FULL 100M (не измерения)
T=2048, один micro-batch:
| Путь | GiB |
|---|---|
| Global attention forward, 8 проходов (в т.ч. вероятности D2H) | 1.14 |
| Global attention backward, 8 проходов (вероятности H2D) | 1.23 |
| FFN forward, 26 проходов (gate, up, act, hat, n2, out D2H) | 1.83 |
| linear_back для FFN, 26 проходов | 2.08 |
| linear_back для QKV, Wo, Wg | 1.21 |
| **Подсчитано** | **7.49** |

За optimizer step (4 micro-batch): **не менее ~30 GiB**. Не учтены RMSNorm, RoPE, прямые GEMM, local attention, SwiGLU backward, LM head.
Самое крупное одно место: матрицы global attention, 32 MiB на группу в обе стороны, около 8 GiB за step (global_attention_forward/backward).

Убирать по порядку: 1) вероятности global attention оставить в VRAM; 2) кэши FFN (gate/up/act) и их backward; 3) QKV→norm→RoPE→attention одной цепочкой; 4) residual и gate. Каждый этап требует сравнения loss и градиентов на GPU.

## VRAM (оценка по коду)
Веса ~380 MiB, Adam m/v/grad ~1140 MiB, рабочие буферы по 64 MiB (MAX = 2048×8192 float) плюс CUDA/cuBLAS. Ожидаемо около 2–2.5 GiB сейчас. Если перенести все кэши активаций, добавится ~4.4 GiB: на T4 помещается, на GTX 1650 4 GB нет.

- **T4:** держать кэши в VRAM, FP16/Tensor Cores для GEMM, FP32 для весов и Adam.
- **GTX 1650:** без Tensor Cores; recomputation вместо хранения всех кэшей.

## Тесты
| Проверка | Результат |
|---|---|
| Rust POCKET / FULL 50M / FULL 100M | по 32 passed, 1 ignored |
| Rust CUDA 100M, компиляция | OK |
| nvcc 12.4, sm_75 и sm_61 (Linux) | OK, без запуска |
| Python unittest (до и после правок) | 41 passed |
| PyTorch против Rust CPU, 100M, контекст 64 (временный тест) | loss 9.168326 / 9.168325, макс. отн. расхождение градиента 4.8e-6, Adam 1.2e-7 |
| CPU против CUDA, self-test, finite differences | НЕ запускались |
| Windows build, installer, PowerShell, C# | НЕ запускались (Release 478 опубликован, это косвенный признак успешной сборки) |
| Статус GitHub Actions, аудит зависимостей | НЕ проверены |

## Не проверено
Большая часть gpt_v3_cuda.rs вне обучения (KV-cache, GGUF, API) проверена только существующими тестами. GPT_Desktop.cs, PowerShell и скрипты данных просмотрены поиском, не построчно. Гонки, shared memory и OOM в CUDA проверены лишь выборочно.

## Следующие шаги
1. Принять патч C1/H1.
2. Замерить 20–40 шагов на T4 (GPU_IO, tok/s, VRAM).
3. Убрать передачу вероятностей attention, сравнить.
4. Определиться с одним основным тренером.

## Приложение: все вызовы cudaMemcpyAsync в gpt_v3_cuda.rs
| Строка | Функция | Тип | Метка |
|---|---|---|---|
| 1755 | `accumulate_embedding_gradient` | H2D | embedding backward IDs H2D |
| 1757 | `accumulate_embedding_gradient` | H2D | embedding backward dX H2D |
| 1853 | `linear_cross_entropy_backward` | H2D | LM-head input H2D |
| 1857 | `linear_cross_entropy_backward` | H2D | LM-head targets H2D |
| 1859 | `linear_cross_entropy_backward` | H2D | LM-head mask H2D |
| 1875 | `linear_cross_entropy_backward` | D2H | LM-head dX D2H |
| 1877 | `linear_cross_entropy_backward` | D2H | LM-head loss D2H |
| 1962 | `adam_with_decay` | H2D | CUDA Adam m initialization |
| 1964 | `adam_with_decay` | H2D | CUDA Adam v initialization |
| 1973 | `adam_with_decay` | H2D | CUDA sparse host gradient chunk H2D |
| 1983 | `adam_with_decay` | H2D | CUDA Adam gradient upload |
| 1986 | `adam_with_decay` | H2D | CUDA Adam decay ranges upload |
| 1998 | `adam_with_decay` | D2H | CUDA Adam active weights download |
| 2002 | `adam_with_decay` | D2H | CUDA Adam norm download |
| 2004 | `adam_with_decay` | D2H | CUDA Adam finite status download |
| 2049 | `sync_model_weights` | D2H | CUDA full model checkpoint download |
| 2070 | `sync_optimizer_state` | D2H | CUDA Adam m checkpoint download |
| 2072 | `sync_optimizer_state` | D2H | CUDA Adam v checkpoint download |
| 2156 | `embedding_lookup` | H2D | CUDA embedding token IDs H2D |
| 2163 | `embedding_lookup` | D2H | CUDA embedding rows D2H |
| 2193 | `sync_weights` | H2D | cudaMemcpyAsync model weights |
| 2278 | `mm` | H2D | cudaMemcpyAsync A H2D |
| 2280 | `mm` | H2D | cudaMemcpyAsync B H2D |
| 2308 | `mm` | D2H | cudaMemcpyAsync C D2H |
| 2419 | `linear_back` | H2D | cudaMemcpyAsync dY H2D |
| 2421 | `linear_back` | H2D | cudaMemcpyAsync X H2D |
| 2436 | `linear_back` | D2H | cudaMemcpyAsync dW D2H |
| 2443 | `linear_back` | D2H | cudaMemcpyAsync dX D2H |
| 2493 | `global_attention_forward` | H2D | attention Q H2D |
| 2495 | `global_attention_forward` | H2D | attention K H2D |
| 2503 | `global_attention_forward` | H2D | attention V H2D |
| 2506 | `global_attention_forward` | D2H | attention probabilities D2H |
| 2508 | `global_attention_forward` | D2H | attention output D2H |
| 2555 | `global_attention_backward` | H2D | attention probabilities H2D |
| 2557 | `global_attention_backward` | H2D | attention dO H2D |
| 2559 | `global_attention_backward` | H2D | attention V H2D |
| 2564 | `global_attention_backward` | D2H | attention dV D2H |
| 2576 | `global_attention_backward` | H2D | attention K H2D |
| 2579 | `global_attention_backward` | D2H | attention dQ D2H |
| 2583 | `global_attention_backward` | H2D | attention Q H2D |
| 2586 | `global_attention_backward` | D2H | attention dK D2H |
| 2647 | `ffn_forward` | H2D | FFN input H2D |
| 2661 | `ffn_forward` | D2H | FFN gate cache D2H |
| 2663 | `ffn_forward` | D2H | FFN up cache D2H |
| 2674 | `ffn_forward` | D2H | FFN RMSNorm hat D2H |
| 2676 | `ffn_forward` | D2H | FFN RMSNorm rstd D2H |
| 2678 | `ffn_forward` | D2H | FFN normalized input D2H |
| 2680 | `ffn_forward` | D2H | FFN SwiGLU activation D2H |
| 2682 | `ffn_forward` | D2H | FFN down projection D2H |

Синхронизации cudaStreamSynchronize в Rust, строки: 1763,1880,2006,2051,2074,2166,2195,2309,2445,2450,2510,2515,2588,2593,2684,2689.
cudaFree в Rust, строки: 1641,2704,2705,2706,2707,2708,2709,2710. В cuda_kernels.cu cudaMalloc/cudaFree: ensure_f, ensure_i и self-test оптимизатора.

## Итог
| Компонент | Проверен | Тесты | Проблемы |
|---|---|---|---|
| Rust | частично | 32×3 passed | предупреждения |
| CUDA | частично | компиляция | self-test не запускался |
| GPU transfers | да, по коду | нет замеров | H3 |
| Optimizer | да | unit, parity | не найдено |
| Training | да | unit | H2, M5 |
| Checkpoint | частично | unit | общее имя файла |
| Tokenizer | да | unit | C1 |
| SFT | частично | unit | C1 в PyTorch |
| Colab | частично | smoke-тесты в unittest | H2 |
| Windows app | поверхностно | нет | не проверено |
| Installer | поверхностно | нет | не проверено |
| CI/CD | частично | нет | M2, M3, M4 |