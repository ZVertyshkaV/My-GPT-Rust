# GGUF: архитектура Vertyshka FULL

Этот документ описывает точную схему FULL 50M и FULL 100M, записываемую
экспортёром в GGUF v3. Это отдельная архитектура, а не преобразование FULL в Qwen3.

## Профили

| Профиль | Параметры | D | F | Слои | Контекст |
|---|---:|---:|---:|---:|---:|
| FULL 50M | 50 342 784 | 768 | 1856 | 6 | 2048 |
| FULL 100M | 99 605 184 | 768 | 2048 | 13 | 2048 |

GGUF сохраняет веса в F32. Экспортёр не квантует и не меняет значения параметров.

## Основные metadata

- \`general.architecture = "vertyshka"\`
- \`vertyshka.architecture_version = 1\`
- \`vertyshka.block_count = N_LAYER\`
- \`vertyshka.loop_count = 2\`
- \`vertyshka.share_layer_weights_across_loops = 1\`
- \`vertyshka.context_length = 2048\`
- \`vertyshka.embedding_length = 768\`
- \`vertyshka.feed_forward_length = 1856\` или \`2048\`
- GQA: 8 query heads, 4 KV heads, head dimension 96
- RoPE base 10000, half-split layout
- RMSNorm and QK-Norm epsilon: 1e-5
- FULL attention residual scale: 0.1
- Clamped SwiGLU clamp: 10
- MTP projection включён, training loss weight 0.3

## Распределение слоёв

Для номера слоя \`l\`, начиная с нуля:

- \`l % 3 != 2\`: causal local attention, окно 32 токена.
- \`l % 3 == 2\`: causal global attention и обучаемый gated-attention.
- Последний слой использует общую матрицу K=V.
- Один и тот же набор уникальных весов проходит через Loop Transformer два раза.

Для FULL 100M локальные слои: 0, 1, 3, 4, 6, 7, 9, 10, 12.
Глобальные gated-слои: 2, 5, 8, 11.

Metadata-массивы \`vertyshka.layer.attention_type\`,
\`vertyshka.layer.gated_attention\`, \`vertyshka.layer.shared_kv\` и
\`vertyshka.layer.qkv_output_width\` задают свойства каждого слоя явно.

## Tensor mapping

На каждый уникальный слой экспортируются:

- \`blk.{l}.attn_qkv.weight\` — Q/K/V в исходном непрерывном layout.
  У последнего слоя K и V разделяют одну матрицу, поэтому QKV шире на D+KV,
  а не D+2*KV.
- \`blk.{l}.attn_q_norm.weight\`, \`blk.{l}.attn_k_norm.weight\`
- \`blk.{l}.attn_gate.weight\` — только для gated-слоёв.
- \`blk.{l}.attn_output.weight\`
- \`blk.{l}.attn_norm.weight\`, \`blk.{l}.ffn_norm.weight\`
- \`blk.{l}.ffn_gate.weight\`, \`blk.{l}.ffn_up.weight\`,
  \`blk.{l}.ffn_down.weight\`

Глобальные тензоры: \`token_embd.weight\`, \`output_norm.weight\`,
\`output.weight\`, \`mtp_proj.weight\`.

QKV и FFN матрицы записываются в исходном порядке измерений GGML;
срезы соответствуют исходным индексам массива параметров. Каждый обучаемый
параметр FULL включён ровно один раз. Встроенный unit test проверяет отсутствие
пропусков и пересечений в полном диапазоне [0, TOTAL).

## Совместимость runtime

GGUF v3 — контейнер весов и metadata. Файл FULL можно разобрать GGUF-reader'ом,
но runtime должен понимать \`general.architecture=vertyshka\` и выполнять
перечисленные операции. Обычная сборка llama.cpp/LM Studio не станет совместимой
автоматически только потому, что файл имеет расширение \`.gguf\`.

POCKET продолжает использовать Qwen3-compatible формат.