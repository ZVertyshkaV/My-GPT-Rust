# Tesla T4: device-resident FFN + Attention caches

## Device residency

The training graph has an automatic, Tensor-Core-gated cache for:
- FFN RMSNorm activations, gate/up projections and SwiGLU activations;
- local-attention Q/K/V and compact sliding-window attention maps;
- global-attention Q/K/V in KV-group layout.

Global attention probabilities are recomputed from cached Q/K on the device during backward. Full causal matrices are not retained in VRAM and are never downloaded to host RAM and uploaded again.

## Approximate VRAM budget at T=2048

For FULL 100M (D=768, F=2048, 13 layers × 2 shared-weight passes):
- FFN cache: approximately 1,560 MiB;
- Attention Q/K/V plus local maps: approximately 348 MiB;
- combined activation cache: approximately 1.87 GiB.

The automatic path requires Tensor Cores and at least 2 GiB of additional free VRAM after each cache allocation. Explicit force mode (`VERTYSHKA_FFN_DEVICE_CACHE=1` or `VERTYSHKA_ATTN_DEVICE_CACHE=1`) keeps at least 512 MiB headroom. Disable either cache independently by setting its variable to `0`.

The GTX 1650 and non-Tensor-Core GPUs remain on the existing path.

## Transfers removed

- Local attention no longer uploads Q/K/V and downloads the attention map for backward. Q/K/V and the map remain in the per-pass device cache; only attention output and dQ/dK/dV cross PCIe.
- Global attention no longer downloads causal probabilities after forward or uploads them for backward. It caches grouped Q/K/V and recomputes probabilities on GPU during backward.
- Global/local backward reuse device-resident Q/K/V rather than uploading them a second time.

At T=2048 in FP32, the removed transfers are **estimated** at roughly 2.38 GiB per micro-batch versus the legacy path: about 2 GiB for global causal probabilities (forward D2H + backward H2D), about 96 MiB for repeated global Q/K/V uploads in backward, and about 288 MiB for repeated local Q/K/V plus local-map transfers. This is a shape-based byte calculation, not a measured T4 result.

The model architecture, tokenizer, checkpoint format, corpus sampling, AdamW and FP32 parameter/state storage are unchanged.

## Still not fully device-resident

QKV projection, Q/K RMSNorm and RoPE, attention output projection, residual-stream bookkeeping and the LM head still have host staging. This is not yet a transfer-free training graph.

## Validation

Rust CPU/CUDA builds and native CUDA export checks run in CI. Before using this on a production run, compare cache-disabled and cache-auto modes on the same checkpoint, seed, sequence length and 100 optimizer steps. Record loss, validation loss, H2D/D2H bytes, stream syncs, peak VRAM and tokens/sec. CI has no attached Tesla T4, so real-device parity/speed validation remains mandatory.
