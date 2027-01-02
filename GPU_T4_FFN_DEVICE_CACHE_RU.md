# Tesla T4: device-resident FFN stage 1

## Scope

This change keeps the FULL 100M SwiGLU/FFN forward activations on the GPU until backward has consumed them. It does not change model weights, tokenizer IDs, architecture, optimizer math, corpus sampling, or checkpoint format.

The new path is selected automatically only when:
- CUDA gradient accumulation is active;
- the cuBLAS Tensor Core path is available;
- the complete per-pass cache fits while leaving at least 2 GiB of VRAM free.

Set `VERTYSHKA_FFN_DEVICE_CACHE=0` to force the legacy path. Set it to `1` only for a deliberate manual experiment; forced mode still requires 512 MiB of free headroom after the cache estimate. Low-VRAM cards without Tensor Cores, including the GTX 1650 default profile, remain on the existing path.

## What stays in VRAM

For each of the 13 shared-loop layers × 2 passes, the cache retains:
- RMSNorm normalized values and inverse RMS;
- normalized FFN input;
- gate and up projections;
- SwiGLU activation.

At T=2048, D=768, F=2048, this is approximately 60 MiB per pass, or 1,560 MiB total for 26 passes.

## Transfer changes

Forward now uploads the FFN input once, executes RMSNorm → gate/up GEMM → split → SwiGLU → down GEMM on the same CUDA stream, and downloads only the FFN output.

Backward uploads dY once. dW_down, dAct, packed dGate/dUp, dW_gate, dNorm, and RMSNorm backward execute on the device. Only dX (needed by the host-side residual/backward path) and the 768-element RMSNorm dGamma are downloaded at the end.

The existing GPU AdamW, global-norm clipping, FP32 parameter/state storage, and cuBLAS Tensor Core math path are unchanged.

## What is not yet device-resident

QKV projections, Q/K RMSNorm and RoPE, global/local attention activations and their backward caches, residual-stream bookkeeping, and final embedding/head work still contain host staging. Therefore this is a bounded stage-1 optimization, not a claim that the complete training graph is transfer-free.

## T4 validation protocol

Compare the same checkpoint, seed, corpus schedule, context length, and 100 optimizer steps with cache mode `0` and `auto`. Record:
- wall seconds/step and tokens/sec;
- H2D and D2H bytes;
- stream synchronizations;
- peak VRAM;
- loss and validation loss.

Reject the optimization if the loss/gradients diverge from the legacy path beyond the established numeric tolerance, if any CUDA fallback occurs, or if the speedup is not reproducible. CI compilation is not a substitute for a real Tesla T4 run.
