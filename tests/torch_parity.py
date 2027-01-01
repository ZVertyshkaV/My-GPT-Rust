"""Сверка train_torch.py с Rust. Эталон:
rustc -O --edition 2021 --cfg full --cfg model_100m --test gpt_v3_cuda.rs -o /tmp/par
/tmp/par dump_torch_parity --ignored && python tests/torch_parity.py v7f100"""
import math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import train_torch as T

layers, ff = T.ARCH[sys.argv[1]]
segs = T.segments(layers, ff)
ref = {n: np.memmap(f"parity_{n}.f32", dtype="<f4", mode="r") for n in ("p", "grad", "after", "loss")}
assert len(ref["p"]) == sum(math.prod(s) for _, s, _ in segs), "размер layout не совпал"

def split(a):
    out, at = {}, 0
    for name, shape, _ in segs:
        n = math.prod(shape)
        out[name] = torch.from_numpy(np.array(a[at:at + n])).view(shape)
        at += n
    return out

P = split(ref["p"])
for p in P.values():
    p.requires_grad_(True)
t = 64  # BLOCK в тестовой сборке Rust
tok = torch.tensor([(i * 7919 + 13) % T.V for i in range(t + 1)])
main, full = T.loss_fn(P, layers, tok[:-1], tok[1:])
full.backward()
print(f"loss rust {ref['loss'][0]:.6f} torch {main.item():.6f}")
assert abs(main.item() - ref["loss"][0]) < 1e-3
want = split(ref["grad"])
worst = max((float((P[n].grad - want[n]).norm() / (want[n].norm() + 1e-12)), n) for n in P)
print(f"худшее относительное расхождение градиента: {worst[0]:.2e} ({worst[1]})")
assert worst[0] < 1e-2
zeros = lambda: {n: torch.zeros(s) for n, s, _ in segs}
state = [P, zeros(), zeros()]
# Adam сверяется на градиенте Rust, чтобы проверить только оптимизатор.
T.adam(segs, state, want, 1000, T.LR)
after = split(ref["after"])
diff = max(float((P[n].detach() - after[n]).abs().max()) for n in P)
print(f"максимальная разница весов после Adam: {diff:.2e}")
assert diff < 1e-6
print("PARITY OK")
