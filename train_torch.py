"""Обучение Vertyshka_AI на PyTorch с чекпоинтом Rust (запуск и чат остаются на Rust).
python train_torch.py --dir ПАПКА --ckpt brain_v7_100m.bin --to 50000
Перед этим в той же папке: <rust-бинарник> --tokenize"""
import argparse, json, math, os, shutil, signal, time
import numpy as np
import torch
import torch.nn.functional as F

D, NH, NKV, HD, V, W, BLOCK, ACCUM = 768, 8, 4, 96, 8192, 32, 2048, 4
KV = NKV * HD
ATTN_RES, CLAMP, MTP_W = 0.1, 10.0, 0.3
LR, PLAN, WARMUP, WD, B1, B2, EPS = 3e-4, 50000, 500, 0.05, 0.9, 0.999, 1e-8
ARCH = {"v7f100": (13, 2048), "v6f": (6, 1856)}
CORPORA = ["rust", "rus", "agent", "math", "eng"]
WEIGHTS = [20, 20, 8, 8, 8]


def segments(layers, ff):
    """Порядок тензоров как в layout() из gpt_v3_cuda.rs: (имя, форма, weight decay)."""
    s = [("emb", (V, D), True)]
    for l in range(layers):
        p = f"{l}."
        s += [(p + "norm1", (D,), False), (p + "qn", (HD,), False), (p + "kn", (HD,), False),
              (p + "wq", (D, D), True), (p + "wk", (KV, D), True)]
        if l != layers - 1:
            s.append((p + "wv", (KV, D), True))
        if l % 3 == 2:
            s.append((p + "wg", (D, D), True))
        s += [(p + "wo", (D, D), True), (p + "norm2", (D,), False), (p + "gate", (ff, D), True),
              (p + "up", (ff, D), True), (p + "down", (D, ff), True)]
    return s + [("lnf", (D,), False), ("head", (V, D), True), ("mtp", (D, D), True)]


def norm(x, g):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g


def rope(x, cos, sin):  # x: (heads, T, HD), половины вектора, как в Rust
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


def local_attention(q, k, v):
    t = q.shape[1]
    kw = F.pad(k, (0, 0, W - 1, 0)).unfold(1, W, 1)  # (H, T, HD, W)
    vw = F.pad(v, (0, 0, W - 1, 0)).unfold(1, W, 1)
    s = torch.einsum("htd,htdw->htw", q, kw).float() / math.sqrt(HD)
    i = torch.arange(t, device=q.device)[:, None]
    j = torch.arange(W, device=q.device)[None, :]
    s = s.masked_fill((i + j < W - 1)[None], float("-inf"))
    return torch.einsum("htw,htdw->htd", s.softmax(-1).to(vw.dtype), vw)


def forward(P, layers, idx):
    t = idx.numel()
    pos = torch.arange(t, device=idx.device).float()[:, None]
    ang = pos * (10000.0 ** (-2.0 * torch.arange(HD // 2, device=idx.device).float() / HD))
    cos, sin = ang.cos(), ang.sin()
    x = F.embedding(idx, P["emb"])
    attn = 0.0
    for i in range(layers * 2):
        l = i % layers
        g = lambda n: P[f"{l}.{n}"]
        n1 = norm(x, g("norm1"))
        q = F.linear(n1, g("wq")).view(t, NH, HD).transpose(0, 1)
        k = F.linear(n1, g("wk")).view(t, NKV, HD).transpose(0, 1)
        v = k if l == layers - 1 else F.linear(n1, g("wv")).view(t, NKV, HD).transpose(0, 1)
        q = rope(norm(q, g("qn")), cos, sin)
        k = rope(norm(k, g("kn")), cos, sin)
        k = k.repeat_interleave(NH // NKV, 0).to(v.dtype)
        v = v.repeat_interleave(NH // NKV, 0)
        q = q.to(v.dtype)
        if l % 3 != 2:
            a = local_attention(q, k, v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = F.linear(a.transpose(0, 1).reshape(t, D), g("wo"))
        if l % 3 == 2:
            out = out * torch.sigmoid(F.linear(n1, g("wg")))
        attn = out + ATTN_RES * attn
        x = x + attn
        n2 = norm(x, g("norm2"))
        gate = F.linear(n2, g("gate")).float().clamp(-CLAMP, CLAMP)
        up = F.linear(n2, g("up")).float().clamp(-CLAMP, CLAMP)
        x = x + F.linear(gate * torch.sigmoid(gate) * up, g("down"))
    return norm(x, P["lnf"])


def loss_fn(P, layers, idx, tgt, mask=None):
    h = forward(P, layers, idx)
    if mask is not None:
        main_tokens = F.cross_entropy(F.linear(h, P["head"]).float(), tgt, reduction="none")
        main = (main_tokens * mask).sum() / mask.sum().clamp_min(1)
        m = F.linear(F.linear(h[:-1], P["mtp"]), P["head"]).float()
        mtp = F.cross_entropy(m, tgt[1:], reduction="none")
        return main, main + MTP_W * (mtp * mask[1:]).sum() / mask[1:].sum().clamp_min(1)
    main = F.cross_entropy(F.linear(h, P["head"]).float(), tgt)
    m = F.linear(F.linear(h[:-1], P["mtp"]), P["head"]).float()
    return main, main + MTP_W * F.cross_entropy(m, tgt[1:])


def load(path, device):
    with open(path, "rb") as f:
        line = f.readline()
    head = line.decode().split()
    if len(head) != 5 or head[0] not in ARCH:
        raise SystemExit(f"{path}: неподдерживаемый заголовок (нужен v7f100 или v6f с отпечатком)")
    layers, ff = ARCH[head[0]]
    segs = segments(layers, ff)
    total = sum(math.prod(s) for _, s, _ in segs)
    if int(head[1]) != total or os.path.getsize(path) != len(line) + total * 12:
        raise SystemExit(f"{path}: размер не совпадает с архитектурой")
    raw = np.memmap(path, dtype="<f4", mode="r", offset=len(line), shape=(3, total))
    state = []
    for part in range(3):
        out, at = {}, 0
        for name, shape, _ in segs:
            n = math.prod(shape)
            out[name] = torch.from_numpy(np.array(raw[part, at:at + n])).view(shape).to(device)
            if not torch.isfinite(out[name]).all():
                raise SystemExit(f"{path}: NaN/Inf в {name}")
            at += n
        state.append(out)
    return head, layers, segs, state


def save(path, head, segs, state, step, loss):
    import hashlib
    if os.path.exists(path):
        with open(path, "rb") as f:
            old = f.readline().decode().split()
        if int(old[2]) > step:
            raise RuntimeError(f"в {path} более новый шаг {old[2]}, не перезаписываю")
    tmp = f"{path}.tmp.{os.getpid()}"
    digest = hashlib.sha256()
    with open(tmp, "wb") as f:
        def write(data):
            f.write(data)
            digest.update(data)
        write(f"{head[0]} {head[1]} {step} {loss} {head[4]}\n".encode())
        for part in state:
            for name, _, _ in segs:
                write(part[name].detach().cpu().numpy().astype("<f4").tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print("Проверяю сохранённые веса:", path, flush=True)
    actual = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            actual.update(chunk)
    if actual.digest() != digest.digest():
        raise RuntimeError("Контрольная сумма сохранённого checkpoint не совпала")
    print("CHECKPOINT_VERIFIED " + json.dumps(dict(path=os.path.abspath(path), step=step,
          bytes=os.path.getsize(path), sha256=actual.hexdigest(), loss=float(loss))), flush=True)


def lr_at(t):  # t: число уже сделанных шагов
    progress = min((t + 1) / PLAN, 1.0)
    return LR * min(t / WARMUP, 1.0) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def adam(segs, state, grads, t, lr):
    P, M, Vv = state
    norm_ = torch.stack([grads[n].double().pow(2).sum() for n, _, _ in segs]).sum().sqrt()
    clip = (1.0 / norm_).clamp(max=1.0).float()
    bc1, bc2 = -math.expm1(t * math.log(B1)), -math.expm1(t * math.log(B2))
    for name, _, decay in segs:
        g = grads[name] * clip
        M[name].mul_(B1).add_(g, alpha=1 - B1)
        Vv[name].mul_(B2).addcmul_(g, g, value=1 - B2)
        P[name].addcdiv_(M[name] / bc1, (Vv[name] / bc2).sqrt() + EPS, value=-lr)
        if decay:
            P[name].mul_(1.0 - lr * WD)
    return norm_.detach()


def schedule(weights):
    credit, out, total = [0] * len(weights), [], sum(weights)
    for _ in range(total):
        credit = [c + w for c, w in zip(credit, weights)]
        best = credit.index(max(credit))
        credit[best] -= total
        out.append(best)
    return out


def python_tokenizer_matches(fingerprint):
    """train.Tokenizer читает только таблицы v5; с другим словарём его токены неверны."""
    return fingerprint.startswith("morphbpe-v5:")


def corpora(folder, python_tok=True):
    train, val, weights, names = [], [], [], []
    for name, weight in zip(CORPORA, WEIGHTS):
        src = os.path.join(folder, f"{name}_corpus.txt")
        tok = src + ".tok"
        if not os.path.isfile(tok) or os.path.getmtime(tok) < os.path.getmtime(src):
            raise SystemExit(f"нет свежего {tok}: запусти в этой папке Rust-бинарник с --tokenize")
        with open(tok, "rb") as f:
            f.readline()
            data = np.frombuffer(f.read(), dtype="<u2")
        cut = len(data) // 50
        if cut > BLOCK * 4:
            val.append((name, data[-cut:]))
            data = data[:-cut]
        if len(data) == 0:
            raise SystemExit(f"пустой корпус: {src}")
        if len(data) <= BLOCK:
            data = np.resize(data, BLOCK + 1)
        train.append(data)
        weights.append(weight if os.path.getsize(src) >= 1 << 20 else 1)
        names.append(name)
    knowledge = os.path.join(folder, "knowledge_corpus.txt")
    if os.path.isfile(knowledge) and not python_tok:
        print("knowledge_corpus пропущен: словарь checkpoint не совпадает с Python-токенизатором (v5)", flush=True)
    elif os.path.isfile(knowledge):
        from train import Tokenizer, load_tokens
        data = load_tokens(Tokenizer(folder), knowledge)
        cut = len(data) // 50
        if cut > BLOCK * 4:
            val.append(("knowledge", data[-cut:]))
            data = data[:-cut]
        if len(data) > BLOCK:
            train.append(data)
            weights.append(12)
            names.append("knowledge")
        else:
            print("knowledge_corpus слишком мал для окна обучения, пропускаю", flush=True)
    extra_dir = os.path.join(folder, "auto_data")
    if python_tok and os.path.isdir(extra_dir):
        from train import Tokenizer, load_tokens
        tok = Tokenizer(folder)
        for entry in sorted(os.scandir(extra_dir), key=lambda e: e.name):
            if entry.is_file() and entry.name.endswith(".txt"):
                data = load_tokens(tok, entry.path)
                if len(data) > BLOCK:
                    train.append(data)
                    weights.append(1)
                    names.append("auto:" + entry.name)
    return train, val, weights, names


def window(data, start, device):
    w = torch.from_numpy(data[start:start + BLOCK + 1].astype(np.int64)).to(device)
    return w[:-1], w[1:]


def sft_corpus(path, folder="."):
    from train import Tokenizer
    tok = Tokenizer(folder)
    tokens, mask = [], []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("messages"), list):
                raise ValueError(f"{path}:{line_no}: требуется messages[]")
            for msg in row["messages"]:
                role, content = msg.get("role"), msg.get("content")
                if role not in ("system", "developer", "user", "assistant", "tool") or not isinstance(content, str):
                    raise ValueError(f"{path}:{line_no}: неверное сообщение")
                prefix = tok.encode("### " + role + ":\n")
                body = tok.encode(content)
                tokens.extend(prefix + body + ([3] if role == "assistant" else tok.encode("\n")))
                mask.extend([0] * len(prefix) + [int(role == "assistant")] * len(body)
                            + [int(role == "assistant")] * (1 if role == "assistant" else len(tok.encode("\n"))))
    if not any(mask):
        raise ValueError("SFT: нет ответов assistant")
    if len(tokens) < BLOCK + 1:
        tokens.extend([3] * (BLOCK + 1 - len(tokens)))
        mask.extend([0] * (BLOCK + 1 - len(mask)))
    return np.asarray(tokens, dtype="<u2"), np.asarray(mask, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--ckpt", default="brain_v7_100m.bin")
    ap.add_argument("--to", type=int, default=50000)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--sft", help="JSONL с messages; loss только на assistant")
    ap.add_argument("--max-minutes", type=float, default=0, help="Лимит времени обучения, 0 без лимита")
    ap.add_argument("--val-windows", type=int, default=1, help="Окон на корпус при проверке")
    ap.add_argument("--live-dir", help="Каталог тематических статей Wikipedia")
    ap.add_argument("--live-themes", default="math,physics,biology,history,geography,programming,ai,chemistry")
    ap.add_argument("--live-every", type=int, default=100, help="Шагов между загрузками")
    args = ap.parse_args()
    if args.save_every < 1 or args.max_minutes < 0 or args.val_windows < 1:
        ap.error("save-every и val-windows должны быть положительными, max-minutes неотрицательным")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA не найдена: выбери GPU runtime")
    dev = torch.device("cuda")
    path = os.path.join(args.dir, args.ckpt)
    with open(path, "rb") as f:
        fields = f.readline().decode().split()
    python_tok = len(fields) == 5 and python_tokenizer_matches(fields[4])
    if (args.sft or args.live_dir) and not python_tok:
        raise SystemExit("SFT и Wikipedia в PyTorch поддерживают только словарь v5; этот checkpoint обучен с другим")
    stop_flag = os.path.join(args.dir, "stop.flag")
    mask = None
    if args.sft:
        data, mask = sft_corpus(os.path.join(args.dir, args.sft), args.dir)
        anchors = np.flatnonzero(mask[1:]) + 1
        if not len(anchors):
            raise SystemExit("SFT: нет целевых токенов")
        train, val, weights, names = [data], [], [1], ["sft"]
    else:
        train, val, weights, names = corpora(args.dir, python_tok)
    live = None
    live_data, live_indices, live_seen = {}, {}, set()
    if args.live_dir and not args.sft:
        from pathlib import Path
        from knowledge_live import LiveKnowledge
        from train import Tokenizer
        if args.live_every < 1:
            raise SystemExit("--live-every должен быть положительным")
        live = LiveKnowledge(args.live_dir, args.live_themes.split(","))
        live_tok = Tokenizer(args.dir)

        def add_live(file):
            try:
                row = live.read(file)
                theme, page_id = row["theme"], row["page_id"]
                if theme not in live.themes or page_id in live_seen:
                    return
                ids = np.asarray(live_tok.encode(row["title"] + "\n\n" + row["text"]) + [3], dtype="<u2")
                live_seen.add(page_id)
                live_data[theme] = np.concatenate((live_data.get(theme, np.empty(0, dtype="<u2")), ids))
                if len(live_data[theme]) <= BLOCK:
                    return
                if theme in live_indices:
                    train[live_indices[theme]] = live_data[theme]
                else:
                    live_indices[theme] = len(train)
                    train.append(live_data[theme])
                    names.append("wiki:" + theme)
                    weights.append(2)
                print(f"knowledge: {theme}, статей {len(live_seen)}, токенов {len(live_data[theme])}", flush=True)
            except (OSError, ValueError, KeyError) as exc:
                print(f"knowledge: ошибка {file}: {exc}", flush=True)

        for file in sorted(Path(args.live_dir).glob("*/*.json")):
            add_live(file)
    head, layers, segs, state = load(path, dev)
    if args.sft:
        if int(head[2]) == 0:
            raise SystemExit("SFT требует предварительно обученный checkpoint")
        backup = path + ".before_sft_" + str(time.time_ns())
        shutil.copy2(path, backup)
        print("SFT backup:", backup, flush=True)
    P = state[0]
    for p in P.values():
        p.requires_grad_(True)
    plan = schedule(weights)
    t = int(head[2])
    # Keep the dynamic loss scale on the host to avoid a device sync per step.
    loss_scale = 65536.0
    scale_successes = 0
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    loss_value = float(head[3])
    last_loss = None
    last_saved = t
    skipped = 0
    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else float("inf")
    domain_names = names
    domain_losses = {}
    print(f"старт: шаг {t}, цель {args.to}, веса корпусов {dict(zip(names, weights))}", flush=True)
    print(f"токены обучения: {dict(zip(names, map(len, train)))}", flush=True)
    while t < args.to and not stop and not os.path.exists(stop_flag) and time.monotonic() < deadline:
        if live:
            for file in live.drain():
                add_live(file)
                plan = schedule(weights)
                domain_names = names
            if (t - int(head[2])) % args.live_every == 0 and not skipped:
                live.request()
        started = time.time()
        rng = np.random.default_rng(t * 1000 + skipped)
        for p in P.values():
            p.grad = None
        losses = []
        for micro in range(ACCUM):
            domain = plan[(t * ACCUM + micro) % len(plan)]
            data = train[domain]
            if mask is None:
                start = rng.integers(len(data) - BLOCK)
                target_mask = None
            else:
                anchor = int(rng.choice(anchors))
                start = min(max(0, anchor - BLOCK // 2), len(data) - BLOCK - 1)
                target_mask = torch.from_numpy(mask[start + 1:start + BLOCK + 1].astype(np.float32)).to(dev)
            idx, tgt = window(data, start, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                main_loss, full = loss_fn(P, layers, idx, tgt, target_mask)
            (full * (loss_scale / ACCUM)).backward()
            losses.append(main_loss.detach())
            domain_losses.setdefault(domain, []).append(main_loss.detach())
        inv = 1.0 / loss_scale
        grads = {n: p.grad for n, p in P.items()}
        torch._foreach_mul_(list(grads.values()), inv)
        # One host synchronization for the combined result.
        finite = bool(torch.stack([torch.isfinite(g).all() for g in grads.values()]).all().item())
        if not finite:
            domain_losses.clear()
            loss_scale *= 0.5
            scale_successes = 0
            skipped += 1
            if skipped > 20:
                raise SystemExit("градиенты постоянно NaN/Inf, останавливаюсь без сохранения")
            continue
        skipped = 0
        lr = lr_at(t) if mask is None else 5e-5 * min((t - int(head[2]) + 1) / 50, 1.0)
        gn = adam(segs, state, grads, t + 1, lr)
        scale_successes += 1
        if scale_successes >= 2000:
            loss_scale = min(loss_scale * 2, 16777216.0)
            scale_successes = 0
        t += 1
        last_loss = torch.stack(losses).mean()
        report = t % 10 == 0 or t - int(head[2]) <= 5
        saving = t % args.save_every == 0
        if report or saving:
            loss_value = last_loss.item()
        if report:
            print(f"step {t} loss {loss_value:.4f} grad_norm {gn:.3f} {time.time() - started:.2f} с/шаг "
                  f"VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ", flush=True)
            for domain, values in sorted(domain_losses.items()):
                avg = torch.stack(values).mean().item()
                print(f"  {domain_names[domain]}: loss {avg:.4f}, окон {len(values)}, токенов {len(values)*BLOCK}", flush=True)
            domain_losses.clear()
        if saving:
            save(path, head, segs, state, t, loss_value)
            last_saved = t
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for name, data in val:
                    starts = np.linspace(0, len(data) - BLOCK - 1, args.val_windows).astype(int)
                    v = [loss_fn(P, layers, *window(data, s, dev))[0].item() for s in starts]
                    print(f"validation {name}: {sum(v) / len(v):.4f}", flush=True)
    if t != last_saved:
        loss_value = last_loss.item()
        save(path, head, segs, state, t, loss_value)
    print(f"сохранено: {path}, шаг {t}")


if __name__ == "__main__":
    main()