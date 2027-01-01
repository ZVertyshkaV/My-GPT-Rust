"""GPT на ~50M параметров: обучение на видеокарте, экспорт в GGUF (qwen3) для PocketPal.
  python train.py            обучать (Ctrl+C сохраняет и выходит)
  python train.py export     сделать model50.gguf
  python train.py gen "текст"
"""
import array, hashlib, math, os, re, shutil, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TINY = os.environ.get("TINY") == "1"  # крошечная модель только для проверки кода
VOCAB = 8192
BYTE_BASE, MERGE_BASE = 6, 262
DIM, LAYERS, HEADS, KV, FFN = (64, 2, 4, 2, 128) if TINY else (512, 14, 8, 4, 1408)
HD = DIM // HEADS
BLOCK = 32 if TINY else 256
BATCH = 4 if TINY else 32          # окон на один шаг
MICRO = 4 if TINY else 16          # окон за один проход по видеокарте
STEPS = 30000                      # на столько шагов рассчитано затухание LR
LR, WARMUP = 6e-4, 1000
PRINT, CHECK = 100, 500
EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA = 20, 0.001
CKPT, TABLE = "brain50.pt", "loss.csv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- токенизатор: те же таблицы, что и в Rust-версии ----------
WORDS = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

class Tokenizer:
    def __init__(self, folder="."):
        for name in ("tokens_v5.txt", "vocab_v5.txt"):
            if not os.path.exists(os.path.join(folder, name)):
                sys.exit(f"Нет {name}: положи train.py в папку, где лежат таблицы словаря")
        self.pieces = [b""] * VOCAB
        seen = set()
        with open(os.path.join(folder, "tokens_v5.txt"), encoding="ascii") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 2:
                    sys.exit("Повреждён tokens_v5.txt: ожидались ID и hex-байты")
                i, hexa = int(parts[0]), parts[1]
                if not BYTE_BASE <= i < VOCAB or i in seen:
                    sys.exit(f"Повреждён tokens_v5.txt: повторный или неверный ID {i}")
                try:
                    self.pieces[i] = bytes.fromhex(hexa)
                except ValueError:
                    sys.exit(f"Повреждён tokens_v5.txt: неверный hex у ID {i}")
                if not self.pieces[i]:
                    sys.exit(f"Пустой токен у ID {i}")
                seen.add(i)
        missing = [i for i in range(BYTE_BASE, VOCAB) if i not in seen]
        if missing:
            sys.exit(f"tokens_v5.txt неполный: отсутствует {len(missing)} ID")
        self.ranks, self.new = {}, []
        with open(os.path.join(folder, "vocab_v5.txt"), encoding="ascii") as f:
            for line in f:
                try:
                    a, b, c = map(int, line.split())
                except ValueError:
                    sys.exit("Повреждён vocab_v5.txt: строка должна содержать три ID")
                if (a, b) in self.ranks or a < BYTE_BASE or b < BYTE_BASE or c != MERGE_BASE + len(self.new) or c >= VOCAB or a >= c or b >= c:
                    sys.exit(f"Повреждён vocab_v5.txt: некорректная или повторная merge-пара {(a, b, c)}")
                self.ranks[(a, b)] = len(self.new)
                self.new.append(c)
        if len(self.new) != VOCAB - MERGE_BASE:
            sys.exit(f"vocab_v5.txt неполный: merge-строк {len(self.new)}, ожидалось {VOCAB - MERGE_BASE}")
        for (a, b), c in zip(self.ranks, self.new):
            if self.pieces[c] != self.pieces[a] + self.pieces[b]:
                sys.exit(f"Словарь не согласован: токен {c} не равен слиянию {a}+{b}")
        self.cache = {}
        # Резервные/специальные ID не должны попадать в обычную генерацию.
        self.invalid_ids = {0, 1, 2, 4, 5}
        self.invalid_ids.update(i for i in range(6, VOCAB) if b"\xff" in self.pieces[i])

    def word(self, w):
        hit = self.cache.get(w)
        if hit is not None:
            return hit
        ids = [6 + b for b in w.encode("utf-8", "replace")]
        while len(ids) > 1:
            best = min((self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(ids, ids[1:])))
            if best[0] == 1 << 30:
                break
            pair, new, out, i = (ids[best[1]], ids[best[1] + 1]), self.new[best[0]], [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self.cache) < 2_000_000:
            self.cache[w] = ids
        return ids

    def encode(self, text):
        return [i for w in WORDS.findall(text) for i in self.word(w)]

    def decode(self, ids):
        return b"".join(
            self.pieces[i] for i in ids
            if 6 <= int(i) < VOCAB and b"\xff" not in self.pieces[int(i)]
        ).decode("utf-8", "replace")

def token_cache_key(path):
    """Связывает Python-кэш с корпусом и точным содержимым обеих таблиц BPE."""
    h = hashlib.sha256()
    folder = os.path.dirname(os.path.abspath(path))
    for name in (path, os.path.join(folder, "vocab_v5.txt"), os.path.join(folder, "tokens_v5.txt")):
        st = os.stat(name)
        h.update(os.path.normcase(os.path.abspath(name)).encode("utf-8"))
        h.update(f"{st.st_size}:{st.st_mtime_ns}\0".encode("ascii"))
    for name in ("vocab_v5.txt", "tokens_v5.txt"):
        with open(name, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def load_tokens(tok, path):
    """Python использует собственный подписанный кэш и никогда не принимает Rust .tok/.u16."""
    cache = path + ".py.u16"
    key = token_cache_key(path)
    try:
        with open(cache, "rb") as f:
            header = f.readline().decode("ascii").strip().split(":")
            raw = f.read()
        if (len(header) == 3 and header[0] == "pytorch-tokcache-v1"
                and header[1] == key and hashlib.sha256(raw).hexdigest() == header[2]
                and raw and len(raw) % 2 == 0):
            values = np.frombuffer(raw, dtype="<u2")
            # Encoded text contains EOS (3) and ordinary tokens, never reserved IDs 0/1/2/4/5.
            if values.size and int(values.max()) < VOCAB:
                reserved = np.asarray([0, 1, 2, 4, 5], dtype=np.uint16)
                has_reserved = any(
                    np.isin(values[i:i + 1_000_000], reserved).any()
                    for i in range(0, values.size, 1_000_000)
                )
                if not has_reserved:
                    return values
    except (OSError, UnicodeError, ValueError):
        pass

    print(f"Режу {path} на токены (один раз, это может занять много минут)...", flush=True)
    out = array.array("H")
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for n, line in enumerate(f, 1):
            line = line.replace("\r", "").replace("\ufeff", "")
            out.extend(tok.encode(line))
            if not line.strip():
                out.append(3)
            if n % 200_000 == 0:
                print(f"  {n} строк", flush=True)

    raw = out.tobytes()
    header = f"pytorch-tokcache-v1:{key}:{hashlib.sha256(raw).hexdigest()}\n"
    tmp = cache + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, cache)
    return np.frombuffer(raw, dtype="<u2")

# ---------- модель: GQA + RoPE + QK-Norm + SwiGLU + RMSNorm ----------
class RMS(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight

def rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)

def lin(i, o):
    return nn.Linear(i, o, bias=False)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm, self.ffn_norm = RMS(DIM), RMS(DIM)
        self.attn_q, self.attn_k = lin(DIM, DIM), lin(DIM, KV * HD)
        self.attn_v, self.attn_output = lin(DIM, KV * HD), lin(DIM, DIM)
        self.attn_q_norm, self.attn_k_norm = RMS(HD), RMS(HD)
        self.ffn_gate, self.ffn_up, self.ffn_down = lin(DIM, FFN), lin(DIM, FFN), lin(FFN, DIM)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h = self.attn_norm(x)
        q = self.attn_q(h).view(B, T, HEADS, HD).transpose(1, 2)
        k = self.attn_k(h).view(B, T, KV, HD).transpose(1, 2)
        v = self.attn_v(h).view(B, T, KV, HD).transpose(1, 2)
        q, k = rope(self.attn_q_norm(q), cos, sin), rope(self.attn_k_norm(k), cos, sin)
        k, v = (t.repeat_interleave(HEADS // KV, dim=1) for t in (k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_output(a.transpose(1, 2).reshape(B, T, DIM))
        h = self.ffn_norm(x)
        return x + self.ffn_down(F.silu(self.ffn_gate(h)) * self.ffn_up(h))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embd = nn.Embedding(VOCAB, DIM)
        self.blk = nn.ModuleList(Block() for _ in range(LAYERS))
        self.output_norm = RMS(DIM)
        self.output = lin(DIM, VOCAB)
        for name, p in self.named_parameters():
            if p.dim() > 1:
                std = 0.02 / math.sqrt(2 * LAYERS) if ("attn_output" in name or "ffn_down" in name) else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, idx):
        x = self.token_embd(idx)
        inv = 10000.0 ** (-torch.arange(0, HD, 2, device=idx.device).float() / HD)
        ang = torch.outer(torch.arange(idx.shape[1], device=idx.device).float(), inv)
        cos, sin = ang.cos(), ang.sin()
        for b in self.blk:
            x = b(x, cos, sin)
        return self.output(self.output_norm(x))

def loss_of(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())

def to_device(rows):
    w = torch.from_numpy(np.stack(rows).astype(np.int64))
    if DEV == "cuda":
        w = w.pin_memory()
    w = w.to(DEV, non_blocking=True)
    return w[:, :-1], w[:, 1:]

def windows(data, starts):
    return to_device([data[s:s + BLOCK + 1] for s in starts])

# ---------- обучение ----------
def backup_checkpoint(path, tag):
    """Copy an existing checkpoint to a unique path without overwriting prior backups."""
    if not os.path.isfile(path):
        return None
    for index in range(1000):
        backup = f"{path}.{tag}.{index}"
        if os.path.exists(backup):
            continue
        tmp = backup + f".tmp.{os.getpid()}"
        shutil.copy2(path, tmp)
        os.replace(tmp, backup)
        return backup
    raise FileExistsError(f"No free backup slot for {path} ({tag})")


def atomic_save_payload(payload, path):
    tmp = path + f".tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save(model, opt, step, path=CKPT, best_metric=None, stale_checks=0):
    metric = None if best_metric is None else float(best_metric)
    if metric is not None and not math.isfinite(metric):
        metric = None
    atomic_save_payload({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "step": int(step),
        "best_metric": metric,
        "stale_checks": max(0, int(stale_checks)),
    }, path)


def migrate_legacy_best_checkpoint(model, best_path, names, val_sets):
    """Measure an old best file before allowing it to be replaced after resume."""
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    stored = best.get("best_metric")
    if stored is not None:
        stored = float(stored)
        if math.isfinite(stored):
            return stored

    # Preserve the exact old file before adding metadata to it.
    backup = backup_checkpoint(best_path, "legacy_without_metric")
    if backup:
        print(f"Старый best-checkpoint без метрики сохранён: {backup}")

    latest_weights = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    was_training = model.training
    try:
        model.load_state_dict(best["model"])
        model.eval()
        values = check(model, names, val_sets)
        metric = float(sum(values.values()) / len(values)) if values else float("inf")
        if not math.isfinite(metric):
            raise ValueError("legacy best validation loss is not finite")
    finally:
        # Keep the latest training weights and optimizer state intact.
        model.load_state_dict(latest_weights)
        model.train(was_training)

    best["best_metric"] = metric
    best["stale_checks"] = max(0, int(best.get("stale_checks", 0)))
    atomic_save_payload(best, best_path)
    return metric


def load_checkpoint(model, opt, path=CKPT):
    ck = torch.load(path, map_location=DEV, weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    step = int(ck["step"])
    metric = ck.get("best_metric")
    metric = None if metric is None else float(metric)
    if metric is not None and not math.isfinite(metric):
        metric = None
    stale = max(0, int(ck.get("stale_checks", 0)))
    return step, metric, stale


def restore_best_checkpoint(model, opt, best_path, latest_path=CKPT):
    """Restore best weights while preserving the previous latest checkpoint."""
    best = torch.load(best_path, map_location=DEV, weights_only=True)
    backup = backup_checkpoint(latest_path, "before_early_stop")
    if backup:
        print(f"Последний checkpoint перед откатом сохранён: {backup}")
    model.load_state_dict(best["model"])
    opt.load_state_dict(best["opt"])
    step = int(best["step"])
    metric = best.get("best_metric")
    metric = None if metric is None else float(metric)
    if metric is not None and not math.isfinite(metric):
        metric = None
    stale = max(0, int(best.get("stale_checks", 0)))
    save(model, opt, step, latest_path, metric, stale)
    return step, metric, stale

def train(steps_limit):
    tok = Tokenizer()
    names, train_sets, val_sets, weights = [], [], [], []
    for path, name, weight in (("rust_corpus.txt", "код", 0.45), ("rus_corpus.txt", "русский", 0.45),
                               ("gemini_corpus.txt", "gemini", 0.10), ("web_corpus.txt", "web", 0.10)):
        if not os.path.exists(path):
            continue
        d = load_tokens(tok, path)
        cut = max(len(d) // 50, BLOCK + 2)
        if len(d) < cut + BLOCK * 4:
            print(f"{path} слишком мал, пропускаю")
            continue
        train_part = d[:-cut]
        # скачанное auto.py идёт только в обучение, поэтому «проверка» остаётся сравнимой
        kind = {"код": "rust_", "русский": "rus_"}.get(name)
        if kind and os.path.isdir("auto_data"):
            extra = [load_tokens(tok, e.path) for e in sorted(os.scandir("auto_data"), key=lambda e: e.name)
                     if e.name.startswith(kind) and e.name.endswith(".txt")]
            train_part = np.concatenate([train_part, *extra])
        print(f"{name}: {len(train_part):,} токенов")
        names.append(name), train_sets.append(train_part), val_sets.append(d[-cut:]), weights.append(weight)
    if not train_sets:
        sys.exit("Нет данных. Запусти: python prepare_data.py")

    model = GPT().to(DEV)
    decay = [p for p in model.parameters() if p.dim() > 1]
    other = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": other, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), fused=DEV == "cuda")
    step, best_metric, stale_checks = 0, None, 0
    if os.path.exists(CKPT):
        step, best_metric, stale_checks = load_checkpoint(model, opt, CKPT)
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,} | {DEV} "
          f"{torch.cuda.get_device_name() if DEV == 'cuda' else ''} | шаг {step}")
    if DEV == "cpu" and not TINY:
        print("ВНИМАНИЕ: видеокарта не найдена, на процессоре это слишком медленно. Поставь torch с CUDA.")

    # без FP16: на GTX 16xx он часто даёт NaN
    rng = np.random.default_rng()
    micro, total, count, t0 = MICRO, 0.0, 0, time.time()
    end = step + steps_limit
    best_path = CKPT[:-3] + ".best.pt"
    # Recover the validation metric from best.pt. For legacy files without metadata,
    # evaluate those saved weights on the current validation split before any replacement.
    if os.path.isfile(best_path):
        try:
            best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            legacy_backup = backup_checkpoint(best_path, "unreadable_best")
            print(f"Best-checkpoint не читается ({exc}); оригинал сохранён: {legacy_backup}")
            best_metric, stale_checks = None, 0
        else:
            stored_best = best_state.get("best_metric")
            if stored_best is not None:
                stored_best = float(stored_best)
            if stored_best is not None and math.isfinite(stored_best):
                best_metric = stored_best
                stale_checks = max(0, int(best_state.get("stale_checks", stale_checks)))
            else:
                try:
                    best_metric = migrate_legacy_best_checkpoint(model, best_path, names, val_sets)
                    stale_checks = 0
                    print(f"Метрика старого best-checkpoint восстановлена: {best_metric:.4f}")
                except Exception as exc:
                    raise RuntimeError(
                        "Не удалось безопасно измерить старый best-checkpoint; обучение остановлено, "
                        "чтобы не перезаписать неизвестно лучшие веса."
                    ) from exc
    elif best_metric is not None:
        print("Метрика лучшего checkpoint сохранена, но сам best-файл отсутствует; начинаю новый baseline.")
        best_metric, stale_checks = None, 0
    p = np.array(weights) / sum(weights)
    # HOURS=10 python train.py: сам остановится и сохранится (для Kaggle)
    stop_at = time.time() + float(os.environ.get("HOURS", "1e9")) * 3600
    try:
        while step < end and time.time() < stop_at and not os.path.exists("stop.flag"):
            lr = LR * min(1, (step + 1) / WARMUP) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, step / STEPS))))
            for g in opt.param_groups:
                g["lr"] = lr
            src = rng.choice(len(train_sets), size=BATCH, p=p)
            batch = [(s, rng.integers(0, len(train_sets[s]) - BLOCK - 1)) for s in src]
            try:
                opt.zero_grad(set_to_none=True)
                step_loss = torch.zeros((), device=DEV)
                for i in range(0, BATCH, micro):
                    part = batch[i:i + micro]
                    x, y = to_device([train_sets[s][a:a + BLOCK + 1] for s, a in part])
                    loss = loss_of(model, x, y) * (len(part) / BATCH)
                    loss.backward()
                    step_loss += loss.detach()  # без .item(): не ждём видеокарту на каждом проходе
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            except torch.OutOfMemoryError:
                if micro == 1:
                    raise
                micro //= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"Не хватило памяти видеокарты, режу проход до {micro} окон")
                continue
            step_loss = step_loss.item()
            if not math.isfinite(step_loss):
                sys.exit("loss = NaN, веса последнего сохранения целы")
            step += 1
            total, count = total + step_loss, count + 1
            if step % PRINT == 0 or step == end:
                dt = time.time() - t0
                print(f"шаги {step - count + 1}-{step}: loss {total / count:.3f} | {dt:.0f} с "
                      f"| {count * BATCH * BLOCK / dt:.0f} токенов/с", flush=True)
                if step % CHECK == 0 or step == end:
                    val = check(model, names, val_sets)
                    print("  проверка: " + ", ".join(f"{n} {v:.3f}" for n, v in val.items()))
                    new = not os.path.exists(TABLE)
                    with open(TABLE, "a", encoding="utf-8-sig" if new else "utf-8") as f:
                        if new:
                            f.write("шаг;loss;код;русский;gemini;web\n")
                        f.write(f"{step};{total / count:.3f};" + ";".join(
                            f"{val[n]:.3f}" if n in val else "" for n in ("код", "русский", "gemini", "web")) + "\n")
                    metric = float(sum(val.values()) / len(val)) if val else float("inf")
                    if math.isfinite(metric):
                        if best_metric is None or metric < best_metric - EARLY_STOP_MIN_DELTA:
                            best_metric, stale_checks = metric, 0
                            save(model, opt, step, best_path, best_metric, stale_checks)
                            print(f"  лучший validation loss: {metric:.4f}")
                        else:
                            stale_checks += 1
                            print(f"  early stopping: без улучшения {stale_checks}/{EARLY_STOP_PATIENCE}")
                    save(model, opt, step, CKPT, best_metric, stale_checks)
                    if best_metric is not None and stale_checks >= EARLY_STOP_PATIENCE:
                        print("  early stopping: восстанавливаю лучший checkpoint")
                        step, best_metric, stale_checks = restore_best_checkpoint(
                            model, opt, best_path, CKPT
                        )
                        break
                total, count, t0 = 0.0, 0, time.time()
    except KeyboardInterrupt:
        print("\nОстановлено, сохраняю...")
    save(model, opt, step, CKPT, best_metric, stale_checks)
    print(f"Сохранено в {CKPT}, шаг {step}")

@torch.no_grad()
def check(model, names, val_sets):
    out = {}
    for n, d in zip(names, val_sets):
        starts = np.linspace(0, len(d) - BLOCK - 2, 16).astype(int)
        out[n] = sum(loss_of(model, *windows(d, starts[i:i + 4])).item() for i in range(0, 16, 4)) / 4
    return out

# ---------- генерация и GGUF ----------
def load_model():
    if not os.path.exists(CKPT):
        sys.exit("Сначала обучи модель: python train.py")
    model = GPT()
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True)["model"])
    return model.eval()

@torch.no_grad()
def generate(model, tok, text, n=200, temp=0.7, top_k=40):
    ids = tok.encode(text) or [3]
    start = len(ids)
    for _ in range(n):
        logits = model(torch.tensor([ids[-BLOCK:]], device=next(model.parameters()).device))[0, -1].clone()
        if tok.invalid_ids:
            blocked = torch.tensor(sorted(tok.invalid_ids), device=logits.device, dtype=torch.long)
            logits[blocked] = -torch.inf
        if temp <= 0:
            nxt = int(logits.argmax())
        else:
            v, i = logits.topk(top_k)
            nxt = int(i[torch.multinomial(F.softmax(v / temp, -1), 1)])
        if nxt in (0, 3):
            break
        ids.append(nxt)
    return tok.decode(ids[start:])

def export(path="model50.gguf"):
    model, tok = load_model(), Tokenizer()
    chars, extra = [], 0
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174:
            chars.append(chr(b))
        else:
            chars.append(chr(256 + extra))
            extra += 1
    show = lambda bs: "".join(chars[b] for b in bs)
    names = ["<pad>", "<unk>", "<bos>", "<eos>", "<rust>", "<rus>"]
    tokens = names + [
        show(tok.pieces[i]) if i not in tok.invalid_ids else f"<unused{i}>"
        for i in range(6, VOCAB)
    ]
    merges = [show(tok.pieces[a]) + " " + show(tok.pieces[b]) for a, b in tok.ranks]

    def s(x):
        x = x.encode("utf-8")
        return struct.pack("<Q", len(x)) + x
    def kv(key, kind, payload):
        return s(key) + struct.pack("<I", kind) + payload
    u32 = lambda k, v: kv(k, 4, struct.pack("<I", v))
    f32 = lambda k, v: kv(k, 6, struct.pack("<f", v))
    st = lambda k, v: kv(k, 8, s(v))
    arr = lambda k, kind, n, body: kv(k, 9, struct.pack("<IQ", kind, n) + body)
    meta = [st("general.architecture", "qwen3"), st("general.name", "my-gpt-50m"),
            u32("general.file_type", 1), u32("qwen3.context_length", BLOCK), u32("qwen3.embedding_length", DIM),
            u32("qwen3.feed_forward_length", FFN), u32("qwen3.block_count", LAYERS),
            u32("qwen3.attention.head_count", HEADS), u32("qwen3.attention.head_count_kv", KV),
            u32("qwen3.attention.key_length", HD), u32("qwen3.attention.value_length", HD),
            f32("qwen3.attention.layer_norm_rms_epsilon", 1e-5), f32("qwen3.rope.freq_base", 10000.0),
            st("tokenizer.ggml.model", "gpt2"), st("tokenizer.ggml.pre", "gpt-2"),
            st("tokenizer.chat_template", "{{ messages[-1]['content'] }}"),
            u32("tokenizer.ggml.bos_token_id", 2), u32("tokenizer.ggml.eos_token_id", 3),
            kv("tokenizer.ggml.add_bos_token", 7, b"\0"),
            arr("tokenizer.ggml.tokens", 8, len(tokens), b"".join(map(s, tokens))),
            arr("tokenizer.ggml.token_type", 5, VOCAB, struct.pack(
                f"<{VOCAB}i",
                *([5, 2, 3, 3, 4, 4] + [5 if i in tok.invalid_ids else 1 for i in range(6, VOCAB)])
            )),
            arr("tokenizer.ggml.merges", 8, len(merges), b"".join(map(s, merges)))]

    infos, blobs, offset = [], [], 0
    for name, p in model.state_dict().items():
        # матрицы в F16 (файл около 100 МБ), нормы в F32
        a = p.numpy().astype("<f2" if p.dim() > 1 else "<f4")
        shape = a.shape[::-1]
        infos.append(s(name if name.endswith(".weight") else name + ".weight") + struct.pack("<I", len(shape))
                     + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", 1 if p.dim() > 1 else 0, offset))
        data = a.tobytes()
        data += b"\0" * (-len(data) % 32)
        blobs.append(data)
        offset += len(data)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(infos), len(meta)) + b"".join(meta) + b"".join(infos)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for blob in blobs:
            f.write(blob)
    print(f"Записан {path}, {os.path.getsize(path) / 1e6:.0f} МБ")

if __name__ == "__main__":
    # Keep the older 50M inference/export tools available explicitly.
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    if command in ("export", "gen"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if command == "export":
            export()
        else:
            m = load_model().to(DEV)
            prompt = open("prompt.txt", encoding="utf-8-sig").read() if sys.argv[2:] == ["--file"] else " ".join(sys.argv[2:])
            print(prompt + generate(m, Tokenizer(), prompt))
    else:
        import train_torch
        args = sys.argv[1:]
        if args and args[0] == "train":
            args = args[1:]
        if len(args) == 1 and args[0].isdigit():
            with open("brain_v7_100m.bin", "rb") as checkpoint:
                current = int(checkpoint.readline().split()[2])
            args = ["--to", str(current + int(args[0]))]
        sys.argv = [sys.argv[0], *args]
        train_torch.main()
