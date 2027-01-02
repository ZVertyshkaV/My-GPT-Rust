//! GPT на чистом Rust (std-only).
//! 50M FULL — базовая конфигурация; 100M FULL включается флагом --cfg model_100m.
//! Обе конфигурации: 8 Q / 4 KV, shared Loop Transformer (2 прохода),
//! standard RoPE (base=10000), QK-Norm, Clamped SwiGLU, Gated Attention, Attention Residual, MTP.
//! Токенизатор: byte-level MorphBPE, 8192 токена
//! Телефон (GGUF для llama.cpp/PocketPal): добавить --cfg pocket
//! Сборка CPU: rustc -O --edition 2021 gpt.rs -o gpt && ./gpt
//! Сборка CUDA: --cfg cuda; Windows загружает cudart/cuBLAS динамически
//! Тесты: rustc -O --edition 2021 --test gpt.rs -o t && ./t
//! Команды: обучи, /переучи, сгенерируй, запомни, не так, тест, тест русский, экспорт, /статистика, выход
#![allow(unexpected_cfgs)]

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufWriter, Read, Seek, Write};
use std::net::TcpListener;
use std::time::Duration;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Reverse;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// Отдельный opt-in режим 100M: обычная сборка остаётся совместимой с v6 FULL/POCKET.
const MODEL_100M: bool = cfg!(model_100m);
#[cfg(all(model_100m, not(full)))]
compile_error!("model_100m is a FULL-only architecture; compile with --cfg full");

const N_LAYER: usize = if MODEL_100M { 13 } else { 6 };
const LOOP: usize = 2; // те же слои прогоняются дважды (Loop Transformer)
const D: usize = 768; // сохраняем hidden size v6 для безопасного переноса весов
const N_HEAD: usize = 8; // Q-головы
const N_KV: usize = 4; // K/V-головы: пара Q-голов делит одну
const HD: usize = D / N_HEAD;
const KV: usize = N_KV * HD;
const F: usize = if MODEL_100M { 2048 } else { 1856 };
const BLOCK: usize = if cfg!(test) { 64 } else { 2048 }; // production: 2K; быстрый короткий контекст в unit-тестах
const CTX: usize = BLOCK;
const VOCAB: usize = 8192;
// POCKET экспортируется в совместимый Qwen3 GGUF. FULL использует отдельную точную архитектуру Vertyshka GGUF.
// Для исполнения FULL в стороннем GGUF-runtime нужна реализация архитектуры «vertyshka».
const POCKET: bool = !cfg!(full);
const WINDOW: usize = 32;
const ATTN_RES: f32 = if POCKET { 0.0 } else { 0.1 };
const CLAMP: f32 = if POCKET { f32::MAX } else { 10.0 };
const MTP_WEIGHT: f32 = 0.3;
const ROPE_BASE: f32 = 10000.0;
const BATCH: usize = 1; // один Work: не дублируем многогигабайтные активации
const ACCUM_STEPS: usize = 4; // четыре окна на один optimizer step, Work переиспользуется
const PRETRAIN_DOMAIN_WEIGHTS: [usize; 5] = [20, 20, 8, 8, 8];
const KNOWLEDGE_DOMAIN_WEIGHT: usize = 4;
const EARLY_STOP_PATIENCE: usize = 20; // проверки раз в 200 шагов
const EARLY_STOP_MIN_DELTA: f32 = 0.001;
const CHECKPOINT_EVERY: usize = 25; // periodic checkpoint for long Colab sessions
const LR: f32 = 0.0003; // default start LR for pretraining
const SFT_LR: f32 = 0.00005;

fn training_lr() -> f32 {
    std::env::var("VERTYSHKA_LR")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite() && *value >= 0.00001 && *value <= 0.0005)
        .unwrap_or(LR)
}

fn pretraining_warmup_scale(global_step: u64) -> f32 {
    (global_step as f32 / WARMUP).clamp(0.0, 1.0)
}

fn checkpoint_every() -> usize {
    std::env::var("VERTYSHKA_CHECKPOINT_EVERY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| (25..=5000).contains(value))
        .unwrap_or(CHECKPOINT_EVERY)
}

fn parse_pretraining_domain_weights(raw: Option<&str>) -> [usize; 5] {
    let Some(raw) = raw else { return PRETRAIN_DOMAIN_WEIGHTS; };
    let parsed = raw
        .split(',')
        .map(|part| part.trim().parse::<usize>())
        .collect::<Result<Vec<_>, _>>();
    let Ok(values) = parsed else { return PRETRAIN_DOMAIN_WEIGHTS; };
    if values.len() != 5 || values.iter().any(|&value| !(1..=96).contains(&value))
        || values.iter().sum::<usize>() != 100 {
        return PRETRAIN_DOMAIN_WEIGHTS;
    }
    [values[0], values[1], values[2], values[3], values[4]]
}

fn configured_pretraining_domain_weights() -> [usize; 5] {
    let raw = std::env::var("VERTYSHKA_CORPUS_WEIGHTS").ok();
    parse_pretraining_domain_weights(raw.as_deref())
}

// бережный fine-tuning поверх уже обученных весов
const SFT_WARMUP: f32 = 50.0;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;
const NORM_EPS: f32 = 1e-5;
const MAX_STEPS: usize = 50000;
// Позволяет остановить обучение командой «стоп» или «выход» из другого потока ввода.
static STOP_TRAINING: AtomicBool = AtomicBool::new(false);
static STOP_API: AtomicBool = AtomicBool::new(false);
const BRAIN: &str = if MODEL_100M { "brain_v7_100m.bin" } else if POCKET { "brain_v6.bin" } else { "brain_v6_full.bin" };
const MEMORY: &str = "memory.txt";
const MERGES_FILE: &str = "vocab_v6.txt";
const TOKENS_FILE: &str = "tokens_v6.txt";
const MAX_PRETOKEN_BYTES: usize = 64;
const MAX_WHITESPACE_PRETOKEN_BYTES: usize = 8;
const PLAN_STEPS: f32 = 50000.0; // график для увеличенного числа токенов на шаг
const WARMUP: f32 = 500.0;
const WEIGHT_DECAY: f32 = 0.05;
const QUALITY_REVIEW_EVERY: u64 = 50;
const QUALITY_REVIEW_QUESTIONS: [&str; 8] = [
    "Привет! Поздоровайся и коротко представься.",
    "Какой сегодня день недели и какая дата? Если у тебя нет доступа к актуальной дате, честно скажи, что не знаешь.",
    "Сколько будет 17 × 23? Покажи короткое вычисление.",
    "Объясни простыми словами, что такое переменная в Rust. Приведи короткий пример.",
    "Напиши короткую функцию на Rust, которая складывает два числа i32.",
    "Чем отличаются Vec<T> и &[T] в Rust? Ответь кратко.",
    "Объясни, зачем нужны тесты в программе. Ответь ровно тремя предложениями.",
    "Если ты не уверен в факте, как должен поступить полезный ассистент?"
];

fn quality_review_question(global_step: u64) -> &'static str {
    let slot = global_step
        .checked_div(QUALITY_REVIEW_EVERY)
        .unwrap_or(0)
        .saturating_sub(1) as usize;
    QUALITY_REVIEW_QUESTIONS[slot % QUALITY_REVIEW_QUESTIONS.len()]
}

fn t_quality_review_schedule() -> bool {
    QUALITY_REVIEW_QUESTIONS.len() == 8
        && QUALITY_REVIEW_QUESTIONS.iter().all(|q| !q.trim().is_empty())
        && quality_review_question(QUALITY_REVIEW_EVERY) == QUALITY_REVIEW_QUESTIONS[0]
        && quality_review_question(QUALITY_REVIEW_EVERY * 2) == QUALITY_REVIEW_QUESTIONS[1]
        && quality_review_question(QUALITY_REVIEW_EVERY * 9) == QUALITY_REVIEW_QUESTIONS[0]
}
const MIN_CORPUS: u64 = 1024 * 1024; // меньше этого словарь строить нельзя
const BPE_BYTES: u64 = 8 * 1024 * 1024; // сколько корпуса читать для словаря
const SPECIAL: usize = 6;
const BYTE_BASE: usize = SPECIAL;
const MERGE_BASE: usize = BYTE_BASE + 256;

/// Tensor Core execution is enabled only for positively identified capable GPUs.
/// GTX 16xx (including GTX 1650) and unknown models use exact FP32 SGEMM.
fn supports_tensor_cores(gpu_name: &str) -> bool {
    let name = gpu_name.to_ascii_lowercase();
    if name.contains("gtx 16") || name.contains("gtx16") || name.contains("1650") {
        return false;
    }
    ["rtx", "tesla t4", "tesla v100", "a10", "a100", "a30", "a40",
     "l4", "l40", "h100", "h200", "b100", "b200"]
        .iter()
        .any(|known| name.contains(known))
}
const MAX_SOURCE_BYTES: u64 = 500 * 1024 * 1024;
const MAX_TRAIN_TOKENS: usize = 150_000_000; // по 2 байта на токен, до 300 МБ ОЗУ на корпус

// FULL: два локальных слоя, затем один глобальный. При 13 слоях индекс 12 локальный;
// последний слой использует общую K=V проекцию, но не является глобальным.
const fn is_local(l: usize) -> bool {
    !POCKET && l % 3 != 2
}
const fn is_gated(l: usize) -> bool {
    !POCKET && l % 3 == 2
}
const fn is_unified(l: usize) -> bool {
    l == N_LAYER - 1
}

/// Смещения весов слоя в плоском векторе; у каждого слоя только нужные ему веса
struct Off {
    norm1: usize, qn: usize, kn: usize, wq: usize, wk: usize, wv: usize, wg: usize,
    wo: usize, norm2: usize, gate: usize, up: usize, down: usize, end: usize,
}

const fn layout(l: usize) -> Off {
    let start = if l == 0 { VOCAB * D } else { layout(l - 1).end };
    let norm1 = start;
    let qn = norm1 + D;
    let kn = qn + HD;
    let wq = kn + HD;
    let wk = wq + D * D;
    let wv = if is_unified(l) { wk } else { wk + KV * D };
    let wg = wv + KV * D;
    let wo = wg + if is_gated(l) { D * D } else { 0 };
    let norm2 = wo + D * D;
    let gate = norm2 + D;
    let up = gate + F * D;
    let down = up + F * D;
    Off { norm1, qn, kn, wq, wk, wv, wg, wo, norm2, gate, up, down, end: down + D * F }
}

const VERSION: &str = if MODEL_100M { "v7f100" } else if POCKET { "v6p" } else { "v6f" };
const EMB: usize = 0;
const LNF: usize = layout(N_LAYER - 1).end;
const HEAD: usize = LNF + D;
const MTP: usize = HEAD + VOCAB * D; // проекция MTP, выходная матрица общая с head
const TOTAL: usize = MTP + D * D;

// Exact v6 FULL layout used only by the explicit 50M -> 100M warm-start importer.
const V6_D: usize = 768;
const V6_F: usize = 1856;
const V6_LAYERS: usize = 6;
const V6_HD: usize = V6_D / 8;
const V6_KV: usize = 4 * V6_HD;
const V6_VOCAB: usize = 8192;
const fn v6_layout(l: usize) -> Off {
    let start = if l == 0 { V6_VOCAB * V6_D } else { v6_layout(l - 1).end };
    let norm1 = start;
    let qn = norm1 + V6_D;
    let kn = qn + V6_HD;
    let wq = kn + V6_HD;
    let wk = wq + V6_D * V6_D;
    let wv = if l == V6_LAYERS - 1 { wk } else { wk + V6_KV * V6_D };
    let wg = wv + V6_KV * V6_D;
    let wo = wg + if l % 3 == 2 { V6_D * V6_D } else { 0 };
    let norm2 = wo + V6_D * V6_D;
    let gate = norm2 + V6_D;
    let up = gate + V6_F * V6_D;
    let down = up + V6_F * V6_D;
    Off { norm1, qn, kn, wq, wk, wv, wg, wo, norm2, gate, up, down, end: down + V6_D * V6_F }
}
const V6_LNF: usize = v6_layout(V6_LAYERS - 1).end;
const V6_HEAD: usize = V6_LNF + V6_D;
const V6_MTP: usize = V6_HEAD + V6_VOCAB * V6_D;
const V6_TOTAL: usize = V6_MTP + V6_D * V6_D;

fn copy_padded_vector(
    source: &[f32], source_at: usize, target: &mut [f32], target_at: usize, count: usize,
) -> io::Result<()> {
    let source_end = source_at.checked_add(count)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "source vector offset overflow"))?;
    let target_end = target_at.checked_add(count)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "target vector offset overflow"))?;
    if source_end > source.len() || target_end > target.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "vector range outside checkpoint layout"));
    }
    target[target_at..target_end].copy_from_slice(&source[source_at..source_end]);
    Ok(())
}

fn copy_padded_matrix(
    source: &[f32], source_at: usize, old_rows: usize, old_cols: usize,
    target: &mut [f32], target_at: usize, new_rows: usize, new_cols: usize,
) -> io::Result<()> {
    if old_rows > new_rows || old_cols > new_cols {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "legacy matrix is larger than target matrix"));
    }
    let source_len = old_rows.checked_mul(old_cols)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "source matrix size overflow"))?;
    let target_len = new_rows.checked_mul(new_cols)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "target matrix size overflow"))?;
    if source_at.checked_add(source_len).filter(|&n| n <= source.len()).is_none()
        || target_at.checked_add(target_len).filter(|&n| n <= target.len()).is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "matrix range outside checkpoint layout"));
    }
    for row in 0..old_rows {
        let src = source_at + row * old_cols;
        let dst = target_at + row * new_cols;
        target[dst..dst + old_cols].copy_from_slice(&source[src..src + old_cols]);
    }
    Ok(())
}

// === RNG ===
struct Rng(u64);
impl Rng {
    fn new() -> Self {
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42);
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (std::f32::consts::TAU * self.uniform()).cos()
    }
}

// === BYTE-LEVEL MorphBPE TOKENIZER ===
// id: 0 pad, 1 unk, 2 bos, 3 eos, 4 rust, 5 rus; 6..261 байты; дальше слияния
#[derive(Clone)]
struct Bpe {
    pieces: Vec<Vec<u8>>,
    merges: Vec<(usize, usize)>,
    ranks: HashMap<(usize, usize), usize>,
}
static TOKENIZER: OnceLock<Bpe> = OnceLock::new();

const SUFFIXES: [&str; 11] = ["ать", "ить", "еть", "ый", "ая", "ое", "ие", "ого", "ему", "ами", "ях"];

fn is_cyrillic(b: &[u8]) -> bool {
    std::str::from_utf8(b).map_or(false, |s| !s.is_empty() && s.chars().any(|c| ('\u{400}'..='\u{4FF}').contains(&c)))
}

/// Упрощённая морфемная граница: не приклеиваем готовое окончание к русской основе
fn crosses_morpheme(a: &[u8], b: &[u8]) -> bool {
    is_cyrillic(a) && SUFFIXES.iter().any(|s| s.as_bytes() == b)
}

/// Добавляет срезы по границам Unicode code point, не превышая лимит в байтах.
fn push_bounded<'a>(
    text: &'a str,
    chars: &[(usize, char)],
    start: usize,
    end: usize,
    max_bytes: usize,
    out: &mut Vec<&'a str>,
) {
    let mut i = start;
    while i < end {
        let byte_start = chars[i].0;
        let mut j = i + 1;
        while j < end && chars[j].0 + chars[j].1.len_utf8() - byte_start <= max_bytes {
            j += 1;
        }
        let byte_end = if j < chars.len() { chars[j].0 } else { text.len() };
        out.push(&text[byte_start..byte_end]);
        i = j;
    }
}

/// MorphBPE v6 pre-tokenizer: сохраняет границы классов и ограничивает длину
/// каждого pre-token. Длинные серии пробелов дробятся отдельно и не съедают vocab.
fn split_words(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let class = |ch: char| {
        if ch.is_whitespace() { 0 } else if ch.is_alphabetic() { 1 } else if ch.is_numeric() { 2 } else { 3 }
    };
    let mut out = Vec::new();
    let mut i = 0;

    while i < n {
        let byte_start = chars[i].0;
        let rest = &text[byte_start..];
        if let Some(suffix) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|suffix| rest.starts_with(**suffix))
        {
            out.push(&rest[..suffix.len()]);
            i += suffix.chars().count();
            continue;
        }

        // Одиночный ASCII-пробел перед словом присоединяется к следующему pre-token.
        let leading_space = chars[i].1 == ' ' && i + 1 < n && !chars[i + 1].1.is_whitespace();
        if chars[i].1.is_whitespace() && !leading_space {
            let mut end = i + 1;
            while end < n && chars[end].1.is_whitespace() {
                end += 1;
            }
            // Из длинного пробельного прогона оставляем только один конечный ASCII space
            // следующему слову. Переносы строк и табуляция остаются отдельными.
            let attach_last_space = end - i > 1 && end < n && chars[end - 1].1 == ' ';
            let emit_end = if attach_last_space { end - 1 } else { end };
            push_bounded(text, &chars, i, emit_end, MAX_WHITESPACE_PRETOKEN_BYTES, &mut out);
            i = emit_end;
            continue;
        }

        let run_start = if leading_space { i + 1 } else { i };
        let run_class = class(chars[run_start].1);
        let mut end = run_start + 1;
        while end < n && class(chars[end].1) == run_class {
            end += 1;
        }
        push_bounded(text, &chars, i, end, MAX_PRETOKEN_BYTES, &mut out);
        i = end;
    }
    out
}

fn is_whitespace_piece(bytes: &[u8]) -> bool {
    std::str::from_utf8(bytes)
        .map(|s| !s.is_empty() && s.chars().all(char::is_whitespace))
        .unwrap_or(false)
}

fn merge_pair(seq: &[usize], a: usize, b: usize, new: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
            out.push(new);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

/// Убирает только неполные UTF-8 code point на краях семпла.
/// Некорректные байты внутри окна остаются: ниже они обрабатываются lossily.
fn utf8_window_bounds(bytes: &[u8]) -> (usize, usize) {
    let mut start = 0;
    while start < bytes.len() && bytes[start] & 0xC0 == 0x80 {
        start += 1;
    }
    let mut end = bytes.len();
    if start < end {
        if let Err(error) = std::str::from_utf8(&bytes[start..end]) {
            if error.error_len().is_none() {
                end = start + error.valid_up_to();
            }
        }
    }
    (start, end)
}

/// Берёт равномерные окна из всего файла; для больших корпусов не читает файл целиком.
/// Каждый корпус получает одинаковый бюджет BPE_BYTES (8 MiB).
fn sample_file(path: &str) -> Option<Vec<u8>> {
    const PART: u64 = 128 * 1024;
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut out = Vec::new();
    if len <= BPE_BYTES {
        file.read_to_end(&mut out).ok()?;
        return Some(out);
    }
    let parts = BPE_BYTES / PART;
    let mut window = Vec::with_capacity(PART as usize);
    for i in 0..parts {
        let offset = i * (len - PART) / (parts - 1);
        file.seek(io::SeekFrom::Start(offset)).ok()?;
        window.clear();
        (&mut file).take(PART).read_to_end(&mut window).ok()?;
        let (start, end) = utf8_window_bounds(&window);
        if start < end {
            out.extend_from_slice(&window[start..end]);
        }
        out.push(b'\n');
    }
    Some(out)
}

impl Bpe {
    fn load() -> Option<Self> {
        let mut pieces = vec![Vec::new(); VOCAB];
        for line in fs::read_to_string(TOKENS_FILE).ok()?.lines() {
            let (id, hex) = line.split_once(' ')?;
            let id: usize = id.parse().ok()?;
            if id >= VOCAB || hex.len() % 2 != 0 || !hex.is_ascii() {
                return None;
            }
            pieces[id] = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()).collect::<Option<_>>()?;
        }
        let mut merges = Vec::new();
        let mut ranks = HashMap::new();
        for line in fs::read_to_string(MERGES_FILE).ok()?.lines() {
            let v: Vec<usize> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if v.len() != 3 || v[2] != MERGE_BASE + merges.len() || v[2] >= VOCAB
                || v[0] < BYTE_BASE || v[1] < BYTE_BASE || v[0] >= v[2] || v[1] >= v[2] {
                return None;
            }
            if ranks.insert((v[0], v[1]), merges.len()).is_some() {
                return None; // повторяющаяся пара делает BPE ranks неоднозначными
            }
            merges.push((v[0], v[1]));
        }
        // словарь другого размера не принимается
        if merges.len() != VOCAB - MERGE_BASE || pieces[BYTE_BASE..].iter().any(|p| p.is_empty()) {
            return None;
        }
        // V6 never stores oversized ordinary tokens or long whitespace-only pieces.
        for piece in &pieces[MERGE_BASE..] {
            if piece.contains(&0xff) { continue; } // unreachable padding IDs
            if piece.len() > MAX_PRETOKEN_BYTES
                || (is_whitespace_piece(piece) && piece.len() > MAX_WHITESPACE_PRETOKEN_BYTES) {
                return None;
            }
        }
        // Byte IDs must map to their exact byte, and every merge must match its parents.
        for b in 0..256 {
            if pieces[BYTE_BASE + b].len() != 1 || pieces[BYTE_BASE + b][0] != b as u8 {
                return None;
            }
        }
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let id = MERGE_BASE + rank;
            if pieces[id] != [pieces[a].as_slice(), pieces[b].as_slice()].concat() {
                return None;
            }
        }
        Some(Self { pieces, merges, ranks })
    }

    fn train() -> Self {
        // уникальные слова с частотами: намного быстрее, чем гонять весь корпус
        let mut freq: HashMap<Vec<u8>, i64> = HashMap::new();
        for (path, weight) in [("rus_corpus.txt", 1i64), ("rust_corpus.txt", 1i64)] {
            let data = sample_file(path)
                .filter(|data| data.len() as u64 >= MIN_CORPUS)
                .unwrap_or_else(|| panic!("не могу построить BPE: корпус {} отсутствует, недоступен или меньше 1 МБ", path));
            for w in split_words(&String::from_utf8_lossy(&data)) {
                *freq.entry(w.as_bytes().to_vec()).or_insert(0) += weight;
            }
        }
        for w in ["привет", "пожалуйста", "нейросеть", "спасибо", "пока", "что", "такое", "fn", "let", "mut", "struct", "impl", "match", "pub", "use", "mod", "return", "self", "main"] {
            *freq.entry(w.as_bytes().to_vec()).or_insert(0) += 1000;
        }
        let mut words: Vec<(Vec<u8>, i64)> = freq.into_iter().collect();
        words.sort();
        let mut seqs: Vec<Vec<usize>> = words.iter().map(|(w, _)| w.iter().map(|&b| BYTE_BASE + b as usize).collect()).collect();

        let mut pieces = vec![Vec::new(); VOCAB];
        for b in 0..256 {
            pieces[BYTE_BASE + b] = vec![b as u8];
        }
        let mut counts: HashMap<(usize, usize), i64> = HashMap::new();
        let mut index: HashMap<(usize, usize), HashSet<usize>> = HashMap::new();
        for (i, s) in seqs.iter().enumerate() {
            for p in s.windows(2) {
                *counts.entry((p[0], p[1])).or_insert(0) += words[i].1;
                index.entry((p[0], p[1])).or_default().insert(i);
            }
        }
        // куча с ленивой проверкой: устаревшие записи пропускаются
        let mut heap: BinaryHeap<(i64, Reverse<(usize, usize)>)> = counts.iter().map(|(&p, &c)| (c, Reverse(p))).collect();
        let mut merges = Vec::new();
        let mut ranks = HashMap::new();
        let mut next = MERGE_BASE;
        while next < VOCAB {
            let Some((count, Reverse(pair))) = heap.pop() else { break };
            if counts.get(&pair) != Some(&count) || count < 2 {
                continue;
            }
            let (a, b) = pair;
            if crosses_morpheme(&pieces[a], &pieces[b]) {
                continue;
            }
            pieces[next] = [pieces[a].as_slice(), pieces[b].as_slice()].concat();
            ranks.insert(pair, merges.len());
            merges.push(pair);
            let mut touched = HashSet::new();
            for i in index.remove(&pair).unwrap_or_default() {
                let new = merge_pair(&seqs[i], a, b, next);
                if new.len() == seqs[i].len() {
                    continue;
                }
                for p in seqs[i].windows(2) {
                    *counts.entry((p[0], p[1])).or_insert(0) -= words[i].1;
                    touched.insert((p[0], p[1]));
                }
                for p in new.windows(2) {
                    *counts.entry((p[0], p[1])).or_insert(0) += words[i].1;
                    index.entry((p[0], p[1])).or_default().insert(i);
                    touched.insert((p[0], p[1]));
                }
                seqs[i] = new;
            }
            for p in touched {
                if let Some(&c) = counts.get(&p) {
                    heap.push((c, Reverse(p)));
                }
            }
            next += 1;
        }
        if next < VOCAB {
            println!("корпус мал: настоящих слияний {}, остальное заполняю пустышками", next - MERGE_BASE);
        }
        // Пустышки содержат байт 0xFF, которого нет в UTF-8, поэтому никогда не применяются
        let ff = BYTE_BASE + 255;
        let mut queue: std::collections::VecDeque<usize> = (BYTE_BASE..MERGE_BASE).collect();
        while next < VOCAB {
            let Some(a) = queue.pop_front() else { break };
            for (x, y) in [(a, ff), (ff, a)] {
                if next < VOCAB && !ranks.contains_key(&(x, y)) {
                    pieces[next] = [pieces[x].as_slice(), pieces[y].as_slice()].concat();
                    ranks.insert((x, y), merges.len());
                    merges.push((x, y));
                    queue.push_back(next);
                    next += 1;
                }
            }
        }
        Self { pieces, merges, ranks }
    }

    fn save(&self) -> io::Result<()> {
        let tmp_t = format!("{}.tmp", TOKENS_FILE);
        let mut tf = BufWriter::new(File::create(&tmp_t)?);
        for (id, bytes) in self.pieces.iter().enumerate().skip(SPECIAL) {
            write!(tf, "{} ", id)?;
            for b in bytes {
                write!(tf, "{:02x}", b)?;
            }
            writeln!(tf)?;
        }
        tf.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        atomic_replace_path(&tmp_t, TOKENS_FILE)?;
        let tmp_m = format!("{}.tmp", MERGES_FILE);
        let mut vf = BufWriter::new(File::create(&tmp_m)?);
        for (i, (a, b)) in self.merges.iter().enumerate() {
            writeln!(vf, "{} {} {}", a, b, MERGE_BASE + i)?;
        }
        vf.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        atomic_replace_path(&tmp_m, MERGES_FILE)
    }

    /// BPE внутри одного слова: каждый раз применяется самое раннее слияние
    fn encode_word(&self, word: &[u8]) -> Vec<usize> {
        let mut ids: Vec<usize> = word.iter().map(|&b| BYTE_BASE + b as usize).collect();
        while let Some(rank) = ids.windows(2).filter_map(|p| self.ranks.get(&(p[0], p[1]))).min().copied() {
            let (a, b) = self.merges[rank];
            ids = merge_pair(&ids, a, b, MERGE_BASE + rank);
        }
        ids
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut cache: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut out = Vec::new();
        for w in split_words(text) {
            out.extend_from_slice(cache.entry(w).or_insert_with(|| self.encode_word(w.as_bytes())));
        }
        out
    }

    fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if (BYTE_BASE..VOCAB).contains(&id) && !self.pieces[id].contains(&0xff) {
                bytes.extend_from_slice(&self.pieces[id]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Разрешаем только реальные текстовые токены и EOS.
    /// Пустышки словаря содержат 0xFF и не встречаются в корректном UTF-8 корпусе.
    fn is_generatable(&self, id: usize) -> bool {
        id == 3 || ((BYTE_BASE..VOCAB).contains(&id) && !self.pieces[id].contains(&0xff))
    }
}

#[cfg(test)]
fn tokenizer_test_fixture() -> Bpe {
    let mut pieces = vec![Vec::new(); VOCAB];
    for byte in 0..256 {
        pieces[BYTE_BASE + byte] = vec![byte as u8];
    }
    let pair = (BYTE_BASE + b'a' as usize, BYTE_BASE + b'b' as usize);
    let mut merges = Vec::with_capacity(VOCAB - MERGE_BASE);
    let mut ranks = HashMap::new();
    for id in MERGE_BASE..VOCAB {
        if id == MERGE_BASE {
            pieces[id] = b"ab".to_vec();
            ranks.insert(pair, 0);
            merges.push(pair);
        } else {
            pieces[id] = vec![0xff];
            merges.push((BYTE_BASE + 255, BYTE_BASE + 255));
        }
    }
    Bpe { pieces, merges, ranks }
}

fn init_tokenizer() {
    TOKENIZER.get_or_init(|| {
        Bpe::load().unwrap_or_else(|| {
            #[cfg(test)]
            {
                return tokenizer_test_fixture();
            }
            #[cfg(not(test))]
            {
                println!("Обучаю MorphBPE v6: {} токенов, max pre-token {} bytes, whitespace {} bytes...",
                    VOCAB, MAX_PRETOKEN_BYTES, MAX_WHITESPACE_PRETOKEN_BYTES);
                let b = Bpe::train();
                if let Err(e) = b.save() {
                    eprintln!("не удалось сохранить MorphBPE v6: {}", e);
                    panic!("MorphBPE v6 must be saved before training or inference");
                }
                b
            }
        })
    });
}
fn bpe() -> &'static Bpe {
    init_tokenizer();
    TOKENIZER.get().expect("BPE initialized")
}
fn encode(text: &str) -> Vec<usize> {
    bpe().encode(text)
}
fn decode(ids: &[usize]) -> String {
    bpe().decode(ids)
}

// === Математика ===
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[inline]
fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * *xi;
    }
}

// CPU-side optimizer helpers. Large parameter vectors are split across the
// CPU cores available to the process; small tensors stay single-threaded.
const OPTIMIZER_PARALLEL_THRESHOLD: usize = 262_144;
const OPTIMIZER_MAX_THREADS: usize = 8;

const CPU_PARALLEL_MAX_THREADS: usize = 8;
const CPU_PARALLEL_MIN_WORK: usize = 1_000_000;

fn cpu_parallel_workers(work: usize, independent_units: usize) -> usize {
    if independent_units <= 1 || work < CPU_PARALLEL_MIN_WORK { return 1; }
    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    available.min(CPU_PARALLEL_MAX_THREADS).min(independent_units).max(1)
}

fn optimizer_threads(len: usize) -> usize {
    if len < OPTIMIZER_PARALLEL_THRESHOLD { return 1; }
    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let useful = (len + OPTIMIZER_PARALLEL_THRESHOLD - 1) / OPTIMIZER_PARALLEL_THRESHOLD;
    available.min(OPTIMIZER_MAX_THREADS).min(useful).max(1)
}

fn optimizer_axpy(a: f32, x: &[f32], y: &mut [f32]) {
    let len = x.len().min(y.len());
    let workers = optimizer_threads(len);
    if workers <= 1 {
        axpy(a, &x[..len], &mut y[..len]);
        return;
    }
    let chunk = (len + workers - 1) / workers;
    std::thread::scope(|scope| {
        for (yc, xc) in y[..len].chunks_mut(chunk).zip(x[..len].chunks(chunk)) {
            scope.spawn(move || {
                for (dst, src) in yc.iter_mut().zip(xc) { *dst += a * *src; }
            });
        }
    });
}

fn optimizer_all_finite(values: &[f32]) -> bool {
    let workers = optimizer_threads(values.len());
    if workers <= 1 { return values.iter().all(|x| x.is_finite()); }
    let chunk = (values.len() + workers - 1) / workers;
    std::thread::scope(|scope| {
        let handles: Vec<_> = values.chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().all(|x| x.is_finite())))
            .collect();
        handles.into_iter().all(|h| h.join().expect("finite-check worker panicked"))
    })
}

/// softmax на месте; максимум вычитается для стабильности
fn softmax(a: &mut [f32]) {
    let mx = a.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in a.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    a.iter_mut().for_each(|v| *v /= sum);
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// === GPU (CUDA + cuBLAS), включается флагом --cfg cuda ===
#[cfg(not(cuda))]
mod gpu {
    #[derive(Clone, Copy)]
    pub enum Op { Abt, Ab, Atb }
    pub fn name() -> Option<String> { None }
    pub fn set_worker(_: usize) {}
    pub fn sync_weights(_: &[f32]) -> bool { false }
    pub fn invalidate_weights() {}
    pub fn invalidate_optimizer_state() {}
    pub fn optimizer_ops_self_test() -> Result<(), String> { Ok(()) }
    pub fn clear_host_grad(grad: &mut [f32]) { grad.fill(0.0); }
    pub fn accumulate_host_grad(scale: f32, grad: &[f32], total: &mut [f32]) {
        super::optimizer_axpy(scale, grad, total);
    }
    pub fn begin_gradient_accumulation() -> Result<bool, String> { Ok(false) }
    pub fn embedding_accumulation_active() -> bool { false }
    pub fn accumulate_embedding_gradient(_: &[usize], _: &[f32], _: f32) -> bool { false }
    pub fn set_gradient_accumulation_source(_: *const f32) {}
    pub fn cancel_gradient_accumulation() {}
    pub fn embedding_lookup(_: &[f32], _: &[usize], _: &mut [f32]) -> bool { false }
    pub fn sync_model_weights(_: &mut [f32]) -> Result<(), String> { Ok(()) }
    pub fn sync_optimizer_state(_: &mut [f32], _: &mut [f32]) -> Result<(), String> { Ok(()) }
    pub fn adam_with_decay(_: &mut [f32], _: &[f32], _: &mut [f32], _: &mut [f32],
        _: u64, _: f32, _: f32) -> Result<Option<f64>, String> { Ok(None) }
    pub fn optimizer_available() -> bool { false }
    pub fn gemm_count() -> u64 { 0 }
    pub fn gemm_seconds() -> f32 { 0.0 }
    pub fn kernel_seconds() -> f32 { 0.0 }
    pub fn pipeline_seconds() -> f32 { 0.0 }
    pub fn pipeline_count() -> u64 { 0 }
    pub fn transfer_h2d_bytes() -> u64 { 0 }
    pub fn transfer_d2h_bytes() -> u64 { 0 }
    pub fn stream_sync_count() -> u64 { 0 }
    pub fn weight_upload_count() -> u64 { 0 }
    pub fn linear_cpu_fallback_count() -> u64 { 0 }
    pub fn linear_cross_entropy_backward(_: &[f32], _: &[f32], _: &[usize], _: &[f32],
        _: f32, _: &mut [f32]) -> Option<f32> { None }
    pub fn record_linear_cpu_fallback() {}
    pub fn linear_backward_cpu_fallback_count() -> u64 { 0 }
    pub fn record_linear_backward_cpu_fallback() {}
    pub fn record_required_cuda_fallback(_: &str) {}
    pub fn kernels_available() -> bool { false }
    pub fn strict_cuda() -> bool { false }
    pub fn clear_execution_failed() {}
    pub fn execution_failed() -> bool { false }
    pub fn causal_softmax(_: &mut [f32], _: usize, _: usize, _: f32) -> bool { false }
    pub fn attention_softmax_backward(_: &[f32], _: &[f32], _: &mut [f32], _: usize, _: usize, _: f32) -> bool { false }
    pub fn rmsnorm(_: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32]) -> bool { false }
    pub fn rmsnorm_back(_: &[f32], _: &mut [f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [f32]) -> bool { false }
    pub fn rope(_: &mut [f32], _: &[(f32, f32)], _: usize, _: usize, _: f32) -> bool { false }
    pub fn cross_entropy_masked(_: &[f32], _: &[usize], _: &mut [f32], _: &[f32], _: f32) -> Option<f32> { None }
    pub fn swiglu_forward(_: &[f32], _: &[f32], _: &mut [f32], _: f32) -> bool { false }
    pub fn swiglu_backward(_: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: f32) -> bool { false }
    pub fn local_attention_forward(_: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: usize, _: f32) -> bool { false }
    pub fn local_attention_backward(_: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: usize, _: f32) -> bool { false }
    pub fn global_attention_forward(_: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: usize, _: usize, _: f32) -> bool { false }
    pub fn global_attention_backward(_: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: usize, _: usize, _: f32) -> bool { false }
    pub fn mm(_: Op, _: &[f32], _: &[f32], _: &mut [f32], _: usize, _: usize, _: usize) -> bool { false }
    pub fn linear_back(_: &[f32], _: &mut [f32], _: &[f32], _: &[f32], _: &mut [f32], _: usize, _: usize) -> bool { false }
    pub fn ffn_forward(_: &[f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: usize, _: f32) -> bool { false }
    pub fn reset_ffn_cache(_: usize) {}
    pub fn begin_ffn_backward() -> bool { false }
    pub fn ffn_backward(_: &[f32], _: &mut [f32], _: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: usize, _: f32) -> bool { false }
    pub fn reset_attention_cache(_: usize) {}
    pub fn attention_cache_enabled(_: usize) -> bool { false }
    pub fn begin_attention_backward() -> bool { false }
    pub fn local_attention_forward_cached(_: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: usize, _: f32, _: usize) -> bool { false }
    pub fn local_attention_backward_cached(_: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: usize, _: f32, _: usize) -> bool { false }
    pub fn global_attention_forward_cached(_: &[f32], _: &[f32], _: &[f32], _: &mut [f32], _: usize, _: usize, _: f32, _: usize, _: usize) -> bool { false }
    pub fn global_attention_backward_cached(_: &[f32], _: &mut [f32], _: &mut [f32], _: &mut [f32], _: usize, _: usize, _: f32, _: usize, _: usize) -> bool { false }
}

#[cfg(cuda)]
mod gpu {
    use std::ffi::{c_void, CStr};
    use std::os::raw::c_char;
    use std::ptr::null_mut;
    use std::sync::{Mutex, OnceLock};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::cell::Cell;

    type H = *mut c_void;
    type CudaMalloc = unsafe extern "C" fn(*mut H, usize) -> i32;
    type CudaFree = unsafe extern "C" fn(H) -> i32;
    type CudaMemcpyAsync = unsafe extern "C" fn(H, *const c_void, usize, i32, H) -> i32;
    type CudaMemsetAsync = unsafe extern "C" fn(H, i32, usize, H) -> i32;
    type CudaMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
    type CudaGetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
    type CudaSetDevice = unsafe extern "C" fn(i32) -> i32;
    type CudaStreamCreate = unsafe extern "C" fn(*mut H, u32) -> i32;
    type CudaStreamSynchronize = unsafe extern "C" fn(H) -> i32;
    type CudaStreamDestroy = unsafe extern "C" fn(H) -> i32;
    type CublasCreate = unsafe extern "C" fn(*mut H) -> i32;
    type CublasSetStream = unsafe extern "C" fn(H, H) -> i32;
    type CublasDestroy = unsafe extern "C" fn(H) -> i32;
    type CublasSgemm = unsafe extern "C" fn(H, i32, i32, i32, i32, i32,
        *const f32, *const f32, i32, *const f32, i32, *const f32, *mut f32, i32) -> i32;
    type CublasGemmEx = unsafe extern "C" fn(
        H, i32, i32, i32, i32, i32,
        *const f32, *const c_void, i32, i32,
        *const c_void, i32, i32,
        *const f32, *mut c_void, i32, i32,
        i32, i32
    ) -> i32;

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> H;
        fn GetProcAddress(module: H, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: H) -> i32;
    }

    #[cfg(target_os = "linux")]
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> H;
        fn dlsym(handle: H, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: H) -> i32;
    }

    #[cfg(windows)]
    unsafe fn library(name: &str) -> H {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        LoadLibraryW(wide.as_ptr())
    }

    #[cfg(target_os = "linux")]
    unsafe fn library(name: &str) -> H {
        use std::ffi::CString;
        let Ok(name) = CString::new(name) else { return null_mut(); };
        // RTLD_NOW | RTLD_LOCAL.
        dlopen(name.as_ptr(), 2)
    }

    #[cfg(windows)]
    unsafe fn get_proc_address(module: H, name: *const c_char) -> *mut c_void {
        GetProcAddress(module, name)
    }

    #[cfg(target_os = "linux")]
    unsafe fn get_proc_address(module: H, name: *const c_char) -> *mut c_void {
        dlsym(module, name)
    }

    #[cfg(windows)]
    unsafe fn free_library(module: H) {
        let _ = FreeLibrary(module);
    }

    #[cfg(target_os = "linux")]
    unsafe fn free_library(module: H) {
        let _ = dlclose(module);
    }

    #[derive(Clone, Copy)]
    pub enum Op { Abt, Ab, Atb }

    type VkCausalSoftmax = unsafe extern "C" fn(*mut f32, i32, i32, f32) -> i32;
    type VkCausalSoftmaxDevice = unsafe extern "C" fn(*mut f32, i32, i32, f32, H) -> i32;
    type VkAttentionSoftmaxBack = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32) -> i32;
    type VkAttentionSoftmaxBackDevice = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32, i32, f32, H) -> i32;
    type VkRmsNorm = unsafe extern "C" fn(*const f32, *const f32, *mut f32, *mut f32, *mut f32, i32, i32, f32) -> i32;
    type VkRmsNormDevice = unsafe extern "C" fn(*const f32, *const f32, *mut f32, *mut f32, *mut f32, i32, i32, f32, H) -> i32;
    type VkRmsNormBackDevice = unsafe extern "C" fn(*const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, H) -> i32;
    type VkSplitGateUpDevice = unsafe extern "C" fn(*const f32, *mut f32, *mut f32, i32, i32, H) -> i32;
    type VkRmsNormBack = unsafe extern "C" fn(*const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32) -> i32;
    type VkRope = unsafe extern "C" fn(*mut f32, *const f32, i32, i32, i32, f32) -> i32;
    type VkCrossEntropy = unsafe extern "C" fn(*const f32, *const i32, *const f32, *mut f32, *mut f32, i32, i32, f32, f32) -> i32;
    type VkSwiGluForward = unsafe extern "C" fn(*const f32, *const f32, *mut f32, usize, f32) -> i32;
    type VkSwiGluForwardDevice = unsafe extern "C" fn(*const f32, *const f32, *mut f32, usize, f32, H) -> i32;
    type VkSwiGluBackward = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, *mut f32, usize, f32) -> i32;
    type VkSwiGluBackwardPackedDevice = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, i32, i32, f32, H) -> i32;
    type VkLocalAttentionForward = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32, f32) -> i32;
    type VkLocalAttentionBackward = unsafe extern "C" fn(*const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32, f32) -> i32;
    type VkLocalAttentionForwardDevice = unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32, f32, H) -> i32;
    type VkLocalAttentionBackwardDevice = unsafe extern "C" fn(*const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32, f32, H) -> i32;
    type VkAdamUpdateDevice = unsafe extern "C" fn(
        *mut f32, *const f32, *mut f32, *mut f32, *mut f64, *mut f64, *mut i32,
        *const u64, usize, usize, i32, f32, f32, f32, f32, f32, f32, f32, H) -> i32;
    type VkEmbeddingLookupDevice = unsafe extern "C" fn(
        *const f32, *const i32, *mut f32, i32, i32, i32, H) -> i32;
    type VkAddScaledDevice = unsafe extern "C" fn(*mut f32, *const f32, usize, f32, H) -> i32;
    type VkEmbeddingBackwardDevice = unsafe extern "C" fn(
        *const i32, *const f32, *mut f32, i32, i32, i32, f32, H) -> i32;
    type VkOptimizerOpsSelfTest = unsafe extern "C" fn() -> i32;
    type VkCrossEntropyDevice = unsafe extern "C" fn(
        *const f32, *const i32, *const f32, *mut f32, *mut f32, *mut f64,
        i32, i32, f32, f32, H) -> i32;

    #[derive(Clone, Copy)]
    struct Kernels {
        causal_softmax: VkCausalSoftmax,
        causal_softmax_device: VkCausalSoftmaxDevice,
        attention_softmax_backward: VkAttentionSoftmaxBack,
        attention_softmax_backward_device: VkAttentionSoftmaxBackDevice,
        rmsnorm: VkRmsNorm,
        rmsnorm_device: VkRmsNormDevice,
        rmsnorm_back_device: VkRmsNormBackDevice,
        split_gate_up_device: VkSplitGateUpDevice,
        rmsnorm_back: VkRmsNormBack,
        rope: VkRope,
        cross_entropy: VkCrossEntropy,
        swiglu_forward: VkSwiGluForward,
        swiglu_forward_device: VkSwiGluForwardDevice,
        swiglu_backward: VkSwiGluBackward,
        swiglu_backward_packed_device: VkSwiGluBackwardPackedDevice,
        local_attention_forward: VkLocalAttentionForward,
        local_attention_backward: VkLocalAttentionBackward,
        local_attention_forward_device: VkLocalAttentionForwardDevice,
        local_attention_backward_device: VkLocalAttentionBackwardDevice,
        adam_update_device: VkAdamUpdateDevice,
        embedding_lookup_device: VkEmbeddingLookupDevice,
        add_scaled_device: VkAddScaledDevice,
        embedding_backward_device: VkEmbeddingBackwardDevice,
        optimizer_ops_self_test: VkOptimizerOpsSelfTest,
        cross_entropy_device: VkCrossEntropyDevice,
    }
    impl Kernels {
        unsafe fn load(module: H) -> Result<Self, String> {
            Ok(Self {
                causal_softmax: symbol(module, b"vk_causal_softmax\0")?,
                causal_softmax_device: symbol(module, b"vk_causal_softmax_device\0")?,
                attention_softmax_backward: symbol(module, b"vk_attention_softmax_backward\0")?,
                attention_softmax_backward_device: symbol(module, b"vk_attention_softmax_backward_device\0")?,
                rmsnorm: symbol(module, b"vk_rmsnorm\0")?,
                rmsnorm_device: symbol(module, b"vk_rmsnorm_device\0")?,
                rmsnorm_back_device: symbol(module, b"vk_rmsnorm_back_device\0")?,
                split_gate_up_device: symbol(module, b"vk_split_gate_up_device\0")?,
                rmsnorm_back: symbol(module, b"vk_rmsnorm_back\0")?,
                rope: symbol(module, b"vk_rope\0")?,
                cross_entropy: symbol(module, b"vk_cross_entropy\0")?,
                swiglu_forward: symbol(module, b"vk_swiglu_forward\0")?,
                swiglu_forward_device: symbol(module, b"vk_swiglu_forward_device\0")?,
                swiglu_backward: symbol(module, b"vk_swiglu_backward\0")?,
                swiglu_backward_packed_device: symbol(module, b"vk_swiglu_backward_packed_device\0")?,
                local_attention_forward: symbol(module, b"vk_local_attention_forward\0")?,
                local_attention_backward: symbol(module, b"vk_local_attention_backward\0")?,
                local_attention_forward_device: symbol(module, b"vk_local_attention_forward_device\0")?,
                local_attention_backward_device: symbol(module, b"vk_local_attention_backward_device\0")?,
                adam_update_device: symbol(module, b"vk_adam_update_device\0")?,
                embedding_lookup_device: symbol(module, b"vk_embedding_lookup_device\0")?,
                add_scaled_device: symbol(module, b"vk_add_scaled_device\0")?,
                embedding_backward_device: symbol(module, b"vk_embedding_backward_device\0")?,
                optimizer_ops_self_test: symbol(module, b"vk_optimizer_ops_self_test\0")?,
                cross_entropy_device: symbol(module, b"vk_cross_entropy_device\0")?,
            })
        }
    }

    #[derive(Clone, Copy)]
    struct FfnCacheSlot {
        hat: H, rstd: H, norm_out: H, gate: H, up: H, act: H, rows_capacity: usize,
    }
    impl FfnCacheSlot {
        fn empty() -> Self {
            Self { hat: null_mut(), rstd: null_mut(), norm_out: null_mut(),
                gate: null_mut(), up: null_mut(), act: null_mut(), rows_capacity: 0 }
        }
    }

    #[derive(Clone, Copy)]
    struct AttentionCacheSlot {
        q: H, k: H, v: H, att: H,
        rows_capacity: usize,
        local: bool,
        ready: bool,
    }
    impl AttentionCacheSlot {
        fn empty(local: bool) -> Self {
            Self { q: null_mut(), k: null_mut(), v: null_mut(), att: null_mut(),
                rows_capacity: 0, local, ready: false }
        }
    }

    struct Gpu {
        _runtime_module: H,
        _cublas_module: H,
        _kernel_module: H,
        kernels: Option<Kernels>,
        cuda_free: CudaFree,
        cuda_malloc: CudaMalloc,
        cuda_memcpy_async: CudaMemcpyAsync,
        cuda_memset_async: CudaMemsetAsync,
        cuda_mem_get_info: CudaMemGetInfo,
        cuda_set_device: CudaSetDevice,
        cuda_stream_synchronize: CudaStreamSynchronize,
        cuda_stream_destroy: CudaStreamDestroy,
        cublas_destroy: CublasDestroy,
        cublas_sgemm: CublasSgemm,
        cublas_gemm_ex: Option<CublasGemmEx>,
        tensor_cores_enabled: bool,
        handle: H,
        stream: H,
        a: H,
        b: H,
        c: H,
        attn_probs: H,
        attn_scores: H,
        norm_rstd: H,
        weights: H,
        host_weights_ptr: usize,
        host_weights_len: usize,
        weights_valid: bool,
        host_weights_fully_synced: bool,
        adam_m: H,
        adam_v: H,
        adam_grad: H,
        adam_partials: H,
        adam_stats: H,
        adam_finite: H,
        adam_decay_ranges: H,
        adam_partial_count: usize,
        adam_state_valid: bool,
        adam_host_state_valid: bool,
        adam_grad_accum_active: bool,
        adam_grad_host_ptr: usize,
        out: Vec<f32>,
        out2: Vec<f32>,
        ffn_cache: Vec<FfnCacheSlot>,
        ffn_cache_count: usize,
        ffn_backward_cursor: usize,
        ffn_cache_enabled: bool,
        ffn_cache_logged: bool,
        attention_cache: Vec<AttentionCacheSlot>,
        attention_cache_enabled: bool,
        attention_cache_logged: bool,
        name: String,
    }
    unsafe impl Send for Gpu {}

    const MAX: usize = super::BLOCK * super::VOCAB; // 2048x8192 = 16 777 216 float32 (64 МиБ); покрывает logits и attention
    const MAX_ATTN: usize = (super::N_HEAD / super::N_KV) * super::BLOCK * super::BLOCK;
    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
    const CUBLAS_OP_N: i32 = 0;
    const CUBLAS_OP_T: i32 = 1;
    const CUDA_R_32F: i32 = 0;
    const CUBLAS_COMPUTE_32F_FAST_16F: i32 = 74;
    const CUBLAS_GEMM_DEFAULT: i32 = -1;

    fn release_ffn_slot(slot: FfnCacheSlot, cuda_free: CudaFree) {
        unsafe {
            for ptr in [slot.hat, slot.rstd, slot.norm_out, slot.gate, slot.up, slot.act] {
                if !ptr.is_null() { let _ = cuda_free(ptr); }
            }
        }
    }

    fn release_ffn_cache(g: &mut Gpu) {
        let free = g.cuda_free;
        for slot in g.ffn_cache.drain(..) { release_ffn_slot(slot, free); }
        g.ffn_cache_count = 0;
        g.ffn_backward_cursor = 0;
        g.ffn_cache_enabled = false;
    }

    fn allocate_ffn_slot(cuda_malloc: CudaMalloc, cuda_free: CudaFree, rows: usize)
        -> Result<FfnCacheSlot, String> {
        let n = rows.checked_mul(super::D).ok_or("FFN cache size overflow")?;
        let nf = rows.checked_mul(super::F).ok_or("FFN cache size overflow")?;
        let mut slot = FfnCacheSlot::empty();
        let result = unsafe {
            (|| -> Result<(), String> {
                slot.hat = alloc(cuda_malloc, n, "FFN cached RMSNorm hat")?;
                slot.rstd = alloc(cuda_malloc, rows, "FFN cached RMSNorm rstd")?;
                slot.norm_out = alloc(cuda_malloc, n, "FFN cached normalized input")?;
                slot.gate = alloc(cuda_malloc, nf, "FFN cached gate")?;
                slot.up = alloc(cuda_malloc, nf, "FFN cached up")?;
                slot.act = alloc(cuda_malloc, nf, "FFN cached SwiGLU activation")?;
                Ok(())
            })()
        };
        if let Err(error) = result {
            release_ffn_slot(slot, cuda_free);
            return Err(error);
        }
        slot.rows_capacity = rows;
        Ok(slot)
    }

    fn ensure_ffn_cache(g: &mut Gpu, rows: usize) -> Result<(), String> {
        let passes = super::N_LAYER * super::LOOP;
        if g.ffn_cache.len() != passes {
            release_ffn_cache(g);
            g.ffn_cache = (0..passes).map(|_| FfnCacheSlot::empty()).collect();
        }
        let malloc = g.cuda_malloc;
        let free = g.cuda_free;
        for index in 0..passes {
            if g.ffn_cache[index].rows_capacity < rows {
                let replacement = match allocate_ffn_slot(malloc, free, rows) {
                    Ok(slot) => slot,
                    Err(error) => { release_ffn_cache(g); return Err(error); }
                };
                let old = std::mem::replace(&mut g.ffn_cache[index], replacement);
                release_ffn_slot(old, free);
            }
        }
        Ok(())
    }

    pub fn reset_ffn_cache(rows: usize) {
        let Some(workers) = get() else { return; };
        let Some(lock) = workers.first() else { return; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        g.ffn_cache_count = 0;
        g.ffn_backward_cursor = 0;
        g.ffn_cache_enabled = false;
        if rows == 0 || rows > super::BLOCK || !g.adam_grad_accum_active {
            if !g.ffn_cache.is_empty() { release_ffn_cache(g); }
            return;
        }

        let mode = std::env::var("VERTYSHKA_FFN_DEVICE_CACHE")
            .unwrap_or_else(|_| "auto".to_string());
        if mode == "0" || mode.eq_ignore_ascii_case("false") || mode.eq_ignore_ascii_case("off") {
            if !g.ffn_cache.is_empty() { release_ffn_cache(g); }
            return;
        }
        let force = mode == "1" || mode.eq_ignore_ascii_case("true") || mode.eq_ignore_ascii_case("on");
        if !force && !g.tensor_cores_enabled {
            if !g.ffn_cache.is_empty() { release_ffn_cache(g); }
            return;
        }

        let passes = super::N_LAYER * super::LOOP;
        let cache_ready = g.ffn_cache.len() == passes && g.ffn_cache.iter().all(|slot| {
            slot.rows_capacity >= rows
                && !slot.hat.is_null() && !slot.rstd.is_null() && !slot.norm_out.is_null()
                && !slot.gate.is_null() && !slot.up.is_null() && !slot.act.is_null()
        });
        // Reuse an already allocated cache across all four gradient-accumulation
        // micro-batches. cudaMemGetInfo reports only *free* memory, so comparing it
        // against the full cache requirement again would double-count its allocation.
        if cache_ready {
            g.ffn_cache_enabled = true;
            if !g.ffn_cache_logged {
                let n = rows.saturating_mul(super::D);
                let nf = rows.saturating_mul(super::F);
                let required = passes.saturating_mul(
                    2usize.saturating_mul(n).saturating_add(rows)
                        .saturating_add(3usize.saturating_mul(nf))
                ).saturating_mul(4);
                eprintln!("FFN device-resident cache: ON ({} passes, {:.0} MiB reserved)",
                    passes, required as f64 / (1024.0 * 1024.0));
                g.ffn_cache_logged = true;
            }
            return;
        }

        // A cache with the wrong sequence length is replaced atomically from the
        // caller's point of view: free it before checking the free-memory budget.
        if !g.ffn_cache.is_empty() { release_ffn_cache(g); }

        let n = rows.saturating_mul(super::D);
        let nf = rows.saturating_mul(super::F);
        let required = passes.saturating_mul(
            2usize.saturating_mul(n).saturating_add(rows)
                .saturating_add(3usize.saturating_mul(nf))
        ).saturating_mul(4);
        let mut free_bytes = 0usize;
        let mut _total_bytes = 0usize;
        if unsafe { (g.cuda_mem_get_info)(&mut free_bytes, &mut _total_bytes) } != 0 { return; }

        // Auto mode is T4/Tensor-Core oriented and leaves 2 GiB free for the rest
        // of the model. Explicit opt-in still keeps at least 512 MiB of headroom.
        let reserve = if force { 512usize * 1024 * 1024 } else { 2usize * 1024 * 1024 * 1024 };
        if free_bytes < required.saturating_add(reserve) { return; }
        if let Err(error) = ensure_ffn_cache(g, rows) {
            if !g.ffn_cache_logged {
                eprintln!("FFN device cache disabled (allocation failed): {}", error);
                g.ffn_cache_logged = true;
            }
            return;
        }
        g.ffn_cache_enabled = true;
        if !g.ffn_cache_logged {
            eprintln!("FFN device-resident cache: ON ({} passes, {:.0} MiB reserved)",
                passes, required as f64 / (1024.0 * 1024.0));
            g.ffn_cache_logged = true;
        }
    }

    pub fn begin_ffn_backward() -> bool {
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.ffn_cache_enabled || !g.adam_grad_accum_active { return false; }
        if g.ffn_cache_count != super::N_LAYER * super::LOOP {
            mark_ffn_cache_failure("FFN cache count does not match the shared-loop layer count");
            return false;
        }
        g.ffn_backward_cursor = g.ffn_cache_count;
        true
    }


    fn release_attention_slot(slot: AttentionCacheSlot, cuda_free: CudaFree) {
        unsafe {
            for ptr in [slot.q, slot.k, slot.v, slot.att] {
                if !ptr.is_null() { let _ = cuda_free(ptr); }
            }
        }
    }

    fn release_attention_cache(g: &mut Gpu) {
        let free = g.cuda_free;
        for slot in g.attention_cache.drain(..) { release_attention_slot(slot, free); }
        g.attention_cache_enabled = false;
    }

    fn allocate_attention_slot(cuda_malloc: CudaMalloc, cuda_free: CudaFree,
        rows: usize, local: bool) -> Result<AttentionCacheSlot, String> {
        let qn = rows.checked_mul(super::D).ok_or("attention Q cache size overflow")?;
        let kn = rows.checked_mul(super::KV).ok_or("attention KV cache size overflow")?;
        let attn = if local {
            super::N_HEAD.checked_mul(super::BLOCK)
                .and_then(|x| x.checked_mul(super::WINDOW))
                .ok_or("local attention map cache size overflow")?
        } else { 0 };
        let mut slot = AttentionCacheSlot::empty(local);
        let result = unsafe {
            (|| -> Result<(), String> {
                slot.q = alloc(cuda_malloc, qn, "attention cached Q")?;
                slot.k = alloc(cuda_malloc, kn, "attention cached K")?;
                slot.v = alloc(cuda_malloc, kn, "attention cached V")?;
                if local { slot.att = alloc(cuda_malloc, attn, "attention cached local map")?; }
                Ok(())
            })()
        };
        if let Err(error) = result { release_attention_slot(slot, cuda_free); return Err(error); }
        slot.rows_capacity = rows;
        Ok(slot)
    }

    fn ensure_attention_cache(g: &mut Gpu, rows: usize) -> Result<(), String> {
        let passes = super::N_LAYER * super::LOOP;
        if g.attention_cache.len() != passes {
            release_attention_cache(g);
            g.attention_cache = (0..passes)
                .map(|pass| AttentionCacheSlot::empty(super::is_local(pass % super::N_LAYER)))
                .collect();
        }
        let malloc = g.cuda_malloc;
        let free = g.cuda_free;
        for pass in 0..passes {
            let local = super::is_local(pass % super::N_LAYER);
            let slot = g.attention_cache[pass];
            if slot.rows_capacity < rows || slot.local != local
                || slot.q.is_null() || slot.k.is_null() || slot.v.is_null()
                || (local && slot.att.is_null()) {
                let replacement = match allocate_attention_slot(malloc, free, rows, local) {
                    Ok(slot) => slot,
                    Err(error) => { release_attention_cache(g); return Err(error); }
                };
                let old = std::mem::replace(&mut g.attention_cache[pass], replacement);
                release_attention_slot(old, free);
            }
        }
        Ok(())
    }

    fn attention_cache_required(rows: usize) -> Option<usize> {
        let passes = super::N_LAYER * super::LOOP;
        let qn = rows.checked_mul(super::D)?;
        let kn = rows.checked_mul(super::KV)?;
        let local_attn = super::N_HEAD.checked_mul(super::BLOCK)?.checked_mul(super::WINDOW)?;
        let mut floats = 0usize;
        for pass in 0..passes {
            let local = super::is_local(pass % super::N_LAYER);
            floats = floats.checked_add(qn.checked_add(kn.checked_mul(2)?)?
                .checked_add(if local { local_attn } else { 0 })?)?;
        }
        floats.checked_mul(4)
    }

    fn mark_attention_cache_failure(reason: &str) {
        if !GPU_EXECUTION_FAILED.swap(true, Ordering::Relaxed) {
            eprintln!("CUDA attention cache failed: {}; optimizer step is cancelled.", reason);
        }
    }

    pub fn reset_attention_cache(rows: usize) {
        let Some(workers) = get() else { return; };
        let Some(lock) = workers.first() else { return; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        g.attention_cache_enabled = false;
        if rows == 0 || rows > super::BLOCK || !g.adam_grad_accum_active {
            if !g.attention_cache.is_empty() { release_attention_cache(g); }
            return;
        }
        let mode = std::env::var("VERTYSHKA_ATTN_DEVICE_CACHE").unwrap_or_else(|_| "auto".to_string());
        if mode == "0" || mode.eq_ignore_ascii_case("false") || mode.eq_ignore_ascii_case("off") {
            if !g.attention_cache.is_empty() { release_attention_cache(g); }
            return;
        }
        let force = mode == "1" || mode.eq_ignore_ascii_case("true") || mode.eq_ignore_ascii_case("on");
        if !force && !g.tensor_cores_enabled {
            if !g.attention_cache.is_empty() { release_attention_cache(g); }
            return;
        }
        let passes = super::N_LAYER * super::LOOP;
        let ready_alloc = g.attention_cache.len() == passes
            && g.attention_cache.iter().enumerate().all(|(pass, slot)| {
                let local = super::is_local(pass % super::N_LAYER);
                slot.rows_capacity >= rows && slot.local == local
                    && !slot.q.is_null() && !slot.k.is_null() && !slot.v.is_null()
                    && (!local || !slot.att.is_null())
            });
        if ready_alloc {
            for slot in &mut g.attention_cache { slot.ready = false; }
            g.attention_cache_enabled = true;
            if !g.attention_cache_logged {
                if let Some(bytes) = attention_cache_required(rows) {
                    eprintln!("Attention device-resident cache: ON ({} passes, {:.0} MiB; global P recomputed in backward)",
                        passes, bytes as f64 / (1024.0 * 1024.0));
                }
                g.attention_cache_logged = true;
            }
            return;
        }
        if !g.attention_cache.is_empty() { release_attention_cache(g); }
        let Some(required) = attention_cache_required(rows) else { return; };
        let mut free_bytes = 0usize;
        let mut _total_bytes = 0usize;
        if unsafe { (g.cuda_mem_get_info)(&mut free_bytes, &mut _total_bytes) } != 0 { return; }
        // FFN cache is already allocated; keep 2 GiB for the remainder of the graph.
        let reserve = if force { 512usize * 1024 * 1024 } else { 2usize * 1024 * 1024 * 1024 };
        if free_bytes < required.saturating_add(reserve) { return; }
        if let Err(error) = ensure_attention_cache(g, rows) {
            if !g.attention_cache_logged {
                eprintln!("Attention device cache disabled (allocation failed): {}", error);
                g.attention_cache_logged = true;
            }
            return;
        }
        g.attention_cache_enabled = true;
        if !g.attention_cache_logged {
            eprintln!("Attention device-resident cache: ON ({} passes, {:.0} MiB; global P recomputed in backward)",
                passes, required as f64 / (1024.0 * 1024.0));
            g.attention_cache_logged = true;
        }
    }

    pub fn attention_cache_enabled(pass: usize) -> bool {
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.attention_cache_enabled && pass < g.attention_cache.len()
    }

    pub fn begin_attention_backward() -> bool {
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.attention_cache_enabled { return false; }
        if g.attention_cache.iter().any(|slot| !slot.ready) {
            mark_attention_cache_failure("not every attention pass populated its device cache");
            return false;
        }
        true
    }

    static GPU: OnceLock<Option<Vec<Mutex<Gpu>>>> = OnceLock::new();
    static GEMM_COUNT: AtomicU64 = AtomicU64::new(0);
    static GEMM_NANOS: AtomicU64 = AtomicU64::new(0);
    static KERNEL_NANOS: AtomicU64 = AtomicU64::new(0);
    static PIPELINE_NANOS: AtomicU64 = AtomicU64::new(0);
    static PIPELINE_COUNT: AtomicU64 = AtomicU64::new(0);
    // Transfer counters include standalone native kernels and fused GPU pipelines.
    static H2D_BYTES: AtomicU64 = AtomicU64::new(0);
    static D2H_BYTES: AtomicU64 = AtomicU64::new(0);
    static STREAM_SYNCS: AtomicU64 = AtomicU64::new(0);
    static WEIGHT_UPLOADS: AtomicU64 = AtomicU64::new(0);
    static LINEAR_CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
    static LINEAR_BACKWARD_CPU_FALLBACKS: AtomicU64 = AtomicU64::new(0);
    static GPU_EXECUTION_FAILED: AtomicBool = AtomicBool::new(false);

    pub fn strict_cuda() -> bool {
        // CUDA builds are strict by default. Only an explicit value of "0" opts out.
        std::env::var("VERTYSHKA_REQUIRE_CUDA_KERNELS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    }

    fn mark_cuda_failure(reason: &str) {
        if strict_cuda() && !GPU_EXECUTION_FAILED.swap(true, Ordering::Relaxed) {
            eprintln!("\nCUDA strict mode: {}. Этот шаг будет отменён до Adam update.", reason);
        }
    }

    fn mark_ffn_cache_failure(reason: &str) {
        if !GPU_EXECUTION_FAILED.swap(true, Ordering::Relaxed) {
            eprintln!("CUDA FFN cache failed: {}; optimizer step is cancelled.", reason);
        }
    }

    thread_local! { static WORKER: Cell<usize> = const { Cell::new(0) }; }

    fn status(code: i32, what: &str) -> Result<(), String> {
        if code == 0 { Ok(()) } else { Err(format!("{} вернул код {}", what, code)) }
    }

    unsafe fn symbol<T: Copy>(module: H, name: &'static [u8]) -> Result<T, String> {
        let p = get_proc_address(module, name.as_ptr().cast());
        if p.is_null() {
            return Err(format!("в CUDA DLL нет символа {}", CStr::from_bytes_until_nul(name).unwrap().to_string_lossy()));
        }
        // В Windows x64 указатель на функцию имеет тот же размер, что и указатель данных.
        Ok(std::mem::transmute_copy(&p))
    }

    unsafe fn alloc_bytes(f: CudaMalloc, bytes: usize, label: &str) -> Result<H, String> {
        let mut p = null_mut();
        status(f(&mut p, bytes), "cudaMalloc")?;
        if p.is_null() { return Err(format!("cudaMalloc вернул пустой буфер {}", label)); }
        Ok(p)
    }

    unsafe fn alloc(f: CudaMalloc, len: usize, label: &str) -> Result<H, String> {
        let bytes = len.checked_mul(4).ok_or("переполнение размера CUDA-буфера")?;
        alloc_bytes(f, bytes, label)
    }

    unsafe fn init() -> Result<Vec<Mutex<Gpu>>, String> {
        // Сопоставляем runtime и cuBLAS одной версии. Никакого OpenCL здесь нет.
        #[cfg(windows)]
        let pairs = [
            ("cudart64_13.dll", "cublas64_13.dll", "CUDA 13"),
            ("cudart64_12.dll", "cublas64_12.dll", "CUDA 12"),
            ("cudart64_110.dll", "cublas64_11.dll", "CUDA 11"),
            ("cudart64_102.dll", "cublas64_10.dll", "CUDA 10.2"),
            ("cudart64_101.dll", "cublas64_10.dll", "CUDA 10.1"),
        ];
        #[cfg(target_os = "linux")]
        let pairs = [
            ("libcudart.so", "libcublas.so", "CUDA (Linux)"),
            ("libcudart.so.13", "libcublas.so.13", "CUDA 13"),
            ("libcudart.so.12", "libcublas.so.12", "CUDA 12"),
            ("libcudart.so.11.0", "libcublas.so.11", "CUDA 11"),
            ("libcudart.so.10.2", "libcublas.so.10", "CUDA 10.2"),
        ];
        let mut loaded = None;
        for (rt_name, blas_name, version) in pairs {
            let rt = library(rt_name);
            if rt.is_null() { continue; }
            let blas = library(blas_name);
            if blas.is_null() { free_library(rt); continue; }
            loaded = Some((rt, blas, version));
            break;
        }
        let (runtime_module, cublas_module, version) = loaded.ok_or_else(||
            "не найдены совместимые CUDA Runtime и cuBLAS библиотеки (cudart/cublas). Установи CUDA Toolkit/runtime с cuBLAS и добавь каталог библиотек в LD_LIBRARY_PATH".to_string())?;

        let cuda_malloc = symbol::<CudaMalloc>(runtime_module, b"cudaMalloc\0")?;
        let cuda_free = symbol::<CudaFree>(runtime_module, b"cudaFree\0")?;
        let cuda_memcpy_async = symbol::<CudaMemcpyAsync>(runtime_module, b"cudaMemcpyAsync\0")?;
        let cuda_memset_async = symbol::<CudaMemsetAsync>(runtime_module, b"cudaMemsetAsync\0")?;
        let cuda_mem_get_info = symbol::<CudaMemGetInfo>(runtime_module, b"cudaMemGetInfo\0")?;
        let cuda_get_device_count = symbol::<CudaGetDeviceCount>(runtime_module, b"cudaGetDeviceCount\0")?;
        let cuda_set_device = symbol::<CudaSetDevice>(runtime_module, b"cudaSetDevice\0")?;
        let cuda_stream_create = symbol::<CudaStreamCreate>(runtime_module, b"cudaStreamCreateWithFlags\0")?;
        let cuda_stream_synchronize = symbol::<CudaStreamSynchronize>(runtime_module, b"cudaStreamSynchronize\0")?;
        let cuda_stream_destroy = symbol::<CudaStreamDestroy>(runtime_module, b"cudaStreamDestroy\0")?;
        let cublas_create = symbol::<CublasCreate>(cublas_module, b"cublasCreate_v2\0")?;
        let cublas_set_stream = symbol::<CublasSetStream>(cublas_module, b"cublasSetStream_v2\0")?;
        let cublas_destroy = symbol::<CublasDestroy>(cublas_module, b"cublasDestroy_v2\0")?;
        let cublas_sgemm = symbol::<CublasSgemm>(cublas_module, b"cublasSgemm_v2\0")?;
        // cuBLAS 11+ exposes GemmEx. Inputs/weights/outputs stay FP32 in memory;
        // FAST_16F lets T4 Tensor Cores use FP16 multiply with FP32 accumulation.
        // Fall back to the exact FP32 SGEMM path if the symbol/mode is unavailable.
        let cublas_gemm_ex = symbol::<CublasGemmEx>(cublas_module, b"cublasGemmEx\0").ok();
        // Compute capability alone is not enough: GTX 16xx are Turing but lack Tensor Cores.
        // Missing nvidia-smi or an unknown GPU name is handled conservatively as FP32 SGEMM.
        let gpu_name = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|names| names.lines().next().map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned));
        let tensor_core_device = gpu_name.as_deref().map(super::supports_tensor_cores).unwrap_or(false);
        let tensor_cores_enabled = cublas_gemm_ex.is_some()
            && tensor_core_device
            && !std::env::var("VERTYSHKA_FP32_ONLY")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);

        // Load native kernels for math that was previously implemented as CPU scalar loops.
        let kernel_path = std::env::var("VERTYSHKA_CUDA_KERNELS")
            .unwrap_or_else(|_| {
                if cfg!(target_os = "windows") {
                    "vert_cuda_kernels.dll".to_string()
                } else if cfg!(target_os = "macos") {
                    "libvert_cuda_kernels.dylib".to_string()
                } else {
                    "libvert_cuda_kernels.so".to_string()
                }
            });
        let loaded_kernels = library(&kernel_path);
        let (kernel_module, kernels) = if loaded_kernels.is_null() {
            (null_mut(), None)
        } else {
            match Kernels::load(loaded_kernels) {
                Ok(k) => (loaded_kernels, Some(k)),
                Err(e) => {
                    eprintln!("Не загрузил native CUDA kernels из {}: {}", kernel_path, e);
                    free_library(loaded_kernels);
                    (null_mut(), None)
                }
            }
        };
        if kernels.is_none() {
            eprintln!("Внимание: native CUDA kernels не загружены; часть вычислений останется на CPU.");
        }

        let mut count = 0i32;
        status(cuda_get_device_count(&mut count), "cudaGetDeviceCount")?;
        if count <= 0 { return Err("CUDA не обнаружила NVIDIA GPU".to_string()); }
        status(cuda_set_device(0), "cudaSetDevice(0)")?;

        // Один общий cuBLAS handle, stream и комплект буферов.
        // Четыре CPU-воркера параллельно готовят окна и градиенты, а GPU-команды
        // проходят через одну защищённую очередь. Так уменьшается расход VRAM.
        let kernels_enabled = kernels.is_some();
        let mut workers = Vec::with_capacity(1);
        for _ in 0..1 {
            let mut handle = null_mut();
            status(cublas_create(&mut handle), "cublasCreate_v2")?;
            let mut stream = null_mut();
            if let Err(e) = status(cuda_stream_create(&mut stream, 1), "cudaStreamCreateWithFlags") {
                let _ = cublas_destroy(handle);
                return Err(e);
            }
            if let Err(e) = status(cublas_set_stream(handle, stream), "cublasSetStream_v2") {
                let _ = cuda_stream_destroy(stream);
                let _ = cublas_destroy(handle);
                return Err(e);
            }
            let a = match alloc(cuda_malloc, MAX, "A") {
                Ok(v) => v,
                Err(e) => { let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle); return Err(e); }
            };
            let b = match alloc(cuda_malloc, MAX, "B") {
                Ok(v) => v,
                Err(e) => { let _ = cuda_free(a); let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle); return Err(e); }
            };
            let c = match alloc(cuda_malloc, MAX, "C") {
                Ok(v) => v,
                Err(e) => { let _ = cuda_free(a); let _ = cuda_free(b); let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle); return Err(e); }
            };
            let attn_probs = match alloc(cuda_malloc, MAX_ATTN, "global attention probabilities") {
                Ok(v) => v,
                Err(e) => {
                    let _ = cuda_free(a); let _ = cuda_free(b); let _ = cuda_free(c);
                    let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle);
                    return Err(format!("не удалось выделить буфер attention probabilities: {}", e));
                }
            };
            let attn_scores = match alloc(cuda_malloc, MAX_ATTN, "global attention scores") {
                Ok(v) => v,
                Err(e) => {
                    let _ = cuda_free(a); let _ = cuda_free(b); let _ = cuda_free(c);
                    let _ = cuda_free(attn_probs); let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle);
                    return Err(format!("не удалось выделить буфер attention scores: {}", e));
                }
            };
            let norm_rstd = match alloc(cuda_malloc, super::BLOCK, "FFN RMSNorm inverse RMS") {
                Ok(v) => v,
                Err(e) => {
                    let _ = cuda_free(a); let _ = cuda_free(b); let _ = cuda_free(c);
                    let _ = cuda_free(attn_probs); let _ = cuda_free(attn_scores);
                    let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle);
                    return Err(format!("не удалось выделить FFN RMSNorm buffer: {}", e));
                }
            };
            let weights = match alloc(cuda_malloc, super::TOTAL, "model weights") {
                Ok(v) => v,
                Err(e) => {
                    let _ = cuda_free(a); let _ = cuda_free(b); let _ = cuda_free(c);
                    let _ = cuda_free(attn_probs); let _ = cuda_free(attn_scores); let _ = cuda_free(norm_rstd);
                    let _ = cuda_stream_destroy(stream); let _ = cublas_destroy(handle);
                    return Err(format!("не удалось разместить веса модели на GPU ({} МиБ): {}", super::TOTAL * 4 / (1024 * 1024), e));
                }
            };
            workers.push(Mutex::new(Gpu {
                _runtime_module: runtime_module, _cublas_module: cublas_module,
                _kernel_module: kernel_module, kernels,
                cuda_free, cuda_malloc, cuda_memcpy_async, cuda_memset_async, cuda_mem_get_info, cuda_set_device,
                cuda_stream_synchronize, cuda_stream_destroy, cublas_destroy, cublas_sgemm,
                cublas_gemm_ex, tensor_cores_enabled,
                handle, stream, a, b, c, attn_probs, attn_scores, norm_rstd, weights,
                host_weights_ptr: 0, host_weights_len: 0, weights_valid: false,
                host_weights_fully_synced: true,
                adam_m: null_mut(), adam_v: null_mut(), adam_grad: null_mut(),
                adam_partials: null_mut(), adam_stats: null_mut(), adam_finite: null_mut(),
                adam_decay_ranges: null_mut(), adam_partial_count: 0, adam_state_valid: false,
                adam_host_state_valid: true,
                adam_grad_accum_active: false, adam_grad_host_ptr: 0,
                out: vec![0.0; MAX],
                out2: vec![0.0; MAX],
                ffn_cache: Vec::new(),
                ffn_cache_count: 0,
                ffn_backward_cursor: 0,
                ffn_cache_enabled: false,
                ffn_cache_logged: false,
                attention_cache: Vec::new(),
                attention_cache_enabled: false,
                attention_cache_logged: false,
                name: format!("NVIDIA CUDA/cuBLAS {} ({} устройств; {}; native CUDA kernels {})",
                    version, count,
                    if tensor_cores_enabled { "Tensor Cores FAST_16F; FP32 storage/accumulation" } else { "FP32 SGEMM fallback" },
                    if kernels_enabled { "ON" } else { "OFF (CPU fallback)" }),
            }));
        }
        Ok(workers)
    }

    fn get() -> Option<&'static [Mutex<Gpu>]> {
        GPU.get_or_init(|| {
            if std::env::var("CPU").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false) {
                if strict_cuda() {
                    GPU_EXECUTION_FAILED.store(true, Ordering::Relaxed);
                    eprintln!("CUDA strict mode: переменная CPU=1 запрещает GPU; CPU fallback отключён.");
                }
                return None;
            }
            match unsafe { init() } {
                Ok(g) => Some(g),
                Err(e) => {
                    if strict_cuda() {
                        GPU_EXECUTION_FAILED.store(true, Ordering::Relaxed);
                        eprintln!("CUDA strict mode: инициализация GPU завершилась ошибкой: {}. CPU fallback запрещён.", e);
                    } else {
                        eprintln!("CUDA недоступна ({}), использую CPU", e);
                    }
                    None
                }
            }
        }).as_ref().map(|v| v.as_slice())
    }

    pub fn clear_execution_failed() {
        GPU_EXECUTION_FAILED.store(false, Ordering::Relaxed);
    }

    pub fn execution_failed() -> bool {
        GPU_EXECUTION_FAILED.load(Ordering::Relaxed)
    }

    fn with_kernels<F>(call: F) -> bool
    where F: FnOnce(&Kernels) -> bool {
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(kernels) = guard.kernels.as_ref() else { return false; };
        let started = std::time::Instant::now();
        let ok = call(kernels);
        if ok {
            KERNEL_NANOS.fetch_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        } else {
            mark_cuda_failure("native CUDA kernel вернул ошибку");
        }
        ok
    }

    pub fn kernels_available() -> bool {
        get().and_then(|workers| workers.first())
            .map(|lock| lock.lock().unwrap_or_else(|e| e.into_inner()).kernels.is_some())
            .unwrap_or(false)
    }

    pub fn optimizer_ops_self_test() -> Result<(), String> {
        let mut code = -1i32;
        let ok = with_kernels(|kernels| {
            code = unsafe { (kernels.optimizer_ops_self_test)() };
            code == 0
        });
        if ok { Ok(()) }
        else { Err(format!("CUDA Adam/embedding kernel self-test вернул код {}", code)) }
    }

    pub fn kernel_seconds() -> f32 {
        KERNEL_NANOS.load(Ordering::Relaxed) as f32 * 1e-9
    }
    pub fn pipeline_seconds() -> f32 {
        PIPELINE_NANOS.load(Ordering::Relaxed) as f32 * 1e-9
    }
    pub fn pipeline_count() -> u64 { PIPELINE_COUNT.load(Ordering::Relaxed) }

    fn record_kernel_io(h2d_bytes: usize, d2h_bytes: usize) {
        H2D_BYTES.fetch_add(h2d_bytes as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add(d2h_bytes as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
    }

    fn record_pipeline_io(h2d_bytes: usize, d2h_bytes: usize, elapsed: std::time::Duration) {
        H2D_BYTES.fetch_add(h2d_bytes as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add(d2h_bytes as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        PIPELINE_NANOS.fetch_add(elapsed.as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        PIPELINE_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub fn causal_softmax(scores: &mut [f32], rows: usize, seq: usize, scale: f32) -> bool {
        if rows == 0 || seq == 0 || scores.len() < rows.saturating_mul(seq) { return false; }
        let n = rows * seq;
        let mut out = scores[..n].to_vec();
        let ok = with_kernels(|k| unsafe {
            (k.causal_softmax)(out.as_mut_ptr(), rows as i32, seq as i32, scale) == 0
        });
        if ok {
            scores[..n].copy_from_slice(&out);
            record_kernel_io(n * 4, n * 4);
        }
        ok
    }

    pub fn attention_softmax_backward(prob: &[f32], dscore: &[f32], ds: &mut [f32],
        rows: usize, seq: usize, scale: f32) -> bool {
        if rows == 0 || seq == 0 { return false; }
        let Some(n) = rows.checked_mul(seq) else { return false; };
        if prob.len() < n || dscore.len() < n || ds.len() < n { return false; }
        let mut out = ds[..n].to_vec();
        let ok = with_kernels(|k| unsafe {
            (k.attention_softmax_backward)(prob.as_ptr(), dscore.as_ptr(), out.as_mut_ptr(),
                rows as i32, seq as i32, scale) == 0
        });
        if ok {
            ds[..n].copy_from_slice(&out);
            record_kernel_io(3 * n * 4, n * 4);
        }
        ok
    }

    pub fn rmsnorm(gamma: &[f32], x: &[f32], hat: &mut [f32], rstd: &mut [f32], y: &mut [f32]) -> bool {
        let dim = gamma.len();
        if dim == 0 || x.len() % dim != 0 { return false; }
        let rows = x.len() / dim;
        if hat.len() < x.len() || y.len() < x.len() || rstd.len() < rows { return false; }
        let ok = with_kernels(|k| unsafe {
            (k.rmsnorm)(x.as_ptr(), gamma.as_ptr(), hat.as_mut_ptr(), rstd.as_mut_ptr(),
                y.as_mut_ptr(), rows as i32, dim as i32, super::NORM_EPS) == 0
        });
        if ok { record_kernel_io((x.len() + dim) * 4, (2 * x.len() + rows) * 4); }
        ok
    }

    pub fn rmsnorm_back(gamma: &[f32], grad: &mut [f32], hat: &[f32], rstd: &[f32],
        dy: &[f32], dx: &mut [f32]) -> bool {
        let dim = gamma.len();
        if dim == 0 || dy.len() % dim != 0 { return false; }
        let rows = dy.len() / dim;
        if grad.len() < dim || hat.len() < dy.len() || rstd.len() < rows || dx.len() < dy.len() { return false; }
        let mut grad_out = vec![0.0f32; dim];
        let mut dx_out = dx.to_vec();
        let ok = with_kernels(|k| unsafe {
            (k.rmsnorm_back)(gamma.as_ptr(), grad.as_ptr(), hat.as_ptr(), rstd.as_ptr(),
                dy.as_ptr(), dx_out.as_mut_ptr(), grad_out.as_mut_ptr(), rows as i32, dim as i32) == 0
        });
        if ok {
            dx.copy_from_slice(&dx_out);
            grad[..dim].copy_from_slice(&grad_out);
            record_kernel_io((2 * dim + 3 * dy.len() + rows) * 4, (dy.len() + dim) * 4);
        }
        ok
    }

    pub fn rope(x: &mut [f32], table: &[(f32, f32)], heads: usize, dim: usize, sign: f32) -> bool {
        if heads == 0 || dim == 0 || x.len() % (heads * dim) != 0 { return false; }
        let tokens = x.len() / (heads * dim);
        if table.len() < tokens * dim / 2 { return false; }
        // Flatten tuple pairs explicitly: Rust tuple layout is not a C ABI contract.
        let mut flat_table = Vec::with_capacity(table.len() * 2);
        for &(cos, sin) in table.iter() {
            flat_table.push(cos);
            flat_table.push(sin);
        }
        let mut out = x.to_vec();
        let ok = with_kernels(|k| unsafe {
            (k.rope)(out.as_mut_ptr(), flat_table.as_ptr(), tokens as i32,
                heads as i32, dim as i32, sign) == 0
        });
        if ok {
            x.copy_from_slice(&out);
            record_kernel_io((x.len() + flat_table.len()) * 4, x.len() * 4);
        }
        ok
    }

    pub fn cross_entropy_masked(logits: &[f32], targets: &[usize], dl: &mut [f32],
        mask: &[f32], weight: f32) -> Option<f32> {
        let rows = targets.len();
        let vocab = super::VOCAB;
        if rows == 0 || logits.len() < rows * vocab || dl.len() < rows * vocab || mask.len() < rows {
            return None;
        }
        let mut target_i32 = Vec::with_capacity(rows);
        let mut masks = Vec::with_capacity(rows);
        for i in 0..rows {
            let y = targets[i];
            let m = mask[i].clamp(0.0, 1.0);
            target_i32.push(if y < vocab { y as i32 } else { 0 });
            masks.push(if y < vocab { m } else { 0.0 });
        }
        let active: f32 = masks.iter().sum();
        if active <= 0.0 {
            dl[..rows*vocab].fill(0.0);
            return Some(0.0);
        }
        let mut row_loss = vec![0.0f32; rows];
        let ok = with_kernels(|k| unsafe {
            (k.cross_entropy)(logits.as_ptr(), target_i32.as_ptr(), masks.as_ptr(),
                dl.as_mut_ptr(), row_loss.as_mut_ptr(), rows as i32, vocab as i32,
                active, weight) == 0
        });
        if !ok || row_loss.iter().any(|v| !v.is_finite()) { return None; }
        record_kernel_io((rows * vocab + 2 * rows) * 4, (rows * vocab + rows) * 4);
        let loss: f32 = row_loss.iter().sum();
        if !loss.is_finite() { None } else { Some(loss / active) }
    }

    pub fn swiglu_forward(gate: &[f32], up: &[f32], act: &mut [f32], clamp: f32) -> bool {
        let n = gate.len().min(up.len()).min(act.len());
        let ok = with_kernels(|k| unsafe {
            (k.swiglu_forward)(gate.as_ptr(), up.as_ptr(), act.as_mut_ptr(), n, clamp) == 0
        });
        if ok { record_kernel_io(2 * n * 4, n * 4); }
        ok
    }

    pub fn swiglu_backward(dact: &[f32], gate: &[f32], up: &[f32],
        dgate: &mut [f32], dup: &mut [f32], clamp: f32) -> bool {
        let n = dact.len().min(gate.len()).min(up.len()).min(dgate.len()).min(dup.len());
        let ok = with_kernels(|k| unsafe {
            (k.swiglu_backward)(dact.as_ptr(), gate.as_ptr(), up.as_ptr(),
                dgate.as_mut_ptr(), dup.as_mut_ptr(), n, clamp) == 0
        });
        if ok { record_kernel_io(3 * n * 4, 2 * n * 4); }
        ok
    }


    pub fn local_attention_forward_cached(q: &[f32], k: &[f32], v: &[f32], ao: &mut [f32],
        t: usize, scale: f32, pass: usize) -> bool {
        let (Some(qn), Some(kn)) = (t.checked_mul(super::D), t.checked_mul(super::KV)) else {
            mark_attention_cache_failure("local forward size overflow"); return false;
        };
        if t == 0 || t > super::BLOCK || q.len() < qn || k.len() < kn || v.len() < kn || ao.len() < qn {
            mark_attention_cache_failure("local forward tensor dimensions are invalid"); return false;
        }
        let Some(workers) = get() else { mark_attention_cache_failure("local cache CUDA context is unavailable"); return false; };
        let Some(lock) = workers.first() else { mark_attention_cache_failure("local cache worker is unavailable"); return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.attention_cache_enabled || pass >= g.attention_cache.len() || !g.attention_cache[pass].local {
            mark_attention_cache_failure("local cache slot is unavailable"); return false;
        }
        let slot = g.attention_cache[pass];
        let Some(kernels) = g.kernels else { mark_attention_cache_failure("local device kernels are unavailable"); return false; };
        let started = std::time::Instant::now();
        let result = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(slot.q, q.as_ptr().cast(), qn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "local Q H2D")?;
                status((g.cuda_memcpy_async)(slot.k, k.as_ptr().cast(), kn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "local K H2D")?;
                status((g.cuda_memcpy_async)(slot.v, v.as_ptr().cast(), kn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "local V H2D")?;
                status((kernels.local_attention_forward_device)(
                    slot.q.cast(), slot.k.cast(), slot.v.cast(), slot.att.cast(), g.a.cast(),
                    t as i32, super::N_HEAD as i32, super::N_KV as i32, super::HD as i32,
                    super::BLOCK as i32, super::WINDOW as i32, scale, g.stream),
                    "local attention forward device")?;
                status((g.cuda_memcpy_async)(ao.as_mut_ptr().cast(), g.a.cast(), qn * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream),
                    "local attention output D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "local forward synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_attention_cache_failure(&format!("local forward: {}", error));
            return false;
        }
        g.attention_cache[pass].ready = true;
        record_pipeline_io((qn + 2 * kn) * 4, qn * 4, started.elapsed());
        true
    }

    pub fn local_attention_backward_cached(dout: &[f32], dq: &mut [f32], dk: &mut [f32],
        dv: &mut [f32], t: usize, scale: f32, pass: usize) -> bool {
        let (Some(qn), Some(kn)) = (t.checked_mul(super::D), t.checked_mul(super::KV)) else {
            mark_attention_cache_failure("local backward size overflow"); return false;
        };
        if t == 0 || t > super::BLOCK || dout.len() < qn || dq.len() < qn || dk.len() < kn || dv.len() < kn {
            mark_attention_cache_failure("local backward tensor dimensions are invalid"); return false;
        }
        let Some(workers) = get() else { mark_attention_cache_failure("local backward CUDA context is unavailable"); return false; };
        let Some(lock) = workers.first() else { mark_attention_cache_failure("local backward worker is unavailable"); return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.attention_cache_enabled || pass >= g.attention_cache.len()
            || !g.attention_cache[pass].local || !g.attention_cache[pass].ready {
            mark_attention_cache_failure("local backward cache slot is not ready"); return false;
        }
        let slot = g.attention_cache[pass];
        let Some(kernels) = g.kernels else { mark_attention_cache_failure("local backward kernels are unavailable"); return false; };
        let started = std::time::Instant::now();
        let result = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(g.a, dout.as_ptr().cast(), qn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "local dO H2D")?;
                status((kernels.local_attention_backward_device)(
                    slot.q.cast(), slot.k.cast(), slot.v.cast(), slot.att.cast(),
                    g.a.cast(), g.attn_scores.cast(), g.b.cast(), g.c.cast(), g.attn_probs.cast(),
                    t as i32, super::N_HEAD as i32, super::N_KV as i32, super::HD as i32,
                    super::BLOCK as i32, super::WINDOW as i32, scale, g.stream),
                    "local attention backward device")?;
                status((g.cuda_memcpy_async)(dq.as_mut_ptr().cast(), g.b.cast(), qn * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "local dQ D2H")?;
                status((g.cuda_memcpy_async)(dk.as_mut_ptr().cast(), g.c.cast(), kn * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "local dK D2H")?;
                status((g.cuda_memcpy_async)(dv.as_mut_ptr().cast(), g.attn_probs.cast(), kn * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "local dV D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "local backward synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_attention_cache_failure(&format!("local backward: {}", error));
            return false;
        }
        record_pipeline_io(qn * 4, (qn + 2 * kn) * 4, started.elapsed());
        true
    }

    pub fn global_attention_forward_cached(q: &[f32], k: &[f32], v: &[f32], result: &mut [f32],
        rows: usize, t: usize, scale: f32, pass: usize, kv: usize) -> bool {
        let (Some(qn), Some(kn)) = (rows.checked_mul(super::HD), t.checked_mul(super::HD)) else {
            mark_attention_cache_failure("global forward size overflow"); return false;
        };
        if rows == 0 || t == 0 || q.len() < qn || k.len() < kn || v.len() < kn || result.len() < qn
            || rows != (super::N_HEAD / super::N_KV) * t {
            mark_attention_cache_failure("global forward tensor dimensions are invalid"); return false;
        }
        let Some(workers) = get() else { mark_attention_cache_failure("global cache CUDA context is unavailable"); return false; };
        let Some(lock) = workers.first() else { mark_attention_cache_failure("global cache worker is unavailable"); return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.attention_cache_enabled || pass >= g.attention_cache.len() || g.attention_cache[pass].local || kv >= super::N_KV {
            mark_attention_cache_failure("global cache slot is unavailable"); return false;
        }
        let slot = g.attention_cache[pass];
        let Some(kernels) = g.kernels else { mark_attention_cache_failure("global device kernels are unavailable"); return false; };
        let q_offset = kv * qn;
        let kv_offset = kv * kn;
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                let q_ptr = (slot.q as *mut f32).add(q_offset);
                let k_ptr = (slot.k as *mut f32).add(kv_offset);
                let v_ptr = (slot.v as *mut f32).add(kv_offset);
                status((g.cuda_memcpy_async)(q_ptr.cast(), q.as_ptr().cast(), qn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "global Q H2D")?;
                status((g.cuda_memcpy_async)(k_ptr.cast(), k.as_ptr().cast(), kn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "global K H2D")?;
                status((g.cuda_memcpy_async)(v_ptr.cast(), v.as_ptr().cast(), kn * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "global V H2D")?;
                launch_gemm(g, Op::Abt, q_ptr.cast(), k_ptr.cast(), g.c, rows, t, super::HD)?;
                status((kernels.causal_softmax_device)(g.c.cast(), rows as i32, t as i32, scale, g.stream), "global softmax")?;
                launch_gemm(g, Op::Ab, g.c, v_ptr.cast(), g.a, rows, super::HD, t)?;
                status((g.cuda_memcpy_async)(result.as_mut_ptr().cast(), g.a.cast(), qn * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "global AO D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "global forward synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_attention_cache_failure(&format!("global forward: {}", error));
            return false;
        }
        if kv + 1 == super::N_KV { g.attention_cache[pass].ready = true; }
        record_pipeline_io((qn + 2 * kn) * 4, qn * 4, started.elapsed());
        GEMM_COUNT.fetch_add(2, Ordering::Relaxed);
        true
    }

    pub fn global_attention_backward_cached(dout: &[f32], dq: &mut [f32], dk: &mut [f32],
        dv: &mut [f32], rows: usize, t: usize, scale: f32, pass: usize, kv: usize) -> bool {
        let (Some(hidden), Some(head), Some(matrix)) =
            (rows.checked_mul(super::HD), t.checked_mul(super::HD), rows.checked_mul(t))
            else { mark_attention_cache_failure("global backward size overflow"); return false; };
        if rows == 0 || t == 0 || dout.len() < hidden || dq.len() < hidden
            || dk.len() < head || dv.len() < head || matrix > MAX_ATTN
            || rows != (super::N_HEAD / super::N_KV) * t {
            mark_attention_cache_failure("global backward tensor dimensions are invalid"); return false;
        }
        let Some(workers) = get() else { mark_attention_cache_failure("global backward CUDA context is unavailable"); return false; };
        let Some(lock) = workers.first() else { mark_attention_cache_failure("global backward worker is unavailable"); return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.attention_cache_enabled || pass >= g.attention_cache.len()
            || g.attention_cache[pass].local || !g.attention_cache[pass].ready || kv >= super::N_KV {
            mark_attention_cache_failure("global backward cache slot is not ready"); return false;
        }
        let slot = g.attention_cache[pass];
        let Some(kernels) = g.kernels else { mark_attention_cache_failure("global backward kernels are unavailable"); return false; };
        let q_ptr = unsafe { (slot.q as *mut f32).add(kv * hidden) };
        let k_ptr = unsafe { (slot.k as *mut f32).add(kv * head) };
        let v_ptr = unsafe { (slot.v as *mut f32).add(kv * head) };
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                // Recompute probabilities from cached Q/K on the device.
                status((g.cuda_memcpy_async)(g.a, dout.as_ptr().cast(), hidden * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "global dO H2D")?;
                launch_gemm(g, Op::Abt, q_ptr.cast(), k_ptr.cast(), g.c, rows, t, super::HD)?;
                status((kernels.causal_softmax_device)(g.c.cast(), rows as i32, t as i32, scale, g.stream), "global backward softmax")?;
                // dV = P^T dO; dScore = dO V^T.
                launch_gemm(g, Op::Atb, g.c, g.a, g.b, t, super::HD, rows)?;
                launch_gemm(g, Op::Abt, g.a, v_ptr.cast(), g.attn_scores, rows, t, super::HD)?;
                status((kernels.attention_softmax_backward_device)(
                    g.c.cast(), g.attn_scores.cast(), g.attn_probs.cast(),
                    rows as i32, t as i32, scale, g.stream), "global softmax backward")?;
                // dQ = dS K; dK = dS^T Q.
                launch_gemm(g, Op::Ab, g.attn_probs, k_ptr.cast(), g.a, rows, super::HD, t)?;
                launch_gemm(g, Op::Atb, g.attn_probs, q_ptr.cast(), g.c, t, super::HD, rows)?;
                status((g.cuda_memcpy_async)(dq.as_mut_ptr().cast(), g.a.cast(), hidden * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "global dQ D2H")?;
                status((g.cuda_memcpy_async)(dk.as_mut_ptr().cast(), g.c.cast(), head * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "global dK D2H")?;
                status((g.cuda_memcpy_async)(dv.as_mut_ptr().cast(), g.b.cast(), head * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "global dV D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "global backward synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_attention_cache_failure(&format!("global backward: {}", error));
            return false;
        }
        record_pipeline_io(hidden * 4, (hidden + 2 * head) * 4, started.elapsed());
        GEMM_COUNT.fetch_add(5, Ordering::Relaxed);
        true
    }

    pub fn local_attention_forward(q: &[f32], k: &[f32], v: &[f32], att: &mut [f32],
        ao: &mut [f32], t: usize, scale: f32) -> bool {
        if t == 0 || t > super::BLOCK { return false; }
        let qn = t * super::D;
        let kvn = t * super::KV;
        let an = super::N_HEAD * super::BLOCK * super::WINDOW;
        let ok = with_kernels(|kernels| unsafe {
            (kernels.local_attention_forward)(q.as_ptr(), k.as_ptr(), v.as_ptr(),
                att.as_mut_ptr(), ao.as_mut_ptr(), t as i32, super::N_HEAD as i32,
                super::N_KV as i32, super::HD as i32, super::BLOCK as i32,
                super::WINDOW as i32, scale) == 0
        });
        if ok { record_kernel_io((qn + 2 * kvn) * 4, (an + qn) * 4); }
        ok
    }

    pub fn local_attention_backward(q: &[f32], k: &[f32], v: &[f32], att: &[f32],
        dout: &[f32], dq: &mut [f32], dk: &mut [f32], dv: &mut [f32],
        t: usize, scale: f32) -> bool {
        if t == 0 || t > super::BLOCK { return false; }
        let mut dq_out = vec![0.0f32; dq.len()];
        let mut dk_out = vec![0.0f32; dk.len()];
        let mut dv_out = vec![0.0f32; dv.len()];
        let ok = with_kernels(|kernels| unsafe {
            (kernels.local_attention_backward)(q.as_ptr(), k.as_ptr(), v.as_ptr(),
                att.as_ptr(), dout.as_ptr(), dq_out.as_mut_ptr(), dk_out.as_mut_ptr(), dv_out.as_mut_ptr(),
                t as i32, super::N_HEAD as i32, super::N_KV as i32, super::HD as i32,
                super::BLOCK as i32, super::WINDOW as i32, scale) == 0
        });
        if ok {
            dq.copy_from_slice(&dq_out);
            dk.copy_from_slice(&dk_out);
            dv.copy_from_slice(&dv_out);
            let qn = t * super::D;
            let kvn = t * super::KV;
            let an = super::N_HEAD * super::BLOCK * super::WINDOW;
            record_kernel_io((2 * qn + 2 * kvn + an) * 4, (qn + 2 * kvn) * 4);
        }
        ok
    }

    pub fn set_worker(index: usize) {
        WORKER.with(|w| w.set(index));
        if let Some(workers) = get() {
            let idx = index % workers.len().max(1);
            if let Some(g) = workers.get(idx) {
                let g = g.lock().unwrap_or_else(|e| e.into_inner());
                unsafe { let _ = (g.cuda_set_device)(0); }
            }
        }
    }

    pub fn name() -> Option<String> {
        get().and_then(|workers| workers.first().map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).name.clone()))
    }


    fn ensure_adam_buffers(g: &mut Gpu) -> Result<(), String> {
        if !g.adam_m.is_null() {
            if !g.adam_v.is_null() && !g.adam_grad.is_null() && !g.adam_partials.is_null()
                && !g.adam_stats.is_null() && !g.adam_finite.is_null() && !g.adam_decay_ranges.is_null() {
                return Ok(());
            }
            return Err("CUDA Adam buffers находятся в неполном состоянии".to_string());
        }
        let n = super::TOTAL;
        let partial_count = (n + 1023) / 1024;
        let ranges_count = super::decay_ranges().len();
        let range_slots = (2 + super::N_LAYER * 2).max(ranges_count);
        let required = n.checked_mul(12)
            .and_then(|v| v.checked_add(partial_count.checked_mul(8)?))
            .and_then(|v| v.checked_add(2 * 8 + 4 + range_slots * 2 * 8))
            .and_then(|v| v.checked_add(256 * 1024 * 1024))
            .ok_or("переполнение расчёта памяти CUDA Adam")?;
        let mut free_bytes = 0usize;
        let mut total_bytes = 0usize;
        unsafe {
            status((g.cuda_mem_get_info)(&mut free_bytes, &mut total_bytes), "cudaMemGetInfo")?;
        }
        if free_bytes < required {
            return Err(format!(
                "Недостаточно VRAM для GPU Adam: требуется примерно {:.2} GiB с резервом 256 MiB, свободно {:.2} GiB из {:.2} GiB. CPU fallback не выполняется.",
                required as f64 / 1073741824.0,
                free_bytes as f64 / 1073741824.0,
                total_bytes as f64 / 1073741824.0
            ));
        }
        let mut made: Vec<H> = Vec::with_capacity(7);
        macro_rules! track_alloc {
            ($expr:expr) => {{
                match $expr {
                    Ok(ptr) => { made.push(ptr); ptr }
                    Err(error) => {
                        for allocated in made.drain(..) {
                            unsafe { let _ = (g.cuda_free)(allocated); }
                        }
                        return Err(error);
                    }
                }
            }};
        }
        let m = track_alloc!(unsafe { alloc(g.cuda_malloc, n, "Adam m") });
        let v = track_alloc!(unsafe { alloc(g.cuda_malloc, n, "Adam v") });
        let grad = track_alloc!(unsafe { alloc(g.cuda_malloc, n, "Adam gradient") });
        let partials = track_alloc!(unsafe { alloc_bytes(g.cuda_malloc, partial_count * 8, "Adam norm partials") });
        let stats = track_alloc!(unsafe { alloc_bytes(g.cuda_malloc, 2 * 8, "Adam norm statistics") });
        let finite = track_alloc!(unsafe { alloc_bytes(g.cuda_malloc, 4, "Adam finite flag") });
        let ranges = track_alloc!(unsafe { alloc_bytes(g.cuda_malloc, range_slots * 2 * 8, "Adam decay ranges") });
        g.adam_m = m; g.adam_v = v; g.adam_grad = grad; g.adam_partials = partials;
        g.adam_stats = stats; g.adam_finite = finite; g.adam_decay_ranges = ranges;
        g.adam_partial_count = partial_count;
        g.adam_state_valid = false;
        g.adam_host_state_valid = true;
        Ok(())
    }


    /// Start one optimizer-step accumulation window. Matrix dW contributions are
    /// accumulated directly into the persistent device gradient buffer across all microbatches.
    pub fn begin_gradient_accumulation() -> Result<bool, String> {
        let Some(workers) = get() else {
            if strict_cuda() { return Err("CUDA backend недоступен для gradient accumulation".to_string()); }
            return Ok(false);
        };
        let Some(lock) = workers.first() else {
            if strict_cuda() { return Err("CUDA worker отсутствует для gradient accumulation".to_string()); }
            return Ok(false);
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if g.kernels.is_none() {
            if strict_cuda() { return Err("native CUDA kernels не загружены для gradient accumulation".to_string()); }
            return Ok(false);
        }
        ensure_adam_buffers(g)?;
        unsafe {
            status((g.cuda_memset_async)(g.adam_grad, 0, super::TOTAL * 4, g.stream),
                "CUDA gradient accumulation reset")?;
        }
        g.adam_grad_accum_active = true;
        g.adam_grad_host_ptr = 0;
        Ok(true)
    }

    /// Set the host gradient base for the Work currently running backprop.
    pub fn set_gradient_accumulation_source(host_grad: *const f32) {
        if host_grad.is_null() { return; }
        if let Some(workers) = get() {
            if let Some(lock) = workers.first() {
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                if g.adam_grad_accum_active {
                    g.adam_grad_host_ptr = host_grad as usize;
                }
            }
        }
    }

    pub fn cancel_gradient_accumulation() {
        if let Some(workers) = get() {
            if let Some(lock) = workers.first() {
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                g.adam_grad_accum_active = false;
                g.adam_grad_host_ptr = 0;
            }
        }
    }

    fn mark_accumulation_failure(reason: &str) {
        if !GPU_EXECUTION_FAILED.swap(true, Ordering::Relaxed) {
            eprintln!("\nCUDA gradient accumulation error: {}. Optimizer step отменён.", reason);
        }
    }

    pub fn embedding_accumulation_active() -> bool {
        gradient_accumulation_active()
    }

    /// Scatter-add dEmbedding gradients directly into the persistent device gradient buffer.
    /// This avoids materializing/sending the 25 MB embedding-gradient table from host.
    pub fn accumulate_embedding_gradient(ids: &[usize], dx: &[f32], scale: f32) -> bool {
        if !gradient_accumulation_active() { return false; }
        if ids.is_empty() || dx.len() != ids.len().saturating_mul(super::D)
            || ids.iter().any(|&id| id >= super::VOCAB) {
            mark_accumulation_failure("неверные размеры/ID для embedding backward");
            return false;
        }
        let Some(workers) = get() else {
            mark_accumulation_failure("CUDA backend недоступен для embedding backward");
            return false;
        };
        let Some(lock) = workers.first() else {
            mark_accumulation_failure("CUDA worker отсутствует для embedding backward");
            return false;
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let Some(kernels) = g.kernels else {
            mark_accumulation_failure("native CUDA embedding backward kernel не загружен");
            return false;
        };
        if g.adam_grad.is_null() || !g.adam_grad_accum_active {
            mark_accumulation_failure("GPU gradient buffer не активен для embedding backward");
            return false;
        }
        let token_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        let token_bytes = token_ids.len() * std::mem::size_of::<i32>();
        let dx_bytes = dx.len() * std::mem::size_of::<f32>();
        let result = unsafe {
            status((g.cuda_memcpy_async)(g.a, token_ids.as_ptr().cast(), token_bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "embedding backward IDs H2D")
                .and_then(|_| status((g.cuda_memcpy_async)(g.b, dx.as_ptr().cast(), dx_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "embedding backward dX H2D"))
                .and_then(|_| status((kernels.embedding_backward_device)(
                    g.a.cast(), g.b.cast(), (g.adam_grad as *mut f32).add(super::EMB),
                    ids.len() as i32, super::VOCAB as i32, super::D as i32, scale, g.stream),
                    "vk_embedding_backward_device"))
                .and_then(|_| status((g.cuda_stream_synchronize)(g.stream),
                    "embedding backward synchronize"))
        };
        if let Err(error) = result {
            mark_accumulation_failure(&format!("embedding backward kernel: {}", error));
            return false;
        }
        H2D_BYTES.fetch_add((token_bytes + dx_bytes) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn gradient_accumulation_active() -> bool {
        get().and_then(|workers| workers.first()).map_or(false, |lock| {
            lock.lock().unwrap_or_else(|e| e.into_inner()).adam_grad_accum_active
        })
    }

    pub fn clear_host_grad(grad: &mut [f32]) {
        if grad.len() == super::TOTAL && gradient_accumulation_active() {
            for (start, end) in super::host_gradient_ranges() {
                grad[start..end].fill(0.0);
            }
        } else {
            grad.fill(0.0);
        }
    }

    pub fn accumulate_host_grad(scale: f32, grad: &[f32], total: &mut [f32]) {
        if grad.len() == super::TOTAL && total.len() == super::TOTAL
            && gradient_accumulation_active() {
            for (start, end) in super::host_gradient_ranges() {
                super::optimizer_axpy(scale, &grad[start..end], &mut total[start..end]);
            }
        } else {
            super::optimizer_axpy(scale, grad, total);
        }
    }


    /// Fused LM-head training: projection -> masked CE -> dW/dX stays on one CUDA stream.
    /// No logits/dLogits are copied through host RAM; only dX and scalar loss return to CPU.
    pub fn linear_cross_entropy_backward(p: &[f32], x: &[f32], targets: &[usize],
        mask: &[f32], weight: f32, dx: &mut [f32]) -> Option<f32> {
        if !gradient_accumulation_active() { return None; }
        let rows = targets.len();
        let dx_len = rows.saturating_mul(super::D);
        let logits_len = rows.saturating_mul(super::VOCAB);
        if rows == 0 || rows > super::BLOCK || p.len() != super::TOTAL
            || x.len() < dx_len || dx.len() < dx_len || mask.len() < rows || logits_len > MAX {
            mark_accumulation_failure("неверные размеры для fused LM-head/cross-entropy");
            return Some(f32::NAN);
        }
        let Some(workers) = get() else {
            mark_accumulation_failure("CUDA backend недоступен для fused LM-head");
            return Some(f32::NAN);
        };
        let Some(lock) = workers.first() else {
            mark_accumulation_failure("CUDA worker отсутствует для fused LM-head");
            return Some(f32::NAN);
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.weights_valid || g.host_weights_ptr != p.as_ptr() as usize
            || !g.adam_grad_accum_active || g.adam_grad.is_null() || g.adam_stats.is_null() {
            mark_accumulation_failure("LM-head weights/optimizer buffer неактуальны в VRAM");
            return Some(f32::NAN);
        }
        let Some(kernels) = g.kernels else {
            mark_accumulation_failure("native CUDA kernels отсутствуют для fused LM-head");
            return Some(f32::NAN);
        };
        let head_device = unsafe { (g.weights as *mut u8).add(super::HEAD * 4) as H };
        let mut target_ids = Vec::<i32>::with_capacity(rows);
        let mut masks = Vec::<f32>::with_capacity(rows);
        for i in 0..rows {
            let valid = targets[i] < super::VOCAB;
            target_ids.push(if valid { targets[i] as i32 } else { 0 });
            masks.push(if valid { mask[i].clamp(0.0, 1.0) } else { 0.0 });
        }
        let active: f32 = masks.iter().sum();
        if active <= 0.0 { return Some(0.0); }

        let x_bytes = dx_len * 4;
        let target_bytes = rows * 4;
        let mask_bytes = rows * 4;
        let mut loss = 0.0f64;
        let started = std::time::Instant::now();
        let result = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(g.a, x.as_ptr().cast(), x_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "LM-head input H2D")?;
                launch_gemm(g, Op::Abt, g.a, head_device, g.c,
                    rows, super::VOCAB, super::D)?;
                status((g.cuda_memcpy_async)(g.norm_rstd.cast(), target_ids.as_ptr().cast(),
                    target_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "LM-head targets H2D")?;
                status((g.cuda_memcpy_async)(g.attn_scores, masks.as_ptr().cast(),
                    mask_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "LM-head mask H2D")?;
                status((kernels.cross_entropy_device)(
                    g.c.cast(), g.norm_rstd.cast(), g.attn_scores.cast(), g.b.cast(),
                    g.attn_probs.cast(), g.adam_stats.cast(), rows as i32,
                    super::VOCAB as i32, active, weight, g.stream),
                    "vk_cross_entropy_device")?;
                launch_gemm(g, Op::Atb, g.b, g.a, g.c,
                    super::VOCAB, super::D, rows)?;
                status((kernels.add_scaled_device)(
                    (g.adam_grad as *mut f32).add(super::HEAD), g.c.cast(),
                    super::VOCAB * super::D,
                    1.0 / (super::BATCH * super::ACCUM_STEPS) as f32, g.stream),
                    "LM-head dW GPU accumulation")?;
                launch_gemm(g, Op::Ab, g.b, head_device, g.c,
                    rows, super::D, super::VOCAB)?;
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), g.c,
                    x_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "LM-head dX D2H")?;
                status((g.cuda_memcpy_async)((&mut loss as *mut f64).cast(), g.adam_stats,
                    std::mem::size_of::<f64>(), CUDA_MEMCPY_DEVICE_TO_HOST, g.stream),
                    "LM-head loss D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "LM-head pipeline synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result {
            mark_accumulation_failure(&format!("fused LM-head pipeline: {}", error));
            return Some(f32::NAN);
        }
        for (dst, &value) in dx[..dx_len].iter_mut().zip(g.out[..dx_len].iter()) {
            *dst += value;
        }
        GEMM_COUNT.fetch_add(3, Ordering::Relaxed);
        GEMM_NANOS.fetch_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        H2D_BYTES.fetch_add((x_bytes + target_bytes + mask_bytes) as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add((x_bytes + 8) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        if !loss.is_finite() {
            mark_accumulation_failure("LM-head cross entropy вернул NaN/Inf");
            return Some(f32::NAN);
        }
        Some(loss as f32)
    }

    pub fn optimizer_available() -> bool {
        get().and_then(|workers| workers.first()).map_or(false, |lock| {
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g.kernels.is_some()
        })
    }

    /// Keep model parameters and Adam moments on the same CUDA device between steps.
    /// Matrix dW is accumulated in VRAM; only embedding and normalization host gradients
    /// are merged from RAM. Updated norm scales return to host because RMSNorm still uses slices.
    pub fn adam_with_decay(p: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32],
        t: u64, lr: f32, decay_factor: f32) -> Result<Option<f64>, String> {
        if p.len() != super::TOTAL || grad.len() < super::TOTAL
            || m.len() != super::TOTAL || v.len() != super::TOTAL {
            return Err("CUDA Adam получил несовместимые размеры массивов".to_string());
        }
        if !sync_weights(p) {
            if strict_cuda() { return Err("не удалось синхронизировать параметры модели с CUDA перед Adam".to_string()); }
            return Ok(None);
        }
        let Some(workers) = get() else {
            if strict_cuda() { return Err("CUDA backend недоступен для GPU Adam".to_string()); }
            return Ok(None);
        };
        let Some(lock) = workers.first() else {
            if strict_cuda() { return Err("CUDA worker отсутствует для GPU Adam".to_string()); }
            return Ok(None);
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let Some(kernels) = g.kernels else {
            if strict_cuda() { return Err("native CUDA kernels не загружены: GPU Adam недоступен".to_string()); }
            return Ok(None);
        };
        if !g.weights_valid || g.host_weights_ptr != p.as_ptr() as usize {
            return Err("GPU weights buffer не соответствует текущему checkpoint".to_string());
        }
        ensure_adam_buffers(g)?;
        let ranges = super::decay_ranges();
        let mut packed_ranges = Vec::<u64>::with_capacity(ranges.len() * 2);
        for (start, end) in &ranges {
            packed_ranges.push(*start as u64);
            packed_ranges.push(*end as u64);
        }
        let step = (t.max(1)) as f64;
        let bc1 = (-(step * (super::BETA1 as f64).ln()).exp_m1()) as f32;
        let bc2 = (-(step * (super::BETA2 as f64).ln()).exp_m1()) as f32;
        let mut stats = [0.0f64; 2];
        let mut finite_flag = 0i32;
        let mut active_d2h_bytes = 0usize;
        let host_ranges = super::host_gradient_ranges();
        let host_gradient_bytes = if g.adam_grad_accum_active {
            host_ranges.iter().map(|(start, end)| (end - start) * 4).sum::<usize>()
        } else {
            super::TOTAL * 4
        };
        let mut h2d = host_gradient_bytes + packed_ranges.len() * 8;
        unsafe {
            if !g.adam_state_valid {
                status((g.cuda_memcpy_async)(g.adam_m, m.as_ptr().cast(), super::TOTAL * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "CUDA Adam m initialization")?;
                status((g.cuda_memcpy_async)(g.adam_v, v.as_ptr().cast(), super::TOTAL * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "CUDA Adam v initialization")?;
                h2d += super::TOTAL * 8;
            }
            if g.adam_grad_accum_active {
                for (start, end) in &host_ranges {
                    let mut offset = *start;
                    while offset < *end {
                        let count = (*end - offset).min(MAX);
                        status((g.cuda_memcpy_async)(g.c, grad[offset..offset + count].as_ptr().cast(),
                            count * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream),
                            "CUDA sparse host gradient chunk H2D")?;
                        status((kernels.add_scaled_device)(
                            (g.adam_grad as *mut f32).add(offset), g.c.cast(), count, 1.0, g.stream),
                            "vk_add_scaled_device sparse host gradient merge")?;
                        offset += count;
                    }
                }
            } else {
                status((g.cuda_memcpy_async)(g.adam_grad, grad.as_ptr().cast(), super::TOTAL * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "CUDA Adam gradient upload")?;
            }
            status((g.cuda_memcpy_async)(g.adam_decay_ranges, packed_ranges.as_ptr().cast(),
                packed_ranges.len() * 8, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "CUDA Adam decay ranges upload")?;
            status((g.cuda_memset_async)(g.adam_finite, 0, 4, g.stream), "CUDA Adam finite flag reset")?;
            status((kernels.adam_update_device)(
                g.weights.cast(), g.adam_grad.cast(), g.adam_m.cast(), g.adam_v.cast(),
                g.adam_partials.cast(), g.adam_stats.cast(), g.adam_finite.cast(),
                g.adam_decay_ranges.cast(), super::TOTAL, g.adam_partial_count,
                ranges.len() as i32, lr, super::BETA1, super::BETA2, bc1, bc2,
                super::EPS, decay_factor, g.stream), "vk_adam_update_device")?;
            for (start, end) in host_consumed_weight_ranges() {
                let bytes = (end - start) * 4;
                let source = (g.weights as *mut f32).add(start);
                status((g.cuda_memcpy_async)(p[start..end].as_mut_ptr().cast(), source.cast(), bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA Adam active weights download")?;
                active_d2h_bytes += bytes;
            }
            status((g.cuda_memcpy_async)(stats.as_mut_ptr().cast(), g.adam_stats,
                2 * 8, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA Adam norm download")?;
            status((g.cuda_memcpy_async)((&mut finite_flag as *mut i32).cast(), g.adam_finite,
                4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA Adam finite status download")?;
            status((g.cuda_stream_synchronize)(g.stream), "CUDA Adam update synchronize")?;
        }
        g.adam_state_valid = true;
        g.adam_host_state_valid = false;
        g.host_weights_fully_synced = false;
        g.adam_grad_accum_active = false;
        g.adam_grad_host_ptr = 0;
        H2D_BYTES.fetch_add(h2d as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add((active_d2h_bytes + 20) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        if finite_flag != 0 || !stats[0].is_finite() {
            return Err("CUDA Adam обнаружил NaN/Inf в градиентах или глобальной норме; обновление пропущено".to_string());
        }
        Ok(Some(stats[0]))
    }


    fn host_consumed_weight_ranges() -> Vec<(usize, usize)> {
        let mut ranges = Vec::with_capacity(1 + super::N_LAYER * 4);
        for layer in 0..super::N_LAYER {
            let o = super::layout(layer);
            ranges.push((o.norm1, o.norm1 + super::D));
            ranges.push((o.qn, o.qn + super::HD));
            ranges.push((o.kn, o.kn + super::HD));
            ranges.push((o.norm2, o.norm2 + super::D));
        }
        ranges.push((super::LNF, super::LNF + super::D));
        ranges
    }

    /// Download the complete model only for checkpoint serialization.
    pub fn sync_model_weights(p: &mut [f32]) -> Result<(), String> {
        if p.len() != super::TOTAL {
            return Err("неверный размер модели для checkpoint sync".to_string());
        }
        let Some(workers) = get() else { return Ok(()); };
        let Some(lock) = workers.first() else { return Ok(()); };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.weights_valid || g.host_weights_ptr != p.as_ptr() as usize || g.host_weights_fully_synced {
            return Ok(());
        }
        unsafe {
            status((g.cuda_memcpy_async)(p.as_mut_ptr().cast(), g.weights, super::TOTAL * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA full model checkpoint download")?;
            status((g.cuda_stream_synchronize)(g.stream), "CUDA full model checkpoint synchronize")?;
        }
        g.host_weights_fully_synced = true;
        D2H_BYTES.fetch_add((super::TOTAL * 4) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Moments are copied to host only when a checkpoint is serialized.
    pub fn sync_optimizer_state(m: &mut [f32], v: &mut [f32]) -> Result<(), String> {
        if m.len() != super::TOTAL || v.len() != super::TOTAL {
            return Err("неверный размер host Adam moments для checkpoint".to_string());
        }
        let Some(workers) = get() else { return Ok(()); };
        let Some(lock) = workers.first() else { return Ok(()); };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.adam_state_valid || g.adam_host_state_valid { return Ok(()); }
        unsafe {
            status((g.cuda_memcpy_async)(m.as_mut_ptr().cast(), g.adam_m, super::TOTAL * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA Adam m checkpoint download")?;
            status((g.cuda_memcpy_async)(v.as_mut_ptr().cast(), g.adam_v, super::TOTAL * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "CUDA Adam v checkpoint download")?;
            status((g.cuda_stream_synchronize)(g.stream), "CUDA Adam checkpoint synchronize")?;
        }
        g.adam_host_state_valid = true;
        D2H_BYTES.fetch_add((super::TOTAL * 8) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn invalidate_optimizer_state() {
        if let Some(workers) = get() {
            if let Some(lock) = workers.first() {
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                g.adam_state_valid = false;
                g.adam_host_state_valid = true;
            }
        }
    }

    pub fn gemm_count() -> u64 {
        GEMM_COUNT.load(Ordering::Relaxed)
    }

    pub fn gemm_seconds() -> f32 {
        GEMM_NANOS.load(Ordering::Relaxed) as f64 as f32 / 1_000_000_000.0
    }
    pub fn transfer_h2d_bytes() -> u64 { H2D_BYTES.load(Ordering::Relaxed) }
    pub fn transfer_d2h_bytes() -> u64 { D2H_BYTES.load(Ordering::Relaxed) }
    pub fn stream_sync_count() -> u64 { STREAM_SYNCS.load(Ordering::Relaxed) }
    pub fn weight_upload_count() -> u64 { WEIGHT_UPLOADS.load(Ordering::Relaxed) }
    pub fn linear_cpu_fallback_count() -> u64 { LINEAR_CPU_FALLBACKS.load(Ordering::Relaxed) }
    pub fn record_linear_cpu_fallback() {
        LINEAR_CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        if gradient_accumulation_active() {
            mark_accumulation_failure("linear forward перешёл на CPU во время CUDA training step; host weights могут быть устаревшими");
        }
    }
    pub fn linear_backward_cpu_fallback_count() -> u64 { LINEAR_BACKWARD_CPU_FALLBACKS.load(Ordering::Relaxed) }
    pub fn record_linear_backward_cpu_fallback() {
        LINEAR_BACKWARD_CPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        if gradient_accumulation_active() {
            mark_accumulation_failure("linear backward перешёл на CPU во время CUDA training step");
        }
    }
    pub fn record_required_cuda_fallback(operation: &str) {
        if gradient_accumulation_active() {
            mark_cuda_failure(&format!("{} перешёл на CPU во время CUDA training step", operation));
        }
    }


    /// Gather token embeddings directly from the persistent model buffer in VRAM.
    /// Only the token IDs travel H2D and the selected activation rows travel D2H.
    pub fn embedding_lookup(p: &[f32], ids: &[usize], out: &mut [f32]) -> bool {
        if ids.is_empty() || p.len() != super::TOTAL
            || out.len() < ids.len().saturating_mul(super::D)
            || ids.iter().any(|&id| id >= super::VOCAB) {
            mark_cuda_failure("некорректные размеры/ID для CUDA embedding lookup");
            return false;
        }
        let Some(workers) = get() else {
            mark_cuda_failure("CUDA backend недоступен для embedding lookup");
            return false;
        };
        let Some(lock) = workers.first() else {
            mark_cuda_failure("CUDA worker отсутствует для embedding lookup");
            return false;
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.weights_valid || g.host_weights_ptr != p.as_ptr() as usize {
            mark_cuda_failure("embedding lookup не нашёл актуальные веса модели в VRAM");
            return false;
        }
        let Some(kernels) = g.kernels else {
            mark_cuda_failure("native CUDA kernels не загружены для embedding lookup");
            return false;
        };
        let token_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        let token_bytes = token_ids.len() * std::mem::size_of::<i32>();
        let output_len = ids.len() * super::D;
        let output_bytes = output_len * std::mem::size_of::<f32>();
        let result = unsafe {
            status((g.cuda_memcpy_async)(g.a, token_ids.as_ptr().cast(), token_bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "CUDA embedding token IDs H2D")
                .and_then(|_| status((kernels.embedding_lookup_device)(
                    (g.weights as *const f32).add(super::EMB),
                    g.a.cast(), g.c.cast(), ids.len() as i32,
                    super::VOCAB as i32, super::D as i32, g.stream),
                    "vk_embedding_lookup_device"))
                .and_then(|_| status((g.cuda_memcpy_async)(out.as_mut_ptr().cast(), g.c,
                    output_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream),
                    "CUDA embedding rows D2H"))
                .and_then(|_| status((g.cuda_stream_synchronize)(g.stream),
                    "CUDA embedding lookup synchronize"))
        };
        if let Err(error) = result {
            mark_cuda_failure(&format!("embedding lookup: {}", error));
            eprintln!("CUDA embedding lookup error: {}", error);
            return false;
        }
        H2D_BYTES.fetch_add(token_bytes as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add(output_bytes as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Копирует весь checkpoint на устройство один раз после обновления Adam.
    /// Далее матричные слои читают веса напрямую из VRAM, не пересылая их при каждом GEMM.
    pub fn sync_weights(p: &[f32]) -> bool {
        if p.len() != super::TOTAL { return false; }
        let Some(workers) = get() else { return false };
        let Some(lock) = workers.first() else { return false };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let ptr = p.as_ptr() as usize;
        if g.weights_valid && g.host_weights_ptr == ptr && g.host_weights_len == p.len() {
            return true;
        }
        let result = unsafe {
            status((g.cuda_memcpy_async)(g.weights, p.as_ptr().cast(), p.len() * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "cudaMemcpyAsync model weights")
                .and_then(|_| status((g.cuda_stream_synchronize)(g.stream), "cudaStreamSynchronize weights"))
        };
        if let Err(e) = result {
            mark_cuda_failure(&format!("загрузка весов на GPU: {}", e));
            eprintln!("не удалось загрузить веса на GPU: {}", e);
            g.weights_valid = false;
            return false;
        }
        H2D_BYTES.fetch_add((p.len() * 4) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        WEIGHT_UPLOADS.fetch_add(1, Ordering::Relaxed);
        g.host_weights_ptr = ptr;
        g.host_weights_len = p.len();
        g.weights_valid = true;
        g.host_weights_fully_synced = true;
        true
    }

    unsafe fn cached_weight_slice(g: &Gpu, host_slice: &[f32]) -> Option<H> {
        if !g.weights_valid { return None; }
        let base = g.host_weights_ptr;
        let start = host_slice.as_ptr() as usize;
        let bytes = host_slice.len().checked_mul(4)?;
        if start < base { return None; }
        let offset = start - base;
        if offset.checked_add(bytes)? > g.host_weights_len.checked_mul(4)? { return None; }
        Some((g.weights as *mut u8).add(offset) as H)
    }

    /// Вызывается после изменения параметров оптимизатором.
    pub fn invalidate_weights() {
        if let Some(workers) = get() {
            if let Some(lock) = workers.first() {
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                g.weights_valid = false;
                g.host_weights_fully_synced = true;
            }
        }
    }

    /// Вычисляет матрицы на NVIDIA cuBLAS; входные матрицы передаются по мере необходимости.
    /// Матрица весов, если она является срезом p, берётся непосредственно из VRAM.
    pub fn mm(op: Op, a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) -> bool {
        let Some(out_len) = m.checked_mul(n) else { return false };
        let (a_need, b_need) = match op {
            Op::Abt => (m.checked_mul(k), n.checked_mul(k)),
            Op::Ab  => (m.checked_mul(k), k.checked_mul(n)),
            Op::Atb => (k.checked_mul(m), k.checked_mul(n)),
        };
        let (Some(a_need), Some(b_need)) = (a_need, b_need) else { return false };
        let work = out_len.checked_mul(k).unwrap_or(usize::MAX);
        if a_need > MAX || b_need > MAX || out_len > MAX || a.len() < a_need || b.len() < b_need || out.len() < out_len
            || m == 0 || n == 0 || k == 0 || work < 250_000
            || m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return false;
        }
        let Some(workers) = get() else { return false };
        let idx = WORKER.with(|w| w.get() % workers.len().max(1));
        let Some(lock) = workers.get(idx) else { return false };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let (ta, tb, bm, bn, bk, lda, bp, ldb, ldc) = match op {
            // C^T = B * A^T; B and A are row-major in host memory.
            Op::Abt => (CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, k, g.a, k, n),
            // C^T = B^T * A^T.
            Op::Ab  => (CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, n, g.a, k, n),
            // C^T = B^T * A.
            Op::Atb => (CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, n, g.a, m, n),
        };
        // Если B — срез основного вектора параметров, используем копию модели в VRAM.
        let b_start = b.as_ptr() as usize;
        let b_bytes = b_need * 4;
        let cached_b = if g.weights_valid && b_start >= g.host_weights_ptr {
            let offset = b_start - g.host_weights_ptr;
            if offset.checked_add(b_bytes).map_or(false, |end| end <= g.host_weights_len * 4) {
                Some(unsafe { (g.weights as *mut u8).add(offset) as H })
            } else { None }
        } else { None };
        let gemm_started = std::time::Instant::now();
        let result = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(g.a, a.as_ptr().cast(), a_need * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "cudaMemcpyAsync A H2D")?;
                if cached_b.is_none() {
                    status((g.cuda_memcpy_async)(g.b, b.as_ptr().cast(), b_need * 4, CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "cudaMemcpyAsync B H2D")?;
                }
                let b_device = cached_b.unwrap_or(g.b);
                let mut gemm_ok = false;
                if g.tensor_cores_enabled {
                    if let Some(gemm_ex) = g.cublas_gemm_ex {
                        let code = (gemm_ex)(
                            g.handle, ta, tb, bm as i32, bn as i32, bk as i32,
                            &alpha, b_device.cast(), CUDA_R_32F, lda as i32,
                            bp.cast(), CUDA_R_32F, ldb as i32,
                            &beta, g.c.cast(), CUDA_R_32F, ldc as i32,
                            CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT,
                        );
                        if code == 0 {
                            gemm_ok = true;
                        } else {
                            g.tensor_cores_enabled = false;
                            eprintln!("cuBLAS Tensor Core GemmEx вернул код {}; переключаюсь на точный FP32 SGEMM", code);
                        }
                    } else {
                        g.tensor_cores_enabled = false;
                    }
                }
                if !gemm_ok {
                    status((g.cublas_sgemm)(g.handle, ta, tb, bm as i32, bn as i32, bk as i32,
                        &alpha, b_device.cast(), lda as i32, bp.cast(), ldb as i32, &beta, g.c.cast(), ldc as i32),
                        "cublasSgemm fallback")?;
                }
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), g.c, out_len * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "cudaMemcpyAsync C D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "cudaStreamSynchronize")?;
                Ok(())
            })()
        };
        if let Err(e) = result {
            mark_cuda_failure(&format!("cuBLAS GEMM: {}", e));
            eprintln!("\n{}; этот матричный блок досчитаю на CPU", e);
            return false;
        }
        H2D_BYTES.fetch_add(((a_need + if cached_b.is_none() { b_need } else { 0 }) * 4) as u64, Ordering::Relaxed);
        D2H_BYTES.fetch_add((out_len * 4) as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        for (dst, &value) in out.iter_mut().zip(g.out[..out_len].iter()) { *dst += value; }
        GEMM_COUNT.fetch_add(1, Ordering::Relaxed);
        GEMM_NANOS.fetch_add(gemm_started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        true
    }


    /// Launch one cuBLAS GEMM using the row-major adapter shared by all operations.
    unsafe fn launch_gemm(g: &mut Gpu, op: Op, a_device: H, b_device: H, output: H,
        m: usize, n: usize, k: usize) -> Result<(), String> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let (ta, tb, bm, bn, bk, lda, ldb, ldc) = match op {
            Op::Abt => (CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, k, k, n),
            Op::Ab  => (CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, n, k, n),
            Op::Atb => (CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, n, m, n),
        };
        let mut gemm_ok = false;
        if g.tensor_cores_enabled {
            if let Some(gemm_ex) = g.cublas_gemm_ex {
                let code = (gemm_ex)(
                    g.handle, ta, tb, bm as i32, bn as i32, bk as i32,
                    &alpha, b_device.cast(), CUDA_R_32F, lda as i32,
                    a_device.cast(), CUDA_R_32F, ldb as i32,
                    &beta, output.cast(), CUDA_R_32F, ldc as i32,
                    CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT,
                );
                if code == 0 {
                    gemm_ok = true;
                } else {
                    g.tensor_cores_enabled = false;
                    eprintln!("cuBLAS Tensor Core GemmEx вернул код {}; переключаюсь на точный FP32 SGEMM", code);
                }
            } else {
                g.tensor_cores_enabled = false;
            }
        }
        if !gemm_ok {
            status((g.cublas_sgemm)(g.handle, ta, tb, bm as i32, bn as i32, bk as i32,
                &alpha, b_device.cast(), lda as i32, a_device.cast(), ldb as i32,
                &beta, output.cast(), ldc as i32), "cublasSgemm fallback")?;
        }
        Ok(())
    }

    /// Run dW = dY^T X and dX = dY W with one upload of dY and one stream sync.
    /// Both outputs are staged separately so failure never partially mutates gradients.
    pub fn linear_back(w: &[f32], gw: &mut [f32], x: &[f32], dy: &[f32],
        dx: &mut [f32], inp: usize, out: usize) -> bool {
        if inp == 0 || out == 0 || x.len() % inp != 0 { return false; }
        let t = x.len() / inp;
        let (Some(x_need), Some(dy_need), Some(w_need), Some(dx_need)) =
            (t.checked_mul(inp), t.checked_mul(out), out.checked_mul(inp), t.checked_mul(inp))
            else { return false; };
        let work = w_need.checked_mul(t).unwrap_or(usize::MAX);
        if t == 0 || x_need > MAX || dy_need > MAX || w_need > MAX || dx_need > MAX
            || x.len() < x_need || dy.len() < dy_need || w.len() < w_need
            || gw.len() < w_need || dx.len() < dx_need || work < 250_000
            || t > i32::MAX as usize || inp > i32::MAX as usize || out > i32::MAX as usize {
            return false;
        }
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;

        // W must be a slice of the model vector already cached on the device.
        let w_start = w.as_ptr() as usize;
        let w_bytes = w_need * 4;
        let cached_w = if g.weights_valid && w_start >= g.host_weights_ptr {
            let offset = w_start - g.host_weights_ptr;
            if offset.checked_add(w_bytes).map_or(false, |end| end <= g.host_weights_len * 4) {
                Some(unsafe { (g.weights as *mut u8).add(offset) as H })
            } else { None }
        } else { None };
        let Some(cached_w) = cached_w else {
            mark_cuda_failure("linear backward не нашёл актуальную копию весов в VRAM");
            return false;
        };
        let gpu_grad_offset = if g.adam_grad_accum_active {
            let start = gw.as_ptr() as usize;
            let base = g.adam_grad_host_ptr;
            let bytes = w_need.saturating_mul(4);
            match start.checked_sub(base) {
                Some(offset) if base != 0 && offset % 4 == 0
                    && offset.checked_add(bytes).map_or(false, |end| end <= super::TOTAL * 4) =>
                    Some(offset / 4),
                _ => {
                    mark_cuda_failure("linear backward не смог сопоставить host dW с device gradient buffer");
                    return false;
                }
            }
        } else { None };
        let grad_scale = 1.0f32 / (super::BATCH * super::ACCUM_STEPS) as f32;

        let gemm_started = std::time::Instant::now();
        let result = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(g.a, dy.as_ptr().cast(), dy_need * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "cudaMemcpyAsync dY H2D")?;
                status((g.cuda_memcpy_async)(g.b, x.as_ptr().cast(), x_need * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "cudaMemcpyAsync X H2D")?;

                // dW = dY^T X. When accumulating a training step, add it directly
                // to the persistent device gradient before reusing C for dX.
                let first_output = g.c;
                let x_device = g.b;
                let a_device = g.a;
                launch_gemm(g, Op::Atb, a_device, x_device, first_output, out, inp, t)?;
                if let Some(offset) = gpu_grad_offset {
                    let kernels = g.kernels.ok_or("native CUDA add kernel is unavailable")?;
                    status((kernels.add_scaled_device)(
                        (g.adam_grad as *mut f32).add(offset), first_output.cast(),
                        w_need, grad_scale, g.stream), "vk_add_scaled_device dW accumulation")?;
                } else {
                    status((g.cuda_memcpy_async)(g.out2.as_mut_ptr().cast(), first_output,
                        w_need * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "cudaMemcpyAsync dW D2H")?;
                }

                // dX = dY W. The weight matrix comes from the persistent model buffer.
                let second_output = g.c;
                launch_gemm(g, Op::Ab, a_device, cached_w, second_output, t, inp, out)?;
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), second_output,
                    dx_need * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "cudaMemcpyAsync dX D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "cudaStreamSynchronize linear backward pair")?;
                Ok(())
            })()
        };
        if let Err(e) = result {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_cuda_failure(&format!("cuBLAS linear backward: {}", e));
            eprintln!("\\n{}; этот линейный backward-блок досчитаю на CPU", e);
            return false;
        }
        H2D_BYTES.fetch_add(((dy_need + x_need) * 4) as u64, Ordering::Relaxed);
        let d2h_bytes = (dx_need + if gpu_grad_offset.is_some() { 0 } else { w_need }) * 4;
        D2H_BYTES.fetch_add(d2h_bytes as u64, Ordering::Relaxed);
        STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
        if gpu_grad_offset.is_none() {
            for (dst, &value) in gw.iter_mut().zip(g.out2[..w_need].iter()) { *dst += value; }
        }
        for (dst, &value) in dx.iter_mut().zip(g.out[..dx_need].iter()) { *dst += value; }
        GEMM_COUNT.fetch_add(2, Ordering::Relaxed);
        GEMM_NANOS.fetch_add(gemm_started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
        true
    }

    /// Global GQA forward pipeline: QK^T -> causal softmax -> P*V.
    /// Intermediates stay in VRAM; only probabilities (for backward) and the result are downloaded.
    pub fn global_attention_forward(q: &[f32], k: &[f32], v: &[f32],
        probabilities: &mut [f32], result: &mut [f32], rows: usize, t: usize, scale: f32) -> bool {
        let (Some(qn), Some(kn), Some(pn), Some(on)) =
            (rows.checked_mul(super::HD), t.checked_mul(super::HD), rows.checked_mul(t), rows.checked_mul(super::HD))
            else { return false; };
        let work = rows.checked_mul(t).and_then(|x| x.checked_mul(super::HD)).unwrap_or(usize::MAX);
        if rows == 0 || t == 0 || rows % t != 0 || q.len() < qn || k.len() < kn || v.len() < kn
            || probabilities.len() < pn || result.len() < on || pn > MAX_ATTN || qn > MAX || kn > MAX
            || on > MAX || rows > i32::MAX as usize || t > i32::MAX as usize || work < 250_000 {
            return false;
        }
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let Some(kernels) = g.kernels else {
            mark_cuda_failure("global attention не получил native CUDA kernels");
            return false;
        };
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                let (a_device, b_device, c_device) = (g.a, g.b, g.c);
                status((g.cuda_memcpy_async)(a_device, q.as_ptr().cast(), qn * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention Q H2D")?;
                status((g.cuda_memcpy_async)(b_device, k.as_ptr().cast(), kn * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention K H2D")?;
                launch_gemm(g, Op::Abt, a_device, b_device, c_device, rows, t, super::HD)?;
                let kernel_started = std::time::Instant::now();
                status((kernels.causal_softmax_device)(g.c.cast(), rows as i32, t as i32, scale, g.stream),
                    "device causal softmax")?;

                // Q has been consumed by QK. Reuse its allocation for PV output.
                status((g.cuda_memcpy_async)(b_device, v.as_ptr().cast(), kn * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention V H2D")?;
                launch_gemm(g, Op::Ab, c_device, b_device, a_device, rows, super::HD, t)?;
                status((g.cuda_memcpy_async)(g.out2.as_mut_ptr().cast(), c_device.cast(), pn * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "attention probabilities D2H")?;
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), a_device.cast(), on * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "attention output D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "attention forward stream synchronize")?;
                Ok(())
            })()
        };
        if let Err(e) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_cuda_failure(&format!("global attention forward pipeline: {}", e));
            eprintln!("CUDA global attention forward: {}", e);
            return false;
        }
        probabilities[..pn].copy_from_slice(&g.out2[..pn]);
        result[..on].copy_from_slice(&g.out[..on]);
        record_pipeline_io((qn + 2 * kn) * 4, (pn + on) * 4, started.elapsed());
        GEMM_COUNT.fetch_add(2, Ordering::Relaxed);
        true
    }

    /// Global GQA backward pipeline: dV, dScore, softmax backward, dQ and dK.
    /// dQ/dK/dV leave the GPU only after all matrix products are complete.
    pub fn global_attention_backward(q: &[f32], k: &[f32], v: &[f32], probabilities: &[f32],
        dout: &[f32], dq: &mut [f32], dk: &mut [f32], dv: &mut [f32], rows: usize, t: usize, scale: f32) -> bool {
        let (Some(hidden), Some(head), Some(matrix)) =
            (rows.checked_mul(super::HD), t.checked_mul(super::HD), rows.checked_mul(t))
            else { return false; };
        let work = rows.checked_mul(t).and_then(|x| x.checked_mul(super::HD)).unwrap_or(usize::MAX);
        if rows == 0 || t == 0 || rows % t != 0 || q.len() < hidden || dout.len() < hidden
            || k.len() < head || v.len() < head || probabilities.len() < matrix
            || dq.len() < hidden || dk.len() < head || dv.len() < head
            || matrix > MAX_ATTN || hidden > MAX || head > MAX || head.saturating_mul(2) > MAX
            || rows > i32::MAX as usize || t > i32::MAX as usize || work < 250_000 {
            return false;
        }
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let Some(kernels) = g.kernels else {
            mark_cuda_failure("global attention backward не получил native CUDA kernels");
            return false;
        };
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                let (a_device, b_device, c_device, prob_device, score_device) =
                    (g.a, g.b, g.c, g.attn_probs, g.attn_scores);
                status((g.cuda_memcpy_async)(prob_device, probabilities.as_ptr().cast(), matrix * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention probabilities H2D")?;
                status((g.cuda_memcpy_async)(a_device, dout.as_ptr().cast(), hidden * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention dO H2D")?;
                status((g.cuda_memcpy_async)(b_device, v.as_ptr().cast(), head * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention V H2D")?;

                // dV = P^T dO.
                launch_gemm(g, Op::Atb, prob_device, a_device, c_device, t, super::HD, rows)?;
                status((g.cuda_memcpy_async)(g.out2.as_mut_ptr().cast(), c_device.cast(), head * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "attention dV D2H")?;

                // dScore = dO V^T, then ds = softmax_backward(P, dScore).
                launch_gemm(g, Op::Abt, a_device, b_device, score_device, rows, t, super::HD)?;
                let kernel_started = std::time::Instant::now();
                status((kernels.attention_softmax_backward_device)(prob_device.cast(), score_device.cast(),
                    score_device.cast(), rows as i32, t as i32, scale, g.stream),
                    "device attention softmax backward")?;
                KERNEL_NANOS.fetch_add(kernel_started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);

                // dQ = ds K. V is no longer needed, so reuse B for K.
                status((g.cuda_memcpy_async)(b_device, k.as_ptr().cast(), head * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention K H2D")?;
                launch_gemm(g, Op::Ab, score_device, b_device, c_device, rows, super::HD, t)?;
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), c_device.cast(), hidden * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "attention dQ D2H")?;

                // dK = ds^T Q. dQ has already been queued for download; reuse C.
                status((g.cuda_memcpy_async)(b_device, q.as_ptr().cast(), hidden * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "attention Q H2D")?;
                launch_gemm(g, Op::Atb, score_device, b_device, c_device, t, super::HD, rows)?;
                status((g.cuda_memcpy_async)(g.out2.as_mut_ptr().add(head).cast(), c_device.cast(), head * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "attention dK D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "attention backward stream synchronize")?;
                Ok(())
            })()
        };
        if let Err(e) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_cuda_failure(&format!("global attention backward pipeline: {}", e));
            eprintln!("CUDA global attention backward: {}", e);
            return false;
        }
        dq[..hidden].copy_from_slice(&g.out[..hidden]);
        dv[..head].copy_from_slice(&g.out2[..head]);
        dk[..head].copy_from_slice(&g.out2[head..head * 2]);
        record_pipeline_io((matrix + 2 * hidden + 2 * head) * 4,
            (hidden + 2 * head) * 4, started.elapsed());
        GEMM_COUNT.fetch_add(3, Ordering::Relaxed);
        true
    }

    /// FFN backward using the per-pass VRAM activation cache.
    /// The host transfers only dY in and dX + the small RMSNorm dGamma out.
    pub fn ffn_backward(gamma: &[f32], grad_gamma: &mut [f32],
        gate_w: &[f32], down_w: &[f32], dout: &[f32], dx: &mut [f32],
        rows: usize, clamp: f32) -> bool {
        let (Some(n), Some(nf), Some(gate_len), Some(down_len)) = (
            rows.checked_mul(super::D), rows.checked_mul(super::F),
            (2 * super::F).checked_mul(super::D), super::D.checked_mul(super::F))
            else { mark_ffn_cache_failure("FFN backward size overflow"); return false; };
        if rows == 0 || rows > super::BLOCK || gamma.len() < super::D || grad_gamma.len() < super::D
            || gate_w.len() < gate_len || down_w.len() < down_len
            || dout.len() < n || dx.len() < n || nf.saturating_mul(2) > MAX {
            mark_ffn_cache_failure("FFN backward received invalid tensor dimensions");
            return false;
        }
        let Some(workers) = get() else {
            mark_ffn_cache_failure("FFN backward lost its CUDA context");
            return false;
        };
        let Some(lock) = workers.first() else {
            mark_ffn_cache_failure("FFN backward has no CUDA worker");
            return false;
        };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        if !g.ffn_cache_enabled || !g.adam_grad_accum_active || g.ffn_backward_cursor == 0
            || g.adam_grad.is_null() {
            mark_ffn_cache_failure("FFN backward cache/Adam gradient state is not ready");
            return false;
        }
        let cache_index = g.ffn_backward_cursor - 1;
        let slot = g.ffn_cache[cache_index];
        let Some(kernels) = g.kernels else {
            mark_ffn_cache_failure("FFN device backward kernels are unavailable");
            return false;
        };
        let (Some(gamma_device), Some(gate_weight_device), Some(down_weight_device)) = (unsafe {
            (cached_weight_slice(g, &gamma[..super::D]),
             cached_weight_slice(g, &gate_w[..gate_len]),
             cached_weight_slice(g, &down_w[..down_len]))
        }) else {
            mark_ffn_cache_failure("FFN backward could not resolve model weights in VRAM");
            return false;
        };
        let weight_offset = |slice: &[f32], len: usize| -> Option<usize> {
            let start = slice.as_ptr() as usize;
            let offset = start.checked_sub(g.host_weights_ptr)?;
            let bytes = len.checked_mul(4)?;
            if offset % 4 != 0 || offset.checked_add(bytes)? > g.host_weights_len.checked_mul(4)? {
                None
            } else { Some(offset / 4) }
        };
        let Some(down_offset) = weight_offset(down_w, down_len) else {
            mark_ffn_cache_failure("FFN down-weight gradient offset is invalid");
            return false;
        };
        let Some(gate_offset) = weight_offset(gate_w, gate_len) else {
            mark_ffn_cache_failure("FFN gate-weight gradient offset is invalid");
            return false;
        };
        let grad_scale = 1.0f32 / (super::BATCH * super::ACCUM_STEPS) as f32;
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(g.a, dout.as_ptr().cast(), n * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "FFN backward dY H2D")?;

                // dW_down = dY^T * act; accumulate directly into persistent Adam grad.
                launch_gemm(g, Op::Atb, g.a, slot.act, g.c, super::D, super::F, rows)?;
                status((kernels.add_scaled_device)(
                    (g.adam_grad as *mut f32).add(down_offset), g.c.cast(),
                    down_len, grad_scale, g.stream), "FFN dW_down accumulation")?;

                // dAct = dY * W_down.
                launch_gemm(g, Op::Ab, g.a, down_weight_device, g.c, rows, super::F, super::D)?;

                // One packed matrix feeds dW_gate and dNorm GEMMs.
                status((kernels.swiglu_backward_packed_device)(
                    g.c.cast(), slot.gate.cast(), slot.up.cast(), g.b.cast(),
                    rows as i32, super::F as i32, clamp, g.stream),
                    "FFN packed SwiGLU backward")?;
                launch_gemm(g, Op::Atb, g.b, slot.norm_out, g.c,
                    2 * super::F, super::D, rows)?;
                status((kernels.add_scaled_device)(
                    (g.adam_grad as *mut f32).add(gate_offset), g.c.cast(),
                    gate_len, grad_scale, g.stream), "FFN dW_gate accumulation")?;
                launch_gemm(g, Op::Ab, g.b, gate_weight_device, g.c,
                    rows, super::D, 2 * super::F)?;

                status((kernels.rmsnorm_back_device)(
                    gamma_device.cast(), slot.hat.cast(), slot.rstd.cast(), g.c.cast(),
                    g.a.cast(), g.attn_scores.cast(), rows as i32, super::D as i32, g.stream),
                    "FFN RMSNorm backward")?;
                status((g.cuda_memcpy_async)(g.out.as_mut_ptr().cast(), g.a.cast(), n * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN dX D2H")?;
                status((g.cuda_memcpy_async)(g.out2.as_mut_ptr().cast(), g.attn_scores.cast(),
                    super::D * 4, CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN dGamma D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "FFN backward synchronize")?;
                Ok(())
            })()
        };
        if let Err(error) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_ffn_cache_failure(&format!("device-resident FFN backward: {}", error));
            eprintln!("CUDA FFN device-resident backward: {}", error);
            return false;
        }
        g.ffn_backward_cursor -= 1;
        for (dst, &value) in dx[..n].iter_mut().zip(g.out[..n].iter()) { *dst += value; }
        for (dst, &value) in grad_gamma[..super::D].iter_mut().zip(g.out2[..super::D].iter()) {
            *dst += value;
        }
        record_pipeline_io(n * 4, (n + super::D) * 4, started.elapsed());
        GEMM_COUNT.fetch_add(4, Ordering::Relaxed);
        true
    }

    /// Fused FFN forward: RMSNorm -> gate/up GEMM -> SwiGLU -> down GEMM.
    /// Intermediates stay resident on the GPU; only activations required by backward are downloaded.
    pub fn ffn_forward(gamma: &[f32], x: &[f32], gate_w: &[f32], down_w: &[f32],
        hat: &mut [f32], rstd: &mut [f32], norm_out: &mut [f32],
        gate: &mut [f32], up: &mut [f32], act: &mut [f32], output: &mut [f32],
        rows: usize, clamp: f32) -> bool {
        let (Some(n), Some(nf), Some(packed), Some(gate_weight_len), Some(down_weight_len)) = (
            rows.checked_mul(super::D), rows.checked_mul(super::F),
            rows.checked_mul(2 * super::F), (2 * super::F).checked_mul(super::D),
            super::D.checked_mul(super::F)) else { return false; };
        let work = rows.checked_mul(super::D).and_then(|v| v.checked_mul(super::F)).unwrap_or(usize::MAX);
        if rows == 0 || rows > super::BLOCK || gamma.len() < super::D || x.len() < n
            || gate_w.len() < gate_weight_len || down_w.len() < down_weight_len
            || hat.len() < n || rstd.len() < rows || norm_out.len() < n
            || gate.len() < nf || up.len() < nf || act.len() < nf || output.len() < n
            || n > MAX || packed > MAX || n > MAX_ATTN || nf > MAX_ATTN
            || rows > i32::MAX as usize || work < 250_000 {
            return false;
        }
        let Some(workers) = get() else { return false; };
        let Some(lock) = workers.first() else { return false; };
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let Some(kernels) = g.kernels else {
            mark_cuda_failure("FFN fused forward требует native CUDA kernels");
            return false;
        };
        let (Some(gamma_device), Some(gate_weight_device), Some(down_weight_device)) = (unsafe {
            (cached_weight_slice(g, &gamma[..super::D]),
             cached_weight_slice(g, &gate_w[..gate_weight_len]),
             cached_weight_slice(g, &down_w[..down_weight_len]))
        }) else {
            mark_cuda_failure("FFN fused forward не нашёл актуальные веса в VRAM");
            return false;
        };
        if g.ffn_cache_enabled {
            let cache_index = g.ffn_cache_count;
            if cache_index >= g.ffn_cache.len() {
                mark_ffn_cache_failure("FFN cache cursor exceeded preallocated slots");
                return true;
            }
            let slot = g.ffn_cache[cache_index];
            let started = std::time::Instant::now();
            let result_status = unsafe {
                (|| -> Result<(), String> {
                    status((g.cuda_memcpy_async)(g.a, x.as_ptr().cast(), n * 4,
                        CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "FFN cached input H2D")?;
                    let kernel_started = std::time::Instant::now();
                    status((kernels.rmsnorm_device)(g.a.cast(), gamma_device.cast(),
                        slot.hat.cast(), slot.rstd.cast(), slot.norm_out.cast(),
                        rows as i32, super::D as i32, super::NORM_EPS, g.stream),
                        "FFN cached RMSNorm")?;
                    launch_gemm(g, Op::Abt, slot.norm_out, gate_weight_device, g.c,
                        rows, 2 * super::F, super::D)?;
                    status((kernels.split_gate_up_device)(g.c.cast(), slot.gate.cast(),
                        slot.up.cast(), rows as i32, super::F as i32, g.stream),
                        "FFN cached split gate/up")?;
                    status((kernels.swiglu_forward_device)(slot.gate.cast(), slot.up.cast(),
                        slot.act.cast(), nf, clamp, g.stream), "FFN cached SwiGLU")?;
                    launch_gemm(g, Op::Abt, slot.act, down_weight_device, g.c,
                        rows, super::D, super::F)?;
                    KERNEL_NANOS.fetch_add(kernel_started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                        Ordering::Relaxed);
                    status((g.cuda_memcpy_async)(output.as_mut_ptr().cast(), g.c.cast(), n * 4,
                        CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN cached output D2H")?;
                    status((g.cuda_stream_synchronize)(g.stream), "FFN cached forward synchronize")?;
                    Ok(())
                })()
            };
            if let Err(error) = result_status {
                mark_ffn_cache_failure(&format!("device-resident FFN forward: {}", error));
                eprintln!("CUDA FFN device-resident forward: {}", error);
                return true;
            }
            g.ffn_cache_count += 1;
            record_pipeline_io(n * 4, n * 4, started.elapsed());
            GEMM_COUNT.fetch_add(2, Ordering::Relaxed);
            return true;
        }

        let (a_device, b_device, c_device, hat_device, act_device, rstd_device) =
            (g.a, g.b, g.c, g.attn_scores, g.attn_probs, g.norm_rstd);
        let started = std::time::Instant::now();
        let result_status = unsafe {
            (|| -> Result<(), String> {
                status((g.cuda_memcpy_async)(a_device, x.as_ptr().cast(), n * 4,
                    CUDA_MEMCPY_HOST_TO_DEVICE, g.stream), "FFN input H2D")?;
                let kernel_started = std::time::Instant::now();
                status((kernels.rmsnorm_device)(a_device.cast(), gamma_device.cast(),
                    hat_device.cast(), rstd_device.cast(), b_device.cast(),
                    rows as i32, super::D as i32, super::NORM_EPS, g.stream), "FFN RMSNorm device")?;

                launch_gemm(g, Op::Abt, b_device, gate_weight_device, c_device,
                    rows, 2 * super::F, super::D)?;
                // Split only after gate/up GEMM has written C. A has been consumed by RMSNorm.
                status((kernels.split_gate_up_device)(c_device.cast(), a_device.cast(),
                    (a_device as *mut f32).add(nf), rows as i32, super::F as i32, g.stream),
                    "FFN split gate/up device")?;
                // Save raw gate/up for backward before overwriting A with later activations.
                status((g.cuda_memcpy_async)(gate.as_mut_ptr().cast(), a_device.cast(), nf * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN gate cache D2H")?;
                status((g.cuda_memcpy_async)(up.as_mut_ptr().cast(),
                    (a_device as *mut f32).add(nf).cast(), nf * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN up cache D2H")?;
                status((kernels.swiglu_forward_device)(a_device.cast(),
                    (a_device as *mut f32).add(nf).cast(), act_device.cast(), nf, clamp, g.stream),
                    "FFN SwiGLU device")?;
                KERNEL_NANOS.fetch_add(kernel_started.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
                launch_gemm(g, Op::Abt, act_device, down_weight_device, c_device,
                    rows, super::D, super::F)?;

                // Backward needs all of these host-side cache values; download them together at the end.
                status((g.cuda_memcpy_async)(hat.as_mut_ptr().cast(), hat_device.cast(), n * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN RMSNorm hat D2H")?;
                status((g.cuda_memcpy_async)(rstd.as_mut_ptr().cast(), rstd_device.cast(), rows * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN RMSNorm rstd D2H")?;
                status((g.cuda_memcpy_async)(norm_out.as_mut_ptr().cast(), b_device.cast(), n * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN normalized input D2H")?;
                status((g.cuda_memcpy_async)(act.as_mut_ptr().cast(), act_device.cast(), nf * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN SwiGLU activation D2H")?;
                status((g.cuda_memcpy_async)(output.as_mut_ptr().cast(), c_device.cast(), n * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST, g.stream), "FFN down projection D2H")?;
                status((g.cuda_stream_synchronize)(g.stream), "FFN pipeline stream synchronize")?;
                Ok(())
            })()
        };
        if let Err(e) = result_status {
            unsafe { let _ = (g.cuda_stream_synchronize)(g.stream); }
            mark_cuda_failure(&format!("FFN fused forward pipeline: {}", e));
            eprintln!("CUDA FFN pipeline: {}", e);
            return false;
        }
        record_pipeline_io(n * 4, (3 * nf + 3 * n + rows) * 4, started.elapsed());
        GEMM_COUNT.fetch_add(2, Ordering::Relaxed);
        true
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.cublas_destroy)(self.handle);
                let _ = (self.cuda_stream_destroy)(self.stream);
                let _ = (self.cuda_free)(self.a);
                let _ = (self.cuda_free)(self.b);
                let _ = (self.cuda_free)(self.c);
                let _ = (self.cuda_free)(self.attn_probs);
                let _ = (self.cuda_free)(self.attn_scores);
                let _ = (self.cuda_free)(self.norm_rstd);
                let _ = (self.cuda_free)(self.weights);
                for slot in self.ffn_cache.drain(..) {
                    for ptr in [slot.hat, slot.rstd, slot.norm_out, slot.gate, slot.up, slot.act] {
                        if !ptr.is_null() { let _ = (self.cuda_free)(ptr); }
                    }
                }
                for slot in self.attention_cache.drain(..) {
                    for ptr in [slot.q, slot.k, slot.v, slot.att] {
                        if !ptr.is_null() { let _ = (self.cuda_free)(ptr); }
                    }
                }
                if !self._kernel_module.is_null() { free_library(self._kernel_module); }
                // CUDA runtime/cuBLAS modules live for process lifetime.
            }
        }
    }
}

/// y = x W^T; x: t x inp, w: out x inp, y: t x out
fn linear(w: &[f32], x: &[f32], y: &mut [f32], inp: usize, out: usize) {
    if inp == 0 || out == 0 { return; }
    y.fill(0.0);
    let t = x.len() / inp;
    if gpu::mm(gpu::Op::Abt, x, w, y, t, out, inp) { return; }
    gpu::record_linear_cpu_fallback();
    if t == 0 || x.len() < t * inp || y.len() < t * out || w.len() < out * inp { return; }

    let work = t.saturating_mul(out).saturating_mul(inp);
    let workers = cpu_parallel_workers(work, t);
    if workers <= 1 {
        for (xr, yr) in x[..t * inp].chunks_exact(inp).zip(y[..t * out].chunks_exact_mut(out)) {
            for j in 0..out {
                yr[j] = dot(&w[j * inp..(j + 1) * inp], xr);
            }
        }
        return;
    }
    let rows_per_worker = (t + workers - 1) / workers;
    std::thread::scope(|scope| {
        for (x_part, y_part) in x[..t * inp].chunks(rows_per_worker * inp)
            .zip(y[..t * out].chunks_mut(rows_per_worker * out)) {
            scope.spawn(move || {
                for (xr, yr) in x_part.chunks_exact(inp).zip(y_part.chunks_exact_mut(out)) {
                    for j in 0..out {
                        yr[j] = dot(&w[j * inp..(j + 1) * inp], xr);
                    }
                }
            });
        }
    });
}
// === BACKWARD: линейный слой ===
/// gw += dy^T x; dx += dy W
fn linear_back(w: &[f32], gw: &mut [f32], x: &[f32], dy: &[f32], dx: &mut [f32], inp: usize, out: usize) {
    if inp == 0 || out == 0 || x.len() % inp != 0 { return; }
    let t = x.len() / inp;
    if gpu::linear_back(w, gw, x, dy, dx, inp, out) { return; }
    gpu::record_linear_backward_cpu_fallback();
    if t == 0 || x.len() < t * inp || dy.len() < t * out
        || gw.len() < out * inp || dx.len() < t * inp || w.len() < out * inp {
        return;
    }

    let work = t.saturating_mul(out).saturating_mul(inp);
    let workers = cpu_parallel_workers(work, t.max(out));
    if workers <= 1 {
        for ((xr, dyr), dxr) in x[..t * inp].chunks_exact(inp)
            .zip(dy[..t * out].chunks_exact(out)).zip(dx[..t * inp].chunks_exact_mut(inp)) {
            for j in 0..out {
                let g = dyr[j];
                axpy(g, xr, &mut gw[j * inp..(j + 1) * inp]);
                axpy(g, &w[j * inp..(j + 1) * inp], dxr);
            }
        }
        return;
    }

    let out_rows_per_worker = (out + workers - 1) / workers;
    let token_rows_per_worker = (t + workers - 1) / workers;
    std::thread::scope(|scope| {
        // dW: each thread owns a disjoint range of output-neuron rows.
        for (chunk_index, gw_part) in gw[..out * inp].chunks_mut(out_rows_per_worker * inp).enumerate() {
            let first_output = chunk_index * out_rows_per_worker;
            scope.spawn(move || {
                for (local_output, gw_row) in gw_part.chunks_exact_mut(inp).enumerate() {
                    let j = first_output + local_output;
                    for (xr, dyr) in x[..t * inp].chunks_exact(inp).zip(dy[..t * out].chunks_exact(out)) {
                        axpy(dyr[j], xr, gw_row);
                    }
                }
            });
        }

        // dX: each thread owns disjoint token rows; reads of W and dY are shared.
        for (chunk_index, dx_part) in dx[..t * inp].chunks_mut(token_rows_per_worker * inp).enumerate() {
            let first_token = chunk_index * token_rows_per_worker;
            let x_part = &x[first_token * inp..first_token * inp + dx_part.len()];
            let dy_part = &dy[first_token * out..first_token * out + (dx_part.len() / inp) * out];
            scope.spawn(move || {
                for ((xr, dyr), dxr) in x_part.chunks_exact(inp)
                    .zip(dy_part.chunks_exact(out)).zip(dx_part.chunks_exact_mut(inp)) {
                    for j in 0..out {
                        axpy(dyr[j], &w[j * inp..(j + 1) * inp], dxr);
                    }
                    let _ = xr; // dX does not depend on X; paired only to keep the row partition explicit.
                }
            });
        }
    });
}
/// RMSNorm по строкам длины gamma.len(): hat = x / rms(x), y = hat * gamma
fn rmsnorm(gamma: &[f32], x: &[f32], hat: &mut [f32], rstd: &mut [f32], y: &mut [f32]) {
    let dim = gamma.len();
    if dim == 0 || x.len() % dim != 0 { return; }
    if gpu::rmsnorm(gamma, x, hat, rstd, y) { return; }
    gpu::record_required_cuda_fallback("RMSNorm forward");
    let rows = x.len() / dim;
    if hat.len() < x.len() || y.len() < x.len() || rstd.len() < rows { return; }
    let workers = cpu_parallel_workers(rows.saturating_mul(dim), rows);
    if workers <= 1 {
        for (row, xr) in x.chunks_exact(dim).enumerate() {
            rstd[row] = 1.0 / (dot(xr, xr) / dim as f32 + NORM_EPS).sqrt();
            for d in 0..dim {
                let i = row * dim + d;
                hat[i] = xr[d] * rstd[row];
                y[i] = hat[i] * gamma[d];
            }
        }
        return;
    }
    let rows_per_worker = (rows + workers - 1) / workers;
    std::thread::scope(|scope| {
        let x_chunks = x[..rows * dim].chunks(rows_per_worker * dim);
        let hat_chunks = hat[..rows * dim].chunks_mut(rows_per_worker * dim);
        let rstd_chunks = rstd[..rows].chunks_mut(rows_per_worker);
        let y_chunks = y[..rows * dim].chunks_mut(rows_per_worker * dim);
        for (x_part, (hat_part, (rstd_part, y_part))) in
            x_chunks.zip(hat_chunks.zip(rstd_chunks.zip(y_chunks))) {
            scope.spawn(move || {
                for (local_row, (xr, (hr, yr))) in x_part.chunks_exact(dim)
                    .zip(hat_part.chunks_exact_mut(dim).zip(y_part.chunks_exact_mut(dim))).enumerate() {
                    let inv = 1.0 / (dot(xr, xr) / dim as f32 + NORM_EPS).sqrt();
                    rstd_part[local_row] = inv;
                    for d in 0..dim {
                        hr[d] = xr[d] * inv;
                        yr[d] = hr[d] * gamma[d];
                    }
                }
            });
        }
    });
}
/// dx += rstd * (dh - hat * mean(dh * hat)), dh = dy * gamma
fn rmsnorm_back(gamma: &[f32], grad: &mut [f32], hat: &[f32], rstd: &[f32], dy: &[f32], dx: &mut [f32]) {
    let dim = gamma.len();
    if dim == 0 || dy.len() % dim != 0 { return; }
    if gpu::rmsnorm_back(gamma, grad, hat, rstd, dy, dx) { return; }
    gpu::record_required_cuda_fallback("RMSNorm backward");
    let rows = dy.len() / dim;
    if grad.len() < dim || hat.len() < dy.len() || rstd.len() < rows || dx.len() < dy.len() { return; }
    let workers = cpu_parallel_workers(rows.saturating_mul(dim), rows);
    if workers <= 1 {
        let mut buf = [0.0f32; D];
        for (row, (dyr, hr)) in dy.chunks_exact(dim).zip(hat.chunks_exact(dim)).enumerate() {
            let dh = &mut buf[..dim];
            for d in 0..dim {
                grad[d] += dyr[d] * hr[d];
                dh[d] = dyr[d] * gamma[d];
            }
            let mean = dot(dh, hr) / dim as f32;
            for d in 0..dim {
                dx[row * dim + d] += rstd[row] * (dh[d] - hr[d] * mean);
            }
        }
        return;
    }

    let rows_per_worker = (rows + workers - 1) / workers;
    let partials = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_index, dx_part) in dx[..rows * dim].chunks_mut(rows_per_worker * dim).enumerate() {
            let first_row = chunk_index * rows_per_worker;
            let row_count = dx_part.len() / dim;
            let dy_part = &dy[first_row * dim..(first_row + row_count) * dim];
            let hat_part = &hat[first_row * dim..(first_row + row_count) * dim];
            let rstd_part = &rstd[first_row..first_row + row_count];
            handles.push(scope.spawn(move || {
                let mut local_grad = vec![0.0f32; dim];
                let mut buf = [0.0f32; D];
                for (row, ((dyr, hr), dxr)) in dy_part.chunks_exact(dim)
                    .zip(hat_part.chunks_exact(dim)).zip(dx_part.chunks_exact_mut(dim)).enumerate() {
                    let dh = &mut buf[..dim];
                    for d in 0..dim {
                        local_grad[d] += dyr[d] * hr[d];
                        dh[d] = dyr[d] * gamma[d];
                    }
                    let mean = dot(dh, hr) / dim as f32;
                    for d in 0..dim {
                        dxr[d] += rstd_part[row] * (dh[d] - hr[d] * mean);
                    }
                }
                local_grad
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| vec![f32::NAN; dim])).collect::<Vec<_>>()
    });
    for local_grad in partials {
        axpy(1.0, &local_grad, &mut grad[..dim]);
    }
}

/// Стандартный RoPE base остаётся неизменным при расширении контекста:
/// так старые веса, обученные на 128 токенах, сохраняют прежнюю геометрию позиций.
fn rope_base(_ctx: usize) -> f32 {
    ROPE_BASE
}

/// Таблица cos/sin для позиций
fn rope_table(ctx: usize) -> Vec<(f32, f32)> {
    let base = rope_base(ctx);
    let mut t = Vec::with_capacity(ctx * HD / 2);
    for pos in 0..ctx {
        for i in 0..HD / 2 {
            let a = pos as f32 * base.powf(-2.0 * i as f32 / HD as f32);
            t.push((a.cos(), a.sin()));
        }
    }
    t
}

/// Поворот пар (x[i], x[i+HD/2]) как в Qwen; sign = -1 это обратный поворот
fn rope(x: &mut [f32], table: &[(f32, f32)], sign: f32) {
    let (lo, hi) = x.split_at_mut(HD / 2);
    for ((a, b), &(c, s)) in lo.iter_mut().zip(hi.iter_mut()).zip(table) {
        let (u, v) = (*a, *b);
        *a = u * c - sign * s * v;
        *b = sign * s * u + v * c;
    }
}

/// Поворачивает все головы во всех позициях (строка = heads * HD)
fn rope_all(x: &mut [f32], table: &[(f32, f32)], heads: usize, sign: f32) {
    if gpu::rope(x, table, heads, HD, sign) { return; }
    gpu::record_required_cuda_fallback("RoPE");
    let row_width = heads * HD;
    if row_width == 0 || x.len() % row_width != 0 { return; }
    let rows = x.len() / row_width;
    let workers = cpu_parallel_workers(rows.saturating_mul(row_width), rows);
    if workers <= 1 {
        for (pos, row) in x.chunks_exact_mut(row_width).enumerate() {
            let tb = &table[pos * HD / 2..(pos + 1) * HD / 2];
            for head in row.chunks_exact_mut(HD) { rope(head, tb, sign); }
        }
        return;
    }
    let rows_per_worker = (rows + workers - 1) / workers;
    std::thread::scope(|scope| {
        for (chunk_index, part) in x.chunks_mut(rows_per_worker * row_width).enumerate() {
            let first_row = chunk_index * rows_per_worker;
            scope.spawn(move || {
                for (offset, row) in part.chunks_exact_mut(row_width).enumerate() {
                    let pos = first_row + offset;
                    let table_row = &table[pos * HD / 2..(pos + 1) * HD / 2];
                    for head in row.chunks_exact_mut(HD) { rope(head, table_row, sign); }
                }
            });
        }
    });
}
/// Первая позиция, которую видит токен i в слое l.
fn first_seen(l: usize, i: usize) -> usize {
    if is_local(l) { i.saturating_sub(WINDOW - 1) } else { 0 }
}

/// Ширина сохранённой attention-строки: локальным слоям хватает WINDOW элементов.
const fn attention_width(l: usize) -> usize {
    if is_local(l) { WINDOW } else { BLOCK }
}

/// Смещение в компактной attention-матрице.
fn attention_slot(l: usize, j: usize, lo: usize) -> usize {
    if is_local(l) { j - lo } else { j }
}

// === MODEL: предаллоцированные буферы ===
struct Cache {
    hat1: Vec<f32>, rstd1: Vec<f32>, n1: Vec<f32>,
    qr: Vec<f32>, qhat: Vec<f32>, qstd: Vec<f32>, q: Vec<f32>,
    kr: Vec<f32>, khat: Vec<f32>, kstd: Vec<f32>, k: Vec<f32>,
    v: Vec<f32>, att: Vec<f32>, ao: Vec<f32>, proj: Vec<f32>, og: Vec<f32>,
    hat2: Vec<f32>, rstd2: Vec<f32>, n2: Vec<f32>,
    gate: Vec<f32>, up: Vec<f32>, act: Vec<f32>,
}

#[derive(Default)]
struct AttentionScratch {
    // These are lazily resized to the active sequence length and then reused.
    q_pair: Vec<f32>, key: Vec<f32>, value: Vec<f32>, out_pair: Vec<f32>,
    mat0: Vec<f32>, mat1: Vec<f32>, mat2: Vec<f32>,
    dval: Vec<f32>, dq_pair: Vec<f32>, dk_group: Vec<f32>, pair_dk: Vec<f32>, pair_dv: Vec<f32>,
}

impl AttentionScratch {
    fn ensure_forward(&mut self, pair_tokens: usize, t: usize) {
        let matrix = pair_tokens.saturating_mul(t);
        let hidden = pair_tokens.saturating_mul(HD);
        let head = t.saturating_mul(HD);
        self.q_pair.resize(hidden, 0.0);
        self.key.resize(head, 0.0);
        self.value.resize(head, 0.0);
        self.out_pair.resize(hidden, 0.0);
        self.mat0.resize(matrix, 0.0); // QK scores
        self.mat1.resize(matrix, 0.0); // probabilities
    }

    fn ensure_backward(&mut self, pair_tokens: usize, t: usize) {
        let matrix = pair_tokens.saturating_mul(t);
        let hidden = pair_tokens.saturating_mul(HD);
        let head = t.saturating_mul(HD);
        self.q_pair.resize(hidden, 0.0);
        self.key.resize(head, 0.0);
        self.value.resize(head, 0.0);
        self.out_pair.resize(hidden, 0.0);
        self.mat0.resize(matrix, 0.0); // probabilities
        self.mat1.resize(matrix, 0.0); // dScores
        self.mat2.resize(matrix, 0.0); // dSoftmax
        self.dval.resize(head, 0.0);
        self.dq_pair.resize(hidden, 0.0);
        self.dk_group.resize(head, 0.0);
        self.pair_dk.resize(hidden, 0.0);
        self.pair_dv.resize(hidden, 0.0);
    }
}

#[derive(Default)]
struct StageTimings {
    forward: f64,
    attention_forward: f64,
    ffn_forward: f64,
    backward: f64,
    attention_backward: f64,
    cross_entropy: f64,
}

impl StageTimings {
    fn reset(&mut self) {
        self.forward = 0.0;
        self.attention_forward = 0.0;
        self.ffn_forward = 0.0;
        self.backward = 0.0;
        self.attention_backward = 0.0;
        self.cross_entropy = 0.0;
    }
}

struct Work {
    layers: Vec<Cache>,
    rope: Vec<(f32, f32)>,
    x: Vec<f32>, tmp: Vec<f32>, attn: Vec<f32>,
    hat: Vec<f32>, rstd: Vec<f32>, lnf: Vec<f32>,
    logits: Vec<f32>, mtp_h: Vec<f32>, mtp: Vec<f32>,
    dx: Vec<f32>, dy: Vec<f32>, carry: Vec<f32>, dh: Vec<f32>,
    dq: Vec<f32>, dk: Vec<f32>, dv: Vec<f32>, dqr: Vec<f32>, dkr: Vec<f32>,
    dgate: Vec<f32>, dup: Vec<f32>, dact: Vec<f32>, dlogits: Vec<f32>,
    grad: Vec<f32>,
    attention_scratch: AttentionScratch,
    stage_timings: StageTimings,
    idx: Vec<usize>, tgt: Vec<usize>, mask: Vec<f32>,
    loss: f32,
}

fn zeros(n: usize) -> Vec<f32> {
    vec![0.0; n]
}

impl Work {
    fn new(train: bool) -> Self {
        let n = BLOCK * D;
        let nk = BLOCK * KV;
        let layers = (0..N_LAYER * LOOP)
            .map(|pass| {
                let att_width = attention_width(pass % N_LAYER);
                Cache {
                    hat1: zeros(n), rstd1: zeros(BLOCK), n1: zeros(n),
                    qr: zeros(n), qhat: zeros(n), qstd: zeros(BLOCK * N_HEAD), q: zeros(n),
                    kr: zeros(nk), khat: zeros(nk), kstd: zeros(BLOCK * N_KV), k: zeros(nk),
                    v: zeros(nk), att: zeros(N_HEAD * BLOCK * att_width), ao: zeros(n), proj: zeros(n), og: zeros(n),
                    hat2: zeros(n), rstd2: zeros(BLOCK), n2: zeros(n),
                    gate: zeros(BLOCK * F), up: zeros(BLOCK * F), act: zeros(BLOCK * F),
                }
            })
            .collect();
        let big = |yes: bool, len: usize| if yes { zeros(len) } else { Vec::new() };
        Work {
            layers,
            rope: rope_table(CTX),
            x: zeros(n), tmp: zeros(n), attn: zeros(n),
            hat: zeros(n), rstd: zeros(BLOCK), lnf: zeros(n),
            logits: zeros(BLOCK * VOCAB), mtp_h: big(train, n), mtp: big(train, BLOCK * VOCAB),
            dx: big(train, n), dy: big(train, n), carry: big(train, n), dh: big(train, n),
            dq: big(train, n), dk: big(train, nk), dv: big(train, nk), dqr: big(train, n), dkr: big(train, nk),
            dgate: big(train, BLOCK * F), dup: big(train, BLOCK * F), dact: big(train, BLOCK * F),
            dlogits: big(train, BLOCK * VOCAB),
            grad: big(train, TOTAL),
            attention_scratch: AttentionScratch::default(),
            stage_timings: StageTimings::default(),
            idx: Vec::with_capacity(BLOCK), tgt: Vec::with_capacity(BLOCK), mask: vec![1.0; BLOCK],
            loss: 0.0,
        }
    }
}

// === FORWARD ===
/// Multi-head attention: two Q heads sharing one KV head are packed into a single GEMM.
/// The local-window path keeps its exact CPU implementation; global attention is batched by GQA pair.
fn attention_forward(q: &[f32], k: &[f32], v: &[f32], att: &mut [f32], ao: &mut [f32],
    t: usize, layer: usize, pass: usize, scale: f32, scratch: &mut AttentionScratch) {
    ao.fill(0.0);
    if gpu::attention_cache_enabled(pass) && is_local(layer) {
        if gpu::local_attention_forward_cached(q, k, v, ao, t, scale, pass) { return; }
        if gpu::execution_failed() { return; }
    }
    if is_local(layer) {
        if gpu::local_attention_forward(q, k, v, att, ao, t, scale) { return; }
        gpu::record_required_cuda_fallback("local attention forward");
    }
    let pair_heads = N_HEAD / N_KV;
    let pair_tokens = pair_heads * t;
    scratch.ensure_forward(pair_tokens, t);
    let AttentionScratch { q_pair, key: kh, value: vh, out_pair: result,
        mat0: scores, mat1: probs, .. } = scratch;

    for kv in 0..N_KV {
        kh.fill(0.0);
        vh.fill(0.0);
        for i in 0..t {
            kh[i * HD..(i + 1) * HD]
                .copy_from_slice(&k[i * KV + kv * HD..i * KV + (kv + 1) * HD]);
            vh[i * HD..(i + 1) * HD]
                .copy_from_slice(&v[i * KV + kv * HD..i * KV + (kv + 1) * HD]);
        }
        for pair in 0..pair_heads {
            let h = kv * pair_heads + pair;
            let base = pair * t * HD;
            for i in 0..t {
                q_pair[base + i * HD..base + (i + 1) * HD]
                    .copy_from_slice(&q[i * D + h * HD..i * D + (h + 1) * HD]);
            }
        }

        // Global attention performs QK, causal softmax and PV in one CUDA stream.
        let cached_attention = gpu::attention_cache_enabled(pass);
        let gpu_done = !is_local(layer) && if cached_attention {
            gpu::global_attention_forward_cached(q_pair, kh, vh, result, pair_tokens, t, scale, pass, kv)
        } else {
            gpu::global_attention_forward(q_pair, kh, vh, probs, result, pair_tokens, t, scale)
        };
        if !is_local(layer) && !gpu_done {
            if cached_attention {
                if !gpu::execution_failed() { gpu::record_required_cuda_fallback("cached global attention forward"); }
            } else { gpu::record_required_cuda_fallback("global attention forward"); }
        }
        if cached_attention && !gpu_done && gpu::execution_failed() { return; }
        if gpu_done {
            if !cached_attention {
                let width = attention_width(layer);
                let att_head_stride = BLOCK * width;
                let att_base = kv * pair_heads * att_head_stride;
                let att_slice = &mut att[att_base..att_base + pair_heads * att_head_stride];
                for pair in 0..pair_heads {
                    let score_part = &probs[pair * t * t..(pair + 1) * t * t];
                    let att_head = &mut att_slice[pair * att_head_stride..(pair + 1) * att_head_stride];
                    for i in 0..t {
                        let lo = first_seen(layer, i);
                        let valid = i - lo + 1;
                        let row = i * width;
                        att_head[row..row + width].fill(0.0);
                        let slot = attention_slot(layer, lo, lo);
                        att_head[row + slot..row + slot + valid]
                            .copy_from_slice(&score_part[i * t + lo..i * t + i + 1]);
                    }
                }
            }
        } else {
            scores.fill(0.0);
            probs.fill(0.0);
            result.fill(0.0);
            let width = attention_width(layer);
            let att_head_stride = BLOCK * width;
            let att_base = kv * pair_heads * att_head_stride;
            let att_slice = &mut att[att_base..att_base + pair_heads * att_head_stride];
            let key_head = &kh[..t * HD];
            let value_head = &vh[..t * HD];
            let compute_head = |q_head: &[f32], score_head: &mut [f32], prob_head: &mut [f32],
                                result_head: &mut [f32], att_head: &mut [f32]| {
                score_head.fill(0.0);
                prob_head.fill(0.0);
                result_head.fill(0.0);
                for i in 0..t {
                    let lo = first_seen(layer, i);
                    let att_row = i * width;
                    let score_row = i * t;
                    att_head[att_row..att_row + width].fill(0.0);
                    for j in lo..=i {
                        score_head[score_row + j] = dot(
                            &q_head[i * HD..(i + 1) * HD],
                            &key_head[j * HD..(j + 1) * HD],
                        ) * scale;
                    }
                    softmax(&mut score_head[score_row + lo..score_row + i + 1]);
                    for j in lo..=i {
                        let probability = score_head[score_row + j];
                        prob_head[score_row + j] = probability;
                        att_head[att_row + attention_slot(layer, j, lo)] = probability;
                        axpy(probability, &value_head[j * HD..(j + 1) * HD],
                            &mut result_head[i * HD..(i + 1) * HD]);
                    }
                }
            };
            let work = pair_heads.saturating_mul(t).saturating_mul(t).saturating_mul(HD);
            let workers = cpu_parallel_workers(work, pair_heads);
            if workers <= 1 {
                for pair in 0..pair_heads {
                    compute_head(
                        &q_pair[pair * t * HD..(pair + 1) * t * HD],
                        &mut scores[pair * t * t..(pair + 1) * t * t],
                        &mut probs[pair * t * t..(pair + 1) * t * t],
                        &mut result[pair * t * HD..(pair + 1) * t * HD],
                        &mut att_slice[pair * att_head_stride..(pair + 1) * att_head_stride],
                    );
                }
            } else {
                std::thread::scope(|scope| {
                    let q_parts = q_pair.chunks_exact(t * HD);
                    let score_parts = scores.chunks_mut(t * t);
                    let prob_parts = probs.chunks_mut(t * t);
                    let result_parts = result.chunks_mut(t * HD);
                    let att_parts = att_slice.chunks_mut(att_head_stride);
                    for ((((q_part, score_part), prob_part), result_part), att_head)
                        in q_parts.zip(score_parts).zip(prob_parts).zip(result_parts).zip(att_parts) {
                        scope.spawn(move || compute_head(q_part, score_part, prob_part, result_part, att_head));
                    }
                });
            }
        }

        for pair in 0..pair_heads {
            let h = kv * pair_heads + pair;
            let out_base = pair * t * HD;
            for i in 0..t {
                ao[i * D + h * HD..i * D + (h + 1) * HD]
                    .copy_from_slice(&result[out_base + i * HD..out_base + (i + 1) * HD]);
            }
        }
    }
}


/// Backward attention: batch the two Q heads that share each KV head.
/// dV and dK are summed inside GEMM; dQ remains separate for each Q head.
fn attention_backward(q: &[f32], k: &[f32], v: &[f32], att: &[f32], dout: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32], t: usize, layer: usize, pass: usize,
    scale: f32, scratch: &mut AttentionScratch) {
    if gpu::attention_cache_enabled(pass) && is_local(layer) {
        if gpu::local_attention_backward_cached(dout, dq, dk, dv, t, scale, pass) { return; }
        if gpu::execution_failed() { return; }
    }
    if is_local(layer) {
        if gpu::local_attention_backward(q, k, v, att, dout, dq, dk, dv, t, scale) { return; }
        gpu::record_required_cuda_fallback("local attention backward");
    }
    let pair_heads = N_HEAD / N_KV;
    let pair_tokens = pair_heads * t;
    scratch.ensure_backward(pair_tokens, t);
    let AttentionScratch { q_pair, key: k_head, value: v_head, out_pair,
        mat0: prob_pair, dval, dq_pair, dk_group, pair_dk, pair_dv, .. } = scratch;

    for kv in 0..N_KV {
        let cached_attention = gpu::attention_cache_enabled(pass);
        if !cached_attention {
            k_head.fill(0.0);
            v_head.fill(0.0);
            for i in 0..t {
                k_head[i * HD..(i + 1) * HD]
                    .copy_from_slice(&k[i * KV + kv * HD..i * KV + (kv + 1) * HD]);
                v_head[i * HD..(i + 1) * HD]
                    .copy_from_slice(&v[i * KV + kv * HD..i * KV + (kv + 1) * HD]);
            }
            prob_pair.fill(0.0);
        }
        for pair in 0..pair_heads {
            let h = kv * pair_heads + pair;
            let pair_base = pair * t * t;
            let q_base = pair * t * HD;
            let width = attention_width(layer);
            for i in 0..t {
                if !cached_attention {
                    q_pair[q_base + i * HD..q_base + (i + 1) * HD]
                        .copy_from_slice(&q[i * D + h * HD..i * D + (h + 1) * HD]);
                    let lo = first_seen(layer, i);
                    let row = (h * BLOCK + i) * width;
                    let valid = i - lo + 1;
                    prob_pair[pair_base + i * t + lo..pair_base + i * t + i + 1]
                        .copy_from_slice(&att[row..row + valid]);
                }
                out_pair[q_base + i * HD..q_base + (i + 1) * HD]
                    .copy_from_slice(&dout[i * D + h * HD..i * D + (h + 1) * HD]);
            }
        }

        let gpu_done = !is_local(layer) && if cached_attention {
            gpu::global_attention_backward_cached(out_pair, dq_pair, dk_group, dval,
                pair_tokens, t, scale, pass, kv)
        } else {
            gpu::global_attention_backward(q_pair, k_head, v_head, prob_pair, out_pair,
                dq_pair, dk_group, dval, pair_tokens, t, scale)
        };
        if !is_local(layer) && !gpu_done {
            if cached_attention {
                if !gpu::execution_failed() { gpu::record_required_cuda_fallback("cached global attention backward"); }
            } else { gpu::record_required_cuda_fallback("global attention backward"); }
        }
        if cached_attention && !gpu_done && gpu::execution_failed() { return; }
        if gpu_done {
            for pair in 0..pair_heads {
                let h = kv * pair_heads + pair;
                let q_base = pair * t * HD;
                for i in 0..t {
                    dq[i * D + h * HD..i * D + (h + 1) * HD]
                        .copy_from_slice(&dq_pair[q_base + i * HD..q_base + (i + 1) * HD]);
                }
            }
            for i in 0..t {
                let base = i * KV + kv * HD;
                axpy(1.0, &dval[i * HD..(i + 1) * HD], &mut dv[base..base + HD]);
                axpy(1.0, &dk_group[i * HD..(i + 1) * HD], &mut dk[base..base + HD]);
            }
            continue;
        }

        // CPU reference: each Q head writes private dK/dV buffers; reduce into the shared KV head after join.
        dq_pair.fill(0.0);
        pair_dk.fill(0.0);
        pair_dv.fill(0.0);
        let key_head = &k_head[..t * HD];
        let value_head = &v_head[..t * HD];
        let compute_head = |q_head: &[f32], dout_head: &[f32], prob_head: &[f32],
                            dq_head: &mut [f32], dk_head: &mut [f32], dv_head: &mut [f32]| {
            for i in 0..t {
                let dout_row = &dout_head[i * HD..(i + 1) * HD];
                let mut mean = 0.0f32;
                for j in 0..=i {
                    mean += prob_head[i * t + j] * dot(dout_row, &value_head[j * HD..(j + 1) * HD]);
                }
                for j in 0..=i {
                    let a = prob_head[i * t + j];
                    let ds_value = a
                        * (dot(dout_row, &value_head[j * HD..(j + 1) * HD]) - mean)
                        * scale;
                    axpy(a, dout_row, &mut dv_head[j * HD..(j + 1) * HD]);
                    axpy(ds_value, &key_head[j * HD..(j + 1) * HD],
                        &mut dq_head[i * HD..(i + 1) * HD]);
                    axpy(ds_value, &q_head[i * HD..(i + 1) * HD],
                        &mut dk_head[j * HD..(j + 1) * HD]);
                }
            }
        };
        let work = pair_heads.saturating_mul(t).saturating_mul(t).saturating_mul(HD);
        let workers = cpu_parallel_workers(work, pair_heads);
        if workers <= 1 {
            for pair in 0..pair_heads {
                compute_head(
                    &q_pair[pair * t * HD..(pair + 1) * t * HD],
                    &out_pair[pair * t * HD..(pair + 1) * t * HD],
                    &prob_pair[pair * t * t..(pair + 1) * t * t],
                    &mut dq_pair[pair * t * HD..(pair + 1) * t * HD],
                    &mut pair_dk[pair * t * HD..(pair + 1) * t * HD],
                    &mut pair_dv[pair * t * HD..(pair + 1) * t * HD],
                );
            }
        } else {
            std::thread::scope(|scope| {
                let q_parts = q_pair.chunks_exact(t * HD);
                let dout_parts = out_pair.chunks_exact(t * HD);
                let prob_parts = prob_pair.chunks_exact(t * t);
                let dq_parts = dq_pair.chunks_mut(t * HD);
                let dk_parts = pair_dk.chunks_mut(t * HD);
                let dv_parts = pair_dv.chunks_mut(t * HD);
                for (((((q_head, dout_head), prob_head), dq_head), dk_head), dv_head)
                    in q_parts.zip(dout_parts).zip(prob_parts).zip(dq_parts).zip(dk_parts).zip(dv_parts) {
                    scope.spawn(move || compute_head(q_head, dout_head, prob_head, dq_head, dk_head, dv_head));
                }
            });
        }
        for pair in 0..pair_heads {
            let h = kv * pair_heads + pair;
            let q_base = pair * t * HD;
            for i in 0..t {
                dq[i * D + h * HD..i * D + (h + 1) * HD]
                    .copy_from_slice(&dq_pair[q_base + i * HD..q_base + (i + 1) * HD]);
                let kv_base = i * KV + kv * HD;
                axpy(1.0, &pair_dk[q_base + i * HD..q_base + (i + 1) * HD],
                    &mut dk[kv_base..kv_base + HD]);
                axpy(1.0, &pair_dv[q_base + i * HD..q_base + (i + 1) * HD],
                    &mut dv[kv_base..kv_base + HD]);
            }
        }
    }
}


/// По w.idx (t токенов) заполняет w.logits (t x VOCAB)
fn forward(p: &[f32], w: &mut Work) {
    let forward_started = Instant::now();
    // Копируем параметры на GPU только при первом запуске/после обновления Adam.
    let _ = gpu::sync_weights(p);
    let t = w.idx.len();
    let n = t * D;
    gpu::reset_ffn_cache(t);
    gpu::reset_attention_cache(t);
    if !gpu::embedding_lookup(p, &w.idx, &mut w.x[..n]) {
        for (i, &id) in w.idx.iter().enumerate() {
            w.x[i * D..(i + 1) * D].copy_from_slice(&p[EMB + id * D..EMB + (id + 1) * D]);
        }
    }
    let scale = 1.0 / (HD as f32).sqrt();
    for (pass, c) in w.layers.iter_mut().enumerate() {
        let l = pass % N_LAYER;
        let o = layout(l);
        rmsnorm(&p[o.norm1..o.norm1 + D], &w.x[..n], &mut c.hat1, &mut c.rstd1, &mut c.n1);
        // Q/K/V weights are adjacent in memory. Fuse them into one larger GEMM
        // to avoid three independent host<->device round trips and stream syncs.
        // The unified final layer stores K=V once, so compute it once and copy it.
        let qkv_out = if is_unified(l) { D + KV } else { D + 2 * KV };
        linear(&p[o.wq..o.wq + qkv_out * D], &c.n1[..n],
            &mut c.gate[..t * qkv_out], D, qkv_out);
        for i in 0..t {
            let row = &c.gate[i * qkv_out..(i + 1) * qkv_out];
            c.qr[i * D..(i + 1) * D].copy_from_slice(&row[..D]);
            let key = &row[D..D + KV];
            c.kr[i * KV..(i + 1) * KV].copy_from_slice(key);
            if is_unified(l) {
                c.v[i * KV..(i + 1) * KV].copy_from_slice(key);
            } else {
                c.v[i * KV..(i + 1) * KV].copy_from_slice(&row[D + KV..D + 2 * KV]);
            }
        }
        // QK-Norm по каждой голове, затем RoPE
        rmsnorm(&p[o.qn..o.qn + HD], &c.qr[..n], &mut c.qhat, &mut c.qstd, &mut c.q);
        rmsnorm(&p[o.kn..o.kn + HD], &c.kr[..t * KV], &mut c.khat, &mut c.kstd, &mut c.k);
        rope_all(&mut c.q[..n], &w.rope, N_HEAD, 1.0);
        rope_all(&mut c.k[..t * KV], &w.rope, N_KV, 1.0);
        let attention_started = Instant::now();
        attention_forward(&c.q[..n], &c.k[..t * KV], &c.v[..t * KV],
            &mut c.att, &mut c.ao[..n], t, l, pass, scale, &mut w.attention_scratch);
        if gpu::execution_failed() { return; }
        w.stage_timings.attention_forward += attention_started.elapsed().as_secs_f64();
        linear(&p[o.wo..o.wo + D * D], &c.ao[..n], &mut c.proj[..n], D, D);
        // Gated Attention на глобальных слоях
        if is_gated(l) {
            linear(&p[o.wg..o.wg + D * D], &c.n1[..n], &mut c.og[..n], D, D);
            c.og[..n].iter_mut().for_each(|v| *v = sigmoid(*v));
        } else {
            c.og[..n].fill(1.0);
        }
        // Attention Residual: добавляем затухающий выход прошлого attention
        for i in 0..n {
            let prev = if pass == 0 { 0.0 } else { w.attn[i] };
            w.attn[i] = c.og[i] * c.proj[i] + ATTN_RES * prev;
        }
        axpy(1.0, &w.attn[..n], &mut w.x[..n]);

        // Clamped SwiGLU. The fused CUDA path keeps normalized input, gate/up, and activations in VRAM.
        let ffn_started = Instant::now();
        let ffn_gpu = gpu::ffn_forward(
            &p[o.norm2..o.norm2 + D], &w.x[..n],
            &p[o.gate..o.gate + 2 * F * D], &p[o.down..o.down + D * F],
            &mut c.hat2[..n], &mut c.rstd2[..t], &mut c.n2[..n],
            &mut c.gate[..t * F], &mut c.up[..t * F], &mut c.act[..t * F],
            &mut w.tmp[..n], t, CLAMP);
        if !ffn_gpu {
            rmsnorm(&p[o.norm2..o.norm2 + D], &w.x[..n], &mut c.hat2, &mut c.rstd2, &mut c.n2);
            linear(&p[o.gate..o.gate + 2 * F * D], &c.n2[..n],
                &mut w.logits[..t * 2 * F], D, 2 * F);
            for i in 0..t {
                let row = &w.logits[i * 2 * F..(i + 1) * 2 * F];
                c.gate[i * F..(i + 1) * F].copy_from_slice(&row[..F]);
                c.up[i * F..(i + 1) * F].copy_from_slice(&row[F..]);
            }
            if !gpu::swiglu_forward(&c.gate[..t * F], &c.up[..t * F], &mut c.act[..t * F], CLAMP) {
                gpu::record_required_cuda_fallback("SwiGLU forward");
                for i in 0..t * F {
                    let g = c.gate[i].clamp(-CLAMP, CLAMP);
                    c.act[i] = g * sigmoid(g) * c.up[i].clamp(-CLAMP, CLAMP);
                }
            }
            linear(&p[o.down..o.down + D * F], &c.act[..t * F], &mut w.tmp[..n], F, D);
        }
        axpy(1.0, &w.tmp[..n], &mut w.x[..n]);
        w.stage_timings.ffn_forward += ffn_started.elapsed().as_secs_f64();
    }
    rmsnorm(&p[LNF..LNF + D], &w.x[..n], &mut w.hat, &mut w.rstd, &mut w.lnf);
    if !gpu::embedding_accumulation_active() {
        linear(&p[HEAD..HEAD + VOCAB * D], &w.lnf[..n], &mut w.logits[..t * VOCAB], D, VOCAB);
    }
    w.stage_timings.forward += forward_started.elapsed().as_secs_f64();
}

/// Кросс-энтропия по строкам; пишет градиент (с весом) и возвращает средний loss
fn cross_entropy(logits: &[f32], targets: &[usize], dl: &mut [f32], weight: f32) -> f32 {
    let t = targets.len();
    let mut loss = 0.0;
    for ((lg, d), &y) in logits.chunks_exact(VOCAB).zip(dl.chunks_exact_mut(VOCAB)).zip(targets) {
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for (dv, &v) in d.iter_mut().zip(lg) {
            *dv = (v - mx).exp();
            sum += *dv;
        }
        loss += sum.ln() - (lg[y] - mx);
        d.iter_mut().for_each(|v| *v *= weight / (sum * t as f32));
        d[y] -= weight / t as f32;
    }
    loss / t as f32
}

/// Cross-entropy с маской по target-токенам. Пользовательские/system позиции дают нулевой градиент.
fn cross_entropy_masked(logits: &[f32], targets: &[usize], dl: &mut [f32], mask: &[f32], weight: f32) -> f32 {
    let t = targets.len();
    if let Some(loss) = gpu::cross_entropy_masked(logits, targets, dl, mask, weight) { return loss; }
    gpu::record_required_cuda_fallback("cross entropy");
    dl.fill(0.0);
    let active: f32 = mask.iter().take(t).map(|&m| m.clamp(0.0, 1.0)).sum();
    if active <= 0.0 { return 0.0; }

    let compute_rows = |logits_part: &[f32], targets_part: &[usize],
                        mask_part: &[f32], dl_part: &mut [f32]| -> f32 {
        let rows = targets_part.len();
        let mut loss = 0.0f32;
        for i in 0..rows {
            let m = mask_part[i].clamp(0.0, 1.0);
            if m == 0.0 { continue; }
            let lg = &logits_part[i * VOCAB..(i + 1) * VOCAB];
            let d = &mut dl_part[i * VOCAB..(i + 1) * VOCAB];
            let y = targets_part[i];
            if y >= VOCAB { continue; }
            let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (dv, &v) in d.iter_mut().zip(lg) { *dv = (v - mx).exp(); sum += *dv; }
            if !(sum > 0.0) || !sum.is_finite() { return f32::INFINITY; }
            loss += m * (sum.ln() - (lg[y] - mx));
            let scale = weight * m / (sum * active);
            d.iter_mut().for_each(|v| *v *= scale);
            d[y] -= weight * m / active;
        }
        loss
    };

    let workers = cpu_parallel_workers(t.saturating_mul(VOCAB), t);
    if workers <= 1 {
        return compute_rows(&logits[..t * VOCAB], targets, &mask[..t], &mut dl[..t * VOCAB]) / active;
    }
    let rows_per_worker = (t + workers - 1) / workers;
    let total_loss = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_index, dl_part) in dl[..t * VOCAB].chunks_mut(rows_per_worker * VOCAB).enumerate() {
            let start = chunk_index * rows_per_worker;
            let rows = dl_part.len() / VOCAB;
            let logits_part = &logits[start * VOCAB..(start + rows) * VOCAB];
            let targets_part = &targets[start..start + rows];
            let mask_part = &mask[start..start + rows];
            handles.push(scope.spawn(move || compute_rows(logits_part, targets_part, mask_part, dl_part)));
        }
        handles.into_iter().map(|h| h.join().unwrap_or(f32::INFINITY)).sum::<f32>()
    });
    total_loss / active
}
// === BACKWARD ===
/// Forward + полный backward; loss (только next) в w.loss, градиенты в w.grad
fn backprop(p: &[f32], w: &mut Work) {
    forward(p, w);
    if gpu::execution_failed() { return; }
    let device_ffn_cache = gpu::begin_ffn_backward();
    let _device_attention_cache = gpu::begin_attention_backward();
    if gpu::execution_failed() { return; }
    let backward_started = Instant::now();
    let t = w.idx.len();
    let n = t * D;
    gpu::clear_host_grad(&mut w.grad);
    w.dy[..n].fill(0.0);
    let head = &p[HEAD..HEAD + VOCAB * D];
    let mtp_w = &p[MTP..MTP + D * D];

    // MTP: позиция i предсказывает ещё и токен i+2
    if t > 1 {
        let m = t - 1;
        linear(mtp_w, &w.lnf[..m * D], &mut w.mtp_h[..m * D], D, D);
        w.dh[..m * D].fill(0.0);
        let ce_started = Instant::now();
        if gpu::linear_cross_entropy_backward(p, &w.mtp_h[..m * D], &w.tgt[1..t],
            &w.mask[1..t], MTP_WEIGHT, &mut w.dh[..m * D]).is_none() {
            linear(head, &w.mtp_h[..m * D], &mut w.mtp[..m * VOCAB], D, VOCAB);
            cross_entropy_masked(&w.mtp[..m * VOCAB], &w.tgt[1..t],
                &mut w.dlogits[..m * VOCAB], &w.mask[1..t], MTP_WEIGHT);
            linear_back(head, &mut w.grad[HEAD..HEAD + VOCAB * D], &w.mtp_h[..m * D],
                &w.dlogits[..m * VOCAB], &mut w.dh[..m * D], D, VOCAB);
        }
        w.stage_timings.cross_entropy += ce_started.elapsed().as_secs_f64();
        linear_back(mtp_w, &mut w.grad[MTP..MTP + D * D], &w.lnf[..m * D], &w.dh[..m * D], &mut w.dy[..m * D], D, D);
    }
    let ce_started = Instant::now();
    if let Some(loss) = gpu::linear_cross_entropy_backward(p, &w.lnf[..n],
        &w.tgt, &w.mask[..t], 1.0, &mut w.dy[..n]) {
        w.loss = loss;
    } else {
        // Non-CUDA/reference path already computed the LM head at the end of forward().
        w.loss = cross_entropy_masked(&w.logits[..t * VOCAB], &w.tgt,
            &mut w.dlogits[..t * VOCAB], &w.mask[..t], 1.0);
        linear_back(head, &mut w.grad[HEAD..HEAD + VOCAB * D], &w.lnf[..n],
            &w.dlogits[..t * VOCAB], &mut w.dy[..n], D, VOCAB);
    }
    w.stage_timings.cross_entropy += ce_started.elapsed().as_secs_f64();
    w.dx[..n].fill(0.0);
    rmsnorm_back(&p[LNF..LNF + D], &mut w.grad[LNF..LNF + D], &w.hat[..n], &w.rstd, &w.dy[..n], &mut w.dx[..n]);
    w.carry[..n].fill(0.0);

    let scale = 1.0 / (HD as f32).sqrt();
    for pass in (0..N_LAYER * LOOP).rev() {
        let l = pass % N_LAYER;
        let o = layout(l);
        let c = &w.layers[pass];
        let g = &mut w.grad;

        if device_ffn_cache {
            // Keep dY in a separate host scratch slice; the fused path adds dX to w.dx.
            w.dy[..n].copy_from_slice(&w.dx[..n]);
            if !gpu::ffn_backward(
                &p[o.norm2..o.norm2 + D], &mut g[o.norm2..o.norm2 + D],
                &p[o.gate..o.gate + 2 * F * D], &p[o.down..o.down + D * F],
                &w.dy[..n], &mut w.dx[..n], t, CLAMP) {
                return;
            }
        } else {
            // Legacy path remains for low-VRAM devices such as GTX 1650 4 GB.
            w.dact[..t * F].fill(0.0);
            linear_back(&p[o.down..o.down + D * F], &mut g[o.down..o.down + D * F],
                &c.act[..t * F], &w.dx[..n], &mut w.dact[..t * F], F, D);
            if !gpu::swiglu_backward(&w.dact[..t * F], &c.gate[..t * F], &c.up[..t * F],
                &mut w.dgate[..t * F], &mut w.dup[..t * F], CLAMP) {
                gpu::record_required_cuda_fallback("SwiGLU backward");
                for i in 0..t * F {
                    let raw = c.gate[i];
                    let x = raw.clamp(-CLAMP, CLAMP);
                    let u = c.up[i].clamp(-CLAMP, CLAMP);
                    let s = sigmoid(x);
                    w.dup[i] = if c.up[i].abs() < CLAMP { w.dact[i] * x * s } else { 0.0 };
                    w.dgate[i] = if raw.abs() < CLAMP { w.dact[i] * u * s * (1.0 + x * (1.0 - s)) } else { 0.0 };
                }
            }
            w.dy[..n].fill(0.0);
            for i in 0..t {
                let row = &mut w.logits[i * 2 * F..(i + 1) * 2 * F];
                row[..F].copy_from_slice(&w.dgate[i * F..(i + 1) * F]);
                row[F..].copy_from_slice(&w.dup[i * F..(i + 1) * F]);
            }
            linear_back(&p[o.gate..o.gate + 2 * F * D], &mut g[o.gate..o.gate + 2 * F * D],
                &c.n2[..n], &w.logits[..t * 2 * F], &mut w.dy[..n], D, 2 * F);
            rmsnorm_back(&p[o.norm2..o.norm2 + D], &mut g[o.norm2..o.norm2 + D],
                &c.hat2[..n], &c.rstd2, &w.dy[..n], &mut w.dx[..n]);
        }

        // градиент по выходу attention: от residual stream и от следующего слоя
        for i in 0..n {
            w.carry[i] = w.dx[i] + ATTN_RES * w.carry[i];
        }
        w.dy[..n].fill(0.0); // градиент по n1
        if is_gated(l) {
            for i in 0..n {
                w.dh[i] = w.carry[i] * c.proj[i] * c.og[i] * (1.0 - c.og[i]);
            }
            linear_back(&p[o.wg..o.wg + D * D], &mut g[o.wg..o.wg + D * D], &c.n1[..n], &w.dh[..n], &mut w.dy[..n], D, D);
        }
        for i in 0..n {
            w.dh[i] = w.carry[i] * c.og[i];
        }
        w.tmp[..n].fill(0.0);
        linear_back(&p[o.wo..o.wo + D * D], &mut g[o.wo..o.wo + D * D], &c.ao[..n], &w.dh[..n], &mut w.tmp[..n], D, D);
        w.dq[..n].fill(0.0);
        w.dk[..t * KV].fill(0.0);
        w.dv[..t * KV].fill(0.0);
        let attention_started = Instant::now();
        attention_backward(&c.q[..n], &c.k[..t * KV], &c.v[..t * KV], &c.att,
            &w.tmp[..n], &mut w.dq[..n], &mut w.dk[..t * KV], &mut w.dv[..t * KV],
            t, l, pass, scale, &mut w.attention_scratch);
        if gpu::execution_failed() { return; }
        w.stage_timings.attention_backward += attention_started.elapsed().as_secs_f64();
        rope_all(&mut w.dq[..n], &w.rope, N_HEAD, -1.0);
        rope_all(&mut w.dk[..t * KV], &w.rope, N_KV, -1.0);
        w.dqr[..n].fill(0.0);
        w.dkr[..t * KV].fill(0.0);
        rmsnorm_back(&p[o.qn..o.qn + HD], &mut g[o.qn..o.qn + HD], &c.qhat[..n], &c.qstd, &w.dq[..n], &mut w.dqr[..n]);
        rmsnorm_back(&p[o.kn..o.kn + HD], &mut g[o.kn..o.kn + HD], &c.khat[..t * KV], &c.kstd, &w.dk[..t * KV], &mut w.dkr[..t * KV]);
        // Fuse Q/K/V gradients. In the unified layer K and V share one matrix,
        // so their input gradients are summed before the single weight-gradient GEMM.
        let qkv_out = if is_unified(l) { D + KV } else { D + 2 * KV };
        for i in 0..t {
            let row = &mut w.logits[i * qkv_out..(i + 1) * qkv_out];
            row[..D].copy_from_slice(&w.dqr[i * D..(i + 1) * D]);
            if is_unified(l) {
                for j in 0..KV {
                    row[D + j] = w.dkr[i * KV + j] + w.dv[i * KV + j];
                }
            } else {
                row[D..D + KV].copy_from_slice(&w.dkr[i * KV..(i + 1) * KV]);
                row[D + KV..D + 2 * KV].copy_from_slice(&w.dv[i * KV..(i + 1) * KV]);
            }
        }
        linear_back(&p[o.wq..o.wq + qkv_out * D], &mut g[o.wq..o.wq + qkv_out * D],
            &c.n1[..n], &w.logits[..t * qkv_out], &mut w.dy[..n], D, qkv_out);
        rmsnorm_back(&p[o.norm1..o.norm1 + D], &mut g[o.norm1..o.norm1 + D], &c.hat1[..n], &c.rstd1, &w.dy[..n], &mut w.dx[..n]);
    }
    if gpu::embedding_accumulation_active() {
        let scale = 1.0 / (BATCH * ACCUM_STEPS) as f32;
        let _ = gpu::accumulate_embedding_gradient(&w.idx, &w.dx[..n], scale);
    } else {
        for (i, &id) in w.idx.iter().enumerate() {
            axpy(1.0, &w.dx[i * D..(i + 1) * D], &mut w.grad[EMB + id * D..EMB + (id + 1) * D]);
        }
    }
    w.stage_timings.backward += backward_started.elapsed().as_secs_f64();
}


fn host_gradient_ranges() -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(1 + N_LAYER * 4);
    for layer in 0..N_LAYER {
        let o = layout(layer);
        ranges.push((o.norm1, o.norm1 + D));
        ranges.push((o.qn, o.qn + HD));
        ranges.push((o.kn, o.kn + HD));
        ranges.push((o.norm2, o.norm2 + D));
    }
    ranges.push((LNF, LNF + D));
    ranges
}

// === ADAM ===
/// Adam с clipping по глобальной норме. Возвращает исходную норму градиента (до clipping).
/// Bias correction считается через f64/exp_m1: без u64 -> i32 переполнения в powi(t).
/// Adam with global-norm clipping. If decay ranges are supplied, decoupled weight
/// decay is fused into the same parameter pass (Adam update, then decay per element).
fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], t: u64, lr: f32) -> f64 {
    adam_internal(p, g, m, v, t, lr, None, 1.0)
}

fn adam_with_decay(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32],
    t: u64, lr: f32, decay_factor: f32) -> f64 {
    let ranges = decay_ranges();
    adam_internal(p, g, m, v, t, lr, Some(&ranges), decay_factor)
}

fn adam_internal(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32],
    t: u64, lr: f32, decay_ranges: Option<&[(usize, usize)]>, decay_factor: f32) -> f64 {
    let len = p.len().min(g.len()).min(m.len()).min(v.len());
    let workers = optimizer_threads(len);
    let norm_sq = if workers <= 1 {
        g[..len].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>()
    } else {
        let chunk = (len + workers - 1) / workers;
        std::thread::scope(|scope| {
            let handles: Vec<_> = g[..len].chunks(chunk).map(|part| {
                scope.spawn(move || part.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>())
            }).collect();
            handles.into_iter().map(|h| h.join().expect("Adam norm worker panicked")).sum::<f64>()
        })
    };
    let norm = norm_sq.sqrt();
    let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
    let step = (t.max(1)) as f64;
    let bc1 = (-(step * (BETA1 as f64).ln()).exp_m1()) as f32;
    let bc2 = (-(step * (BETA2 as f64).ln()).exp_m1()) as f32;

    let update_chunk = |pc: &mut [f32], mc: &mut [f32], vc: &mut [f32],
                        gc: &[f32], base: usize| {
        let mut range_index = 0usize;
        if let Some(ranges) = decay_ranges {
            while range_index < ranges.len() && ranges[range_index].1 <= base {
                range_index += 1;
            }
        }
        for i in 0..pc.len() {
            let global_index = base + i;
            if let Some(ranges) = decay_ranges {
                while range_index < ranges.len() && ranges[range_index].1 <= global_index {
                    range_index += 1;
                }
            }
            let gi = (gc[i] as f64 * clip) as f32;
            mc[i] = BETA1 * mc[i] + (1.0 - BETA1) * gi;
            vc[i] = BETA2 * vc[i] + (1.0 - BETA2) * gi * gi;
            pc[i] -= lr * (mc[i] / bc1) / ((vc[i] / bc2).sqrt() + EPS);
            if let Some(ranges) = decay_ranges {
                if range_index < ranges.len()
                    && ranges[range_index].0 <= global_index
                    && global_index < ranges[range_index].1 {
                    pc[i] *= decay_factor;
                }
            }
        }
    };

    if workers <= 1 {
        update_chunk(&mut p[..len], &mut m[..len], &mut v[..len], &g[..len], 0);
    } else {
        let chunk = (len + workers - 1) / workers;
        std::thread::scope(|scope| {
            for (chunk_id, (((pc, mc), vc), gc)) in p[..len].chunks_mut(chunk)
                .zip(m[..len].chunks_mut(chunk))
                .zip(v[..len].chunks_mut(chunk))
                .zip(g[..len].chunks(chunk)).enumerate() {
                let base = chunk_id * chunk;
                let update = &update_chunk;
                scope.spawn(move || update(pc, mc, vc, gc, base));
            }
        });
    }
    norm
}

/// Parameter ranges subject to decoupled weight decay. Norm vectors are excluded.
fn decay_ranges() -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(2 + N_LAYER * 2);
    ranges.push((EMB, layout(0).norm1));
    for l in 0..N_LAYER {
        let o = layout(l);
        ranges.push((o.wq, o.norm2));
        ranges.push((o.gate, o.end));
    }
    ranges.push((HEAD, TOTAL));
    ranges
}

/// Reference implementation retained for the optimizer equivalence test.
fn decay(p: &mut [f32], k: f32) {
    for (a, b) in decay_ranges() {
        p[a..b].iter_mut().for_each(|x| *x *= k);
    }
}

struct Model {
    p: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    t: u64,
    loss: f32,
    rng: Rng,
}


struct KvLayer { k: Vec<f32>, v: Vec<f32> }

/// Keeps only the last local-attention window in an incremental-decode cache.
/// Keys already contain their absolute RoPE positions, so truncating old entries
/// does not change the remaining attention scores. Global layers must not call this.
fn retain_last_local_kv_window(cache: &mut KvLayer) {
    let keep = WINDOW * KV;
    if cache.k.len() > keep {
        let remove = cache.k.len() - keep;
        cache.k.drain(..remove);
    }
    if cache.v.len() > keep {
        let remove = cache.v.len() - keep;
        cache.v.drain(..remove);
    }
}

/// Prefill computes the prompt once and keeps only the visible window for local layers.
fn prefill_kv(p: &[f32], tokens: &[usize], cache: &mut [KvLayer]) -> Vec<f32> {
    let mut w = Work::new(false);
    w.idx.extend_from_slice(tokens);
    forward(p, &mut w);
    let t = tokens.len();
    for (pass, (dst, src)) in cache.iter_mut().zip(w.layers.iter()).enumerate() {
        let layer = pass % N_LAYER;
        let first = if is_local(layer) { t.saturating_sub(WINDOW) } else { 0 };
        let start = first * KV;
        let end = t * KV;
        // Allocate only the retained suffix: Vec::drain alone would keep the
        // original full-prompt capacity allocated.
        dst.k = src.k[start..end].to_vec();
        dst.v = src.v[start..end].to_vec();
    }
    w.logits[(t - 1) * VOCAB..t * VOCAB].to_vec()
}

/// Один decode-token: пересчитывает только текущий токен, используя сохранённые K/V
/// отдельно для каждого прохода Loop Transformer.
fn forward_token(p: &[f32], token: usize, position: usize,
    cache: &mut [KvLayer], rope_table: &[(f32, f32)]) -> Vec<f32> {
    let _ = gpu::sync_weights(p);
    let mut x = vec![0.0f32; D];
    if !gpu::embedding_lookup(p, &[token], &mut x) {
        x.copy_from_slice(&p[EMB + token * D..EMB + (token + 1) * D]);
    }
    let mut attn_state = vec![0.0f32; D];
    let scale = 1.0 / (HD as f32).sqrt();

    for pass in 0..N_LAYER * LOOP {
        let l = pass % N_LAYER;
        let o = layout(l);

        let mut h1 = vec![0.0f32; D];
        let mut r1 = vec![0.0f32; 1];
        let mut n1 = vec![0.0f32; D];
        rmsnorm(&p[o.norm1..o.norm1 + D], &x, &mut h1, &mut r1, &mut n1);

        let mut qr = vec![0.0f32; D];
        let mut kr = vec![0.0f32; KV];
        let mut v = vec![0.0f32; KV];
        linear(&p[o.wq..o.wq + D * D], &n1, &mut qr, D, D);
        linear(&p[o.wk..o.wk + KV * D], &n1, &mut kr, D, KV);
        linear(&p[o.wv..o.wv + KV * D], &n1, &mut v, D, KV);

        let mut qhat = vec![0.0f32; D];
        let mut qstd = vec![0.0f32; N_HEAD];
        let mut q = vec![0.0f32; D];
        rmsnorm(&p[o.qn..o.qn + HD], &qr, &mut qhat, &mut qstd, &mut q);

        let mut khat = vec![0.0f32; KV];
        let mut kstd = vec![0.0f32; N_KV];
        let mut k = vec![0.0f32; KV];
        rmsnorm(&p[o.kn..o.kn + HD], &kr, &mut khat, &mut kstd, &mut k);

        let rope_pos = &rope_table[position * HD / 2..(position + 1) * HD / 2];
        for head in q.chunks_exact_mut(HD) { rope(head, rope_pos, 1.0); }
        for head in k.chunks_exact_mut(HD) { rope(head, rope_pos, 1.0); }

        let layer_cache = &mut cache[pass];
        layer_cache.k.extend_from_slice(&k);
        layer_cache.v.extend_from_slice(&v);
        let cached_tokens = layer_cache.k.len() / KV;
        let first = if is_local(l) { cached_tokens.saturating_sub(WINDOW) } else { 0 };
        let mut ao = vec![0.0f32; D];

        for h in 0..N_HEAD {
            let kv_head = h / (N_HEAD / N_KV);
            let qh = &q[h * HD..(h + 1) * HD];
            let mut scores = Vec::with_capacity(cached_tokens - first);
            for j in first..cached_tokens {
                let base = j * KV + kv_head * HD;
                scores.push(dot(qh, &layer_cache.k[base..base + HD]) * scale);
            }
            softmax(&mut scores);
            for (offset, &prob) in scores.iter().enumerate() {
                let j = first + offset;
                let base = j * KV + kv_head * HD;
                axpy(prob, &layer_cache.v[base..base + HD], &mut ao[h * HD..(h + 1) * HD]);
            }
        }
        // The current token has already attended to the correct last WINDOW entries.
        // Keep that bounded history for the next decode step.
        if is_local(l) {
            retain_last_local_kv_window(layer_cache);
        }

        let mut proj = vec![0.0f32; D];
        linear(&p[o.wo..o.wo + D * D], &ao, &mut proj, D, D);
        let mut gate = vec![1.0f32; D];
        if is_gated(l) {
            linear(&p[o.wg..o.wg + D * D], &n1, &mut gate, D, D);
            gate.iter_mut().for_each(|v| *v = sigmoid(*v));
        }
        for i in 0..D {
            attn_state[i] = gate[i] * proj[i] + ATTN_RES * attn_state[i];
            x[i] += attn_state[i];
        }

        let mut h2 = vec![0.0f32; D];
        let mut r2 = vec![0.0f32; 1];
        let mut n2 = vec![0.0f32; D];
        rmsnorm(&p[o.norm2..o.norm2 + D], &x, &mut h2, &mut r2, &mut n2);
        let mut fg = vec![0.0f32; F];
        let mut up = vec![0.0f32; F];
        let mut act = vec![0.0f32; F];
        linear(&p[o.gate..o.gate + F * D], &n2, &mut fg, D, F);
        linear(&p[o.up..o.up + F * D], &n2, &mut up, D, F);
        for i in 0..F {
            let g = fg[i].clamp(-CLAMP, CLAMP);
            act[i] = g * sigmoid(g) * up[i].clamp(-CLAMP, CLAMP);
        }
        let mut down = vec![0.0f32; D];
        linear(&p[o.down..o.down + D * F], &act, &mut down, F, D);
        axpy(1.0, &down, &mut x);
    }

    let mut hat = vec![0.0f32; D];
    let mut rstd = vec![0.0f32; 1];
    let mut lnf = vec![0.0f32; D];
    rmsnorm(&p[LNF..LNF + D], &x, &mut hat, &mut rstd, &mut lnf);
    let mut logits = vec![0.0f32; VOCAB];
    linear(&p[HEAD..HEAD + VOCAB * D], &lnf, &mut logits, D, VOCAB);
    logits
}

fn atomic_replace_path(tmp: &str, destination: &str) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(existing: *const u16, new_name: *const u16, flags: u32) -> i32;
        }
        let from: Vec<u16> = std::ffi::OsStr::new(tmp).encode_wide().chain(std::iter::once(0)).collect();
        let to: Vec<u16> = std::ffi::OsStr::new(destination).encode_wide().chain(std::iter::once(0)).collect();
        // MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, destination)
    }
}

fn select_top_k(items: &mut Vec<(f32, usize)>, requested: usize) {
    if items.is_empty() { return; }
    let keep = requested.max(1).min(items.len());
    let ordering = |a: &(f32, usize), b: &(f32, usize)| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    };
    if keep < items.len() {
        items.select_nth_unstable_by(keep, ordering);
        items.truncate(keep);
    }
    items.sort_unstable_by(ordering);
}

fn recent_token_counts(tokens: &[usize], window: usize) -> Vec<u16> {
    let mut counts = vec![0u16; VOCAB];
    for &id in tokens.iter().rev().take(window) {
        if id < counts.len() { counts[id] = counts[id].saturating_add(1); }
    }
    counts
}

fn update_recent_token_counts(counts: &mut [u16], sequence_after_append: &[usize],
    added: usize, window: usize) {
    if added < counts.len() { counts[added] = counts[added].saturating_add(1); }
    if sequence_after_append.len() > window {
        let evicted = sequence_after_append[sequence_after_append.len() - window - 1];
        if evicted < counts.len() && counts[evicted] > 0 { counts[evicted] -= 1; }
    }
}

impl Model {
    /// Warm-start 100M FULL from a compatible v6 FULL checkpoint.
    /// Old dimensions are copied into upper-left tensor blocks; new dimensions
    /// and the two added layers retain fresh initialization. Adam state is reset.
    fn import_v6_full_checkpoint(&mut self, path: &str) -> io::Result<(u64, f32)> {
        if !MODEL_100M || POCKET {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "v6 import is supported only by the 100M FULL build"));
        }
        let data = fs::read(path)?;
        let newline = data.iter().position(|&b| b == b'\n')
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "checkpoint header is missing"))?;
        let header = std::str::from_utf8(&data[..newline])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "checkpoint header is not UTF-8"))?;
        let fields: Vec<&str> = header.split_whitespace().collect();
        if (fields.len() != 4 && fields.len() != 5)
            || fields[0] != "v6f"
            || fields[1].parse::<usize>() != Ok(V6_TOTAL) {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                "source is not a supported v6 FULL 50M checkpoint"));
        }
        if fields.len() == 5 && tokenizer_fingerprint().as_deref() != Some(fields[4]) {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                "v6 checkpoint MorphBPE fingerprint does not match the current tokenizer"));
        }
        if fields.len() == 4 {
            eprintln!("WARNING: legacy v6 checkpoint has no tokenizer fingerprint; explicit import requested.");
        }
        let source_step = fields[2].parse::<u64>()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid source optimizer step"))?;
        let source_loss = fields[3].parse::<f32>()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid source loss"))?;
        if !source_loss.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "source loss is not finite"));
        }
        let body = &data[newline + 1..];
        if body.len() != V6_TOTAL * 12 || body.len() % 4 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "v6 checkpoint payload has an unexpected size"));
        }
        if body.chunks_exact(4).any(|b| {
            !f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite()
        }) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "v6 checkpoint contains NaN or infinity"));
        }
        let source_weights: Vec<f32> = body[..V6_TOTAL * 4].chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if source_weights.len() != V6_TOTAL {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "could not decode v6 weights"));
        }

        copy_padded_vector(&source_weights, 0, &mut self.p, EMB, V6_VOCAB * V6_D)?;
        for layer in 0..V6_LAYERS {
            let old = v6_layout(layer);
            let new = layout(layer);
            copy_padded_vector(&source_weights, old.norm1, &mut self.p, new.norm1, V6_D)?;
            copy_padded_vector(&source_weights, old.qn, &mut self.p, new.qn, V6_HD)?;
            copy_padded_vector(&source_weights, old.kn, &mut self.p, new.kn, V6_HD)?;
            copy_padded_matrix(&source_weights, old.wq, V6_D, V6_D,
                &mut self.p, new.wq, D, D)?;
            copy_padded_matrix(&source_weights, old.wk, V6_KV, V6_D,
                &mut self.p, new.wk, KV, D)?;
            // v6's final block shares K/V. v7 layer 5 has separate K and V,
            // so initialize both new matrices from the old unified projection.
            let old_v = if layer == V6_LAYERS - 1 { old.wk } else { old.wv };
            copy_padded_matrix(&source_weights, old_v, V6_KV, V6_D,
                &mut self.p, new.wv, KV, D)?;
            if layer % 3 == 2 {
                copy_padded_matrix(&source_weights, old.wg, V6_D, V6_D,
                    &mut self.p, new.wg, D, D)?;
            }
            copy_padded_matrix(&source_weights, old.wo, V6_D, V6_D,
                &mut self.p, new.wo, D, D)?;
            copy_padded_vector(&source_weights, old.norm2, &mut self.p, new.norm2, V6_D)?;
            self.p[new.gate..new.gate + F * D].fill(0.0);
            self.p[new.up..new.up + F * D].fill(0.0);
            self.p[new.down..new.down + D * F].fill(0.0);
            copy_padded_matrix(&source_weights, old.gate, V6_F, V6_D,
                &mut self.p, new.gate, F, D)?;
            copy_padded_matrix(&source_weights, old.up, V6_F, V6_D,
                &mut self.p, new.up, F, D)?;
            copy_padded_matrix(&source_weights, old.down, V6_D, V6_F,
                &mut self.p, new.down, D, F)?;
        }
        // Added blocks start as near-identity residual blocks, so they do not
        // immediately destroy the function represented by the imported layers.
        for layer in V6_LAYERS..N_LAYER {
            let o = layout(layer);
            self.p[o.wo..o.wo + D * D].fill(0.0);
            self.p[o.down..o.down + D * F].fill(0.0);
        }
        copy_padded_vector(&source_weights, V6_LNF, &mut self.p, LNF, V6_D)?;
        copy_padded_matrix(&source_weights, V6_HEAD, V6_VOCAB, V6_D,
            &mut self.p, HEAD, VOCAB, D)?;
        copy_padded_matrix(&source_weights, V6_MTP, V6_D, V6_D,
            &mut self.p, MTP, D, D)?;

        self.m.fill(0.0);
        self.v.fill(0.0);
        self.t = 0;
        self.loss = source_loss;
        Ok((source_step, source_loss))
    }

    fn new() -> Self {
        let mut rng = Rng::new();
        let mut p = zeros(TOTAL);
        let mut init = |from: usize, len: usize, std: f32| {
            p[from..from + len].iter_mut().for_each(|x| *x = rng.normal() * std);
        };
        let small = 0.02 / (2.0 * (N_LAYER * LOOP) as f32).sqrt();
        init(EMB, VOCAB * D, 0.02);
        for l in 0..N_LAYER {
            let o = layout(l);
            init(o.wq, D * D, 0.02);
            init(o.wk, o.wg - o.wk, 0.02);
            if is_gated(l) {
                init(o.wg, D * D, 0.02);
            }
            init(o.wo, D * D, small);
            init(o.gate, 2 * F * D, 0.02);
            init(o.down, D * F, small);
        }
        init(HEAD, VOCAB * D, 0.02);
        for l in 0..N_LAYER {
            let o = layout(l);
            p[o.norm1..o.norm1 + D].fill(1.0);
            p[o.qn..o.wq].fill(1.0);
            p[o.norm2..o.norm2 + D].fill(1.0);
        }
        p[LNF..HEAD].fill(1.0);
        for d in 0..D {
            p[MTP + d * D + d] = 1.0;
        }
        Model { p, m: zeros(TOTAL), v: zeros(TOTAL), t: 0, loss: f32::NAN, rng }
    }

    // === TRAIN ===
    /// Окна берутся по очереди из источников (код, русский, память)
    fn validate(&self, w: &mut Work, val: &[(String, Vec<u16>)], masks: &[Option<Vec<u8>>]) -> Option<f32> {
        if val.is_empty() {
            eprintln!("validation недоступна: отложенных данных недостаточно");
            return None;
        }
        let mut total = 0.0f32;
        let mut domains = 0usize;
        for (index, (name, d)) in val.iter().enumerate() {
            if d.len() <= BLOCK + 1 {
                eprintln!("validation {} пропущена: слишком короткий отложенный фрагмент", name);
                continue;
            }
            let mask = masks.get(index).and_then(|m| m.as_deref());
            let max_start = d.len() - BLOCK - 1;
            let mut sum = 0.0f32;
            let mut used_windows = 0usize;
            for k in 0..8 {
                let start = k * max_start / 7;
                fill_window_masked(w, d, mask, start);
                if mask.is_some() && !w.mask[..BLOCK].iter().any(|&m| m > 0.0) {
                    continue;
                }
                forward(&self.p, w);
                let loss = cross_entropy_masked(
                    &w.logits[..BLOCK * VOCAB],
                    &w.tgt,
                    &mut w.dlogits[..BLOCK * VOCAB],
                    &w.mask[..BLOCK],
                    1.0,
                );
                if !loss.is_finite() {
                    eprintln!("validation {} вернула NaN/Inf", name);
                    return None;
                }
                sum += loss;
                used_windows += 1;
            }
            if used_windows == 0 {
                eprintln!("validation {} пропущена: окна не содержат assistant target tokens", name);
                continue;
            }
            let domain_loss = sum / used_windows as f32;
            eprintln!("проверка на незнакомом тексте ({}): loss {:.4}", name, domain_loss);
            total += domain_loss;
            domains += 1;
        }
        if domains == 0 { None } else { Some(total / domains as f32) }
    }

    fn train(&mut self, set: &Data, steps: usize) -> bool {
        gpu::clear_execution_failed();
        let data = &set.train;
        if data.is_empty() {
            println!("нет данных для обучения");
            return false;
        }
        let mut workers: Vec<Work> = (0..BATCH).map(|_| Work::new(true)).collect();
        let mut total = zeros(TOTAL);
        let mut clock = Instant::now();
        let source_schedule = if set.sft { Vec::new() } else { weighted_round_robin(&set.train_weights) };
        if !set.sft && (source_schedule.is_empty() || set.train_domains.len() != data.len()
            || set.train_weights.len() != data.len()) {
            eprintln!("ошибка sampler: список доменов/весов не соответствует загруженным корпусам");
            return false;
        }
        let diagnostic_interval = std::env::var("VERTYSHKA_DIAGNOSTICS_EVERY")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
        let best_path = if set.sft {
            format!("{}.sft_best.bin", BRAIN)
        } else {
            format!("{}.best.bin", BRAIN)
        };
        let best_metric_path = format!("{}.val", best_path);
        if set.sft { println!("Режим SFT: loss, validation и градиенты учитывают только assistant target tokens."); }
        let initial_val = if set.val.is_empty() { None } else { self.validate(&mut workers[0], &set.val, &set.val_masks) };
        let saved_best = if std::path::Path::new(&best_path).is_file() {
            Self::read_best_metric(&best_metric_path)
        } else { None };
        let mut best_val = saved_best;
        let mut stale_checks = 0usize;
        let disable_early_stopping = std::env::var("VERTYSHKA_DISABLE_EARLY_STOP")
            .map(|value| value.trim() == "1")
            .unwrap_or(false);
        if disable_early_stopping {
            eprintln!("early stopping: отключён переменной VERTYSHKA_DISABLE_EARLY_STOP=1; validation продолжает считаться, выбранное число шагов сохраняется.");
        }
        if let Some(current) = initial_val {
            if best_val.map_or(true, |best| current < best - EARLY_STOP_MIN_DELTA) {
                match self.save_best_checkpoint(&best_path, &best_metric_path, current) {
                    Ok(true) => {
                        best_val = Some(current);
                        eprintln!("Начальный best-checkpoint сохранён: validation loss {:.4}", current);
                    }
                    Ok(false) => {
                        best_val = Self::read_best_metric(&best_metric_path).or(best_val);
                    }
                    Err(e) => {
                        eprintln!("не удалось сохранить начальный best-checkpoint: {}", e);
                        best_val = saved_best;
                    }
                }
            } else if best_val.is_none() {
                best_val = Some(current);
            }
        }
        // Exclude the initial validation/checkpoint preparation from step 1 timing.
        clock = Instant::now();
        for step in 1..=steps {
            if let Ok(path) = std::env::var("VERTYSHKA_STOP_FILE") {
                if !path.is_empty() && std::path::Path::new(&path).exists() {
                    STOP_TRAINING.store(true, Ordering::Relaxed);
                }
            }
            if STOP_TRAINING.load(Ordering::Relaxed) {
                eprintln!("\nОбучение остановлено. Сохраняю веса...");
                break;
            }
            if step == 1 || step % diagnostic_interval == 0 {
                eprintln!("STEP_BEGIN: local {}/{} (global next {})", step, steps, self.t.saturating_add(1));
            }
            // Sampling depends on the global step, so resuming does not replay the initial windows.
            let mut sample_rng = Rng(self.t.wrapping_add(0x9e3779b97f4a7c15).max(1));
            let global_window_base = self.t.saturating_mul((BATCH * ACCUM_STEPS) as u64);
            let mut sampled_windows = vec![0usize; data.len()];
            let mut sampled_tokens = vec![0usize; data.len()];
            let gpu_gradient_accumulation = match gpu::begin_gradient_accumulation() {
                Ok(enabled) => enabled,
                Err(error) => {
                    eprintln!("\nНе удалось начать GPU gradient accumulation: {}. Обучение остановлено до изменения весов.", error);
                    return false;
                }
            };
            gpu::clear_host_grad(&mut total);
            let mut loss = 0.0;
            let mut backprop_seconds = 0.0f32;
            let mut accumulation_seconds = 0.0f32;
            let gemm_seconds_before = gpu::gemm_seconds();
            let gemm_count_before = gpu::gemm_count();
            let kernel_seconds_before = gpu::kernel_seconds();
            let pipeline_seconds_before = gpu::pipeline_seconds();
            let pipeline_count_before = gpu::pipeline_count();
            let h2d_before = gpu::transfer_h2d_bytes();
            let d2h_before = gpu::transfer_d2h_bytes();
            let sync_before = gpu::stream_sync_count();
            let uploads_before = gpu::weight_upload_count();
            let linear_fallback_before = gpu::linear_cpu_fallback_count();
            let linear_backward_fallback_before = gpu::linear_backward_cpu_fallback_count();
            // Matrix weight gradients are accumulated in VRAM; only RMSNorm host gradients
            // are merged into the device buffer before Adam.
            for w in workers.iter_mut() { w.stage_timings.reset(); }
            for _micro in 0..ACCUM_STEPS {
                for w in workers.iter_mut() {
                    let window_ordinal = sampled_windows.iter().sum::<usize>() as u64;
                    let src = if set.sft {
                        0
                    } else {
                        source_schedule[((global_window_base + window_ordinal) % source_schedule.len() as u64) as usize]
                    };
                    sampled_windows[src] += 1;
                    sampled_tokens[src] += BLOCK;
                    let d = &data[src];
                    if let Some(mask) = set.train_masks.get(src).and_then(|m| m.as_deref()) {
                        let supervised = &set.sft_positions;
                        if supervised.is_empty() { eprintln!("SFT: в датасете нет assistant target tokens"); return false; }
                        let anchor = supervised[(sample_rng.next() as usize) % supervised.len()] as usize;
                        let max_start = d.len() - BLOCK - 1;
                        let start = anchor.saturating_sub(BLOCK / 2).min(max_start);
                        fill_window_masked(w, d, Some(mask), start);
                    } else {
                        let start = (sample_rng.next() % (d.len() - BLOCK) as u64) as usize;
                        fill_window(w, d, start);
                    }
                }
                for (worker_id, w) in workers.iter_mut().enumerate() {
                    gpu::set_worker(worker_id);
                    if gpu_gradient_accumulation {
                        gpu::set_gradient_accumulation_source(w.grad.as_ptr());
                    }
                    let backprop_started = Instant::now();
                    backprop(&self.p, w);
                    backprop_seconds += backprop_started.elapsed().as_secs_f32();
                    if gpu::execution_failed() {
                        eprintln!("\nCUDA операция завершилась ошибкой в строгом GPU-режиме. Optimizer step отменён; сохраняю последний корректный global step {}.", self.t);
                        gpu::cancel_gradient_accumulation();
                        self.save_report();
                        return false;
                    }
                    let accumulation_started = Instant::now();
                    gpu::accumulate_host_grad(1.0 / (BATCH * ACCUM_STEPS) as f32, &w.grad, &mut total);
                    loss += w.loss / (BATCH * ACCUM_STEPS) as f32;
                    accumulation_seconds += accumulation_started.elapsed().as_secs_f32();
                }
            }
            let finite_check_started = Instant::now();
            let finite_ok = loss.is_finite()
                && (gpu::optimizer_available() || optimizer_all_finite(&total));
            let finite_check_seconds = finite_check_started.elapsed().as_secs_f32();
            if !finite_ok {
                eprintln!("\nloss взорвался, уменьши LR (веса после этого шага не менялись)");
                gpu::cancel_gradient_accumulation();
                self.save_report();
                return false;
            }
            let next_t = self.t.saturating_add(1);
            // Pretraining использует глобальный график; SFT — отдельный меньший LR
            // с коротким warmup и cosine decay по длине текущей fine-tuning сессии.
            let lr = if set.sft {
                let progress = (step as f32 / steps.max(1) as f32).min(1.0);
                let cosine = 0.1 + 0.45 * (1.0 + (std::f32::consts::PI * progress).cos());
                SFT_LR * (step as f32 / SFT_WARMUP).min(1.0) * cosine
            } else {
                let progress = (next_t as f32 / PLAN_STEPS).min(1.0);
                let cosine = 0.1 + 0.45 * (1.0 + (std::f32::consts::PI * progress).cos());
                training_lr() * pretraining_warmup_scale(next_t) * cosine
            };
            let optimizer_started = Instant::now();
            let (grad_norm, gpu_adam) = match gpu::adam_with_decay(
                &mut self.p, &total, &mut self.m, &mut self.v,
                next_t, lr, 1.0 - lr * WEIGHT_DECAY) {
                Ok(Some(norm)) => (norm, true),
                Ok(None) => (adam_with_decay(&mut self.p, &total, &mut self.m, &mut self.v,
                    next_t, lr, 1.0 - lr * WEIGHT_DECAY), false),
                Err(e) => {
                    eprintln!("\nGPU Adam завершился ошибкой: {}. Обучение остановлено; global step {} не засчитан. Последний checkpoint не перезаписываю.", e, self.t);
                    return false;
                }
            };
            let optimizer_seconds = optimizer_started.elapsed().as_secs_f32();
            if !gpu_adam {
                gpu::invalidate_weights();
            }
            self.t = next_t;
            self.loss = loss;
            let step_seconds = clock.elapsed().as_secs_f32().max(1e-6);
            let tokens_per_second = (BATCH * ACCUM_STEPS * BLOCK) as f32 / step_seconds;
            let gemm_seconds = (gpu::gemm_seconds() - gemm_seconds_before).max(0.0);
            let gemm_calls = gpu::gemm_count().saturating_sub(gemm_count_before);
            let kernel_seconds = (gpu::kernel_seconds() - kernel_seconds_before).max(0.0);
            let pipeline_seconds = (gpu::pipeline_seconds() - pipeline_seconds_before).max(0.0);
            let pipeline_calls = gpu::pipeline_count().saturating_sub(pipeline_count_before);
            let h2d_mib = gpu::transfer_h2d_bytes().saturating_sub(h2d_before) as f64 / (1024.0 * 1024.0);
            let d2h_mib = gpu::transfer_d2h_bytes().saturating_sub(d2h_before) as f64 / (1024.0 * 1024.0);
            let stream_syncs = gpu::stream_sync_count().saturating_sub(sync_before);
            let weight_uploads = gpu::weight_upload_count().saturating_sub(uploads_before);
            let linear_fallbacks = gpu::linear_cpu_fallback_count().saturating_sub(linear_fallback_before);
            let linear_backward_fallbacks = gpu::linear_backward_cpu_fallback_count().saturating_sub(linear_backward_fallback_before);
            let backprop_cpu_estimate = (backprop_seconds - gemm_seconds - kernel_seconds - pipeline_seconds).max(0.0);
            let stages = &workers[0].stage_timings;
            eprintln!("step {}/{} (global {}) loss {:.4} grad_norm {:.3e}  compute {:.2} с/шаг  {:.0} токенов/с compute  backprop {:.2} с (forward {:.2}; attention fwd {:.2}; FFN {:.2}; backward {:.2}; attention bwd {:.2}; CE {:.2}; GEMM+sync {:.2}; CUDA kernels/transfer wrappers {:.2}; fused GPU pipelines {:.2}/{}; CPU/прочее ~{:.2}; {} GEMM)  Adam+decay({}) {:.2} с [dW+embedding accumulation {}; host_grad sparse {}; accum {:.2}; finite {:.2}] CPU threads={}",
                step, steps, self.t, loss, grad_norm, step_seconds, tokens_per_second,
                backprop_seconds, stages.forward, stages.attention_forward, stages.ffn_forward, stages.backward,
                stages.attention_backward, stages.cross_entropy, gemm_seconds, kernel_seconds,
                pipeline_seconds, pipeline_calls, backprop_cpu_estimate, gemm_calls,
                if gpu_adam { "CUDA" } else { "CPU" }, optimizer_seconds,
                if gpu_gradient_accumulation { "CUDA" } else { "CPU" },
                if gpu_gradient_accumulation { "RMSNorm-only" } else { "dense CPU" },
                accumulation_seconds, finite_check_seconds, optimizer_threads(TOTAL));
            if step == 1 || step % diagnostic_interval == 0 || step == steps {
                eprintln!("GPU_IO: H2D {:.1} MiB | D2H {:.1} MiB | stream_sync {} | weight_uploads {} | linear_CPU_fallbacks fwd={} bwd={}",
                    h2d_mib, d2h_mib, stream_syncs, weight_uploads, linear_fallbacks, linear_backward_fallbacks);
                if !set.sft {
                    let domains = set.train_domains.iter().enumerate().map(|(i, name)| {
                        format!("{}={} windows/{} tokens (weight {})", name, sampled_windows[i],
                            sampled_tokens[i], set.train_weights[i])
                    }).collect::<Vec<_>>().join("; ");
                    eprintln!("DOMAIN_WINDOWS global_step={} {}", self.t, domains);
                }
            }
            if step % checkpoint_every() == 0 {
                if !self.save_report() { return false; }
                eprintln!("checkpoint: {} (global step {})", BRAIN, self.t);
            }
            let validation_due = if set.sft { step % 200 == 0 } else { self.t % 200 == 0 };
            if validation_due {
                let val_loss = if set.val.is_empty() { None } else { self.validate(&mut workers[0], &set.val, &set.val_masks) };
                if gpu::execution_failed() {
                    eprintln!("\nCUDA ошибка во время validation. Останавливаю тренировку и сохраняю последний корректный checkpoint global step {}.", self.t);
                    self.save_report();
                    return false;
                }
                if let Some(current) = val_loss {
                    if best_val.map_or(true, |best| current < best - EARLY_STOP_MIN_DELTA) {
                        match self.save_best_checkpoint(&best_path, &best_metric_path, current) {
                            Ok(true) => {
                                best_val = Some(current);
                                stale_checks = 0;
                                eprintln!("best validation loss: {:.4}", current);
                            }
                            Ok(false) => {
                                stale_checks += 1;
                                best_val = Self::read_best_metric(&best_metric_path).or(best_val);
                                eprintln!("best checkpoint уже содержит не худший validation loss");
                            }
                            Err(e) => {
                                stale_checks += 1;
                                eprintln!("не удалось сохранить best-checkpoint: {}", e);
                            }
                        }
                    } else {
                        stale_checks += 1;
                        eprintln!("early stopping: без улучшения {}/{} проверок", stale_checks, EARLY_STOP_PATIENCE);
                    }
                }
                self.save_report();
                if !disable_early_stopping && val_loss.is_some() && stale_checks >= EARLY_STOP_PATIENCE {
                    eprintln!("early stopping: восстанавливаю лучший checkpoint {}", best_path);
                    if !std::path::Path::new(&best_path).is_file() || !self.load(&best_path) {
                        eprintln!("не удалось восстановить best-checkpoint; оставляю последний checkpoint");
                    } else {
                        match self.save_restored(BRAIN) {
                            Ok(()) => eprintln!("лучшие веса восстановлены и сохранены в {}", BRAIN),
                            Err(e) => eprintln!("не удалось сохранить восстановленные веса: {}; последний checkpoint сохранён", e),
                        }
                    }
                    break;
                }
            }
            // The desktop app gets one live quality sample per 50 GLOBAL steps.
            // This is evaluation only: it never adds generated text to the training
            // corpus or changes the optimizer/checkpoint format.
            if self.t > 0
                && self.t % QUALITY_REVIEW_EVERY == 0
                && std::env::var_os("VERTYSHKA_GUI").is_some()
            {
                let question = quality_review_question(self.t);
                let prompt = format!(
                    "{}### user:\n{}\n### assistant:\n",
                    local_tools_system_prompt(),
                    question
                );
                println!("__VERTYSHKA_QUALITY_BEGIN__:{}", self.t);
                println!("__VERTYSHKA_QUALITY_PROMPT__:{}", question);
                println!("__VERTYSHKA_QUALITY_ANSWER_BEGIN__");
                let generated = self.generate(&encode(&prompt), 64, 0.3, 20);
                let answer = decode(&generated);
                if answer.trim().is_empty() {
                    println!("(Модель не сгенерировала ответ.)");
                } else {
                    println!("{}", answer);
                }
                println!("__VERTYSHKA_QUALITY_ANSWER_END__");
                let _ = io::stdout().flush();
                if gpu::execution_failed() {
                    eprintln!("CUDA ошибка во время контрольной генерации. Останавливаю обучение и сохраняю последний корректный шаг {}.", self.t);
                    self.save_report();
                    return false;
                }
            }
            let wall_seconds = clock.elapsed().as_secs_f32().max(1e-6);
            let wall_tokens_per_second =
                (BATCH * ACCUM_STEPS * BLOCK) as f32 / wall_seconds;
            eprintln!("STEP_WALL: global_step={} {:.2} с/шаг; {:.0} токенов/с включая checkpoint, validation и review",
                self.t, wall_seconds, wall_tokens_per_second);
            clock = Instant::now();
        }
        eprintln!();
        if !set.val.is_empty() { self.validate(&mut workers[0], &set.val, &set.val_masks); }
        self.save_report()
    }

    // === GENERATE ===
    fn generate(&mut self, prompt: &[usize], max_new: usize, temp: f32, top_k: usize) -> Vec<usize> {
        let generation_started = Instant::now();
        let mut seq = if prompt.is_empty() { vec![1] } else { prompt.to_vec() };
        let first = seq.len();
        let mut context = seq[seq.len().saturating_sub(BLOCK)..].to_vec();
        let mut cache: Vec<KvLayer> = (0..N_LAYER * LOOP)
            .map(|_| KvLayer { k: Vec::with_capacity(BLOCK * KV), v: Vec::with_capacity(BLOCK * KV) })
            .collect();
        let mut logits = prefill_kv(&self.p, &context, &mut cache);
        let rope = rope_table(CTX);
        let mut top: Vec<(f32, usize)> = Vec::with_capacity(VOCAB);
        let mut recent_counts = recent_token_counts(&seq, BLOCK);

        for _ in 0..max_new {
            top.clear();
            top.extend(logits.iter().enumerate()
                .filter(|(id, _)| bpe().is_generatable(*id))
                .map(|(id, &logit)| {
                    let adjusted = if recent_counts.get(id).copied().unwrap_or(0) > 0 {
                        if logit >= 0.0 { logit / 1.05 } else { logit * 1.05 }
                    } else { logit };
                    (adjusted, id)
                }));
            if top.is_empty() { break; }
            select_top_k(&mut top, top_k);
            let mx = top[0].0;
            let mut denom = 0.0f32;
            for (score, _) in top.iter_mut() {
                *score = ((*score - mx) / temp.max(0.05)).exp();
                denom += *score;
            }
            if !(denom > 0.0) { break; }
            let mut r = self.rng.uniform() * denom;
            let mut pick = top[0].1;
            for &(pr, v) in &top {
                if r < pr { pick = v; break; }
                r -= pr;
            }
            if pick == 3 { break; }
            seq.push(pick);
            update_recent_token_counts(&mut recent_counts, &seq, pick, BLOCK);

            if context.len() < BLOCK {
                logits = forward_token(&self.p, pick, context.len(), &mut cache, &rope);
                context.push(pick);
            } else {
                // На границе контекста сдвигаем окно и строим cache заново,
                // чтобы RoPE позиции соответствовали новому скользящему контексту.
                context = seq[seq.len() - BLOCK..].to_vec();
                logits = prefill_kv(&self.p, &context, &mut cache);
            }
        }

        let generated = seq.len().saturating_sub(first.min(seq.len()));
        let elapsed = generation_started.elapsed().as_secs_f32().max(1e-6);
        eprintln!("generation: {} токенов за {:.2} с ({:.1} токенов/с; KV-cache включён)",
            generated, elapsed, generated as f32 / elapsed);
        seq.split_off(first.min(seq.len()))
    }

    // === IO (save/load) ===
    /// Заголовок, затем строки p, m, v; запись через tmp + rename
    fn save(&self, path: &str) -> io::Result<()> {
        self.save_impl(path, false, false)
    }

    /// Intentional rollback: back up the active checkpoint before replacing it with older weights.
    fn save_restored(&self, path: &str) -> io::Result<()> {
        self.save_impl(path, true, true)
    }

    fn save_impl(&self, path: &str, allow_older: bool, backup_existing: bool) -> io::Result<()> {
        // Serialize writers across independent Colab processes. flock is released
        // automatically by the OS if a process exits or crashes.
        #[cfg(target_os = "linux")]
        let _checkpoint_lock = {
            use std::os::unix::io::AsRawFd;
            extern "C" { fn flock(fd: i32, operation: i32) -> i32; }
            let lock_path = format!("{}.lock", path);
            let lock = OpenOptions::new().create(true).read(true).write(true).open(lock_path)?;
            if unsafe { flock(lock.as_raw_fd(), 2) } != 0 {
                return Err(io::Error::last_os_error());
            }
            lock
        };

        // A slower/older duplicate trainer must never overwrite a newer checkpoint.
        if !allow_older {
            if let Ok(file) = File::open(path) {
                let mut reader = io::BufReader::new(file);
                let mut header = String::new();
                if reader.read_line(&mut header).is_ok() {
                    let fields: Vec<&str> = header.split_whitespace().collect();
                    if fields.len() >= 3 && fields[0] == VERSION {
                        if let Ok(existing_step) = fields[2].parse::<u64>() {
                            if existing_step > self.t {
                                return Err(io::Error::new(io::ErrorKind::Other,
                                    format!("refusing to overwrite newer checkpoint step {} with older step {}", existing_step, self.t)));
                            }
                        }
                    }
                }
            }
        }

        // A restore must preserve the active file under a unique, never-overwritten name.
        if backup_existing && std::path::Path::new(path).is_file() {
            let mut copied = false;
            for i in 0..1000 {
                let backup = format!("{}.restore_backup_{}", path, i);
                if !std::path::Path::new(&backup).exists() {
                    fs::copy(path, &backup)?;
                    copied = true;
                    break;
                }
            }
            if !copied {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists,
                    "no free checkpoint restore-backup slot"));
            }
        }

        // Unique temporary file prevents two processes from truncating the same .tmp.
        let tmp = format!("{}.tmp.{}", path, std::process::id());
        let fingerprint = tokenizer_fingerprint().ok_or_else(|| io::Error::new(
            io::ErrorKind::InvalidData, "не удалось вычислить отпечаток токенизатора"
        ))?;
        let mut f = BufWriter::new(File::create(&tmp)?);
        writeln!(f, "{} {} {} {} {}", VERSION, TOTAL, self.t, self.loss, fingerprint)?;
        for vec in [&self.p, &self.m, &self.v] {
            for x in vec {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        atomic_replace_path(&tmp, path)
    }

    fn read_best_metric(path: &str) -> Option<f32> {
        let value = fs::read_to_string(path).ok()?.trim().parse::<f32>().ok()?;
        if value.is_finite() { Some(value) } else { None }
    }

    fn save_best_checkpoint(&mut self, path: &str, metric_path: &str, metric: f32) -> io::Result<bool> {
        if !metric.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "best validation metric is not finite"));
        }
        if let Some(previous) = Self::read_best_metric(metric_path) {
            if metric >= previous - EARLY_STOP_MIN_DELTA {
                return Ok(false);
            }
        }

        gpu::sync_model_weights(&mut self.p).map_err(|e| {
            io::Error::new(io::ErrorKind::Other, format!("не удалось синхронизировать GPU weights перед best-checkpoint: {}", e))
        })?;
        gpu::sync_optimizer_state(&mut self.m, &mut self.v).map_err(|e| {
            io::Error::new(io::ErrorKind::Other, format!("не удалось синхронизировать GPU Adam state перед best-checkpoint: {}", e))
        })?;
        // Keep one known-good previous-best copy; never overwrite that backup.
        if std::path::Path::new(path).is_file() {
            let backup = format!("{}.previous.bin", path);
            if !std::path::Path::new(&backup).exists() {
                fs::copy(path, &backup)?;
            }
        }
        self.save_impl(path, true, false)?;

        let tmp = format!("{}.tmp.{}", metric_path, std::process::id());
        fs::write(&tmp, format!("{:.9}\n", metric))?;
        atomic_replace_path(&tmp, metric_path)?;
        Ok(true)
    }

    fn save_report(&mut self) -> bool {
        if let Err(e) = gpu::sync_model_weights(&mut self.p) {
            eprintln!("\nне удалось синхронизировать GPU weights перед checkpoint: {}", e);
            return false;
        }
        if let Err(e) = gpu::sync_optimizer_state(&mut self.m, &mut self.v) {
            eprintln!("\nне удалось синхронизировать GPU Adam state перед checkpoint: {}", e);
            return false;
        }
        match self.save(BRAIN) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("\nне могу сохранить {}: {}", BRAIN, e);
                false
            }
        }
    }

    /// false, если файл не подходит; модель тогда не меняется
    fn load(&mut self, path: &str) -> bool {
        let Ok(data) = fs::read(path) else { return false };
        let Some(end) = data.iter().position(|&b| b == b'\n') else { return false };
        let head: Vec<&str> = std::str::from_utf8(&data[..end]).unwrap_or("").split_whitespace().collect();
        let body = &data[end + 1..];
        if (head.len() != 4 && head.len() != 5)
            || head[0] != VERSION
            || head[1].parse::<usize>() != Ok(TOTAL)
            || body.len() != TOTAL * 12 {
            return false;
        }
        if head.len() == 5 && tokenizer_fingerprint().as_deref() != Some(head[4]) {
            eprintln!("отклоняю веса: словарь токенизатора отличается от словаря, с которым они были сохранены");
            return false;
        }
        if head.len() == 4 {
            eprintln!("предупреждение: старый файл весов не содержит отпечатка токенизатора; загружаю без проверки совместимости");
        }
        let Ok(step) = head[2].parse::<u64>() else { return false; };
        let Ok(loss) = head[3].parse::<f32>() else { return false; };
        if !loss.is_finite() {
            eprintln!("отклоняю checkpoint: loss в заголовке не является конечным числом");
            return false;
        }
        if body.chunks_exact(4).any(|c| {
            !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()
        }) {
            eprintln!("отклоняю веса: обнаружены NaN или бесконечные значения");
            return false;
        }
        let mut values = body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        for vec in [&mut self.p, &mut self.m, &mut self.v] {
            vec.iter_mut().zip(&mut values).for_each(|(x, v)| *x = v);
        }
        self.t = step;
        self.loss = loss;
        // load() may replace RAM weights after early stopping. Force the next GEMM
        // to upload this exact checkpoint instead of reusing the previous VRAM copy.
        gpu::invalidate_weights();
        gpu::invalidate_optimizer_state();
        true
    }
}

/// FNV-1a по небольшим файлам словаря; корпус целиком в память не загружается.
fn hash_file(path: &str) -> Option<u64> {
    let mut file = File::open(path).ok()?;
    let mut hash = 0xcbf29ce484222325u64;
    let mut buffer = [0u8; 8192];
    loop {
        let n = file.read(&mut buffer).ok()?;
        if n == 0 { break; }
        for &byte in &buffer[..n] {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Some(hash)
}

/// Идентификатор пары файлов, определяющих отображение token ID -> bytes.
fn tokenizer_fingerprint() -> Option<String> {
    // Change this tag whenever split_words/BPE semantics change.
    Some(format!("morphbpe-v6:pt64-ws8:{:016x}-{:016x}", hash_file(MERGES_FILE)?, hash_file(TOKENS_FILE)?))
}

/// Отпечаток корпуса и обоих файлов словаря: старый кэш не переживает смену токенизатора.
fn stamp(path: &str) -> String {
    let one = |p: &str| {
        fs::metadata(p)
            .map(|m| {
                let t = m.modified().ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                format!("{}-{}", m.len(), t)
            })
            .unwrap_or_else(|_| "missing".to_string())
    };
    format!("tokcache-v6:{}:{}:{}", one(path), one(MERGES_FILE), tokenizer_fingerprint().unwrap_or_else(|| "missing".to_string()))
}

fn read_cache(cache: &str, key: &str) -> Option<Vec<u16>> {
    let data = fs::read(cache).ok()?;
    let end = data.iter().position(|&b| b == b'\n')?;
    if &data[..end] != key.as_bytes() {
        return None;
    }
    let payload = &data[end + 1..];
    if payload.len() % 2 != 0 {
        return None;
    }
    let tokens: Vec<u16> = payload.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    if tokens.iter().any(|&id| !bpe().is_generatable(id as usize)) {
        return None;
    }
    Some(tokens)
}

/// Токенизирует построчно; второй раз берёт готовое из <файл>.tok
fn read_tokens(path: &str) -> Vec<u16> {
    let cache = format!("{}.tok", path);
    let key = stamp(path);
    let exists = fs::metadata(path).is_ok();
    if exists {
        if let Some(t) = read_cache(&cache, &key) {
            return t;
        }
        println!("Токенизирую {} (один раз, дальше из кэша)...", path);
    }
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("не удалось открыть корпус {}: {}", path, e);
            return Vec::new();
        }
    };
    let mut reader: Box<dyn BufRead + '_> = Box::new(io::BufReader::new(file));
    let mut all: Vec<u16> = Vec::new();
    let mut seen: HashMap<String, Vec<u16>> = HashMap::new();
    let mut raw = Vec::new();
    let mut bytes = 0u64;
    loop {
        raw.clear();
        let n = match reader.read_until(b'\n', &mut raw) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("ошибка чтения корпуса {} после {} байт: {}", path, bytes, e);
                return Vec::new();
            }
        };
        bytes += n as u64;
        if n == 0 || bytes > MAX_SOURCE_BYTES || all.len() >= MAX_TRAIN_TOKENS {
            break;
        }
        let line = String::from_utf8_lossy(&raw).replace('\r', "").replace('\u{feff}', "");
        for w in split_words(&line) {
            if let Some(ids) = seen.get(w) {
                all.extend_from_slice(ids);
                continue;
            }
            let ids: Vec<u16> = bpe().encode_word(w.as_bytes()).iter().map(|&i| i as u16).collect();
            all.extend_from_slice(&ids);
            if seen.len() < 2_000_000 {
                seen.insert(w.to_string(), ids);
            }
        }
        if line.trim().is_empty() {
            all.push(3);
        }
    }
    if exists {
        let write = || -> io::Result<()> {
            let mut f = BufWriter::new(File::create(&cache)?);
            writeln!(f, "{}", key)?;
            for t in &all {
                f.write_all(&t.to_le_bytes())?;
            }
            f.flush()
        };
        if let Err(e) = write() {
            println!("кэш {} не записан: {}", cache, e);
        }
    }
    all
}

/// Повторяет короткий текст, чтобы хватило на окно
fn repeat_to_window(mut v: Vec<u16>) -> Vec<u16> {
    let one = v.clone();
    while !one.is_empty() && v.len() <= BLOCK + 1 {
        v.extend_from_slice(&one);
    }
    v
}

struct Data {
    train: Vec<Vec<u16>>,
    train_masks: Vec<Option<Vec<u8>>>, // Some(mask): 1 только на target-токенах assistant
    train_domains: Vec<String>,
    train_weights: Vec<usize>,
    sft_positions: Vec<u32>,
    val: Vec<(String, Vec<u16>)>,
    val_masks: Vec<Option<Vec<u8>>>,
    sft: bool,
}

fn weighted_round_robin(weights: &[usize]) -> Vec<usize> {
    if weights.is_empty() { return Vec::new(); }
    let normalized: Vec<usize> = weights.iter().map(|&w| w.max(1)).collect();
    let total: usize = normalized.iter().sum();
    let mut current = vec![0isize; normalized.len()];
    let mut schedule = Vec::with_capacity(total);
    for _ in 0..total {
        let mut selected = 0usize;
        for i in 0..normalized.len() {
            current[i] += normalized[i] as isize;
            if current[i] > current[selected] { selected = i; }
        }
        current[selected] -= total as isize;
        schedule.push(selected);
    }
    schedule
}

fn pretraining_weight(bytes: u64, normal_weight: usize) -> usize {
    if bytes < MIN_CORPUS { 1 } else { normal_weight.max(1) }
}

fn weighted_source_for_window(weights: &[usize], global_window: u64) -> Option<usize> {
    let schedule = weighted_round_robin(weights);
    if schedule.is_empty() { None } else {
        Some(schedule[(global_window % schedule.len() as u64) as usize])
    }
}

fn load_data(rust_file: Option<&str>) -> Option<Data> {
    // Five independent domains. Each corpus is sampled as its own stream so a large
    // language file cannot silently erase the smaller math/English/agent domains.
    let rust_path = rust_file.unwrap_or("rust_corpus.txt");
    let sources = [
        ("Rust", rust_path),
        ("русский", "rus_corpus.txt"),
        ("агент", "agent_corpus.txt"),
        ("математика", "math_corpus.txt"),
        ("английский", "eng_corpus.txt"),
    ];
    for (label, path) in sources {
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {
                if meta.len() < MIN_CORPUS {
                    println!("предупреждение: корпус {} меньше 1 МБ ({} байт); это допустимый seed-корпус, его нужно расширять проверенными данными", label, meta.len());
                }
            }
            Ok(_) => {
                println!("корпус {} пуст или не является файлом: {}", label, path);
                return None;
            }
            Err(e) => {
                println!("корпус {} недоступен ({}): {}. Обучение отменено.", label, path, e);
                return None;
            }
        }
    }
    let mut train: Vec<Vec<u16>> = Vec::with_capacity(sources.len() + 2);
    let mut train_domains = Vec::with_capacity(sources.len() + 2);
    let mut train_weights = Vec::with_capacity(sources.len() + 2);
    let domain_weights = configured_pretraining_domain_weights();
    println!("Pretraining corpus weights RUST/RUS/AGENT/MATH/ENG={:?} (sum={})", domain_weights, domain_weights.iter().sum::<usize>());
    let mut val: Vec<(String, Vec<u16>)> = Vec::new();
    for (source_index, (label, path)) in sources.iter().enumerate() {
        let bytes = fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
        let mut tokens = read_tokens(path);
        if tokens.is_empty() {
            println!("корпус {} не дал токенов: {}", label, path);
            return None;
        }
        let count = tokens.len();
        // Keep one full validation window when a corpus can still retain
        // one full training window. Do not reserve a useless 2% fragment.
        let cut = (count / 50).max(BLOCK + 1);
        if cut > BLOCK && count.saturating_sub(cut) > BLOCK {
            let held_out = tokens.split_off(count - cut);
            val.push(((*label).to_string(), held_out));
            println!("Validation {}: {} токенов; train после split: {}", label, cut, count - cut);
        } else {
            println!("validation для {} отключена: {} токенов недостаточно для двух независимых окон по {}; требуется больше {}",
                label, count, BLOCK + 1, (BLOCK + 1) * 2);
        }
        println!("Корпус {}: {} train-токенов", label, tokens.len());
        train.push(repeat_to_window(tokens));
        train_domains.push((*label).to_string());
        train_weights.push(pretraining_weight(bytes, domain_weights[source_index]));
    }

    // Optional Wikipedia domains: built-in curated articles and separately attributed live downloads.
    // Both use the same MorphBPE v6 vocabulary and receive independent sampler entries.
    for (label, knowledge_path) in [
        ("Wikipedia/knowledge", "knowledge_corpus.txt"),
        ("Wikipedia/live", "wiki_live_generated.txt"),
    ] {
        if let Ok(meta) = fs::metadata(knowledge_path) {
            if meta.is_file() && meta.len() > 0 {
                let mut tokens = read_tokens(knowledge_path);
                if tokens.is_empty() {
                    eprintln!("корпус {} существует, но не дал токенов: {}", label, knowledge_path);
                    return None;
                }
                let count = tokens.len();
                let cut = (count / 50).max(BLOCK + 1);
                if cut > BLOCK && count.saturating_sub(cut) > BLOCK {
                    let held_out = tokens.split_off(count - cut);
                    val.push((label.to_string(), held_out));
                }
                println!("Корпус {}: {} train-токенов", label, tokens.len());
                train.push(repeat_to_window(tokens));
                train_domains.push(label.to_string());
                train_weights.push(pretraining_weight(meta.len(), KNOWLEDGE_DOMAIN_WEIGHT));
            }
        }
    }

    if let Ok(mem) = fs::read_to_string(MEMORY) {
        if !mem.trim().is_empty() {
            let memory_tokens: Vec<u16> = encode(&mem).iter().map(|&i| i as u16).collect();
            if !memory_tokens.is_empty() {
                train.push(repeat_to_window(memory_tokens));
                train_domains.push("memory".to_string());
                train_weights.push(1);
            }
        }
    }
    let train_masks = vec![None; train.len()];
    let val_masks = vec![None; val.len()];
    println!("Sampler domains/weights: {:?}", train_domains.iter().zip(&train_weights).collect::<Vec<_>>());
    Some(Data { train, train_masks, train_domains, train_weights, sft_positions: Vec::new(), val, val_masks, sft: false })
}

/// Окно: вход d[start..start+BLOCK], цель сдвинута на 1
fn fill_window(w: &mut Work, d: &[u16], start: usize) {
    fill_window_masked(w, d, None, start);
}

fn fill_window_masked(w: &mut Work, d: &[u16], mask: Option<&[u8]>, start: usize) {
    w.idx.clear(); w.tgt.clear();
    w.idx.extend(d[start..start + BLOCK].iter().map(|&x| x as usize));
    w.tgt.extend(d[start + 1..start + BLOCK + 1].iter().map(|&x| x as usize));
    match mask {
        Some(m) => for i in 0..BLOCK { w.mask[i] = if m[start + i + 1] != 0 { 1.0 } else { 0.0 }; },
        None => w.mask[..BLOCK].fill(1.0),
    }
}


#[derive(Debug, Clone)]
enum JsonValue { Object(HashMap<String, JsonValue>), Array(Vec<JsonValue>), String(String), Other(String) }

fn valid_json_number(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() { return false; }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() { return false; }
    }
    if bytes[i] == b'0' {
        i += 1;
        if i < bytes.len() && bytes[i].is_ascii_digit() { return false; }
    } else if (b'1'..=b'9').contains(&bytes[i]) {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
    } else {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
        if i == start { return false; }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') { i += 1; }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
        if i == start { return false; }
    }
    i == bytes.len()
}

fn valid_json_primitive(value: &str) -> bool {
    matches!(value, "true" | "false" | "null") || valid_json_number(value)
}

struct JsonParser<'a> { bytes: &'a [u8], at: usize, depth: usize }
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self { Self { bytes: s.as_bytes(), at: 0, depth: 0 } }
    fn ws(&mut self) { while self.at < self.bytes.len() && self.bytes[self.at].is_ascii_whitespace() { self.at += 1; } }
    fn string(&mut self) -> Option<String> {
        if self.bytes.get(self.at) != Some(&b'"') { return None; }
        self.at += 1;
        let mut out = String::new();
        while self.at < self.bytes.len() {
            let b = self.bytes[self.at]; self.at += 1;
            match b {
                b'"' => return Some(out),
                b'\\' => {
                    let e = *self.bytes.get(self.at)?; self.at += 1;
                    match e {
                        b'"' => out.push('"'), b'\\' => out.push('\\'), b'/' => out.push('/'),
                        b'b' => out.push(char::from(8)), b'f' => out.push(char::from(12)),
                        b'n' => out.push('\n'), b'r' => out.push('\r'), b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.bytes.get(self.at..self.at + 4)?).ok()?;
                            let first = u16::from_str_radix(hex, 16).ok()?;
                            self.at += 4;
                            let code = if (0xD800..=0xDBFF).contains(&first) {
                                if self.bytes.get(self.at..self.at + 2)? != &b"\\u"[..] { return None; }
                                self.at += 2;
                                let hex = std::str::from_utf8(self.bytes.get(self.at..self.at + 4)?).ok()?;
                                let second = u16::from_str_radix(hex, 16).ok()?;
                                self.at += 4;
                                if !(0xDC00..=0xDFFF).contains(&second) { return None; }
                                0x10000 + (((first as u32 - 0xD800) << 10) | (second as u32 - 0xDC00))
                            } else if (0xDC00..=0xDFFF).contains(&first) { return None; }
                            else { first as u32 };
                            out.push(char::from_u32(code)?);
                        }
                        _ => return None,
                    }
                }
                0..=0x1f => return None,
                0x20..=0x7f => out.push(b as char),
                _ => {
                    self.at -= 1;
                    let rest = std::str::from_utf8(&self.bytes[self.at..]).ok()?;
                    let ch = rest.chars().next()?;
                    out.push(ch);
                    self.at += ch.len_utf8();
                }
            }
        }
        None
    }
    fn parse(mut self) -> Option<JsonValue> {
        let value = self.value()?;
        self.ws();
        if self.at == self.bytes.len() { Some(value) } else { None }
    }

    fn value(&mut self) -> Option<JsonValue> {
        self.ws();
        self.depth += 1;
        if self.depth > 64 { return None; }
        let result = match *self.bytes.get(self.at)? {
            b'"' => JsonValue::String(self.string()?),
            b'{' => {
                self.at += 1; self.ws();
                let mut obj = HashMap::new();
                if self.bytes.get(self.at) == Some(&b'}') { self.at += 1; JsonValue::Object(obj) }
                else {
                    loop {
                        self.ws();
                        let key = self.string()?;
                        self.ws();
                        if self.bytes.get(self.at) != Some(&b':') { return None; }
                        self.at += 1;
                        let value = self.value()?;
                        obj.insert(key, value);
                        self.ws();
                        match self.bytes.get(self.at)? {
                            b',' => self.at += 1,
                            b'}' => { self.at += 1; break; },
                            _ => return None,
                        }
                    }
                    JsonValue::Object(obj)
                }
            }
            b'[' => {
                self.at += 1; self.ws();
                let mut arr = Vec::new();
                if self.bytes.get(self.at) == Some(&b']') { self.at += 1; JsonValue::Array(arr) }
                else {
                    loop {
                        arr.push(self.value()?);
                        self.ws();
                        match self.bytes.get(self.at)? {
                            b',' => self.at += 1,
                            b']' => { self.at += 1; break; },
                            _ => return None,
                        }
                    }
                    JsonValue::Array(arr)
                }
            }
            _ => {
                let start = self.at;
                while self.at < self.bytes.len()
                    && !self.bytes[self.at].is_ascii_whitespace()
                    && !matches!(self.bytes[self.at], b',' | b']' | b'}') { self.at += 1; }
                if self.at == start { return None; }
                let primitive = std::str::from_utf8(&self.bytes[start..self.at]).ok()?;
                if !valid_json_primitive(primitive) { return None; }
                JsonValue::Other(primitive.to_string())
            }
        };
        self.depth -= 1;
        Some(result)
    }
}

fn append_encoded(dst: &mut Vec<u16>, mask: &mut Vec<u8>, text: &str, supervised: bool) {
    for id in encode(text) {
        dst.push(id as u16);
        mask.push(if supervised { 1 } else { 0 });
    }
}

/// OpenAI-style JSONL: {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
/// Токены ролей и user/system/developer остаются в контексте, но не входят в loss.
fn load_sft_data_mode(path: &str, validation_only: bool, split_internal: bool) -> Option<Data> {
    match fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() <= MAX_SOURCE_BYTES => {}
        Ok(meta) if meta.len() > MAX_SOURCE_BYTES => {
            eprintln!("SFT файл {} слишком большой: {} байт (лимит {} байт)", path, meta.len(), MAX_SOURCE_BYTES);
            return None;
        }
        Ok(_) => { eprintln!("SFT путь {} не является обычным файлом", path); return None; }
        Err(e) => { eprintln!("SFT файл {} недоступен: {}", path, e); return None; }
    }
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => { eprintln!("SFT файл {} не найден: {}", path, e); return None; }
    };
    let mut train_tokens = Vec::<u16>::new();
    let mut train_mask = Vec::<u8>::new();
    let mut val_tokens = Vec::<u16>::new();
    let mut val_mask = Vec::<u8>::new();
    let mut accepted = 0usize;
    let mut train_dialogs = 0usize;
    let mut val_dialogs = 0usize;
    let mut skipped = 0usize;

    for (line_no, line) in io::BufReader::new(file).lines().enumerate() {
        let line = match line {
            Ok(s) => s,
            Err(e) => { eprintln!("SFT: ошибка строки {}: {}", line_no + 1, e); skipped += 1; continue; }
        };
        if line.trim().is_empty() { continue; }
        let root = match JsonParser::new(&line).parse() {
            Some(JsonValue::Object(o)) => o,
            _ => { eprintln!("SFT: строка {} — некорректный JSON object", line_no + 1); skipped += 1; continue; }
        };
        let messages = match root.get("messages") {
            Some(JsonValue::Array(a)) => a,
            _ => { eprintln!("SFT: строка {} не содержит messages[]", line_no + 1); skipped += 1; continue; }
        };

        // Сначала собираем один диалог отдельно: целый диалог попадёт только в train или validation.
        let mut dialog_tokens = Vec::<u16>::new();
        let mut dialog_mask = Vec::<u8>::new();
        for msg in messages {
            let obj = match msg { JsonValue::Object(o) => o, _ => continue };
            let role = match obj.get("role") { Some(JsonValue::String(s)) => s.as_str(), _ => continue };
            let content = match obj.get("content") { Some(JsonValue::String(s)) => s.as_str(), _ => continue };
            if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") { continue; }
            let role_label = match role {
                "assistant" => "### assistant:\n", "user" => "### user:\n",
                "system" => "### system:\n", "tool" => "### tool:\n", _ => "### developer:\n"
            };
            append_encoded(&mut dialog_tokens, &mut dialog_mask, role_label, false);
            append_encoded(&mut dialog_tokens, &mut dialog_mask, content, role == "assistant");
            if role == "assistant" { dialog_tokens.push(3); dialog_mask.push(1); }
            else { append_encoded(&mut dialog_tokens, &mut dialog_mask, "\n", false); }
        }

        if dialog_tokens.is_empty() || !dialog_mask.iter().any(|&m| m != 0) {
            skipped += 1;
            continue;
        }
        accepted += 1;

        // Legacy mode keeps every fifth dialogue for validation. A separate val file disables this split.
        if validation_only || (split_internal && accepted % 5 == 0) {
            val_tokens.extend_from_slice(&dialog_tokens);
            val_mask.extend_from_slice(&dialog_mask);
            val_dialogs += 1;
        } else {
            train_tokens.extend_from_slice(&dialog_tokens);
            train_mask.extend_from_slice(&dialog_mask);
            train_dialogs += 1;
        }

        if train_tokens.len().saturating_add(val_tokens.len()) >= MAX_TRAIN_TOKENS {
            eprintln!("SFT: достигнут лимит {} токенов; дальнейшие строки не читаются", MAX_TRAIN_TOKENS);
            break;
        }
    }

    if validation_only {
        if val_tokens.len() < 2 || val_mask.iter().all(|&m| m == 0) {
            eprintln!("SFT: validation JSONL не содержит assistant targets: {}", path);
            return None;
        }
    } else if train_tokens.len() < 2 || train_mask.iter().all(|&m| m == 0) {
        eprintln!("SFT: нет обучающих диалогов с assistant content в {}", path);
        return None;
    }

    // A small train fragment is repeated only to fill the minimum training window.
    if !validation_only {
        let base_train_tokens = train_tokens.clone();
        let base_train_mask = train_mask.clone();
        while train_tokens.len() <= BLOCK + 1 {
            train_tokens.extend_from_slice(&base_train_tokens);
            train_mask.extend_from_slice(&base_train_mask);
            if train_tokens.len() > MAX_TRAIN_TOKENS { break; }
        }
    }

    let mut val = Vec::new();
    let mut val_masks = Vec::new();
    if !val_tokens.is_empty() && val_mask.iter().any(|&m| m != 0) {
        let base_val_tokens = val_tokens.clone();
        let base_val_mask = val_mask.clone();
        while val_tokens.len() <= BLOCK + 1 {
            val_tokens.extend_from_slice(&base_val_tokens);
            val_mask.extend_from_slice(&base_val_mask);
            if val_tokens.len() > MAX_TRAIN_TOKENS { break; }
        }
        val.push(("SFT assistant".to_string(), val_tokens));
        val_masks.push(Some(val_mask));
    } else {
        eprintln!("SFT: validation отключена — для holdout нужно не менее пяти корректных диалогов.");
    }

    let supervised = train_mask.iter().filter(|&&m| m != 0).count();
    let sft_positions: Vec<u32> = train_mask.iter().enumerate()
        .filter_map(|(i, &v)| if i > 0 && v != 0 { Some((i - 1) as u32) } else { None })
        .collect();
    println!(
        "SFT: train диалогов {}, validation диалогов {}, пропущено строк {}, train токенов {}, assistant target tokens {}",
        train_dialogs, val_dialogs, skipped, train_tokens.len(), supervised
    );
    Some(Data {
        train: vec![train_tokens],
        train_masks: vec![Some(train_mask)],
        train_domains: vec!["SFT".to_string()],
        train_weights: vec![1],
        sft_positions,
        val,
        val_masks,
        sft: true,
    })
}

fn load_sft_data(path: &str) -> Option<Data> {
    load_sft_data_mode(path, false, true)
}

fn remember(text: &str) {
    let r = OpenOptions::new().create(true).append(true).open(MEMORY).and_then(|mut f| writeln!(f, "{}", text));
    match r {
        Ok(()) => println!("записал в {}; чтобы выучить, набери /переучи", MEMORY),
        Err(e) => println!("не могу записать {}: {}", MEMORY, e),
    }
}

// === GGUF: Qwen3-compatible POCKET + exact custom Vertyshka FULL schema ===
fn g_str(f: &mut impl Write, s: &str) -> io::Result<()> {
    f.write_all(&(s.len() as u64).to_le_bytes())?;
    f.write_all(s.as_bytes())
}

fn g_key(f: &mut impl Write, key: &str, kind: u32) -> io::Result<()> {
    g_str(f, key)?;
    f.write_all(&kind.to_le_bytes())
}

fn g_array(f: &mut impl Write, key: &str, kind: u32, len: usize) -> io::Result<()> {
    g_key(f, key, 9)?;
    f.write_all(&kind.to_le_bytes())?;
    f.write_all(&(len as u64).to_le_bytes())
}

/// Таблица GPT-2: байт -> печатный символ Unicode
fn byte_chars() -> Vec<char> {
    let mut extra = 0u32;
    (0..=255u32)
        .map(|b| {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
            let code = if printable {
                b
            } else {
                extra += 1;
                255 + extra
            };
            char::from_u32(code).unwrap_or('?')
        })
        .collect()
}

// Для FULL сохраняем каждый обучаемый параметр ровно один раз.
// Два прохода Loop Transformer задаются metadata loop_count=2, а не дублированием весов.
fn full_gguf_tensor_manifest() -> Vec<(String, usize, Vec<usize>)> {
    let mut ts: Vec<(String, usize, Vec<usize>)> =
        vec![("token_embd.weight".into(), EMB, vec![D, VOCAB])];

    for l in 0..N_LAYER {
        let o = layout(l);
        let qkv_out = if is_unified(l) { D + KV } else { D + 2 * KV };

        // Attention input RMSNorm, затем Q, K и V.
        ts.push((format!("blk.{}.attn_norm.weight", l), o.norm1, vec![D]));
        // Q, K и V хранятся непрерывно; в последнем слое одна K=V матрица.
        ts.push((format!("blk.{}.attn_qkv.weight", l), o.wq, vec![D, qkv_out]));
        ts.push((format!("blk.{}.attn_q_norm.weight", l), o.qn, vec![HD]));
        ts.push((format!("blk.{}.attn_k_norm.weight", l), o.kn, vec![HD]));

        if is_gated(l) {
            ts.push((format!("blk.{}.attn_gate.weight", l), o.wg, vec![D, D]));
        }
        ts.push((format!("blk.{}.attn_output.weight", l), o.wo, vec![D, D]));
        ts.push((format!("blk.{}.ffn_norm.weight", l), o.norm2, vec![D]));
        ts.push((format!("blk.{}.ffn_gate.weight", l), o.gate, vec![D, F]));
        ts.push((format!("blk.{}.ffn_up.weight", l), o.up, vec![D, F]));
        ts.push((format!("blk.{}.ffn_down.weight", l), o.down, vec![F, D]));
    }

    ts.push(("output_norm.weight".into(), LNF, vec![D]));
    ts.push(("output.weight".into(), HEAD, vec![D, VOCAB]));
    // MTP projection обучается вместе с моделью и также переносится в GGUF.
    ts.push(("mtp_proj.weight".into(), MTP, vec![D, D]));
    ts
}

fn export_gguf(p: &[f32], path: &str) -> io::Result<()> {
    if p.len() != TOTAL {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            format!("размер весов {} не совпадает с профилем {}", p.len(), TOTAL)));
    }
    if p.iter().any(|x| !x.is_finite()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            "веса содержат NaN или Infinity; экспорт остановлен"));
    }

    // (имя, смещение, размеры в порядке GGML)
    let ts: Vec<(String, usize, Vec<usize>)> = if POCKET {
        let mut pocket: Vec<(String, usize, Vec<usize>)> =
            vec![("token_embd.weight".into(), EMB, vec![D, VOCAB])];
        for l in 0..N_LAYER * LOOP {
            let o = layout(l % N_LAYER);
            // POCKET использует стандартные Qwen3-тензоры; повторение слоёв
            // в GGUF отражает два прохода исходного Loop Transformer.
            let parts: [(&str, usize, Vec<usize>); 11] = [
                ("attn_norm", o.norm1, vec![D]),
                ("attn_q", o.wq, vec![D, D]),
                ("attn_k", o.wk, vec![D, KV]),
                ("attn_v", o.wv, vec![D, KV]),
                ("attn_q_norm", o.qn, vec![HD]),
                ("attn_k_norm", o.kn, vec![HD]),
                ("attn_output", o.wo, vec![D, D]),
                ("ffn_norm", o.norm2, vec![D]),
                ("ffn_gate", o.gate, vec![D, F]),
                ("ffn_up", o.up, vec![D, F]),
                ("ffn_down", o.down, vec![F, D]),
            ];
            for (name, off, dims) in parts {
                pocket.push((format!("blk.{}.{}.weight", l, name), off, dims));
            }
        }
        pocket.push(("output_norm.weight".into(), LNF, vec![D]));
        pocket.push(("output.weight".into(), HEAD, vec![D, VOCAB]));
        pocket
    } else {
        full_gguf_tensor_manifest()
    };

    // Проверяем диапазоны до создания файла: ни один тензор не должен выйти за checkpoint.
    for (name, off, dims) in &ts {
        let len = dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData,
                format!("переполнение размера тензора {}", name)))?;
        if off.checked_add(len).filter(|&end| end <= p.len()).is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,
                format!("тензор {} выходит за пределы checkpoint", name)));
        }
    }

    // Экспортируем тот же MorphBPE словарь, что использует обучение.
    let tok = bpe();
    let mut tokens = Vec::with_capacity(VOCAB);
    tokens.push("<pad>".to_string()); tokens.push("<unk>".to_string());
    tokens.push("<bos>".to_string()); tokens.push("<eos>".to_string());
    tokens.push("<rust>".to_string()); tokens.push("<rus>".to_string());
    let bc = byte_chars();
    for id in BYTE_BASE..VOCAB {
        if tok.is_generatable(id) {
            let mut t = String::new();
            for &b in &tok.pieces[id] { t.push(bc[b as usize]); }
            tokens.push(t);
        } else {
            tokens.push(format!("<unused{}>", id));
        }
    }
    if tokens.len() != VOCAB {
        return Err(io::Error::new(io::ErrorKind::InvalidData,
            format!("MorphBPE содержит {} токенов вместо {}", tokens.len(), VOCAB)));
    }
    let piece = |id: usize| -> String {
        tok.pieces[id].iter().map(|&b| bc[b as usize]).collect()
    };
    let merges: Vec<String> = tok.merges.iter()
        .map(|&(a, b)| format!("{} {}", piece(a), piece(b))).collect();

    let model_name = if MODEL_100M {
        "Vertyshka_AI-100M-FULL"
    } else if POCKET {
        "Vertyshka_AI-POCKET-50M"
    } else {
        "Vertyshka_AI-FULL-50M"
    };

    let (strings, ints, floats): (Vec<(&str, &str)>, Vec<(&str, usize)>, Vec<(&str, f32)>) =
        if POCKET {
            (
                vec![
                    ("general.architecture", "qwen3"),
                    ("general.name", "rust-micro-gpt-v2"),
                    ("tokenizer.ggml.model", "gpt2"),
                    ("tokenizer.ggml.pre", "gpt-2"),
                    ("tokenizer.chat_template", "{{ messages[-1]['content'] }}"),
                ],
                vec![
                    ("general.file_type", 0),
                    ("qwen3.attention.key_length", HD),
                    ("qwen3.attention.value_length", HD),
                    ("qwen3.context_length", CTX),
                    ("qwen3.embedding_length", D),
                    ("qwen3.feed_forward_length", F),
                    ("qwen3.block_count", N_LAYER * LOOP),
                    ("qwen3.attention.head_count", N_HEAD),
                    ("qwen3.attention.head_count_kv", N_KV),
                    ("qwen3.rope.dimension_count", HD),
                    ("tokenizer.ggml.bos_token_id", 2),
                    ("tokenizer.ggml.eos_token_id", 3),
                ],
                vec![
                    ("qwen3.attention.layer_norm_rms_epsilon", NORM_EPS),
                    ("qwen3.rope.freq_base", rope_base(CTX)),
                ],
            )
        } else {
            (
                vec![
                    ("general.architecture", "vertyshka"),
                    ("general.name", model_name),
                    ("general.description", "Vertyshka FULL: exact custom architecture, local/global GQA, gated attention, attention residual, shared loop weights and MTP."),
                    ("tokenizer.ggml.model", "gpt2"),
                    ("tokenizer.ggml.pre", "vertyshka-morphbpe-v6"),
                    ("vertyshka.rope.layout", "half_split"),
                    ("vertyshka.activation", "clamped_swiglu"),
                    ("vertyshka.attention.layout", "mixed_local_global_gqa"),
                ],
                vec![
                    ("general.file_type", 0),
                    ("general.alignment", 32),
                    ("vertyshka.architecture_version", 1),
                    ("vertyshka.parameter_count", TOTAL),
                    ("vertyshka.context_length", CTX),
                    ("vertyshka.embedding_length", D),
                    ("vertyshka.feed_forward_length", F),
                    ("vertyshka.block_count", N_LAYER),
                    ("vertyshka.loop_count", LOOP),
                    ("vertyshka.share_layer_weights_across_loops", 1),
                    ("vertyshka.attention.head_count", N_HEAD),
                    ("vertyshka.attention.head_count_kv", N_KV),
                    ("vertyshka.attention.key_length", HD),
                    ("vertyshka.attention.value_length", HD),
                    ("vertyshka.attention.window_size", WINDOW),
                    ("vertyshka.attention.causal", 1),
                    ("vertyshka.qk_norm.enabled", 1),
                    ("vertyshka.mtp.enabled", 1),
                    ("tokenizer.ggml.padding_token_id", 0),
                    ("tokenizer.ggml.unknown_token_id", 1),
                    ("tokenizer.ggml.bos_token_id", 2),
                    ("tokenizer.ggml.eos_token_id", 3),
                ],
                vec![
                    ("vertyshka.rms_norm.epsilon", NORM_EPS),
                    ("vertyshka.qk_norm.epsilon", NORM_EPS),
                    ("vertyshka.rope.freq_base", rope_base(CTX)),
                    ("vertyshka.attention.residual_scale", ATTN_RES),
                    ("vertyshka.swiglu.clamp", CLAMP),
                    ("vertyshka.mtp.loss_weight", MTP_WEIGHT),
                ],
            )
        };

    // В FULL эти массивы обязательны: они сохраняют per-layer схему, не сводя её к Qwen3.
    let custom_array_count = if POCKET { 0 } else { 4 };
    let tmp = format!("{}.tmp", path);
    let mut f = BufWriter::new(File::create(&tmp)?);
    f.write_all(b"GGUF")?;
    f.write_all(&3u32.to_le_bytes())?;
    f.write_all(&(ts.len() as u64).to_le_bytes())?;
    let kv_count = strings.len() + ints.len() + floats.len() + 4 + custom_array_count;
    f.write_all(&(kv_count as u64).to_le_bytes())?;

    for (k, v) in strings {
        g_key(&mut f, k, 8)?;
        g_str(&mut f, v)?;
    }
    for (k, v) in ints {
        g_key(&mut f, k, 4)?;
        f.write_all(&(v as u32).to_le_bytes())?;
    }
    for (k, v) in floats {
        g_key(&mut f, k, 6)?;
        f.write_all(&v.to_le_bytes())?;
    }
    g_key(&mut f, "tokenizer.ggml.add_bos_token", 7)?;
    f.write_all(&[0])?;
    g_array(&mut f, "tokenizer.ggml.tokens", 8, tokens.len())?;
    for t in &tokens { g_str(&mut f, t)?; }
    g_array(&mut f, "tokenizer.ggml.token_type", 5, tokens.len())?;
    for i in 0..tokens.len() {
        let kind = match i {
            0 => 5i32,       // padding / unused
            1 => 2i32,       // unknown
            2 | 3 => 3i32,   // BOS / EOS control tokens
            4 | 5 => 4i32,   // reserved user-defined tokens
            _ if !tok.is_generatable(i) => 5i32,
            _ => 1i32,       // normal text token
        };
        f.write_all(&kind.to_le_bytes())?;
    }
    g_array(&mut f, "tokenizer.ggml.merges", 8, merges.len())?;
    for m in &merges { g_str(&mut f, m)?; }

    if !POCKET {
        g_array(&mut f, "vertyshka.layer.attention_type", 4, N_LAYER)?;
        for l in 0..N_LAYER {
            // 0 = global causal attention, 1 = causal sliding window.
            let kind = if is_local(l) { 1u32 } else { 0u32 };
            f.write_all(&kind.to_le_bytes())?;
        }
        g_array(&mut f, "vertyshka.layer.gated_attention", 7, N_LAYER)?;
        for l in 0..N_LAYER { f.write_all(&[if is_gated(l) { 1 } else { 0 }])?; }
        g_array(&mut f, "vertyshka.layer.shared_kv", 7, N_LAYER)?;
        for l in 0..N_LAYER { f.write_all(&[if is_unified(l) { 1 } else { 0 }])?; }
        g_array(&mut f, "vertyshka.layer.qkv_output_width", 4, N_LAYER)?;
        for l in 0..N_LAYER {
            let width = if is_unified(l) { D + KV } else { D + 2 * KV };
            f.write_all(&(width as u32).to_le_bytes())?;
        }
    }

    let mut offset = 0u64;
    for (name, _, dims) in &ts {
        g_str(&mut f, name)?;
        f.write_all(&(dims.len() as u32).to_le_bytes())?;
        for &d in dims { f.write_all(&(d as u64).to_le_bytes())?; }
        f.write_all(&0u32.to_le_bytes())?; // F32
        f.write_all(&offset.to_le_bytes())?;
        let elements = dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d as u64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "переполнение размера GGUF tensor"))?;
        let bytes = elements.checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "переполнение размера GGUF tensor bytes"))?;
        offset = offset.checked_add((bytes + 31) / 32 * 32)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "переполнение GGUF offsets"))?;
    }
    f.flush()?;
    let pos = f.stream_position()?;
    f.write_all(&vec![0u8; ((32 - pos % 32) % 32) as usize])?;
    for (_, off, dims) in &ts {
        let len: usize = dims.iter().product();
        for x in &p[*off..*off + len] { f.write_all(&x.to_le_bytes())?; }
        f.write_all(&vec![0u8; (32 - len * 4 % 32) % 32])?;
    }
    f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    atomic_replace_path(&tmp, path)
}

// === ТЕСТЫ (команда "тест" и rustc --test) ===
fn t_tokenizer() -> bool {
    let tok = bpe();
    let samples = [
        "fn main() {\n    let x: usize = 42;\n}",
        "Привет, мир! Русский + English; emoji 🧠🚀; путь: C:\\Rust\\src",
        "let long_identifier_name_0123456789 = \"таблица\"; // комментарий",
        "line\n\t  repeated   whitespace\r\n",
    ];
    samples.iter().all(|sample| tok.decode(&tok.encode(sample)) == *sample)
        && tok.merges.len() == VOCAB - MERGE_BASE
        && tok.pieces[MERGE_BASE..].iter().filter(|p| !p.contains(&0xff)).all(|p| {
            p.len() <= MAX_PRETOKEN_BYTES
                && (!is_whitespace_piece(p) || p.len() <= MAX_WHITESPACE_PRETOKEN_BYTES)
        })
}
fn t_generation_tokens() -> bool {
    let tok = bpe();
    (0..SPECIAL).all(|id| tok.is_generatable(id) == (id == 3))
        && (BYTE_BASE..BYTE_BASE + 255).all(|id| tok.is_generatable(id))
        && !tok.is_generatable(BYTE_BASE + 255)
        && tok.decode(&[BYTE_BASE + 255]).is_empty()
        && (MERGE_BASE..VOCAB).all(|id| tok.is_generatable(id) == !tok.pieces[id].contains(&0xff))
}

fn t_top_k_selection() -> bool {
    let mut items = vec![(1.0, 3), (7.0, 9), (3.0, 1), (7.0, 2), (5.0, 4), (2.0, 0)];
    select_top_k(&mut items, 3);
    if items != vec![(7.0, 2), (7.0, 9), (5.0, 4)] { return false; }

    let mut all = vec![(0.0, 5), (1.0, 2)];
    select_top_k(&mut all, 10);
    if all != vec![(1.0, 2), (0.0, 5)] { return false; }

    let mut one = vec![(4.0, 7), (9.0, 1), (3.0, 2)];
    select_top_k(&mut one, 1);
    one == vec![(9.0, 1)]
}

fn t_recent_token_counts() -> bool {
    let mut sequence = vec![1, 7, 9, 7, 12, 9];
    let mut counts = recent_token_counts(&sequence, 4);
    if counts[7] != 1 || counts[9] != 2 || counts[12] != 1 || counts[4] != 0 {
        return false;
    }
    for added in [4usize, 7, 7, 12, 3, 4] {
        sequence.push(added);
        update_recent_token_counts(&mut counts, &sequence, added, 4);
        if counts != recent_token_counts(&sequence, 4) { return false; }
    }
    true
}

fn t_pretraining_warmup() -> bool {
    pretraining_warmup_scale(0) == 0.0
        && (pretraining_warmup_scale(1) - 0.002).abs() < 1e-7
        && pretraining_warmup_scale(500) == 1.0
        && pretraining_warmup_scale(501) == 1.0
}

fn t_pre_tokenizer() -> bool {
    let long_spaces = " ".repeat(257);
    let long_tabs = "\t".repeat(90);
    let long_russian = "проверка".repeat(30);
    let samples = [
        "",
        "  hello  world  ",
        "русский текст и English text",
        "fn main() { let n = 123456789; }",
        "emoji 🧠🚀👩‍💻 and combining e\u{301}",
        "line\n\t  mixed\r\nend",
    ];
    let check = |sample: &str| {
        let pieces = split_words(sample);
        pieces.iter().all(|piece| {
            !piece.is_empty()
                && piece.len() <= if is_whitespace_piece(piece.as_bytes()) {
                    MAX_WHITESPACE_PRETOKEN_BYTES
                } else {
                    MAX_PRETOKEN_BYTES
                }
        }) && pieces.iter().copied().collect::<String>() == sample
    };
    samples.iter().all(|sample| check(sample))
        && check(&long_spaces)
        && check(&long_tabs)
        && check(&long_russian)
}
fn t_attention() -> bool {
    let max_diff = |actual: &[f32], expected: &[f32]| -> (f32, usize) {
        let mut best = (0.0f32, 0usize);
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            if !a.is_finite() || !b.is_finite() { return (f32::INFINITY, i); }
            let diff = (a - b).abs();
            if diff > best.0 { best = (diff, i); }
        }
        best
    };
    let t = if cfg!(test) { (BLOCK / 2).max(32) } else { 64.min(BLOCK) }; // short prefix: tests fixed BLOCK-stride indexing without allocating a 2K quadratic matrix
    let q: Vec<f32> = (0..t * D).map(|i| ((i * 13 % 97) as f32 * 0.01).sin()).collect();
    let k: Vec<f32> = (0..t * KV).map(|i| ((i * 7 % 89) as f32 * 0.013).cos()).collect();
    let v: Vec<f32> = (0..t * KV).map(|i| ((i * 11 % 83) as f32 * 0.009).sin()).collect();
    let scale = 1.0 / (HD as f32).sqrt();
    let layer = if POCKET { 0 } else { 2 }; // global layer: checks short-prefix row stride

    let width = attention_width(layer);
    let mut att = zeros(N_HEAD * BLOCK * width);
    let mut ao = zeros(t * D);
    let mut attention_scratch = AttentionScratch::default();
    attention_forward(&q, &k, &v, &mut att, &mut ao, t, layer, 0, scale, &mut attention_scratch);

    // Independent CPU reference for forward attention.
    let mut ref_att = zeros(N_HEAD * BLOCK * width);
    let mut ref_ao = zeros(t * D);
    for h in 0..N_HEAD {
        let kv = h / (N_HEAD / N_KV);
        for i in 0..t {
            let lo = first_seen(layer, i);
            let row = (h * BLOCK + i) * width;
            for j in lo..=i {
                ref_att[row + attention_slot(layer, j, lo)] = dot(
                    &q[i * D + h * HD..i * D + (h + 1) * HD],
                    &k[j * KV + kv * HD..j * KV + (kv + 1) * HD],
                ) * scale;
            }
            softmax(&mut ref_att[row..row + i - lo + 1]);
            for j in lo..=i {
                axpy(ref_att[row + attention_slot(layer, j, lo)], &v[j * KV + kv * HD..j * KV + (kv + 1) * HD],
                    &mut ref_ao[i * D + h * HD..i * D + (h + 1) * HD]);
            }
        }
    }

    let mut normalized = true;
    for h in 0..N_HEAD {
        for i in 0..t {
            let lo = first_seen(layer, i);
            let row = (h * BLOCK + i) * width;
            let valid = i - lo + 1;
            let sum: f32 = att[row..row + valid].iter().sum();
            normalized &= (sum - 1.0).abs() < 1e-3;
            normalized &= att[row + valid..row + width].iter().all(|x| x.abs() < 1e-7);
        }
    }
    let (ao_max_diff, ao_max_index) = max_diff(&ao, &ref_ao);
    let (att_max_diff, att_max_index) = max_diff(&att, &ref_att);
    let forward_close = ao_max_diff < 2e-3 && att_max_diff < 2e-3;
    if !normalized {
        eprintln!("GQA attention test: probability rows are not normalized or masked padding is nonzero");
    }
    if !forward_close {
        eprintln!("GQA attention forward mismatch: output max |Δ| {:.3e} at {}; probabilities max |Δ| {:.3e} at {}",
            ao_max_diff, ao_max_index, att_max_diff, att_max_index);
    }

    let dout: Vec<f32> = (0..t * D).map(|i| ((i * 5 % 71) as f32 * 0.02).cos()).collect();
    let mut dq = zeros(t * D);
    let mut dk = zeros(t * KV);
    let mut dv = zeros(t * KV);
    attention_backward(&q, &k, &v, &att, &dout, &mut dq, &mut dk, &mut dv, t, layer, 0, scale, &mut attention_scratch);

    // Independent CPU reference for attention gradients.
    let mut ref_dq = zeros(t * D);
    let mut ref_dk = zeros(t * KV);
    let mut ref_dv = zeros(t * KV);
    for h in 0..N_HEAD {
        let kv = h / (N_HEAD / N_KV);
        for i in 0..t {
            let dout_row = &dout[i * D + h * HD..i * D + (h + 1) * HD];
            let mean = dot(dout_row, &ref_ao[i * D + h * HD..i * D + (h + 1) * HD]);
            let row = (h * BLOCK + i) * width;
            for j in first_seen(layer, i)..=i {
                let a = ref_att[row + attention_slot(layer, j, first_seen(layer, i))];
                let base = j * KV + kv * HD;
                let ds = a * (dot(dout_row, &v[base..base + HD]) - mean) * scale;
                axpy(a, dout_row, &mut ref_dv[base..base + HD]);
                axpy(ds, &k[base..base + HD], &mut ref_dq[i * D + h * HD..i * D + (h + 1) * HD]);
                axpy(ds, &q[i * D + h * HD..i * D + (h + 1) * HD], &mut ref_dk[base..base + HD]);
            }
        }
    }
    let (dq_max_diff, dq_max_index) = max_diff(&dq, &ref_dq);
    let (dk_max_diff, dk_max_index) = max_diff(&dk, &ref_dk);
    let (dv_max_diff, dv_max_index) = max_diff(&dv, &ref_dv);
    let backward_close = dq_max_diff < 5e-3 && dk_max_diff < 5e-3 && dv_max_diff < 5e-3;
    if !backward_close {
        eprintln!("GQA attention backward mismatch: dQ max |Δ| {:.3e} at {}; dK {:.3e} at {}; dV {:.3e} at {}",
            dq_max_diff, dq_max_index, dk_max_diff, dk_max_index, dv_max_diff, dv_max_index);
    }

    normalized && forward_close && backward_close
        && ao.iter().all(|x| x.is_finite())
        && dq.iter().chain(&dk).chain(&dv).all(|x| x.is_finite())
        && dq.iter().any(|x| x.abs() > 0.0)
        && dk.iter().any(|x| x.abs() > 0.0)
        && dv.iter().any(|x| x.abs() > 0.0)
}

fn t_kv_cache_equivalence() -> bool {
    let mut p = zeros(TOTAL);
    for (i, value) in p.iter_mut().enumerate() {
        *value = (((i * 37) % 1009) as f32 - 504.0) * 0.00001;
    }
    for l in 0..N_LAYER {
        let o = layout(l);
        p[o.norm1..o.norm1 + D].fill(1.0);
        p[o.qn..o.wq].fill(1.0);
        p[o.norm2..o.norm2 + D].fill(1.0);
    }
    p[LNF..HEAD].fill(1.0);

    // One token beyond the local window, followed by two decode steps.
    // The final logits are compared with a fresh full-sequence forward pass.
    let prompt = vec![BYTE_BASE + b'x' as usize; WINDOW + 1];
    let additions = [
        BYTE_BASE + b'!' as usize,
        BYTE_BASE + b'y' as usize,
    ];
    if prompt.len() < 2 || prompt.len() + additions.len() >= BLOCK { return false; }

    let mut cache: Vec<KvLayer> = (0..N_LAYER * LOOP)
        .map(|_| KvLayer { k: Vec::new(), v: Vec::new() }).collect();
    let _ = prefill_kv(&p, &prompt, &mut cache);

    for (pass, layer_cache) in cache.iter().enumerate() {
        let layer = pass % N_LAYER;
        let expected_len = if is_local(layer) { WINDOW } else { prompt.len() };
        if layer_cache.k.len() != expected_len * KV
            || layer_cache.v.len() != expected_len * KV {
            return false;
        }
    }

    let rope = rope_table(CTX);
    let mut sequence = prompt;
    let mut actual = Vec::new();
    for &next_token in &additions {
        actual = forward_token(&p, next_token, sequence.len(), &mut cache, &rope);
        sequence.push(next_token);
    }

    let mut reference = Work::new(false);
    reference.idx = sequence.clone();
    forward(&p, &mut reference);
    let t = reference.idx.len();
    let expected = &reference.logits[(t - 1) * VOCAB..t * VOCAB];
    let logits_match = expected.iter().zip(&actual)
        .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() < 2e-3);
    if !logits_match {
        eprintln!("KV cache incremental logits differ from full forward");
        return false;
    }

    for (pass, layer_cache) in cache.iter().enumerate() {
        let layer = pass % N_LAYER;
        let expected_len = if is_local(layer) {
            sequence.len().min(WINDOW)
        } else {
            sequence.len()
        };
        if layer_cache.k.len() != expected_len * KV
            || layer_cache.v.len() != expected_len * KV {
            eprintln!("KV cache length mismatch at pass {}", pass);
            return false;
        }
    }
    true
}
fn t_masked_loss() -> bool {
    let logits = vec![0.0f32; 2 * VOCAB];
    let targets = [17usize, 23usize];
    let mut grad = vec![0.0f32; 2 * VOCAB];
    let loss = cross_entropy_masked(&logits, &targets, &mut grad, &[0.0, 1.0], 1.0);
    let user_zero = grad[..VOCAB].iter().all(|&x| x == 0.0);
    let assistant_sum = grad[VOCAB..].iter().sum::<f32>().abs() < 1e-5;
    let assistant_target = grad[VOCAB + targets[1]] < -0.9;
    user_zero && assistant_sum && assistant_target
        && (loss - (VOCAB as f32).ln()).abs() < 1e-4
}

fn t_sft_loader_role_mask() -> bool {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let path = std::env::temp_dir().join(format!("vertyshka-sft-test-{}-{}.jsonl", std::process::id(), nonce));
    let json = r#"{"messages":[{"role":"user","content":"SFTUNIQUEUSER"},{"role":"assistant","content":"SFTUNIQUEANSWER"},{"role":"tool","content":"SFTUNIQUETOOL"}]}"#;
    if fs::write(&path, json).is_err() { return false; }
    let loaded = load_sft_data(path.to_string_lossy().as_ref());
    let _ = fs::remove_file(&path);
    let Some(data) = loaded else { return false; };
    if !data.sft || data.train.len() != 1 || data.train_masks.len() != 1 { return false; }
    let tokens = &data.train[0];
    let Some(mask) = data.train_masks[0].as_deref() else { return false; };
    if tokens.len() != mask.len() { return false; }

    let find_span = |text: &str| -> Option<std::ops::Range<usize>> {
        let ids: Vec<u16> = encode(text).into_iter().map(|id| id as u16).collect();
        if ids.is_empty() { return None; }
        tokens.windows(ids.len()).position(|w| w == ids.as_slice()).map(|i| i..i + ids.len())
    };
    let Some(user) = find_span("SFTUNIQUEUSER") else { return false; };
    let Some(assistant) = find_span("SFTUNIQUEANSWER") else { return false; };
    let Some(tool) = find_span("SFTUNIQUETOOL") else { return false; };
    let user_masked_out = mask[user].iter().all(|&m| m == 0);
    let assistant_masked_in = mask[assistant].iter().all(|&m| m != 0);
    let tool_masked_out = mask[tool].iter().all(|&m| m == 0);
    user_masked_out && assistant_masked_in && tool_masked_out
}

fn t_sft_validation_split() -> bool {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let path = std::env::temp_dir().join(format!("vertyshka-sft-split-{}-{}.jsonl", std::process::id(), nonce));
    let mut lines = Vec::new();
    for i in 0..5 {
        lines.push(format!(
            r#"{{"messages":[{{"role":"user","content":"SFTSPLITUSER{}"}},{{"role":"assistant","content":"SFTSPLITANSWER{}"}}]}}"#,
            i, i
        ));
    }
    if fs::write(&path, lines.join("\n")).is_err() { return false; }
    let loaded = load_sft_data(path.to_string_lossy().as_ref());
    let _ = fs::remove_file(&path);
    let Some(data) = loaded else { return false; };
    if data.val.len() != 1 || data.val_masks.len() != 1 || data.val_masks[0].is_none() { return false; }
    let train_tokens = &data.train[0];
    let val_tokens = &data.val[0].1;
    let train_has = |text: &str| -> bool {
        let ids: Vec<u16> = encode(text).into_iter().map(|id| id as u16).collect();
        !ids.is_empty() && train_tokens.windows(ids.len()).any(|w| w == ids.as_slice())
    };
    let val_has = |text: &str| -> bool {
        let ids: Vec<u16> = encode(text).into_iter().map(|id| id as u16).collect();
        !ids.is_empty() && val_tokens.windows(ids.len()).any(|w| w == ids.as_slice())
    };
    !train_has("SFTSPLITANSWER4")
        && train_has("SFTSPLITANSWER0")
        && val_has("SFTSPLITANSWER4")
        && val_has("SFTSPLITUSER4")
}

fn t_sft_json_parser() -> bool {
    let parsed = JsonParser::new(r#"{"messages":[{"role":"user","content":"Привет \"мир\""},{"role":"assistant","content":"Ответ \\ ok"}]}"#).parse();
    let valid = match parsed {
        Some(JsonValue::Object(root)) => match root.get("messages") {
            Some(JsonValue::Array(items)) => items.len() == 2,
            _ => false,
        },
        _ => false,
    };
    let leading_zero_rejected = JsonParser::new(r#"{"x":01}"#).parse().is_none();
    let non_json_nan_rejected = JsonParser::new(r#"{"x":NaN}"#).parse().is_none();
    let trailing_garbage_rejected = JsonParser::new(r#"{} trailing"#).parse().is_none();
    valid && leading_zero_rejected && non_json_nan_rejected && trailing_garbage_rejected
}

fn t_checkpoint_source_name_guard() -> bool {
    checkpoint_source_filename_is_safe("brain_v7_100m.pre_sft_0.bin")
        && checkpoint_source_filename_is_safe("brain.old")
        && !checkpoint_source_filename_is_safe("../brain_v7_100m.bin")
        && !checkpoint_source_filename_is_safe("brain\\outside.bin")
        && !checkpoint_source_filename_is_safe("other.bin")
        && !checkpoint_source_filename_is_safe("brain bad.bin")
}

fn t_workspace_search_query_guard() -> bool {
    let mut args = HashMap::new();
    args.insert("query".to_string(), JsonValue::String("CUDA".to_string()));
    let valid = workspace_search_query(&args).map(|q| q == "CUDA").unwrap_or(false);
    args.insert("query".to_string(), JsonValue::String("   ".to_string()));
    let empty = workspace_search_query(&args).is_err();
    args.insert("query".to_string(), JsonValue::String(String::from_utf8(vec![98,97,100,10,113,117,101,114,121]).unwrap()));
    let control = workspace_search_query(&args).is_err();
    args.insert("query".to_string(), JsonValue::String("x".repeat(257)));
    let too_long = workspace_search_query(&args).is_err();
    valid && empty && control && too_long
}

fn t_workspace_path_guard() -> bool {
    let mut args = HashMap::new();
    args.insert("name".to_string(), JsonValue::String("notes.txt".to_string()));
    let valid = workspace_name(&args).is_ok();
    args.insert("name".to_string(), JsonValue::String("../outside.txt".to_string()));
    let parent = workspace_name(&args).is_err();
    args.insert("name".to_string(), JsonValue::String("sub\\outside.txt".to_string()));
    let backslash = workspace_name(&args).is_err();
    args.insert("name".to_string(), JsonValue::String("C:outside.txt".to_string()));
    let drive = workspace_name(&args).is_err();

    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let root = std::env::temp_dir().join(format!("vertyshka-hardlink-test-{}-{}", std::process::id(), nonce));
    if fs::create_dir_all(&root).is_err() { return false; }
    let original = root.join("original.txt");
    let linked = root.join("linked.txt");
    let hardlink = fs::write(&original, b"private").and_then(|_| fs::hard_link(&original, &linked));
    let hardlink_blocked = match hardlink {
        Ok(()) => !workspace_file_has_single_link(&linked),
        Err(_) => false,
    };

    let target = root.join("atomic.txt");
    let temporary = root.join("atomic.tmp");
    let replace_result = fs::write(&target, b"old")
        .and_then(|_| fs::write(&temporary, b"new"))
        .and_then(|_| replace_workspace_file(&temporary, &target));
    let atomic_replace = replace_result.is_ok()
        && fs::read(&target).map(|v| v == b"new").unwrap_or(false)
        && !temporary.exists();

    let _ = fs::remove_dir_all(&root);
    valid && parent && backslash && drive && hardlink_blocked && atomic_replace
}

fn t_full_gguf_manifest() -> bool {
    if POCKET { return true; }
    let ts = full_gguf_tensor_manifest();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(ts.len());
    for (_, off, dims) in &ts {
        let Some(len) = dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) else {
            return false;
        };
        if len == 0 || off.checked_add(len).filter(|&end| end <= TOTAL).is_none() {
            return false;
        }
        ranges.push((*off, len));
    }
    ranges.sort_unstable_by_key(|range| range.0);
    let mut cursor = 0usize;
    for (off, len) in ranges {
        if off != cursor { return false; }
        let Some(next) = cursor.checked_add(len) else { return false; };
        cursor = next;
    }
    let expected_gates = (0..N_LAYER).filter(|&l| is_gated(l)).count();
    let actual_gates = ts.iter().filter(|(name, _, _)| name.ends_with(".attn_gate.weight")).count();
    let qkv_last_ok = ts.iter()
        .find(|(name, _, _)| name == &format!("blk.{}.attn_qkv.weight", N_LAYER - 1))
        .map(|(_, _, dims)| *dims == vec![D, D + KV])
        .unwrap_or(false);
    cursor == TOTAL && actual_gates == expected_gates && qkv_last_ok
        && ts.iter().any(|(name, off, _)| name == "mtp_proj.weight" && *off == MTP)
}

fn t_parameter_count() -> bool {
    if MODEL_100M {
        !POCKET && TOTAL == 99_605_184 && V6_TOTAL == 50_342_784
    } else if POCKET {
        TOTAL == 49_163_136
    } else {
        TOTAL == 50_342_784
    }
}
fn t_padded_matrix_copy() -> bool {
    let source = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut target = vec![-1.0; 12];
    if copy_padded_matrix(&source, 0, 2, 3, &mut target, 0, 3, 4).is_err() {
        return false;
    }
    target == vec![
        1.0, 2.0, 3.0, -1.0,
        4.0, 5.0, 6.0, -1.0,
        -1.0, -1.0, -1.0, -1.0,
    ]
}
fn t_morph() -> bool {
    crosses_morpheme("дел".as_bytes(), "ать".as_bytes()) && !crosses_morpheme("а".as_bytes(), "т".as_bytes())
        && split_words("a  b, в") == vec!["a", " ", " b", ",", " в"]
}
fn t_rmsnorm() -> bool {
    let x: Vec<f32> = (0..D).map(|i| i as f32 * 0.01 - 1.0).collect();
    let (mut h, mut r, mut y) = (zeros(D), zeros(1), zeros(D));
    rmsnorm(&vec![1.0; D], &x, &mut h, &mut r, &mut y);
    (dot(&y, &y) / D as f32 - 1.0).abs() < 1e-3
}
fn t_rope() -> bool {
    let table = rope_table(CTX);
    let mut x: Vec<f32> = (0..HD).map(|i| (i as f32).sin()).collect();
    let orig = x.clone();
    rope(&mut x, &table[5 * HD / 2..6 * HD / 2], 1.0);
    let same_len = (dot(&x, &x) - dot(&orig, &orig)).abs() < 1e-3;
    rope(&mut x, &table[5 * HD / 2..6 * HD / 2], -1.0);
    same_len && x.iter().zip(&orig).all(|(a, b)| (a - b).abs() < 1e-5)
        && (rope_base(128) - 10000.0).abs() < 0.5
        && (rope_base(256) - 10000.0).abs() < 0.5
        && (rope_base(2048) - 10000.0).abs() < 0.5
}
fn t_softmax() -> bool {
    let mut a = [1000.0, 1001.0, 999.0];
    softmax(&mut a);
    (a.iter().sum::<f32>() - 1.0).abs() < 1e-6
}
fn t_adam() -> bool {
    let (mut p, mut m, mut v) = ([1.0f32], [0.0f32], [0.0f32]);
    let first = adam(&mut p, &[0.5], &mut m, &mut v, 1, 0.1);
    let mut p2 = [1.0f32];
    let (mut m2, mut v2) = ([0.0f32], [0.0f32]);
    let huge = adam(&mut p2, &[0.5], &mut m2, &mut v2, u64::MAX, 0.1);
    p[0] < 1.0 && p[0].is_finite() && first.is_finite()
        && p2[0].is_finite() && huge.is_finite()
}

fn t_adam_parallel() -> bool {
    const N: usize = 1_100_000;
    let mut p = vec![1.0f32; N];
    let g = vec![0.5f32; N];
    let mut m = vec![0.0f32; N];
    let mut v = vec![0.0f32; N];
    let norm = adam(&mut p, &g, &mut m, &mut v, 1, 0.1);
    let expected_norm = (N as f64 * 0.25).sqrt();
    norm.is_finite()
        && (norm - expected_norm).abs() < 1e-9
        && p[0].is_finite()
        && (p[0] - p[N - 1]).abs() < 1e-6
        && (m[0] - m[N - 1]).abs() < 1e-6
        && (v[0] - v[N - 1]).abs() < 1e-6
        && p[0] < 1.0
}
#[cfg(test)]
fn t_model() -> bool {
    let m = Model::new();
    let mut w = Work::new(true);
    let ids = encode("fn main() { привет мир, что такое спасибо }");
    // The test tokenizer fixture intentionally has only a minimal merge table.
    // Keep the synthetic sequence inside the configured context window.
    let len = ids.len().min(BLOCK);
    if len < 2 { return false; }
    w.idx = ids[..len - 1].to_vec();
    w.tgt = ids[1..len].to_vec();
    backprop(&m.p, &mut w);
    let shape = w.logits[..w.idx.len() * VOCAB].iter().all(|x| x.is_finite());
    let grad = w.grad[MTP..TOTAL].iter().any(|&g| g != 0.0);
    shape && grad && w.loss.is_finite()
}

fn t_weighted_sampler() -> bool {
    let weights = [20usize, 20, 8, 8, 8];
    let schedule = weighted_round_robin(&weights);
    if schedule.len() != 64 { return false; }
    let mut counts = [0usize; 5];
    for &source in &schedule {
        if source >= counts.len() { return false; }
        counts[source] += 1;
    }
    counts == weights
        && parse_pretraining_domain_weights(Some("35,25,15,15,10")) == [35, 25, 15, 15, 10]
        && parse_pretraining_domain_weights(Some("1,1,1,1,1")) == PRETRAIN_DOMAIN_WEIGHTS
        && (0..schedule.len() as u64).all(|step| {
            weighted_source_for_window(&weights, step) == Some(schedule[step as usize])
                && weighted_source_for_window(&weights, step + 64) == Some(schedule[step as usize])
        })
}

fn t_sampler_small_and_memory() -> bool {
    let weights = [20usize, 20, 8, 8, 8];
    let effective: Vec<usize> = weights.iter().enumerate()
        .map(|(i, &weight)| pretraining_weight(
            if i < 2 { MIN_CORPUS } else { 16 * 1024 }, weight))
        .chain(std::iter::once(1usize)) // connected memory.txt
        .collect();
    if effective != [20, 20, 1, 1, 1, 1] { return false; }
    let schedule = weighted_round_robin(&effective);
    schedule.len() == 44 && schedule.iter().any(|&source| source == 5)
}

fn t_knowledge_domain_weight() -> bool {
    pretraining_weight(MIN_CORPUS, KNOWLEDGE_DOMAIN_WEIGHT) == KNOWLEDGE_DOMAIN_WEIGHT
        && pretraining_weight(16 * 1024, KNOWLEDGE_DOMAIN_WEIGHT) == 1
}

fn t_adam_fused_decay() -> bool {
    let (mut reference_p, mut reference_m, mut reference_v) =
        (vec![0.5f32; 12], vec![0.01f32; 12], vec![0.02f32; 12]);
    let (mut fused_p, mut fused_m, mut fused_v) =
        (reference_p.clone(), reference_m.clone(), reference_v.clone());
    let grad: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.03).collect();
    let ranges = [(0usize, 3usize), (7, 12)];
    let factor = 0.997;
    let norm_a = adam(&mut reference_p, &grad, &mut reference_m, &mut reference_v, 17, 0.0003);
    for &(a, b) in &ranges { reference_p[a..b].iter_mut().for_each(|x| *x *= factor); }
    let norm_b = adam_internal(&mut fused_p, &grad, &mut fused_m, &mut fused_v,
        17, 0.0003, Some(&ranges), factor);
    (norm_a - norm_b).abs() < 1e-12
        && reference_p.iter().zip(&fused_p).all(|(a,b)| a.to_bits() == b.to_bits())
        && reference_m.iter().zip(&fused_m).all(|(a,b)| a.to_bits() == b.to_bits())
        && reference_v.iter().zip(&fused_v).all(|(a,b)| a.to_bits() == b.to_bits())
}

#[derive(Debug, Default)]
struct TokenizerDomainStats {
    bytes: usize,
    text_tokens: usize,
    merge_tokens: usize,
    unique_merges: usize,
}

fn tokenizer_domain_stats_from_ids(bytes: usize, ids: &[u16]) -> TokenizerDomainStats {
    let mut used_merges = HashSet::new();
    let mut text_tokens = 0usize;
    let mut merge_tokens = 0usize;
    for &token in ids {
        let id = token as usize;
        if id >= BYTE_BASE { text_tokens += 1; }
        if id >= MERGE_BASE {
            merge_tokens += 1;
            used_merges.insert(id);
        }
    }
    TokenizerDomainStats { bytes, text_tokens, merge_tokens, unique_merges: used_merges.len() }
}

fn tokenizer_domain_stats(tok: &Bpe, text: &str) -> TokenizerDomainStats {
    let ids: Vec<u16> = tok.encode(text).into_iter().map(|id| id as u16).collect();
    tokenizer_domain_stats_from_ids(text.len(), &ids)
}

fn print_tokenizer_domain_report() -> bool {
    println!("MorphBPE v6 domain report; vocabulary unchanged; BPE training sources remain rus_corpus.txt + rust_corpus.txt.");
    let mut all_ok = true;
    for (name, path) in [
        ("Rust", "rust_corpus.txt"),
        ("русский", "rus_corpus.txt"),
        ("агент", "agent_corpus.txt"),
        ("математика", "math_corpus.txt"),
        ("английский", "eng_corpus.txt"),
    ] {
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {
                let ids = read_tokens(path);
                let stats = tokenizer_domain_stats_from_ids(meta.len() as usize, &ids);
                let bytes_per_token = if stats.text_tokens == 0 { 0.0 } else {
                    stats.bytes as f64 / stats.text_tokens as f64
                };
                let merge_share = if stats.text_tokens == 0 { 0.0 } else {
                    100.0 * stats.merge_tokens as f64 / stats.text_tokens as f64
                };
                println!("TOKENIZER_DOMAIN {}: bytes={} text_tokens={} bytes/token={:.3} merge_tokens={} merge_share={:.1}% unique_merges={}/{}",
                    name, stats.bytes, stats.text_tokens, bytes_per_token, stats.merge_tokens,
                    merge_share, stats.unique_merges, VOCAB - MERGE_BASE);
            }
            Ok(_) => {
                eprintln!("TOKENIZER_DOMAIN {}: unavailable {} (empty or not a file)", name, path);
                all_ok = false;
            }
            Err(e) => {
                eprintln!("TOKENIZER_DOMAIN {}: unavailable {} ({})", name, path, e);
                all_ok = false;
            }
        }
    }
    all_ok
}

fn t_tokenizer_domain_stats() -> bool {
    let stats = tokenizer_domain_stats(bpe(), "ab ab");
    stats.bytes == 5
        && stats.text_tokens > 0
        && stats.merge_tokens <= stats.text_tokens
        && stats.unique_merges <= stats.merge_tokens
}

fn self_test() -> bool {
    let tests: [(&str, fn() -> bool); 30] = [
        ("tokenizer", t_tokenizer), ("generation tokens", t_generation_tokens),
        ("top-k selection", t_top_k_selection), ("recent token count", t_recent_token_counts),
        ("pretraining LR warmup", t_pretraining_warmup),
        ("pre-tokenizer bounds", t_pre_tokenizer),
        ("parameter count", t_parameter_count), ("50M->100M padding copy", t_padded_matrix_copy), ("morph", t_morph),
        ("rmsnorm", t_rmsnorm), ("rope", t_rope), ("softmax", t_softmax),
        ("adam", t_adam), ("parallel Adam (large vector)", t_adam_parallel), ("assistant loss mask", t_masked_loss), ("SFT JSONL parser", t_sft_json_parser),
        ("SFT role mask loader", t_sft_loader_role_mask),
        ("SFT train/validation split", t_sft_validation_split),
        ("workspace path guard", t_workspace_path_guard),
        ("workspace search query guard", t_workspace_search_query_guard),
        ("checkpoint source filename guard", t_checkpoint_source_name_guard), ("FULL GGUF manifest", t_full_gguf_manifest),
        ("KV cache equivalence", t_kv_cache_equivalence),
        ("training quality review schedule", t_quality_review_schedule),
        ("weighted sampler exact ratios and resume", t_weighted_sampler),
        ("small corpus weight cap and memory weight", t_sampler_small_and_memory),
        ("Wikipedia domain weight", t_knowledge_domain_weight),
        ("Adam+weight-decay fused equivalence", t_adam_fused_decay),
        ("tokenizer domain stats", t_tokenizer_domain_stats),
        ("attention forward+backward", t_attention),
    ];
    let mut all = true;
    for (name, f) in tests {
        let ok = f();
        println!("{}: {}", name, if ok { "ok" } else { "ОШИБКА" });
        all &= ok;
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn tokenizer() { assert!(t_tokenizer()); }
    #[test] fn generation_tokens() { assert!(t_generation_tokens()); }
    #[test] fn top_k_selection() { assert!(t_top_k_selection()); }
    #[test] fn recent_token_counts() { assert!(t_recent_token_counts()); }
    #[test] fn pretraining_lr_warmup() { assert!(t_pretraining_warmup()); }
    #[test] fn pre_tokenizer_bounds() { assert!(t_pre_tokenizer()); }
    #[test] fn parameter_count() { assert!(t_parameter_count()); }
    #[test] fn padded_matrix_copy_for_checkpoint_migration() { assert!(t_padded_matrix_copy()); }
    #[test] fn morph() { assert!(t_morph()); }
    #[test] fn rms() { assert!(t_rmsnorm()); }
    #[test] fn rotation() { assert!(t_rope()); }
    #[test] fn soft() { assert!(t_softmax()); }
    #[test] fn gtx_16xx_disables_tensor_cores() {
        assert!(!supports_tensor_cores("NVIDIA GeForce GTX 1650"));
        assert!(!supports_tensor_cores("NVIDIA GeForce GTX 1660 Ti"));
        assert!(supports_tensor_cores("NVIDIA GeForce RTX 2060"));
        assert!(supports_tensor_cores("Tesla T4"));
        assert!(!supports_tensor_cores("Unknown CUDA GPU"));
    }

    #[test] fn adam_step() { assert!(t_adam()); }
    #[test] fn adam_parallel_large_vector() { assert!(t_adam_parallel()); }
    #[test] fn assistant_loss_mask() { assert!(t_masked_loss()); }
    #[test] fn sft_jsonl_parser() { assert!(t_sft_json_parser()); }
    #[test] fn sft_loader_role_mask() { assert!(t_sft_loader_role_mask()); }
    #[test] fn sft_validation_split() { assert!(t_sft_validation_split()); }
    #[test] fn workspace_path_guard() { assert!(t_workspace_path_guard()); }
    #[test] fn workspace_search_query_guard() { assert!(t_workspace_search_query_guard()); }
    #[test] fn checkpoint_source_name_guard() { assert!(t_checkpoint_source_name_guard()); }
    #[test] fn full_gguf_tensor_manifest_covers_all_weights() { assert!(t_full_gguf_manifest()); }
    #[test] fn kv_cache_equivalence() { assert!(t_kv_cache_equivalence()); }
    #[test] fn training_quality_review_schedule() { assert!(t_quality_review_schedule()); }
    #[test] fn weighted_sampler_exact_ratios_and_resume() { assert!(t_weighted_sampler()); }
    #[test] fn sampler_small_corpus_and_memory_weight() { assert!(t_sampler_small_and_memory()); }
    #[test] fn adam_weight_decay_fused_equivalence() { assert!(t_adam_fused_decay()); }
    #[test] fn tokenizer_domain_stats_report() { assert!(t_tokenizer_domain_stats()); }
    #[test] fn attention() { assert!(t_attention()); }
    #[test] fn api_requires_loopback_host_and_rejects_origin() {
        assert!(local_request_headers_allowed("POST /health HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\r\n"));
        assert!(local_request_headers_allowed("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        assert!(!local_request_headers_allowed("POST /health HTTP/1.1\r\nHost: evil.example\r\n\r\n"));
        assert!(!local_request_headers_allowed("POST /health HTTP/1.1\r\nHost: evil.localhost\r\n\r\n"));
        assert!(!local_request_headers_allowed("POST /health HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nOrigin: https://evil.example\r\n\r\n"));
        assert!(!local_request_headers_allowed("POST /health HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nOrigin: http://localhost:8000\r\n\r\n"));
        assert!(!local_request_headers_allowed("POST /health HTTP/1.1\r\n\r\n"));
    }

    #[test]
    #[ignore = "writes and copies a full-size (~600 MB) V6 checkpoint; run manually when disk space allows"]
    fn checkpoint_refuses_older_step_but_explicit_restore_backs_up_current_file() {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("vertyshka-checkpoint-{}-{}", std::process::id(), nonce));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("brain_v6_test.bin").to_string_lossy().to_string();
        let mut model = Model::new();
        model.t = 10;
        model.loss = 1.0;
        model.save(&path).unwrap();
        model.t = 5;
        assert!(model.save(&path).is_err(), "older step must not overwrite newer checkpoint");
        model.save_restored(&path).unwrap();
        let file = File::open(&path).unwrap();
        let mut header = String::new();
        io::BufReader::new(file).read_line(&mut header).unwrap();
        assert_eq!(header.split_whitespace().nth(2), Some("5"));
        assert!(std::path::Path::new(&format!("{}.restore_backup_0", path)).is_file());
        let _ = fs::remove_dir_all(&dir);
    }
    #[cfg(cuda)]
    #[test]
    #[ignore = "requires an initialized CUDA/cuBLAS device; run explicitly on GPU"]
    fn cuda_attention_backend_matches_cpu_reference() {
        let before = gpu::gemm_count();

        // POCKET layer 0 and FULL layer 2 are global; local FULL layers stay on CPU.
        // BLOCK=64 in tests, and 64*64*HD exceeds the backend's GEMM threshold.
        let layer = if POCKET { 0 } else { 2 };
        let t = 64;
        let scale = 1.0 / (HD as f32).sqrt();
        let q: Vec<f32> = (0..t * D).map(|i| ((i * 13 % 97) as f32 * 0.01).sin()).collect();
        let k: Vec<f32> = (0..t * KV).map(|i| ((i * 7 % 89) as f32 * 0.013).cos()).collect();
        let v: Vec<f32> = (0..t * KV).map(|i| ((i * 11 % 83) as f32 * 0.009).sin()).collect();
        let mut att = zeros(N_HEAD * t * attention_width(layer));
        let mut ao = zeros(t * D);
        let mut attention_scratch = AttentionScratch::default();
        attention_forward(&q, &k, &v, &mut att, &mut ao, t, layer, 0, scale, &mut attention_scratch);

        // Independent CPU reference for GPU QK^T and P*V results.
        let width = attention_width(layer);
        let mut ref_att = zeros(N_HEAD * t * width);
        let mut ref_ao = zeros(t * D);
        for h in 0..N_HEAD {
            let kv = h / (N_HEAD / N_KV);
            for i in 0..t {
                let lo = first_seen(layer, i);
                let row = (h * BLOCK + i) * width;
                for j in lo..=i {
                    ref_att[row + attention_slot(layer, j, lo)] = dot(
                        &q[i * D + h * HD..i * D + (h + 1) * HD],
                        &k[j * KV + kv * HD..j * KV + (kv + 1) * HD],
                    ) * scale;
                }
                let valid = i - lo + 1;
                softmax(&mut ref_att[row..row + valid]);
                for j in lo..=i {
                    axpy(ref_att[row + attention_slot(layer, j, lo)],
                        &v[j * KV + kv * HD..j * KV + (kv + 1) * HD],
                        &mut ref_ao[i * D + h * HD..i * D + (h + 1) * HD]);
                }
            }
        }
        assert!(ao.iter().zip(&ref_ao).all(|(a, b)| (a - b).abs() < 2e-3),
            "CUDA attention forward differs from CPU reference");
        assert!(att.iter().zip(&ref_att).all(|(a, b)| (a - b).abs() < 2e-3),
            "CUDA attention probabilities differ from CPU reference");

        // Also compare all four CUDA backward GEMMs (dV, dScore, dQ, dK).
        let dout: Vec<f32> = (0..t * D).map(|i| ((i * 5 % 71) as f32 * 0.02).cos()).collect();
        let mut dq = zeros(t * D);
        let mut dk = zeros(t * KV);
        let mut dv = zeros(t * KV);
        attention_backward(&q, &k, &v, &att, &dout, &mut dq, &mut dk, &mut dv, t, layer, 0, scale, &mut attention_scratch);

        let mut ref_dq = zeros(t * D);
        let mut ref_dk = zeros(t * KV);
        let mut ref_dv = zeros(t * KV);
        for h in 0..N_HEAD {
            let kv = h / (N_HEAD / N_KV);
            for i in 0..t {
                let dout_row = &dout[i * D + h * HD..i * D + (h + 1) * HD];
                let mean = dot(dout_row, &ref_ao[i * D + h * HD..i * D + (h + 1) * HD]);
                let lo = first_seen(layer, i);
                let row = (h * BLOCK + i) * width;
                for j in lo..=i {
                    let prob = ref_att[row + attention_slot(layer, j, lo)];
                    let base = j * KV + kv * HD;
                    let ds = prob * (dot(dout_row, &v[base..base + HD]) - mean) * scale;
                    axpy(prob, dout_row, &mut ref_dv[base..base + HD]);
                    axpy(ds, &k[base..base + HD], &mut ref_dq[i * D + h * HD..i * D + (h + 1) * HD]);
                    axpy(ds, &q[i * D + h * HD..i * D + (h + 1) * HD], &mut ref_dk[base..base + HD]);
                }
            }
        }
        assert!(dq.iter().zip(&ref_dq).all(|(a, b)| (a - b).abs() < 5e-3),
            "CUDA dQ differs from CPU reference");
        assert!(dk.iter().zip(&ref_dk).all(|(a, b)| (a - b).abs() < 5e-3),
            "CUDA dK differs from CPU reference");
        assert!(dv.iter().zip(&ref_dv).all(|(a, b)| (a - b).abs() < 5e-3),
            "CUDA dV differs from CPU reference");
        assert!(gpu::gemm_count() >= before + 24,
            "expected 8 forward and 16 backward grouped cuBLAS GEMMs; got {}",
            gpu::gemm_count() - before);
    }
    #[test] fn model() { assert!(t_model()); }
}


fn json_string<'a>(obj: &'a HashMap<String, JsonValue>, key: &str) -> Option<&'a str> {
    match obj.get(key) { Some(JsonValue::String(s)) => Some(s.as_str()), _ => None }
}
fn json_usize(obj: &HashMap<String, JsonValue>, key: &str, default: usize) -> usize {
    match obj.get(key) { Some(JsonValue::Other(s)) => s.parse::<usize>().unwrap_or(default), _ => default }
}
fn json_f32(obj: &HashMap<String, JsonValue>, key: &str, default: f32) -> f32 {
    match obj.get(key) { Some(JsonValue::Other(s)) => s.parse::<f32>().unwrap_or(default), _ => default }
}
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn workspace_root() -> io::Result<std::path::PathBuf> {
    let cwd = fs::canonicalize(std::env::current_dir()?)?;
    let path = cwd.join("workspace");
    fs::create_dir_all(&path)?;
    let root = fs::canonicalize(path)?;
    if root == cwd || !root.starts_with(&cwd) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "workspace must resolve to a subdirectory inside the application folder",
        ));
    }
    Ok(root)
}
fn workspace_name(args: &HashMap<String, JsonValue>) -> Result<String, String> {
    let name = json_string(args, "name").ok_or_else(|| "required argument: name".to_string())?;
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\')
        || name.contains(':') || name.chars().any(|c| c.is_control()) {
        return Err("name must be a simple filename inside the private workspace directory".to_string());
    }
    Ok(name.to_string())
}

fn workspace_search_query(args: &HashMap<String, JsonValue>) -> Result<String, String> {
    let query = json_string(args, "query").ok_or_else(|| "required argument: query".to_string())?;
    let query = query.trim();
    if query.is_empty() {
        return Err("query must not be empty".to_string());
    }
    if query.chars().any(|c| c.is_control()) {
        return Err("query must not contain control characters".to_string());
    }
    if query.len() > 256 {
        return Err("query is limited to 256 UTF-8 bytes".to_string());
    }
    Ok(query.to_string())
}

fn search_workspace_files(query: &str) -> Result<String, String> {
    const MAX_ENTRIES: usize = 100;
    const MAX_FILE_BYTES: u64 = 1024 * 1024;
    const MAX_TOTAL_BYTES: u64 = 16 * 1024 * 1024;
    const MAX_MATCHES: usize = 20;
    const MAX_OUTPUT_BYTES: usize = 8192;

    let root = workspace_root().map_err(|e| e.to_string())?;
    let needle = query.to_lowercase();
    let mut entries = Vec::new();
    for entry in fs::read_dir(&root).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let file_type = entry.file_type().map_err(|e| e.to_string())?;
        if !file_type.is_file() { continue; }
        entries.push(entry);
        if entries.len() >= MAX_ENTRIES { break; }
    }
    entries.sort_by_key(|entry| entry.file_name());

    let mut output = String::new();
    let mut matches = 0usize;
    let mut scanned = 0usize;
    let mut scanned_bytes = 0u64;
    for entry in entries {
        let path = entry.path();
        let canonical = match fs::canonicalize(&path) { Ok(p) => p, Err(_) => continue };
        if !canonical.starts_with(&root) || !workspace_file_has_single_link(&canonical) { continue; }
        let file = match File::open(&canonical) { Ok(f) => f, Err(_) => continue };
        let metadata = match file.metadata() { Ok(m) => m, Err(_) => continue };
        if !metadata.is_file() || metadata.len() > MAX_FILE_BYTES || scanned_bytes.saturating_add(metadata.len()) > MAX_TOTAL_BYTES { continue; }
        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        if file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > MAX_FILE_BYTES { continue; }
        let content = match String::from_utf8(bytes) { Ok(s) => s, Err(_) => continue };
        scanned_bytes = scanned_bytes.saturating_add(metadata.len());
        scanned += 1;
        for (line_index, line) in content.lines().enumerate() {
            if !line.to_lowercase().contains(&needle) { continue; }
            let snippet = line.trim().replace('\t', " ");
            let compact: String = snippet.chars().take(180).collect();
            let record = format!("{}:{}: {}\n", entry.file_name().to_string_lossy(), line_index + 1, compact);
            if output.len() + record.len() > MAX_OUTPUT_BYTES {
                output.push_str("[результат обрезан по лимиту размера]\n");
                return Ok(output);
            }
            output.push_str(&record);
            matches += 1;
            if matches >= MAX_MATCHES {
                output.push_str("[показаны первые 20 совпадений]\n");
                return Ok(output);
            }
        }
    }
    if matches == 0 {
        Ok(format!("Совпадений нет. Проверено текстовых файлов: {}.\nЛимиты: до 100 файлов, до 1 MiB на файл и до 16 MiB суммарно.", scanned))
    } else {
        Ok(format!("Совпадений: {}. Проверено текстовых файлов: {}.\n{}", matches, scanned, output))
    }
}
#[cfg(windows)]
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn MoveFileExW(existing: *const u16, new_name: *const u16, flags: u32) -> i32;
}

fn replace_workspace_file(temporary: &std::path::Path, target: &std::path::Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let from: Vec<u16> = temporary.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let to: Vec<u16> = target.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH. Both paths are inside workspace.
        let ok = unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }
    #[cfg(not(windows))]
    {
        fs::rename(temporary, target)
    }
}

#[cfg(windows)]
#[repr(C)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time_low: u32,
    creation_time_high: u32,
    last_access_time_low: u32,
    last_access_time_high: u32,
    last_write_time_low: u32,
    last_write_time_high: u32,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetFileInformationByHandle(
        file: *mut std::ffi::c_void,
        info: *mut ByHandleFileInformation,
    ) -> i32;
}

#[cfg(windows)]
fn workspace_file_has_single_link(path: &std::path::Path) -> bool {
    use std::os::windows::io::AsRawHandle;
    let file = match File::open(path) { Ok(f) => f, Err(_) => return false };
    let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::uninit();
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle() as *mut _, info.as_mut_ptr()) };
    if ok == 0 { return false; }
    unsafe { info.assume_init().number_of_links <= 1 }
}

#[cfg(unix)]
fn workspace_file_has_single_link(path: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).map(|meta| meta.nlink() <= 1).unwrap_or(false)
}

#[cfg(not(any(windows, unix)))]
fn workspace_file_has_single_link(path: &std::path::Path) -> bool {
    let _ = path;
    true
}

fn execute_local_tool(name: &str, args: &HashMap<String, JsonValue>) -> Result<String, String> {
    match name {
        "get_system_info" => Ok(format!(
            "OS={}, ARCH={}, WINDOWS={}, WORKSPACE=./workspace",
            std::env::consts::OS, std::env::consts::ARCH, cfg!(windows)
        )),
        "list_workspace" => {
            let root = workspace_root().map_err(|e| e.to_string())?;
            let mut names = Vec::new();
            for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
                let entry = entry.map_err(|e| e.to_string())?;
                names.push(format!("{}{}", entry.file_name().to_string_lossy(),
                    if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) { "/" } else { "" }));
                if names.len() >= 500 { break; }
            }
            names.sort();
            Ok(if names.is_empty() { "(workspace is empty)".to_string() } else { names.join("\n") })
        }
        "search_workspace" => {
            let query = workspace_search_query(args)?;
            search_workspace_files(&query)
        }
        "read_workspace_file" => {
            let name = workspace_name(args)?;
            let root = workspace_root().map_err(|e| e.to_string())?;
            let path = root.join(name);
            let canonical = fs::canonicalize(&path).map_err(|e| e.to_string())?;
            if !canonical.starts_with(&root) { return Err("path escapes workspace".to_string()); }
            let file = File::open(&canonical).map_err(|e| e.to_string())?;
            let meta = file.metadata().map_err(|e| e.to_string())?;
            if !meta.is_file() || meta.len() > 65536 { return Err("file must be a regular file no larger than 64 KiB".to_string()); }
            if !workspace_file_has_single_link(&canonical) { return Err("multiply-linked files are blocked by workspace isolation".to_string()); }
            let mut content = String::new();
            file.take(65537).read_to_string(&mut content).map_err(|e| format!("file is not UTF-8 text: {}", e))?;
            if content.len() > 65536 { return Err("file grew beyond the 64 KiB read limit".to_string()); }
            Ok(content)
        }
        "write_workspace_file" => {
            let name = workspace_name(args)?;
            let content = json_string(args, "content").ok_or_else(|| "required argument: content".to_string())?;
            if content.len() > 65536 { return Err("content is limited to 64 KiB".to_string()); }
            let root = workspace_root().map_err(|e| e.to_string())?;
            let path = root.join(&name);
            let existing = match fs::symlink_metadata(&path) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err("symbolic links and reparse points are not writable through tools".to_string());
                    }
                    let canonical = fs::canonicalize(&path).map_err(|e| e.to_string())?;
                    if !canonical.starts_with(&root) { return Err("path escapes workspace".to_string()); }
                    if !meta.is_file() { return Err("only regular workspace files can be overwritten".to_string()); }
                    if !workspace_file_has_single_link(&path) {
                        return Err("multiply-linked files are blocked by workspace isolation".to_string());
                    }
                    true
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => false,
                Err(e) => return Err(e.to_string()),
            };
            let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            let temporary = root.join(format!(".vertyshka-{}-{}.tmp", std::process::id(), nonce));
            let write_result = (|| -> io::Result<()> {
                let mut file = OpenOptions::new().write(true).create_new(true).open(&temporary)?;
                file.write_all(content.as_bytes())?;
                file.sync_all()?;
                let _ = existing; // The replacement helper safely replaces a regular file or creates a new one.
                replace_workspace_file(&temporary, &path)?;
                Ok(())
            })();
            if let Err(e) = write_result {
                let _ = fs::remove_file(&temporary);
                return Err(e.to_string());
            }
            Ok(format!("saved workspace/{}", name))
        }
        "open_in_notepad" => {
            let name = workspace_name(args)?;
            let root = workspace_root().map_err(|e| e.to_string())?;
            let path = root.join(&name);
            let canonical = fs::canonicalize(&path).map_err(|e| e.to_string())?;
            if !canonical.starts_with(&root) || !canonical.is_file() { return Err("file is not a workspace file".to_string()); }
            if !workspace_file_has_single_link(&canonical) { return Err("multiply-linked files are blocked by workspace isolation".to_string()); }
            if cfg!(windows) {
                std::process::Command::new("notepad.exe").arg(&canonical).spawn()
                    .map_err(|e| e.to_string())?;
                Ok(format!("opened workspace/{} in Notepad", name))
            } else {
                Err("open_in_notepad is available only on Windows".to_string())
            }
        }
        _ => Err(format!("tool '{}' is not in the local allowlist", name)),
    }
}

fn extract_tool_call(text: &str) -> Option<(String, HashMap<String, JsonValue>, String)> {
    let raw = text.split_once("<tool_call>")?.1.split_once("</tool_call>")?.0.trim();
    let root = match JsonParser::new(raw).parse()? { JsonValue::Object(o) => o, _ => return None };
    let name = json_string(&root, "name")?.to_string();
    let args = match root.get("arguments") {
        Some(JsonValue::Object(o)) => o.clone(),
        _ => HashMap::new(),
    };
    Some((name, args, raw.to_string()))
}


fn local_tools_system_prompt() -> &'static str {
    "### system:\nYou are Vertyshka_AI, a local Russian-language assistant. Be clear and truthful. \
When local file or Windows desktop access is needed, you may call only these tools: \
get_system_info{}; list_workspace{}; search_workspace{query}; read_workspace_file{name}; \
write_workspace_file{name,content}; open_in_notepad{name}. \
search_workspace ищет только по обычным текстовым файлам верхнего уровня внутри ./workspace, не более 100 файлов, 1 MiB на файл и 16 MiB суммарно. \
Call a tool by emitting exactly <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>. \
Never claim a tool ran unless a tool result is supplied. The workspace is a dedicated ./workspace folder. \
No arbitrary shell, PowerShell, CMD, registry, network, or unrestricted filesystem access is available.\n"
}

fn infer_with_local_tools(model: &mut Model, prompt: &str, max_tokens: usize, temperature: f32) -> (String, bool) {
    let mut context = prompt.to_string();
    let mut answer = decode(&model.generate(&encode(&context), max_tokens, temperature, 40));
    let mut used_tool = false;

    // Ограничиваем цикл тремя вызовами, чтобы модель не могла зациклиться.
    for _ in 0..3 {
        let Some((name, args, _raw)) = extract_tool_call(&answer) else { break; };
        let result = execute_local_tool(&name, &args).unwrap_or_else(|e| format!("TOOL ERROR: {}", e));
        context.push_str(&answer);
        context.push_str("\n### tool:\n");
        context.push_str(&result);
        context.push_str("\n### assistant:\n");
        answer = decode(&model.generate(&encode(&context), max_tokens, temperature, 40));
        used_tool = true;
    }
    (answer, used_tool)
}

fn api_chat(model: &mut Model, body: &str) -> Result<String, String> {
    if model.t == 0 { return Err("Модель не обучена: сначала выполни raw pretraining, затем SFT.".to_string()); }
    let root = match JsonParser::new(body).parse() {
        Some(JsonValue::Object(o)) => o,
        _ => return Err("request body must be a JSON object".to_string()),
    };
    let messages = match root.get("messages") {
        Some(JsonValue::Array(a)) => a,
        _ => return Err("missing messages[]".to_string()),
    };
    let max_tokens = json_usize(&root, "max_completion_tokens", json_usize(&root, "max_tokens", 256)).clamp(1, 1024);
    if matches!(root.get("stream"), Some(JsonValue::Other(v)) if v == "true") {
        return Err("streaming/SSE is not supported by this local server".to_string());
    }
    let temperature = json_f32(&root, "temperature", 0.6).clamp(0.05, 2.0);
    let mut prompt = String::from(local_tools_system_prompt());
    for msg in messages {
        let obj = match msg { JsonValue::Object(o) => o, _ => continue };
        let role = match json_string(obj, "role") { Some(s) => s, None => continue };
        let content = match json_string(obj, "content") { Some(s) => s, None => continue };
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") { continue; }
        prompt.push_str("### "); prompt.push_str(role); prompt.push_str(":\n");
        prompt.push_str(content); prompt.push('\n');
    }
    prompt.push_str("### assistant:\n");
    let prompt_tokens = encode(&prompt).len();
    let (answer, _tool_was_used) = infer_with_local_tools(model, &prompt, max_tokens, temperature);
    let completion_tokens = encode(&answer).len();
    let finish_reason = if completion_tokens >= max_tokens { "length" } else { "stop" };
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let id = format!("chatcmpl-vert-{}", nonce);
    Ok(format!(
        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"Vertyshka_AI-1.0.1\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        id, created, json_escape(&answer), finish_reason, prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
    ))
}

fn local_host_allowed(authority: &str) -> bool {
    let authority = authority.trim();
    if authority.is_empty() || authority.contains('@') || authority.contains('/') ||
        authority.contains('\\') || authority.contains('?') || authority.contains('#') {
        return false;
    }
    let parts: Vec<&str> = authority.split(':').collect();
    if parts.len() > 2 { return false; }
    let host = parts[0];
    if let Some(port) = parts.get(1) {
        if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
        match port.parse::<u16>() {
            Ok(value) if value > 0 => {}
            _ => return false,
        }
    }
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

/// Browser Origin headers are rejected entirely: this API is intended for local
/// native clients, not websites. Host is checked to prevent DNS-rebinding access.
fn local_request_headers_allowed(headers: &str) -> bool {
    let mut host: Option<&str> = None;
    for line in headers.lines().skip(1) {
        let Some((name, value)) = line.split_once(':') else { continue; };
        let name = name.trim();
        if name.eq_ignore_ascii_case("origin") {
            return false;
        }
        if name.eq_ignore_ascii_case("host") {
            if host.is_some() { return false; }
            host = Some(value.trim());
        }
    }
    host.map(local_host_allowed).unwrap_or(false)
}

fn write_http(stream: &mut std::net::TcpStream, status: &str, body: &str) -> io::Result<()> {
    write!(stream, "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status, body.as_bytes().len(), body)?;
    stream.flush()
}

fn api_server(model: &mut Model, port: u16) {
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(v) => v,
        Err(e) => { eprintln!("API server bind error: {}", e); return; }
    };
    println!("OpenAI-compatible API: http://127.0.0.1:{}/v1/chat/completions", port);
    println!("GET /health, GET /v1/models, POST /v1/chat/completions, POST /admin/shutdown");
    println!("Windows tools are restricted to the local ./workspace folder; no arbitrary shell access.");
    if let Err(e) = listener.set_nonblocking(true) {
        eprintln!("API nonblocking mode error: {}", e);
        return;
    }
    loop {
        let mut stream = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                if STOP_API.load(Ordering::Relaxed) {
                    println!("API server stopped by local exit command.");
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
            Err(e) => { eprintln!("API accept: {}", e); continue; }
        };
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let mut request = Vec::<u8>::new();
        let mut chunk = [0u8; 8192];
        let mut expected = None;
        loop {
            let n = match stream.read(&mut chunk) { Ok(0) => break, Ok(n) => n, Err(_) => break };
            request.extend_from_slice(&chunk[..n]);
            if request.len() > 2 * 1024 * 1024 { break; }
            if expected.is_none() {
                if let Some(pos) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head_end = pos + 4;
                    let head = String::from_utf8_lossy(&request[..pos]);
                    let len = head.lines().find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case("content-length") { v.trim().parse::<usize>().ok() } else { None }
                    }).unwrap_or(0);
                    expected = Some(head_end.saturating_add(len));
                }
            }
            if expected.map_or(false, |len| request.len() >= len) { break; }
        }
        if request.len() > 2 * 1024 * 1024 {
            let _ = write_http(&mut stream, "413 Payload Too Large", "{\"error\":\"request too large\"}");
            continue;
        }
        let header_end = match request.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(p) => p,
            None => { let _ = write_http(&mut stream, "400 Bad Request", "{\"error\":\"invalid HTTP request\"}"); continue; }
        };
        let headers = String::from_utf8_lossy(&request[..header_end]);
        if !local_request_headers_allowed(&headers) {
            let _ = write_http(&mut stream, "403 Forbidden", "{\"error\":\"request Host/Origin is not local\"}");
            continue;
        }
        let request_line = headers.lines().next().unwrap_or("");
        let mut request_parts = request_line.split_whitespace();
        let method = request_parts.next().unwrap_or("");
        let path = request_parts.next().unwrap_or("");
        let body_start = header_end + 4;
        let body = String::from_utf8_lossy(request.get(body_start..).unwrap_or(&[]));
        let shutdown = method == "POST" && path == "/admin/shutdown";
        let (status, response) = if method == "OPTIONS" {
            ("200 OK", "{}".to_string())
        } else if method == "GET" && path == "/health" {
            ("200 OK", "{\"status\":\"ok\",\"model\":\"Vertyshka_AI-1.0.1\"}".to_string())
        } else if method == "GET" && path == "/v1/models" {
            ("200 OK", "{\"object\":\"list\",\"data\":[{\"id\":\"Vertyshka_AI-1.0.1\",\"object\":\"model\",\"owned_by\":\"local\"}]}".to_string())
        } else if method == "POST" && path == "/v1/chat/completions" {
            if model.t == 0 {
                ("503 Service Unavailable", "{\"error\":\"model checkpoint has no training steps; run raw pretraining before chat SFT\"}".to_string())
            } else {
                match api_chat(model, &body) { Ok(v) => ("200 OK", v), Err(e) => ("400 Bad Request", format!("{{\"error\":\"{}\"}}", json_escape(&e))) }
            }
        } else if shutdown {
            ("200 OK", "{\"status\":\"shutting_down\"}".to_string())
        } else {
            ("404 Not Found", "{\"error\":\"route not found\"}".to_string())
        };
        let _ = write_http(&mut stream, status, &response);
        if shutdown { println!("API server stopped by local shutdown request."); break; }
    }
}

// === MAIN ===
/// Не затирает чужие веса: brain.old, brain.old1, ...
fn backup_sft_base() -> io::Result<String> {
    let base = BRAIN.strip_suffix(".bin").unwrap_or(BRAIN);
    for i in 0..100 {
        let path = format!("{}.pre_sft_{}.bin", base, i);
        if std::path::Path::new(&path).exists() { continue; }
        fs::copy(BRAIN, &path)?;
        return Ok(path);
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "100 SFT backup slots are already occupied"))
}

fn latest_sft_backup() -> Option<String> {
    let base = BRAIN.strip_suffix(".bin").unwrap_or(BRAIN);
    for i in (0..100).rev() {
        let path = format!("{}.pre_sft_{}.bin", base, i);
        if std::path::Path::new(&path).is_file() { return Some(path); }
    }
    None
}

fn backup_brain() -> bool {
    for i in 0..100 {
        let name = if i == 0 { "brain.old".to_string() } else { format!("brain.old{}", i) };
        if !std::path::Path::new(&name).exists() {
            match fs::rename(BRAIN, &name) {
                Ok(()) => {
                    println!("{} от другой модели, сохранён как {}", BRAIN, name);
                    return true;
                }
                Err(e) => {
                    eprintln!("не могу сохранить резервную копию {}: {}", BRAIN, e);
                    return false;
                }
            }
        }
    }
    eprintln!("не удалось создать резервную копию: заняты все 100 backup-слотов");
    false
}

fn checkpoint_source_filename_is_safe(name: &str) -> bool {
    !name.is_empty()
        && name.starts_with("brain")
        && name != "." && name != ".."
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

fn checkpoint_source_name(name: &str) -> Result<String, String> {
    if !checkpoint_source_filename_is_safe(name) {
        return Err("укажи имя checkpoint-файла brain* без пути".to_string());
    }
    let path = std::path::Path::new(name);
    let meta = fs::symlink_metadata(path).map_err(|e| format!("checkpoint не найден: {}", e))?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err("checkpoint должен быть обычным файлом, не ссылкой или каталогом".to_string());
    }
    let root = fs::canonicalize(std::env::current_dir().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let canonical = fs::canonicalize(path).map_err(|e| e.to_string())?;
    if canonical.parent() != Some(root.as_path()) {
        return Err("checkpoint должен находиться непосредственно в папке приложения".to_string());
    }
    if !workspace_file_has_single_link(&canonical) {
        return Err("checkpoint с несколькими hard links отклонён".to_string());
    }
    Ok(name.to_string())
}

fn gui_event(name: &str) {
    if std::env::var_os("VERTYSHKA_GUI").is_some() {
        println!("__VERTYSHKA_EVENT__:{}", name);
    }
}

fn print_chat_response(answer: &str) {
    if std::env::var_os("VERTYSHKA_GUI").is_some() {
        println!("__VERTYSHKA_CHAT_BEGIN__");
        println!("{}", answer);
        println!("__VERTYSHKA_CHAT_END__");
    } else {
        println!("{}", answer);
    }
}

fn print_help() {
    println!("Команды:");
    println!("  обучи [шагов]             — raw next-token обучение (по умолчанию 50000)");
    println!("  sft [jsonl] [шагов]       — диалоговое SFT, loss только на assistant (по умолчанию sft.jsonl, 1000 шагов)");
    println!("  /откат-sft                — восстановить последний checkpoint до SFT");
    println!("  восстанови <brain*.bin>   — проверить и восстановить checkpoint с резервной копией текущего");
    println!("  api [порт]                — локальный OpenAI API на 127.0.0.1 (по умолчанию 8000; остановка POST /admin/shutdown)");
    println!("  обучи <файл> [шагов]      — обучение на указанном файле Rust");
    println!("  /переучи [шагов]          — продолжить обучение (по умолчанию 200)");
    println!("  чат <текст>               — диалоговый ответ с role-template для SFT-модели");
    println!("  сгенерируй <текст>        — raw completion без chat-template");
    println!("  запомни <текст>           — добавить пример в memory.txt");
    println!("  не так <ответ>            — добавить исправление последнего запроса");
    println!("  тест | тест русский       — выполнить тесты");
    println!("  /статистика               — показать число шагов и loss");
    println!("  /сохранить                — сохранить веса");
    println!("  экспорт [путь.gguf]       — GGUF export: POCKET/Qwen3 или точная custom FULL 50M/100M архитектура");
    println!("  стоп                      — остановить текущее обучение и сохранить веса");
    println!("  выход                     — остановить обучение, сохранить и закрыть программу");
    println!("Обычный текст в окне приложения автоматически отправляется на генерацию.");
}


fn cuda_check_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!("{}: размер {} != {}", label, actual.len(), expected.len()));
    }
    let mut max_diff = 0.0f32;
    let mut max_index = 0usize;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(format!("{}: NaN/Inf в элементе {}", label, i));
        }
        let diff = (a - b).abs();
        if diff > max_diff { max_diff = diff; max_index = i; }
    }
    if max_diff > tol {
        return Err(format!("{}: max |Δ| {:.3e} > {:.3e} (индекс {})", label, max_diff, tol, max_index));
    }
    Ok(())
}

/// Runtime parity test for every custom CUDA training kernel.
/// It runs before model allocation/checkpoint loading and never changes model weights.
fn cuda_kernel_self_test() -> Result<(), String> {
    if !gpu::kernels_available() {
        return Err("native CUDA kernel library не загружена".to_string());
    }
    gpu::optimizer_ops_self_test()?;

    // Global causal softmax and its derivative.
    let (rows, seq, scale) = (11usize, 23usize, 0.17f32);
    let scores: Vec<f32> = (0..rows * seq)
        .map(|i| ((i * 17 % 101) as f32 * 0.031).sin() * 3.0)
        .collect();
    let mut probabilities = scores.clone();
    if !gpu::causal_softmax(&mut probabilities, rows, seq, scale) {
        return Err("CUDA causal softmax не запустился".to_string());
    }
    // The full causal row is defined: valid prefix is softmax, future slots are zero.
    let mut ref_prob = zeros(rows * seq);
    for row in 0..rows {
        let valid = row % seq + 1;
        let base = row * seq;
        for j in 0..valid { ref_prob[base+j] = scores[base+j] * scale; }
        softmax(&mut ref_prob[base..base+valid]);
    }
    cuda_check_close("causal softmax (including zeroed future slots)", &probabilities, &ref_prob, 3e-5)?;

    let dscore: Vec<f32> = (0..rows * seq)
        .map(|i| ((i * 29 % 89) as f32 * 0.017).cos())
        .collect();
    let mut ds = zeros(rows * seq);
    if !gpu::attention_softmax_backward(&probabilities, &dscore, &mut ds, rows, seq, scale) {
        return Err("CUDA attention softmax backward не запустился".to_string());
    }
    let mut ref_ds = zeros(rows * seq);
    for row in 0..rows {
        let valid = row % seq + 1;
        let base = row * seq;
        let mut mean = 0.0f32;
        for j in 0..valid { mean += probabilities[base+j] * dscore[base+j]; }
        for j in 0..valid {
            ref_ds[base+j] = probabilities[base+j] * (dscore[base+j] - mean) * scale;
        }
    }
    cuda_check_close("attention softmax backward", &ds, &ref_ds, 4e-5)?;
    if !t_attention() {
        return Err("integrated global GQA attention forward/backward differs from CPU reference".to_string());
    }

    // RMSNorm forward and backward.
    let (norm_rows, dim) = (9usize, HD);
    let gamma: Vec<f32> = (0..dim).map(|i| 0.8 + (i as f32 * 0.013).sin() * 0.1).collect();
    let x: Vec<f32> = (0..norm_rows * dim)
        .map(|i| (i as f32 * 0.021).sin() * 1.4)
        .collect();
    let mut hat = zeros(x.len());
    let mut rstd = zeros(norm_rows);
    let mut y = zeros(x.len());
    if !gpu::rmsnorm(&gamma, &x, &mut hat, &mut rstd, &mut y) {
        return Err("CUDA RMSNorm forward не запустился".to_string());
    }
    let mut ref_hat = zeros(x.len());
    let mut ref_rstd = zeros(norm_rows);
    let mut ref_y = zeros(x.len());
    for row in 0..norm_rows {
        let xr = &x[row*dim..(row+1)*dim];
        ref_rstd[row] = 1.0 / (dot(xr, xr) / dim as f32 + NORM_EPS).sqrt();
        for d in 0..dim {
            let idx = row*dim+d;
            ref_hat[idx] = xr[d] * ref_rstd[row];
            ref_y[idx] = ref_hat[idx] * gamma[d];
        }
    }
    cuda_check_close("RMSNorm hat", &hat, &ref_hat, 4e-5)?;
    cuda_check_close("RMSNorm rstd", &rstd, &ref_rstd, 4e-5)?;
    cuda_check_close("RMSNorm output", &y, &ref_y, 4e-5)?;

    let dy: Vec<f32> = (0..x.len()).map(|i| (i as f32 * 0.037).cos() * 0.2).collect();
    let mut grad = vec![0.03f32; dim];
    let mut ref_grad = grad.clone();
    let mut dx = vec![0.07f32; x.len()];
    let mut ref_dx = dx.clone();
    for row in 0..norm_rows {
        let base = row*dim;
        let mut dh = vec![0.0f32; dim];
        for d in 0..dim {
            ref_grad[d] += dy[base+d] * ref_hat[base+d];
            dh[d] = dy[base+d] * gamma[d];
        }
        let mean = dh.iter().zip(&ref_hat[base..base+dim]).map(|(a,b)| a*b).sum::<f32>() / dim as f32;
        for d in 0..dim {
            ref_dx[base+d] += ref_rstd[row] * (dh[d] - ref_hat[base+d] * mean);
        }
    }
    if !gpu::rmsnorm_back(&gamma, &mut grad, &hat, &rstd, &dy, &mut dx) {
        return Err("CUDA RMSNorm backward не запустился".to_string());
    }
    cuda_check_close("RMSNorm dGamma", &grad, &ref_grad, 5e-5)?;
    cuda_check_close("RMSNorm dX", &dx, &ref_dx, 5e-5)?;

    // Fused linear backward must use the persistent VRAM weight cache for both dW and dX.
    let (inp, out_dim, batch) = (96usize, 256usize, 128usize);
    let weight_len = inp * out_dim;
    let mut model_weights = zeros(TOTAL);
    for i in 0..weight_len {
        model_weights[i] = ((i * 19 % 101) as f32 * 0.0007) - 0.035;
    }
    if !gpu::sync_weights(&model_weights) {
        return Err("не удалось загрузить тестовые веса в VRAM".to_string());
    }
    let test_w = &model_weights[..weight_len];
    let x_lin: Vec<f32> = (0..batch*inp).map(|i| ((i*7%83) as f32*0.013).sin()).collect();
    let dy_lin: Vec<f32> = (0..batch*out_dim).map(|i| ((i*11%97) as f32*0.009).cos()).collect();
    let mut gw_lin = zeros(weight_len);
    let mut dx_lin = zeros(batch*inp);
    let mut ref_gw_lin = zeros(weight_len);
    let mut ref_dx_lin = zeros(batch*inp);
    for row in 0..batch {
        for j in 0..out_dim {
            let g = dy_lin[row*out_dim+j];
            for d in 0..inp {
                ref_gw_lin[j*inp+d] += g * x_lin[row*inp+d];
                ref_dx_lin[row*inp+d] += g * test_w[j*inp+d];
            }
        }
    }
    if !gpu::linear_back(test_w, &mut gw_lin, &x_lin, &dy_lin, &mut dx_lin, inp, out_dim) {
        return Err("CUDA fused linear backward не запустился через VRAM cache".to_string());
    }
    cuda_check_close("fused linear dW", &gw_lin, &ref_gw_lin, 2e-3)?;
    cuda_check_close("fused linear dX", &dx_lin, &ref_dx_lin, 2e-3)?;

    // Fused FFN forward keeps RMSNorm -> gate/up -> SwiGLU -> down in VRAM.
    // Compare every cache needed by backward and the final output to a CPU reference.
    let ffn_rows = 4usize;
    let ffn_layout = layout(0);
    for d in 0..D {
        model_weights[ffn_layout.norm2 + d] = 0.85 + d as f32 * 0.0002;
    }
    for i in 0..(2 * F * D) {
        model_weights[ffn_layout.gate + i] = ((i * 13 % 97) as f32 - 48.0) * 0.000018;
    }
    for i in 0..(D * F) {
        model_weights[ffn_layout.down + i] = ((i * 17 % 89) as f32 - 44.0) * 0.000014;
    }
    gpu::invalidate_weights();
    if !gpu::sync_weights(&model_weights) {
        return Err("не удалось обновить синтетические FFN веса в VRAM".to_string());
    }
    let ffn_x: Vec<f32> = (0..ffn_rows * D)
        .map(|i| ((i * 7 % 113) as f32 * 0.017).sin() * 0.7)
        .collect();
    let mut ffn_hat = zeros(ffn_rows * D);
    let mut ffn_rstd = zeros(ffn_rows);
    let mut ffn_norm = zeros(ffn_rows * D);
    let mut ffn_gate = zeros(ffn_rows * F);
    let mut ffn_up = zeros(ffn_rows * F);
    let mut ffn_act = zeros(ffn_rows * F);
    let mut ffn_output = zeros(ffn_rows * D);
    if !gpu::ffn_forward(
        &model_weights[ffn_layout.norm2..ffn_layout.norm2 + D],
        &ffn_x,
        &model_weights[ffn_layout.gate..ffn_layout.gate + 2 * F * D],
        &model_weights[ffn_layout.down..ffn_layout.down + D * F],
        &mut ffn_hat, &mut ffn_rstd, &mut ffn_norm,
        &mut ffn_gate, &mut ffn_up, &mut ffn_act, &mut ffn_output,
        ffn_rows, CLAMP) {
        return Err("fused FFN device pipeline не запустился".to_string());
    }

    let ffn_gamma = &model_weights[ffn_layout.norm2..ffn_layout.norm2 + D];
    let ffn_gate_w = &model_weights[ffn_layout.gate..ffn_layout.gate + 2 * F * D];
    let ffn_down_w = &model_weights[ffn_layout.down..ffn_layout.down + D * F];
    let mut ref_hat = zeros(ffn_rows * D);
    let mut ref_rstd = zeros(ffn_rows);
    let mut ref_norm = zeros(ffn_rows * D);
    let mut ref_gate = zeros(ffn_rows * F);
    let mut ref_up = zeros(ffn_rows * F);
    let mut ref_act = zeros(ffn_rows * F);
    let mut ref_output = zeros(ffn_rows * D);
    for row in 0..ffn_rows {
        let base = row * D;
        let xr = &ffn_x[base..base + D];
        let inv = 1.0 / (dot(xr, xr) / D as f32 + NORM_EPS).sqrt();
        ref_rstd[row] = inv;
        for d in 0..D {
            ref_hat[base + d] = xr[d] * inv;
            ref_norm[base + d] = ref_hat[base + d] * ffn_gamma[d];
        }
        let norm_row = &ref_norm[base..base + D];
        let gate_base = row * F;
        for j in 0..F {
            ref_gate[gate_base + j] = dot(
                &ffn_gate_w[j * D..(j + 1) * D], norm_row);
            ref_up[gate_base + j] = dot(
                &ffn_gate_w[(F + j) * D..(F + j + 1) * D], norm_row);
            let g = ref_gate[gate_base + j].clamp(-CLAMP, CLAMP);
            ref_act[gate_base + j] = g * sigmoid(g) * ref_up[gate_base + j].clamp(-CLAMP, CLAMP);
        }
        for d in 0..D {
            ref_output[base + d] = dot(
                &ffn_down_w[d * F..(d + 1) * F],
                &ref_act[gate_base..gate_base + F]);
        }
    }
    cuda_check_close("fused FFN RMSNorm hat", &ffn_hat, &ref_hat, 2e-4)?;
    cuda_check_close("fused FFN RMSNorm rstd", &ffn_rstd, &ref_rstd, 2e-5)?;
    cuda_check_close("fused FFN normalized input", &ffn_norm, &ref_norm, 2e-4)?;
    cuda_check_close("fused FFN gate", &ffn_gate, &ref_gate, 2e-3)?;
    cuda_check_close("fused FFN up", &ffn_up, &ref_up, 2e-3)?;
    cuda_check_close("fused FFN SwiGLU activation", &ffn_act, &ref_act, 2e-3)?;
    cuda_check_close("fused FFN down projection", &ffn_output, &ref_output, 3e-3)?;

    // RoPE, including the interleaved cosine/sine table ABI.
    let (rope_tokens, rope_heads) = (7usize, 3usize);
    let rope_tab = rope_table(rope_tokens);
    let mut rope_x: Vec<f32> = (0..rope_tokens * rope_heads * HD)
        .map(|i| (i as f32 * 0.019).sin())
        .collect();
    let mut ref_rope = rope_x.clone();
    for token in 0..rope_tokens {
        let tb = &rope_tab[token*HD/2..(token+1)*HD/2];
        for head in 0..rope_heads {
            let base = (token*rope_heads+head)*HD;
            rope(&mut ref_rope[base..base+HD], tb, 1.0);
        }
    }
    if !gpu::rope(&mut rope_x, &rope_tab, rope_heads, HD, 1.0) {
        return Err("CUDA RoPE не запустился".to_string());
    }
    cuda_check_close("RoPE", &rope_x, &ref_rope, 2e-6)?;

    // Masked cross entropy (including ignored rows and fractional mask weight).
    let ce_rows = 4usize;
    let logits: Vec<f32> = (0..ce_rows * VOCAB)
        .map(|i| ((i * 13 % 97) as f32 * 0.009) - 0.4)
        .collect();
    let targets = [17usize, 23usize, 311usize, 7001usize];
    let masks = [1.0f32, 0.0, 1.0, 0.5];
    let weight = 0.7f32;
    let mut ce_grad = zeros(ce_rows * VOCAB);
    let Some(ce_loss) = gpu::cross_entropy_masked(&logits, &targets, &mut ce_grad, &masks, weight) else {
        return Err("CUDA masked cross entropy не запустился".to_string());
    };
    let active: f32 = masks.iter().sum();
    let mut ref_ce_grad = zeros(ce_rows * VOCAB);
    let mut ref_ce_loss = 0.0f32;
    for row in 0..ce_rows {
        let m = masks[row];
        if m == 0.0 { continue; }
        let base = row * VOCAB;
        let lg = &logits[base..base+VOCAB];
        let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lg.iter().map(|v| (v-mx).exp()).sum();
        ref_ce_loss += m * (sum.ln() - (lg[targets[row]] - mx));
        let scale_row = weight * m / (sum * active);
        for j in 0..VOCAB {
            ref_ce_grad[base+j] = scale_row * (lg[j]-mx).exp()
                - if j == targets[row] { weight*m/active } else { 0.0 };
        }
    }
    ref_ce_loss /= active;
    if (ce_loss - ref_ce_loss).abs() > 2e-4 {
        return Err(format!("masked cross entropy loss: CUDA {:.6} CPU {:.6}", ce_loss, ref_ce_loss));
    }
    cuda_check_close("masked cross entropy dLogits", &ce_grad, &ref_ce_grad, 2e-6)?;

    // SwiGLU forward and backward, including clamp boundaries.
    let n = 1031usize;
    let gate: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 12.0).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.071).cos()) * 12.0).collect();
    let dact: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.11).sin()) * 0.3).collect();
    let mut act = zeros(n);
    let mut ref_act = zeros(n);
    if !gpu::swiglu_forward(&gate, &up, &mut act, CLAMP) {
        return Err("CUDA SwiGLU forward не запустился".to_string());
    }
    for i in 0..n {
        let g = gate[i].clamp(-CLAMP, CLAMP);
        ref_act[i] = g * sigmoid(g) * up[i].clamp(-CLAMP, CLAMP);
    }
    cuda_check_close("SwiGLU forward", &act, &ref_act, 1e-4)?;
    let mut dgate = zeros(n);
    let mut dup = zeros(n);
    let mut ref_dgate = zeros(n);
    let mut ref_dup = zeros(n);
    if !gpu::swiglu_backward(&dact, &gate, &up, &mut dgate, &mut dup, CLAMP) {
        return Err("CUDA SwiGLU backward не запустился".to_string());
    }
    for i in 0..n {
        let raw = gate[i];
        let g = raw.clamp(-CLAMP, CLAMP);
        let u = up[i].clamp(-CLAMP, CLAMP);
        let sig = sigmoid(g);
        ref_dup[i] = if up[i].abs() < CLAMP { dact[i] * g * sig } else { 0.0 };
        ref_dgate[i] = if raw.abs() < CLAMP { dact[i] * u * sig * (1.0 + g*(1.0-sig)) } else { 0.0 };
    }
    cuda_check_close("SwiGLU dGate", &dgate, &ref_dgate, 1e-4)?;
    cuda_check_close("SwiGLU dUp", &dup, &ref_dup, 1e-4)?;

    // Global GQA attention must keep QK -> causal softmax -> PV and backward
    // dV/dScore/softmax/dQ/dK on the GPU. Compare both directions with CPU reference.
    let ga_t = 64usize;
    let ga_rows = (N_HEAD / N_KV) * ga_t;
    let ga_scale = 1.0 / (HD as f32).sqrt();
    let ga_q: Vec<f32> = (0..ga_rows * HD)
        .map(|i| ((i * 13 % 97) as f32 * 0.011).sin() * 0.8).collect();
    let ga_k: Vec<f32> = (0..ga_t * HD)
        .map(|i| ((i * 7 % 89) as f32 * 0.013).cos() * 0.7).collect();
    let ga_v: Vec<f32> = (0..ga_t * HD)
        .map(|i| ((i * 11 % 83) as f32 * 0.009).sin() * 0.6).collect();
    let mut ga_prob = zeros(ga_rows * ga_t);
    let mut ga_out = zeros(ga_rows * HD);
    if !gpu::global_attention_forward(&ga_q, &ga_k, &ga_v,
        &mut ga_prob, &mut ga_out, ga_rows, ga_t, ga_scale) {
        return Err("CUDA global attention forward VRAM pipeline не запустился".to_string());
    }
    let mut ga_ref_prob = zeros(ga_rows * ga_t);
    let mut ga_ref_out = zeros(ga_rows * HD);
    for row in 0..ga_rows {
        let valid = row % ga_t + 1;
        let score_base = row * ga_t;
        for j in 0..valid {
            ga_ref_prob[score_base + j] = dot(
                &ga_q[row * HD..(row + 1) * HD],
                &ga_k[j * HD..(j + 1) * HD],
            ) * ga_scale;
        }
        softmax(&mut ga_ref_prob[score_base..score_base + valid]);
        for j in 0..valid {
            axpy(ga_ref_prob[score_base + j],
                &ga_v[j * HD..(j + 1) * HD],
                &mut ga_ref_out[row * HD..(row + 1) * HD]);
        }
    }
    cuda_check_close("global attention probabilities", &ga_prob, &ga_ref_prob, 3e-4)?;
    cuda_check_close("global attention output", &ga_out, &ga_ref_out, 5e-4)?;

    let ga_dout: Vec<f32> = (0..ga_rows * HD)
        .map(|i| ((i * 5 % 71) as f32 * 0.019).cos() * 0.4).collect();
    let mut ga_dq = zeros(ga_rows * HD);
    let mut ga_dk = zeros(ga_t * HD);
    let mut ga_dv = zeros(ga_t * HD);
    if !gpu::global_attention_backward(&ga_q, &ga_k, &ga_v, &ga_prob,
        &ga_dout, &mut ga_dq, &mut ga_dk, &mut ga_dv, ga_rows, ga_t, ga_scale) {
        return Err("CUDA global attention backward VRAM pipeline не запустился".to_string());
    }
    let mut ga_ref_dq = zeros(ga_rows * HD);
    let mut ga_ref_dk = zeros(ga_t * HD);
    let mut ga_ref_dv = zeros(ga_t * HD);
    for row in 0..ga_rows {
        let valid = row % ga_t + 1;
        let q_row = &ga_q[row * HD..(row + 1) * HD];
        let dout_row = &ga_dout[row * HD..(row + 1) * HD];
        let mut ga_dscore = vec![0.0f32; valid];
        let mut ga_mean = 0.0f32;
        for j in 0..valid {
            ga_dscore[j] = dot(dout_row, &ga_v[j * HD..(j + 1) * HD]);
            ga_mean += ga_ref_prob[row * ga_t + j] * ga_dscore[j];
        }
        for j in 0..valid {
            let prob = ga_ref_prob[row * ga_t + j];
            let ds = prob * (ga_dscore[j] - ga_mean) * ga_scale;
            let kv_base = j * HD;
            axpy(prob, dout_row, &mut ga_ref_dv[kv_base..kv_base + HD]);
            axpy(ds, &ga_k[kv_base..kv_base + HD],
                &mut ga_ref_dq[row * HD..(row + 1) * HD]);
            axpy(ds, q_row, &mut ga_ref_dk[kv_base..kv_base + HD]);
        }
    }
    cuda_check_close("global attention dQ", &ga_dq, &ga_ref_dq, 2e-3)?;
    cuda_check_close("global attention dK", &ga_dk, &ga_ref_dk, 2e-3)?;
    cuda_check_close("global attention dV", &ga_dv, &ga_ref_dv, 2e-3)?;

    // Local GQA attention forward/backward, which is the main previously CPU-only path.
    let (t, layer) = (40usize, 0usize);
    let scale = 1.0 / (HD as f32).sqrt();
    let q: Vec<f32> = (0..t * D).map(|i| ((i * 13 % 97) as f32 * 0.01).sin()).collect();
    let k: Vec<f32> = (0..t * KV).map(|i| ((i * 7 % 89) as f32 * 0.013).cos()).collect();
    let v: Vec<f32> = (0..t * KV).map(|i| ((i * 11 % 83) as f32 * 0.009).sin()).collect();
    let mut att = zeros(N_HEAD * BLOCK * WINDOW);
    let mut ao = zeros(t * D);
    if !gpu::local_attention_forward(&q, &k, &v, &mut att, &mut ao, t, scale) {
        return Err("CUDA local attention forward не запустился".to_string());
    }
    let mut ref_att = zeros(N_HEAD * BLOCK * WINDOW);
    let mut ref_ao = zeros(t * D);
    for h in 0..N_HEAD {
        let kv = h / (N_HEAD / N_KV);
        for i in 0..t {
            let lo = first_seen(layer, i);
            let row = (h * BLOCK + i) * WINDOW;
            for j in lo..=i {
                ref_att[row + (j-lo)] = dot(
                    &q[i*D+h*HD..i*D+(h+1)*HD],
                    &k[j*KV+kv*HD..j*KV+(kv+1)*HD],
                ) * scale;
            }
            let valid = i-lo+1;
            softmax(&mut ref_att[row..row+valid]);
            for j in lo..=i {
                axpy(ref_att[row+(j-lo)], &v[j*KV+kv*HD..j*KV+(kv+1)*HD],
                    &mut ref_ao[i*D+h*HD..i*D+(h+1)*HD]);
            }
        }
    }
    // Compare valid entries only; padding slots are intentionally unused by attention.
    for h in 0..N_HEAD {
        for i in 0..t {
            let lo = first_seen(layer, i);
            let valid = i-lo+1;
            let row = (h*BLOCK+i)*WINDOW;
            cuda_check_close("local attention probabilities", &att[row..row+valid],
                &ref_att[row..row+valid], 8e-5)?;
        }
    }
    cuda_check_close("local attention output", &ao, &ref_ao, 3e-4)?;

    let dout: Vec<f32> = (0..t*D).map(|i| ((i*5%71) as f32*0.02).cos()).collect();
    let mut dq = zeros(t*D);
    let mut dk = zeros(t*KV);
    let mut dv = zeros(t*KV);
    if !gpu::local_attention_backward(&q,&k,&v,&att,&dout,&mut dq,&mut dk,&mut dv,t,scale) {
        return Err("CUDA local attention backward не запустился".to_string());
    }
    let mut ref_dq = zeros(t*D);
    let mut ref_dk = zeros(t*KV);
    let mut ref_dv = zeros(t*KV);
    for h in 0..N_HEAD {
        let kv = h / (N_HEAD/N_KV);
        for i in 0..t {
            let dout_row = &dout[i*D+h*HD..i*D+(h+1)*HD];
            let lo = first_seen(layer,i);
            let row = (h*BLOCK+i)*WINDOW;
            let mut mean = 0.0f32;
            for j in lo..=i {
                mean += ref_att[row+(j-lo)] * dot(dout_row,&v[j*KV+kv*HD..j*KV+(kv+1)*HD]);
            }
            for j in lo..=i {
                let prob = ref_att[row+(j-lo)];
                let base = j*KV+kv*HD;
                let ds_value = prob * (dot(dout_row,&v[base..base+HD]) - mean) * scale;
                axpy(prob,dout_row,&mut ref_dv[base..base+HD]);
                axpy(ds_value,&k[base..base+HD],&mut ref_dq[i*D+h*HD..i*D+(h+1)*HD]);
                axpy(ds_value,&q[i*D+h*HD..i*D+(h+1)*HD],&mut ref_dk[base..base+HD]);
            }
        }
    }
    cuda_check_close("local attention dQ", &dq, &ref_dq, 8e-4)?;
    cuda_check_close("local attention dK", &dk, &ref_dk, 8e-4)?;
    cuda_check_close("local attention dV", &dv, &ref_dv, 8e-4)?;

    if gpu::execution_failed() {
        return Err("одна из CUDA операций отметила runtime failure".to_string());
    }
    println!("CUDA self-test: causal softmax (masked future slots), global/local GQA attention forward+backward, RMSNorm/backward, RoPE, masked loss, SwiGLU/backward — OK");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(pos) = args.iter().position(|arg| arg == "--train-steps") {
        let valid = args.get(pos + 1).and_then(|value| value.parse::<usize>().ok())
            .map_or(false, |steps| steps > 0 && steps <= MAX_STEPS);
        if !valid {
            eprintln!("COLAB_TRAIN_STEPS_FAILED: --train-steps ожидает число от 1 до {}.", MAX_STEPS);
            return;
        }
    }
    // Build/validate the tokenizer as a standalone preparation step: no model allocation or GPU needed.
    if args.iter().any(|arg| arg == "--build-tokenizer") {
        if Bpe::load().is_none() {
            for path in ["rus_corpus.txt", "rust_corpus.txt"] {
                if fs::metadata(path).map_or(0, |meta| meta.len()) < MIN_CORPUS {
                    eprintln!("TOKENIZER_BUILD_FAILED: {} отсутствует или меньше 1 MiB.", path);
                    std::process::exit(2);
                }
            }
        }
        init_tokenizer();
        let tok = bpe();
        let max_piece = tok.pieces[MERGE_BASE..].iter()
            .filter(|piece| !piece.contains(&0xff)).map(|piece| piece.len()).max().unwrap_or(0);
        let max_whitespace = tok.pieces[MERGE_BASE..].iter()
            .filter(|piece| !piece.contains(&0xff) && is_whitespace_piece(piece))
            .map(|piece| piece.len()).max().unwrap_or(0);
        println!("TOKENIZER_READY: MorphBPE v6; vocab={}; merges={}; max_piece_bytes={}; max_whitespace_bytes={}",
            VOCAB, tok.merges.len(), max_piece, max_whitespace);
        println!("TOKENIZER_FINGERPRINT: {}", tokenizer_fingerprint().unwrap_or_else(|| "unavailable".to_string()));
        return;
    }
    // A clean training run builds V6 from the two actual source corpora.
    if Bpe::load().is_none() {
        for path in ["rus_corpus.txt", "rust_corpus.txt"] {
            if fs::metadata(path).map_or(0, |meta| meta.len()) < MIN_CORPUS {
                eprintln!("Нет данных: {} отсутствует или меньше 1 MiB. Добавь корпус; MorphBPE v6 не строится по коротким встроенным фразам.", path);
                return;
            }
        }
    }
    init_tokenizer();
    if args.iter().any(|arg| arg == "--tokenizer-report") {
        if !print_tokenizer_domain_report() { std::process::exit(2); }
        return;
    }
    let mode = if POCKET { "POCKET" } else { "FULL" };
    println!("Модель {}: {} параметров ({:.3} млн)", mode, TOTAL, TOTAL as f64 / 1_000_000.0);
    println!("Конфигурация: {}; архитектура: {} слоёв × {} прохода с общими весами; D={}, F={}, Q/KV={}/{}, vocab={}, контекст={}",
        if MODEL_100M { "100M FULL" } else if POCKET { "50M POCKET" } else { "50M FULL" },
        N_LAYER, LOOP, D, F, N_HEAD, N_KV, VOCAB, CTX);
    println!("Важно: LOOP повторно использует те же веса и не умножает число параметров.");
    println!("Контекст 2048; FULL хранит локальные attention-строки компактно (32 позиции).");
    println!("Обучение: micro-batch={} × accumulation={} окон, effective={} токенов/optimizer step; LR={}, warmup={}, cosine-план={} шагов; CPU optimizer threads={}", BATCH, ACCUM_STEPS, BATCH * ACCUM_STEPS * BLOCK, training_lr(), WARMUP, PLAN_STEPS, optimizer_threads(TOTAL));
    println!("Early stopping: patience={} validation-проверок, min_delta={}; sampler weights Rust/RU/Agent/Math/EN={:?}; tiny corpora and memory use weight 1",
        EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, configured_pretraining_domain_weights());
    println!("BPE: словарь {} (спец 6 + байты 256 + merges {})", VOCAB, bpe().merges.len());
    match gpu::name() {
        Some(n) => println!("CUDA/cuBLAS GPU: {}", n),
        None if cfg!(cuda) && gpu::strict_cuda() => {
            eprintln!("ОШИБКА: CUDA strict mode включён, но NVIDIA GPU не инициализирована. Обучение остановлено; CPU fallback запрещён.");
            return;
        }
        None if cfg!(cuda) => println!("CUDA strict mode отключён через VERTYSHKA_REQUIRE_CUDA_KERNELS=0: разрешён CPU fallback."),
        None => println!("CUDA не собрана: работаю на CPU"),
    }
    if gpu::strict_cuda() && !gpu::kernels_available() {
        eprintln!("ОШИБКА: native CUDA kernels обязательны, но не загружены. Обучение не запущено; проверь nvcc и VERTYSHKA_CUDA_KERNELS.");
        return;
    }
    if args.iter().any(|a| a == "--cuda-self-test") {
        match cuda_kernel_self_test() {
            Ok(()) => return,
            Err(e) => {
                eprintln!("CUDA SELF-TEST FAILED: {}", e);
                std::process::exit(3);
            }
        }
    }
    let mut model = Model::new();
    let require_checkpoint = args.iter().any(|a| a == "--require-checkpoint");
    let checkpoint_exists = std::path::Path::new(BRAIN).is_file();
    let import_v6_at = args.iter().position(|a| a == "--import-v6-checkpoint");
    let mut migrated_v6 = false;
    if let Some(pos) = import_v6_at {
        let Some(source_path) = args.get(pos + 1).filter(|value| !value.starts_with("--")) else {
            eprintln!("ОШИБКА: после --import-v6-checkpoint укажи путь к brain_v6_full.bin.");
            return;
        };
        if !MODEL_100M || POCKET {
            eprintln!("ОШИБКА: --import-v6-checkpoint доступен только в сборке 100M FULL.");
            return;
        }
        if checkpoint_exists {
            eprintln!("ОШИБКА: {} уже существует; импорт запрещён, чтобы не перезаписать 100M checkpoint.", BRAIN);
            return;
        }
        match model.import_v6_full_checkpoint(source_path) {
            Ok((old_step, old_loss)) => {
                if let Err(e) = model.save(BRAIN) {
                    eprintln!("ОШИБКА: перенос выполнен в памяти, но новый checkpoint не удалось сохранить: {}", e);
                    return;
                }
                println!("CHECKPOINT_MIGRATION_DONE: v6 50M -> v7 100M; source_step={} source_loss={:.6}; target_step=0; Adam moments reset; saved={}",
                    old_step, old_loss, BRAIN);
                migrated_v6 = true;
            }
            Err(e) => {
                eprintln!("CHECKPOINT_MIGRATION_FAILED: {}; source checkpoint left untouched; no training started.", e);
                return;
            }
        }
    }
    if !migrated_v6 {
        if model.load(BRAIN) {
            println!("Загружен {} (шаг {})", BRAIN, model.t);
        } else if checkpoint_exists {
            if require_checkpoint {
                eprintln!("ОШИБКА: найден {}, но он несовместим/повреждён или не совпадает с токенизатором. Существующий файл оставлен нетронутым; проверь tokens_v6.txt и vocab_v6.txt.", BRAIN);
                return;
            }
            if !backup_brain() {
                eprintln!("Запуск отменён: существующий checkpoint не удалось безопасно сохранить.");
                return;
            }
            println!("Checkpoint {} несовместим или повреждён. Старая копия сохранена; создана новая модель.", BRAIN);
        } else {
            println!("Checkpoint {} не найден. Будет создана новая модель.", BRAIN);
            // Persist deterministic initial weights and zeroed Adam state before
            // expensive first-run tokenization/training. A restart can then resume
            // from global step 0 instead of reinitializing the network.
            if args.iter().any(|a| a == "--auto-train-to" || a == "--train-steps") {
                model.loss = 0.0;
                if !model.save_report() {
                    eprintln!("ОШИБКА: не удалось сохранить начальный checkpoint {}. Автообучение отменено.", BRAIN);
                    return;
                }
                println!("INITIAL_CHECKPOINT_SAVED: {} (global step 0)", BRAIN);
            }
        }
    }

    // Non-interactive assistant-only SFT entry point for Colab/automation.
    // The existing interactive "sft <jsonl> <steps>" command remains unchanged.
    if let Some(pos) = args.iter().position(|a| a == "--sft") {
        if model.t == 0 {
            eprintln!("COLAB_SFT_FAILED: базовый checkpoint не обучен; сначала выполни raw pretraining.");
            std::process::exit(2);
        }
        let path = args.get(pos + 1)
            .filter(|value| !value.starts_with("--"))
            .map(String::as_str)
            .unwrap_or("sft.jsonl");
        let steps = match args.get(pos + 2).and_then(|value| value.parse::<usize>().ok()) {
            Some(n) if n > 0 => n,
            Some(_) => {
                eprintln!("COLAB_SFT_FAILED: число шагов должно быть положительным.");
                std::process::exit(2);
            }
            None => 1000,
        };
        STOP_TRAINING.store(false, Ordering::Relaxed);
        let sft_target = model.t.saturating_add(steps as u64);
        println!(
            "COLAB_SFT_START: global {} -> target {} ({} SFT steps), dataset {}",
            model.t, sft_target, steps, path
        );
        let external_val_path = args.iter()
            .position(|value| value == "--sft-val")
            .and_then(|position| args.get(position + 1))
            .filter(|value| !value.starts_with("--"))
            .map(String::as_str);
        let mut data = match external_val_path {
            Some(_) => load_sft_data_mode(path, false, false),
            None => load_sft_data(path),
        };
        let Some(mut data) = data.take() else {
            eprintln!("COLAB_SFT_FAILED: train JSONL dataset не удалось загрузить.");
            std::process::exit(2);
        };
        if let Some(val_path) = external_val_path {
            let Some(validation) = load_sft_data_mode(val_path, true, false) else {
                eprintln!("COLAB_SFT_FAILED: external validation JSONL не удалось загрузить.");
                std::process::exit(2);
            };
            data.val = validation.val;
            data.val_masks = validation.val_masks;
            println!(
                "COLAB_SFT_EXTERNAL_VAL: {} validation sequence(s) loaded from {}; internal 20% holdout disabled.",
                data.val.len(), val_path
            );
        }
        if args.iter().any(|a| a == "--sft-resume") {
            println!("SFT_RESUME: продолжаю текущую SFT-сессию; исходная резервная копия не дублируется.");
        } else {
            let backup = match backup_sft_base() {
                Ok(path) => path,
                Err(e) => {
                    eprintln!("COLAB_SFT_FAILED: не удалось сохранить исходные веса: {}", e);
                    std::process::exit(2);
                }
            };
            println!("SFT_BASE_BACKUP: {}", backup);
        }
        let saved = model.train(&data, steps);
        if !saved || gpu::execution_failed() {
            eprintln!("COLAB_SFT_FAILED: ошибка обучения/сохранения; global step {}.", model.t);
            std::process::exit(2);
        }
        if STOP_TRAINING.load(Ordering::Relaxed) {
            println!(
                "COLAB_SFT_STOPPED: global step {} / {}",
                model.t,
                sft_target
            );
        } else {
            println!("COLAB_SFT_DONE: global step {}", model.t);
        }
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--train-to") {
        let target = match args.get(pos + 1).and_then(|v| v.parse::<usize>().ok()) {
            Some(v) if v > 0 => v,
            _ => { eprintln!("ОШИБКА: после --train-to укажи положительное число шагов."); return; }
        };
        if model.t >= target as u64 {
            println!("Целевой шаг уже достигнут: global step {} / {}.", model.t, target);
            return;
        }
        let steps = target - model.t as usize;
        println!("COLAB_AUTOTRAIN_START: global {} -> target {} ({} новых шагов)", model.t, target, steps);
        let data = match load_data(None) {
            Some(data) => data,
            None => { eprintln!("ОШИБКА: не удалось загрузить оба учебных корпуса."); return; }
        };
        let saved = model.train(&data, steps);
        if !saved || gpu::execution_failed() {
            eprintln!("COLAB_AUTOTRAIN_FAILED: ошибка обучения или сохранения; текущий global step {}. Проверь журнал checkpoint.", model.t);
            std::process::exit(2);
        }
        if STOP_TRAINING.load(Ordering::Relaxed) {
            println!("COLAB_AUTOTRAIN_STOPPED: global step {} / {}", model.t, target);
        } else {
            println!("COLAB_AUTOTRAIN_DONE: global step {} / {}", model.t, target);
        }
        return;
    }

    // Colab entry point: train exactly N additional global steps, then return.
    if let Some(pos) = args.iter().position(|a| a == "--train-steps") {
        let steps = args.get(pos + 1).and_then(|value| value.parse::<usize>().ok()).unwrap_or(0);
        let Some(target) = model.t.checked_add(steps as u64) else {
            eprintln!("COLAB_TRAIN_STEPS_FAILED: переполнение global step.");
            std::process::exit(2);
        };
        println!("COLAB_TRAIN_STEPS_START: global {} -> target {} ({} новых шагов)", model.t, target, steps);
        STOP_TRAINING.store(false, Ordering::Relaxed);
        match load_data(None) {
            Some(data) => {
                let saved = model.train(&data, steps);
                if !saved || gpu::execution_failed() {
                    eprintln!("COLAB_TRAIN_STEPS_FAILED: обучение или checkpoint завершились ошибкой; global step {}.", model.t);
                    std::process::exit(2);
                }
                if STOP_TRAINING.load(Ordering::Relaxed) {
                    println!("COLAB_TRAIN_STEPS_STOPPED: global step {} / {}", model.t, target);
                } else {
                    println!("COLAB_TRAIN_STEPS_DONE: global step {} / {}", model.t, target);
                }
            }
            None => {
                eprintln!("COLAB_TRAIN_STEPS_FAILED: не удалось загрузить учебные корпуса.");
                std::process::exit(2);
            }
        }
        return;
    }

    print_help();

    // Ввод вынесен в отдельный поток: команда «стоп»/«выход» может прервать обучение.
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut input = String::new();
        loop {
            input.clear();
            match stdin.read_line(&mut input) {
                Ok(0) => break,
                Ok(_) => {
                    let command = input.trim().to_string();
                    let lower = command.to_lowercase();
                    if lower == "стоп" || lower == "stop" || lower == "выход" || lower == "exit" || lower == "/exit" || lower == "/quit" {
                        STOP_TRAINING.store(true, Ordering::Relaxed);
                    }
                    if lower == "выход" || lower == "exit" || lower == "/exit" || lower == "/quit" {
                        STOP_API.store(true, Ordering::Relaxed);
                    }
                    if tx.send(command).is_err() { break; }
                }
                Err(_) => break,
            }
        }
    });

    let mut last_prompt = String::new();
    let mut changed = false;

    // A packaged Windows install resumes pretraining automatically until the
    // configured global step. Existing checkpoints are loaded above, so this
    // never resets trained weights and becomes a no-op after reaching target.
    if let Some(pos) = args.iter().position(|a| a == "--auto-train-to") {
        let target = args.get(pos + 1).and_then(|value| value.parse::<usize>().ok());
        match target {
            Some(target) if target > 0 && target <= MAX_STEPS => {
                if model.t < target as u64 {
                    let steps = target - model.t as usize;
                    println!(
                        "AUTO_TRAIN_START: global {} -> target {} ({} новых шагов)",
                        model.t, target, steps
                    );
                    STOP_TRAINING.store(false, Ordering::Relaxed);
                    gui_event("TRAIN_BEGIN");
                    if let Some(data) = load_data(None) {
                        let saved = model.train(&data, steps);
                        if saved && !gpu::execution_failed() {
                            changed = true;
                            println!("AUTO_TRAIN_DONE: global step {} / {}", model.t, target);
                        } else {
                            eprintln!("AUTO_TRAIN_FAILED: обучение или сохранение завершилось ошибкой; global step {}.", model.t);
                        }
                    } else {
                        eprintln!("AUTO_TRAIN_FAILED: не удалось загрузить оба учебных корпуса; обучение не запущено.");
                    }
                    gui_event("TRAIN_END");
                } else {
                    println!("AUTO_TRAIN_SKIPPED: global step {} уже достиг цели {}.", model.t, target);
                }
            }
            _ => eprintln!("AUTO_TRAIN_FAILED: --auto-train-to ожидает число от 1 до {}.", MAX_STEPS),
        }
    }

    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        let text = match rx.recv() {
            Ok(s) => s,
            Err(_) => break,
        };
        let text = text.trim();
        let (cmd, arg) = text.split_once(' ').unwrap_or((text, ""));
        let arg = arg.trim();
        let cmd_lower = cmd.to_lowercase();
        match cmd_lower.as_str() {
            "восстанови" | "restore" => {
                if arg.is_empty() {
                    println!("Использование: восстанови brain_v7_100m.pre_sft_0.bin");
                    continue;
                }
                let source = match checkpoint_source_name(arg) {
                    Ok(name) => name,
                    Err(e) => { println!("Восстановление отклонено: {}", e); continue; }
                };
                if source == BRAIN {
                    println!("Этот файл уже является активным checkpoint.");
                    continue;
                }
                if !model.load(&source) {
                    println!("Checkpoint {} несовместим, повреждён или имеет другой tokenizer fingerprint. Активные веса на диске не изменены.", source);
                    continue;
                }
                match model.save_restored(BRAIN) {
                    Ok(()) => {
                        changed = false;
                        println!("CHECKPOINT_RESTORED: {} -> {}; прежний активный файл сохранён как .restore_backup_N.", source, BRAIN);
                        gui_event("CHECKPOINT_RESTORED");
                    }
                    Err(e) => {
                        let rolled_back = model.load(BRAIN);
                        println!("Не удалось записать восстановленный checkpoint: {}. Веса в памяти {}.", e,
                            if rolled_back { "возвращены к активному файлу" } else { "не удалось вернуть; не закрывай приложение и проверь checkpoint" });
                    }
                }
            }
            "/откат-sft" | "откат-sft" => {
                match latest_sft_backup() {
                    Some(path) => {
                        if model.load(&path) {
                            match model.save_restored(BRAIN) {
                                Ok(()) => {
                                    changed = false;
                                    println!("SFT отменён. Веса восстановлены из {} и сохранены в {}", path, BRAIN);
                                }
                                Err(e) => println!("SFT backup загружен в память, но активный checkpoint не заменён: {}", e),
                            }
                        } else {
                            println!("Не удалось загрузить SFT backup {}", path);
                        }
                    }
                    None => println!("SFT backup не найден."),
                }
            }
            "api" | "/api" => {
                STOP_API.store(false, Ordering::Relaxed);
                let port = if arg.is_empty() { 8000 } else { arg.parse::<u16>().unwrap_or(8000) };
                api_server(&mut model, port);
            }
            "sft" | "/sft" => {
                if model.t == 0 {
                    println!("SFT отменено: сначала обучи базовую модель командой «обучи 1000» и сохрани checkpoint.");
                    gui_event("TRAIN_END");
                    continue;
                }
                STOP_TRAINING.store(false, Ordering::Relaxed);
                gui_event("TRAIN_BEGIN");
                let mut parts = arg.split_whitespace();
                let first = parts.next();
                let (file, steps) = match first.and_then(|x| x.parse::<usize>().ok()) {
                    Some(n) => ("sft.jsonl", Some(n)),
                    None => (first.unwrap_or("sft.jsonl"), parts.next().and_then(|x| x.parse::<usize>().ok())),
                };
                if let Some(data) = load_sft_data(file) {
                    let backup = match backup_sft_base() {
                        Ok(path) => path,
                        Err(e) => {
                            println!("SFT отменено: не удалось сохранить исходный checkpoint {}: {}", BRAIN, e);
                            gui_event("TRAIN_END");
                            continue;
                        }
                    };
                    let count = steps.unwrap_or(1000);
                    println!("Исходные веса сохранены: {}. Запускаю assistant-only SFT: файл {}, шагов {}",
                        backup, file, count);
                    model.train(&data, count);
                    changed = true;
                }
                gui_event("TRAIN_END");
            }
            "обучи" | "обучить" | "train" | "/переучи" | "переучи" => {
                // Новая сессия обучения сбрасывает флаг предыдущей остановки.
                STOP_TRAINING.store(false, Ordering::Relaxed);
                gui_event("TRAIN_BEGIN");
                let mut parts = arg.split_whitespace();
                let first = parts.next();
                let (file, steps) = match first.and_then(|x| x.parse::<usize>().ok()) {
                    Some(n) => (None, Some(n)),
                    None => (first, parts.next().and_then(|x| x.parse().ok())),
                };
                let default = if cmd_lower == "/переучи" || cmd_lower == "переучи" { 200 } else { MAX_STEPS };
                if let Some(data) = load_data(file) {
                    println!("Обучение запущено. Для остановки отправь «стоп». Другие команды будут обработаны после обучения.");
                    model.train(&data, steps.unwrap_or(default));
                    changed = true;
                }
                gui_event("TRAIN_END");
            }
            "чат" | "chat" => {
                if model.t == 0 { println!("Модель ещё не обучена. Сначала выполни «обучи 1000»."); continue; }
                if arg.is_empty() { println!("Напиши текст после команды: чат <сообщение>"); continue; }
                last_prompt = arg.to_string();
                let prompt = format!("{}### user:\n{}\n### assistant:\n", local_tools_system_prompt(), arg);
                let (answer, _tool_used) = infer_with_local_tools(&mut model, &prompt, 200, 0.6);
                print_chat_response(&answer);
            }
            "сгенерируй" | "generate" => {
                if model.t == 0 { println!("Модель ещё не обучена. Сначала выполни «обучи 1000»."); continue; }
                if arg.is_empty() {
                    println!("Напиши текст после команды: сгенерируй <текст>");
                    continue;
                }
                last_prompt = arg.to_string();
                let out = model.generate(&encode(arg), 200, 0.6, 40);
                println!("{}{}", arg, decode(&out));
            }
            "запомни" if !arg.is_empty() => remember(arg),
            "не" if arg.starts_with("так") => {
                let right = arg.trim_start_matches("так").trim();
                if right.is_empty() || last_prompt.is_empty() {
                    println!("Сначала сгенерируй ответ, затем введи: не так <правильный ответ>");
                } else {
                    remember(&format!("{}\n{}", last_prompt, right));
                }
            }
            "тест" if arg == "русский" => {
                if model.t == 0 { println!("Модель ещё не обучена. Сначала выполни «обучи 1000»."); continue; }
                for prompt in ["привет", "как дела", "что такое", "спасибо", "пока"] {
                    let mut start = encode(prompt); start.extend(encode("\n"));
                    let out = model.generate(&start, 60, 0.6, 40);
                    println!("{} -> {}", prompt, decode(&out).lines().next().unwrap_or(""));
                }
                let size = fs::metadata("rus_corpus.txt").map(|m| m.len()).unwrap_or(0);
                if size < 200_000 {
                    println!("внимание: русский корпус мал ({} байт), добавь данных", size);
                }
            }
            "тест" => println!("{}", if self_test() { "все тесты прошли" } else { "есть ошибки" }),
            "экспорт" | "export" => {
                if model.t == 0 {
                    println!("GGUF экспорт отменён: сначала обучи модель и сохрани checkpoint.");
                    continue;
                }
                let default_path = if MODEL_100M { "Vertyshka_AI-100M-FULL.gguf" } else if POCKET { "Vertyshka_AI-POCKET-50M.gguf" } else { "Vertyshka_AI-FULL-50M.gguf" };
                let path = if arg.is_empty() { default_path } else { arg };
                match export_gguf(&model.p, path) {
                    Ok(()) => println!("GGUF_EXPORT_DONE: {}", path),
                    Err(e) => println!("GGUF_EXPORT_FAILED: {}", e),
                }
            }
            "/статистика" | "статистика" => {
                println!("параметров: {}, шагов: {}, loss: {:.4}", TOTAL, model.t, model.loss);
            }
            "/сохранить" | "сохранить" | "save" => {
                if model.save_report() {
                    changed = false;
                    println!("веса сохранены в {}", BRAIN);
                } else {
                    println!("не удалось подтвердить сохранение; смотри ошибку выше");
                }
            }
            "стоп" | "stop" => {
                println!("команда остановки получена. Если обучение шло, веса уже сохранены.");
            }
            "помощь" | "help" | "/help" => print_help(),
            "выход" | "exit" | "/exit" | "/quit" | "q" => {
                STOP_TRAINING.store(true, Ordering::Relaxed);
                break;
            }
            "" => {}
            _ => {
                // Обычный текст считается запросом к локальному SFT/chat runtime.
                if model.t == 0 {
                    println!("Модель ещё не обучена. Сначала выполни «обучи 1000».");
                    continue;
                }
                last_prompt = text.to_string();
                let prompt = format!("{}### user:\n{}\n### assistant:\n", local_tools_system_prompt(), text);
                let (answer, _tool_used) = infer_with_local_tools(&mut model, &prompt, 200, 0.6);
                print_chat_response(&answer);
            }
        }
    }
    STOP_TRAINING.store(true, Ordering::Relaxed);
    if changed {
        model.save_report();
    }
    println!("GPT завершила работу.");
}
