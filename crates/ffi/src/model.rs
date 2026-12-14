use crate::*;
use llama_gguf::{GgufSet, Value};
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::transformer::Family;
use llama_tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::ffi::c_char;
use std::sync::Arc;

pub struct VocabHandle {
    pub(crate) tokenizer: Tokenizer,
    pub(crate) texts: Vec<Vec<u8>>,
    pub(crate) scores: Vec<f32>,
    pub(crate) attrs: Vec<i32>,
    pub(crate) add_sep: bool,
    pub(crate) special: BTreeMap<&'static str, i32>,
}
pub struct ModelHandle {
    pub(crate) data: Arc<ModelData>,
    pub(crate) owned: bool,
}
pub(crate) struct ModelData {
    pub publication: std::sync::Mutex<crate::training::Publication>,
    pub dense_f32: bool,
    pub load_started: i64,
    pub load_elapsed: i64,
    pub model: Option<Model>,
    pub save_profile: Option<crate::model_save::Profile>,
    pub architecture: String,
    pub vocab: VocabHandle,
    pub train_context: i32,
    pub width: i32,
    pub layers: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub rope_base: f32,
    pub sliding_window: i32,
    pub rope_train_scale: f32,
    pub causal_attention: bool,
    pub classifier_labels: Vec<Vec<u8>>,
    pub bytes: u64,
    pub parameters: u64,
    pub ftype: i32,
    pub description: String,
    pub metadata: crate::model_metadata::MetadataCache,
    pub adapters: std::sync::Mutex<BTreeMap<usize, usize>>,
    pub tensor_names: std::collections::BTreeSet<String>,
}
impl Drop for ModelData {
    fn drop(&mut self) {
        crate::adapter::release_model_adapters(self);
    }
}
fn integer(meta: &BTreeMap<String, Value>, key: &str, default: i32) -> Result<i32> {
    match meta.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| format!("invalid integer metadata: {key}")),
    }
}
fn nul_bytes(value: &str) -> Vec<u8> {
    let mut out = value.as_bytes().to_vec();
    out.push(0);
    out
}
// Model names mirror each source factory's size class. These are labels,
// not measured parameter counts (llama_model_n_params reports the latter).
fn size_label(arch: &str, layers: i32, width: i32, heads: i32, ff: Option<u64>) -> &'static str {
    match (arch, layers) {
        ("falcon" | "deci", 32) | ("codeshell", 42) => "7B",
        ("falcon", 60) => "40B",
        ("deci", 80) | ("jais2", 68) => "70B",
        ("deci", 162) => "405B",
        ("jais2", 32) => "8B",
        ("starcoder", 24) | ("refact", 32) => "1B",
        ("starcoder", 36) => "3B",
        ("starcoder", 40) => "15B",
        ("starcoder", 42) | ("mpt", 32) => "7B",
        ("mpt", 48) => "30B",
        ("jais", 24) => "1.3B",
        ("jais", 40) => "13B",
        ("granitemoe", 24) => "1B.A400M",
        ("granitemoe", 32) => "3B.A800M",
        ("olmoe", 16) => "A1.7B",
        ("granite", 32) => "3B",
        ("granite", 40) => match width {
            2048 => "2B",
            2560 => "3B",
            4096 => "8B",
            _ => "?B",
        },
        ("granite", 64) => "30B",
        ("minicpm", 52) | ("maincoder", 32) => "1B",
        ("minicpm", 40) => "2B",
        ("mistral3", 26) => "3B",
        ("mistral3", 34) => "8B",
        ("mistral3" | "orion", 40) => "14B",
        ("arcee", 36) | ("nemotron", 32) => "4B",
        ("seed_oss", 64) => "36B",
        ("xverse", 32) => "7B",
        ("xverse", 40) => "13B",
        ("xverse", 80) => "65B",
        ("bert", 3) => "17M",
        ("bert", 6) => "22M",
        ("bert", 12) if width == 384 => "33M",
        ("bert", 12) if width == 768 => "109M",
        ("bert", 24) => "335M",
        ("gpt2", 12) => "0.1B",
        ("gpt2", 24) => "0.4B",
        ("gpt2", 36) => "0.8B",
        ("gpt2", 48) => "1.5B",
        ("bloom", 30) if width == 2560 => "3B",
        ("bloom", 30) if width == 4096 => "7B",
        ("gptneox", _) => match (layers, ff) {
            (6, Some(512)) => "14M",
            (6, Some(2048)) => "70M",
            (12, Some(3072)) => "160M",
            (16, Some(8192)) => "1B",
            (24, Some(4096)) => "410M",
            (24, Some(8192)) => "1.4B",
            (32, Some(10240)) => "2.8B",
            (32, Some(16384)) => "6.9B",
            (36, Some(20480)) => "12B",
            (44, Some(24576)) => "20B",
            _ => "?B",
        },
        ("qwen2", 24) if width == 1024 => "0.5B",
        ("qwen2", 28) if width == 1536 => "1.5B",
        ("qwen2", 40) if heads == 20 => "4B",
        ("qwen2moe", 24) => "A2.7B",
        ("qwen2moe", 28) => "57B.A14B",
        ("qwen3", 28) if width == 1024 => "0.6B",
        ("qwen3", 28) => "1.7B",
        ("qwen3", 36) if width == 2560 => "4B",
        ("qwen3", 36) => "8B",
        ("qwen3moe", 48) => "30B.A3B",
        ("qwen3moe", 94) => "235B.A22B",
        ("gemma3", 18) => "270M",
        ("bloom" | "phi2" | "phi3" | "stablelm" | "qwen2", 24)
        | ("gemma3", 26)
        | ("olmo", 22)
        | ("olmo2", 16) => "1B",
        ("gemma", 18) | ("gemma2", 26) => "2B",
        ("phi2" | "phi3" | "stablelm", 32) | ("qwen2" | "smollm3", 36) | ("starcoder2", 30) => "3B",
        ("gemma3", 34) | ("domynedge", 36) => "4B",
        ("baichuan" | "qwen" | "qwen2" | "internlm2" | "olmo" | "olmo2" | "starcoder2", 32)
        | ("qwen2" | "gemma", 28) => "7B",
        ("gemma3" | "exaone", 32) => "8B",
        ("gemma2", 42) => "9B",
        ("gemma3", 48) | ("stablelm", 40) => "12B",
        ("baichuan" | "qwen" | "qwen2" | "olmo2" | "plamo", 40) => "13B",
        ("qwen2", 48) | ("qwen3" | "phi3", 40) => "14B",
        ("starcoder2", 40) => "15B",
        ("starcoder2", 52) | ("internlm2", 48) => "20B",
        ("gemma2", 46) | ("gemma3", 62) => "27B",
        ("olmo2" | "qwen2" | "qwen3", 64) => "32B",
        ("starcoder2", 88) => "34B",
        ("qwen2" | "olmo", 80) => "70B",
        _ => "?B",
    }
}
fn file_type_name(ftype: i32) -> String {
    let name = match ftype & !1024 {
        0 => "all F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K - Medium",
        11 => "Q3_K - Small",
        12 => "Q3_K - Medium",
        13 => "Q3_K - Large",
        14 => "Q4_K - Small",
        15 => "Q4_K - Medium",
        16 => "Q5_K - Small",
        17 => "Q5_K - Medium",
        18 => "Q6_K",
        19 => "IQ2_XXS - 2.0625 bpw",
        20 => "IQ2_XS - 2.3125 bpw",
        21 => "Q2_K - Small",
        22 => "IQ3_XS - 3.3 bpw",
        23 => "IQ3_XXS - 3.0625 bpw",
        24 => "IQ1_S - 1.5625 bpw",
        25 => "IQ4_NL - 4.5 bpw",
        26 => "IQ3_S - 3.4375 bpw",
        27 => "IQ3_S mix - 3.66 bpw",
        28 => "IQ2_S - 2.5 bpw",
        29 => "IQ2_M - 2.7 bpw",
        30 => "IQ4_XS - 4.25 bpw",
        31 => "IQ1_M - 1.75 bpw",
        32 => "BF16",
        36 => "TQ1_0 - 1.69 bpw ternary",
        37 => "TQ2_0 - 2.06 bpw ternary",
        38 => "MXFP4 MoE",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        42 => "F8_E4M3",
        143 => "PTQ1_0 - 1.75 bpw ternary",
        _ => "unknown, may not work",
    };
    format!(
        "{}{name}",
        if ftype & 1024 != 0 { "(guessed) " } else { "" }
    )
}
fn guess_ftype(files: &GgufSet) -> i32 {
    let mut counts = BTreeMap::new();
    let mut dominant = 0;
    let mut largest = 0;
    let mut ordered: Vec<_> = files.tensors().iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(&b.name));
    for tensor in ordered {
        let n = counts.entry(tensor.dtype as u32).or_insert(0usize);
        *n += 1;
        if *n > largest {
            largest = *n;
            dominant = tensor.dtype as u32;
        }
    }
    let ty = match dominant {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        6 => 8,
        7 => 9,
        8 => 7,
        10 => 10,
        11 => 12,
        12 => 15,
        13 => 17,
        14 => 18,
        16 => 19,
        17 => 20,
        18 => 23,
        19 => 24,
        20 => 25,
        21 => 26,
        22 => 28,
        23 => 30,
        29 => 31,
        30 => 32,
        34 => 36,
        35 => 37,
        40 => 39,
        41 => 40,
        42 => 41,
        43 => 42,
        143 => 143,
        _ => 0,
    };
    ty | 1024
}
pub(crate) fn validate_params(p: &LlamaModelParams) -> Result<bool> {
    for value in [
        p.vocab_only,
        p.check_tensors,
        p.use_extra_bufts,
        p.no_host,
        p.no_alloc,
        p.load_mtp,
    ] {
        boolean(value)?;
    }
    if !p.devices.is_null()
        || !p.tensor_buft_overrides.is_null()
        || !p.tensor_split.is_null()
        || !p.kv_overrides.is_null()
    {
        return Err(
            "device lists, tensor overrides, tensor split and metadata overrides are not supported"
                .into(),
        );
    }
    if !(-1..=0).contains(&p.n_gpu_layers) || p.main_gpu != 0 || !(0..=3).contains(&p.split_mode) {
        return Err("this C ABI currently executes on the scalar CPU; requested GPU placement is unavailable".into());
    }
    if ![-1, 0].contains(&p.load_mode) || ![0, 1].contains(&p.lazy_mode) {
        return Err("this C ABI supports eager file reads, not mmap/mlock/direct I/O or forced lazy loading".into());
    }
    if p.no_host != 0 || p.no_alloc != 0 || p.load_mtp != 0 {
        return Err("no_host, no_alloc and MTP loading are not implemented".into());
    }
    Ok(p.vocab_only != 0)
}
pub(crate) unsafe fn progress(p: &LlamaModelParams, amount: f32) -> Result<()> {
    if let Some(callback) = p.progress_callback {
        // SAFETY: foreign caller supplies a valid, non-reentrant callback and userdata.
        if !unsafe { callback(amount, p.progress_callback_user_data) } {
            return Err("model loading cancelled by progress callback".into());
        }
    }
    Ok(())
}
fn owned_path(path: &std::path::Path) -> Result<std::path::PathBuf> {
    let mut owned = std::path::PathBuf::new();
    owned
        .try_reserve_exact(path.as_os_str().len())
        .map_err(|_| "foreign model path allocation failed")?;
    owned.push(path);
    Ok(owned)
}
unsafe fn owned_split_path(path: *const c_char) -> Result<std::path::PathBuf> {
    if path.is_null() {
        return Err("null path in explicit model split list".into());
    }
    // SAFETY: each caller-supplied path is a live NUL-terminated string.
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        owned_path(std::path::Path::new(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        let text = std::str::from_utf8(bytes).map_err(|_| "model split path is not UTF-8")?;
        owned_path(std::path::Path::new(text))
    }
}
pub(crate) unsafe fn load(path: *const c_char, p: LlamaModelParams) -> Result<*mut ModelHandle> {
    let load_started = monotonic_time_us();
    let vocab_only = validate_params(&p)?;
    // Retain an owned path before invoking foreign callbacks, as the original
    // C++ entry point retains its std::string. The existing UTF-8 single-file
    // entry contract is unchanged.
    let path = owned_path(std::path::Path::new(unsafe { c_string(path)? }))?;
    unsafe {
        progress(&p, 0.0)?;
    }
    let files = GgufSet::open(path).map_err(|e| e.to_string())?;
    unsafe { load_set(files, p, vocab_only, load_started) }
}
unsafe fn load_splits(
    paths: *const *const c_char,
    n_paths: usize,
    p: LlamaModelParams,
) -> Result<*mut ModelHandle> {
    let load_started = monotonic_time_us();
    if n_paths == 0 {
        return Err("explicit model split list is empty".into());
    }
    let vocab_only = validate_params(&p)?;
    // SAFETY: the foreign caller supplies n_paths live pointer elements.
    let supplied = unsafe { input_slice(paths, n_paths)? };
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(supplied.len())
        .map_err(|_| "explicit model split path list allocation failed")?;
    for &path in supplied {
        owned.push(unsafe { owned_split_path(path)? });
    }
    unsafe {
        progress(&p, 0.0)?;
    }
    let files = GgufSet::open_splits(&owned).map_err(|e| e.to_string())?;
    unsafe { load_set(files, p, vocab_only, load_started) }
}
pub(crate) unsafe fn load_set(
    files: GgufSet,
    p: LlamaModelParams,
    vocab_only: bool,
    load_started: i64,
) -> Result<*mut ModelHandle> {
    unsafe { load_source(files, p, vocab_only, load_started, false) }
}
pub(crate) unsafe fn load_virtual(
    files: GgufSet,
    p: LlamaModelParams,
    vocab_only: bool,
    load_started: i64,
) -> Result<*mut ModelHandle> {
    unsafe { load_source(files, p, vocab_only, load_started, true) }
}
unsafe fn load_source(
    files: GgufSet,
    p: LlamaModelParams,
    vocab_only: bool,
    load_started: i64,
    virtual_model: bool,
) -> Result<*mut ModelHandle> {
    let model = build_model(files, vocab_only, load_started, virtual_model, || {
        // SAFETY: the FFI caller keeps this callback and its userdata alive through load.
        unsafe { progress(&p, 1.0) }
    })?;
    Ok(Box::into_raw(Box::new(model)))
}

/// No C pointers or callbacks are involved in the native fine-tuning CLI.
pub(crate) fn load_for_training(files: GgufSet) -> Result<ModelHandle> {
    build_model(files, false, monotonic_time_us(), false, || Ok(()))
}

fn build_model(
    files: GgufSet,
    vocab_only: bool,
    load_started: i64,
    virtual_model: bool,
    on_complete: impl FnOnce() -> Result<()>,
) -> Result<ModelHandle> {
    // Vocabulary-only loading also validates every declared shard. Metadata is
    // taken only from the primary file; statistics cover the validated set.
    let m = files.metadata();
    let architecture = match m.get("general.architecture") {
        None => "llama",
        Some(value) => value
            .as_str()
            .ok_or("general.architecture must be a UTF-8 STRING")?,
    };
    // These architectures share the implemented tokenizer families. Their
    // vocabulary-only source path does not load tensor hyperparameters.
    use llama_model_runtime::registry::{ExecutionSlice::*, by_name};
    let executable = matches!(
        by_name(architecture).and_then(|arch| arch.executable_slice),
        Some(
            Qwen2DenseF32
                | Qwen3DenseF32
                | GraniteMoeF32
                | OlmoeF32
                | Qwen2MoeF32
                | Qwen3MoeF32
                | DomynEdgeF32
                | TransformerF32
                | GemmaDenseF32
                | Gemma2DenseF32
                | Gemma3DenseF32
                | Gpt2DenseF32
                | BloomDenseF32
                | GptNeoXDenseF32
                | LlamaDenseF32
                | BertDenseF32
        )
    );
    if !executable {
        if !matches!(
            architecture,
            "mpt" | "falcon" | "command-r" | "refact" | "gemma4" | "nomic-bert-moe"
        ) {
            return Err(format!(
                "unsupported C ABI model architecture: {architecture}"
            ));
        }
        if !vocab_only {
            return Err(format!("{architecture} supports vocabulary-only loading"));
        }
    }
    let tokenizer = Tokenizer::from_metadata(m).map_err(|e| e.to_string())?;
    // NONE has a nominal vocabulary count but no token data in the frozen API.
    let stored_tokens = if tokenizer.vocab_type() as i32 == 0 {
        0
    } else {
        tokenizer.vocabulary_size()
    };
    let mut texts = Vec::with_capacity(stored_tokens);
    let mut scores = Vec::with_capacity(texts.capacity());
    let mut attrs = Vec::with_capacity(texts.capacity());
    for id in 0..stored_tokens {
        let (text, score, _) = tokenizer
            .token_info(id as i32)
            .ok_or("missing vocabulary item")?;
        let bits = tokenizer
            .token_attributes(id as i32)
            .ok_or("missing token attributes")? as i32;
        texts.push(nul_bytes(text));
        scores.push(score);
        attrs.push(bits);
    }
    let mut special = BTreeMap::new();
    special.insert("bos", tokenizer.bos_id);
    special.insert("eos", tokenizer.eos_id);
    special.insert("sep", tokenizer.sep_id);
    special.insert("pad", tokenizer.pad_id);
    special.insert("mask", tokenizer.mask_id);
    special.insert("eot", tokenizer.eot_id);
    special.insert("eom", tokenizer.eom_id);
    special.insert("fim_pre", tokenizer.fim_pre_id);
    special.insert("fim_suf", tokenizer.fim_suf_id);
    special.insert("fim_mid", tokenizer.fim_mid_id);
    special.insert("fim_pad", tokenizer.fim_pad_id);
    special.insert("fim_rep", tokenizer.fim_rep_id);
    special.insert("fim_sep", tokenizer.fim_sep_id);
    special.insert("nl", tokenizer.newline_id());
    let train_context = if vocab_only {
        0
    } else {
        integer(m, &format!("{architecture}.context_length"), 0)?
    };
    let width = if vocab_only {
        0
    } else {
        integer(m, &format!("{architecture}.embedding_length"), 0)?
    };
    let layers = if vocab_only {
        0
    } else {
        integer(m, &format!("{architecture}.block_count"), 0)?
    };
    let heads = if vocab_only {
        0
    } else {
        integer(m, &format!("{architecture}.attention.head_count"), 0)?
    };
    let kv_heads = if vocab_only {
        0
    } else {
        integer(m, &format!("{architecture}.attention.head_count_kv"), heads)?
    };
    let rope_base = m
        .get(&format!("{architecture}.rope.freq_base"))
        .and_then(Value::as_f64)
        .unwrap_or(10000.0) as f32;
    if [train_context, width, layers, heads, kv_heads]
        .iter()
        .any(|v| *v < 0)
    {
        return Err("negative model dimension metadata".into());
    }
    let causal_attention = if vocab_only {
        true
    } else {
        match m.get(&format!("{architecture}.attention.causal")) {
            None => true,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err("attention.causal must be a boolean".into()),
        }
    };
    let classifier_labels = if vocab_only {
        Vec::new()
    } else {
        match m.get(&format!("{architecture}.classifier.output_labels")) {
            None => Vec::new(),
            Some(value) => {
                let labels = value
                    .as_array()
                    .ok_or("classifier labels must be an array")?;
                if labels.len() > 65_536 {
                    return Err("classifier label count exceeds 65536".into());
                }
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(labels.len())
                    .map_err(|_| "classifier labels allocation failed")?;
                let mut bytes = 0usize;
                for label in labels {
                    let label = label
                        .as_bytes()
                        .ok_or("classifier labels must be byte strings")?;
                    bytes = bytes
                        .checked_add(label.len())
                        .and_then(|n| n.checked_add(1))
                        .ok_or("classifier labels size overflow")?;
                    if bytes > 16 * 1024 * 1024 {
                        return Err("classifier labels exceed 16 MiB".into());
                    }
                    let mut terminated = Vec::new();
                    terminated
                        .try_reserve_exact(label.len() + 1)
                        .map_err(|_| "classifier label allocation failed")?;
                    terminated.extend_from_slice(label);
                    terminated.push(0);
                    owned.push(terminated);
                }
                owned
            }
        }
    };
    // For user models these counters represent the original loader's
    // file-backed weights map, not the virtual in-memory working set.
    let bytes = if virtual_model {
        0
    } else {
        files.tensor_bytes()
    };
    let parameters = if virtual_model {
        0
    } else {
        files.tensor_elements()
    };
    let ftype = if vocab_only {
        0
    } else {
        let fallback = if virtual_model {
            1024
        } else {
            guess_ftype(&files)
        };
        integer(m, "general.file_type", fallback)?
    };
    let family = match architecture {
        "llama" if m.get("llama.expert_count").and_then(Value::as_u64) == Some(8) => match layers {
            32 => "8x7B",
            56 => "8x22B",
            _ => "?B",
        },
        "llama" => match layers {
            16 | 22 => "1B",
            26 | 28 => "3B",
            30 => "256M",
            32 if tokenizer.vocabulary_size() == 49152 => "3B",
            32 if tokenizer.vocabulary_size() < 40000 => "7B",
            32 | 36 => "8B",
            40 => "13B",
            48 => "34B",
            60 => "30B",
            80 if heads == kv_heads => "65B",
            80 => "70B",
            _ => "?B",
        },
        _ => size_label(
            architecture,
            layers,
            width,
            heads,
            m.get(&format!("{architecture}.feed_forward_length"))
                .and_then(Value::as_u64),
        ),
    };
    let description = if vocab_only {
        String::new()
    } else {
        format!("{architecture} {family} {}", file_type_name(ftype))
    };
    let metadata = crate::model_metadata::MetadataCache::build_model(&files)?;
    let dense_f32 = files
        .tensors()
        .iter()
        .all(|t| t.dtype == llama_quant::DType::F32);
    let tensor_names = files
        .tensors()
        .iter()
        .map(|tensor| tensor.name.clone())
        .collect();
    let architecture = architecture.to_owned();
    let save_profile = if !virtual_model && !vocab_only && architecture == "llama" {
        crate::model_save::Profile::capture(&files)
    } else {
        None
    };
    let model = if vocab_only {
        None
    } else {
        if train_context <= 0 {
            return Err("missing positive training context".into());
        }
        Some(
            // Consume the same validated handles used for the getters above.
            Model::load_from_gguf(
                files,
                &LoadOptions {
                    context_length: train_context as usize,
                    ..LoadOptions::default()
                },
            )
            .map_err(|e| e.to_string())?,
        )
    };
    on_complete()?;
    let (rope_train_scale, sliding_window) = match &model {
        None => (0.0, 0),
        Some(_) if architecture == "bert" => (1.0, 0),
        Some(loaded) => {
            let decoder = loaded.runtime_model().map_err(|error| error.to_string())?;
            let window = i32::try_from(decoder.sliding_window().unwrap_or(0))
                .map_err(|_| "sliding window exceeds C range")?;
            (decoder.rope_frequency_scale_train(), window)
        }
    };
    let data = Arc::new(ModelData {
        publication: Default::default(),
        dense_f32,
        load_started,
        load_elapsed: monotonic_time_us().saturating_sub(load_started),
        rope_train_scale,
        sliding_window,
        save_profile,
        model,
        architecture,
        vocab: VocabHandle {
            add_sep: tokenizer.add_sep,
            tokenizer,
            texts,
            scores,
            attrs,
            special,
        },
        train_context,
        width,
        layers,
        heads,
        kv_heads,
        rope_base,
        causal_attention,
        classifier_labels,
        bytes,
        parameters,
        ftype,
        description,
        metadata,
        adapters: std::sync::Mutex::new(BTreeMap::new()),
        tensor_names,
    });
    Ok(ModelHandle { data, owned: true })
}

ffi!(
    llama_model_load_from_file(path: *const c_char, p: LlamaModelParams) -> *mut ModelHandle,
    ptr::null_mut(),
    { unsafe { load(path, p) } }
);
ffi!(
    llama_model_load_from_splits(
        paths: *const *const c_char,
        n_paths: usize,
        p: LlamaModelParams,
    ) -> *mut ModelHandle,
    ptr::null_mut(),
    { unsafe { load_splits(paths, n_paths, p) } }
);
ffi!(
    llama_load_model_from_file(path: *const c_char, p: LlamaModelParams) -> *mut ModelHandle,
    ptr::null_mut(),
    { unsafe { load(path, p) } }
);
pub(crate) unsafe fn free(model: *mut ModelHandle) -> Result<()> {
    if model.is_null() {
        return Ok(());
    }
    if !unsafe { reference(model)? }.owned {
        return Err("cannot free a borrowed context model handle".into());
    }
    // SAFETY: owning handle is returned once by load and must be freed exactly once.
    unsafe {
        drop(Box::from_raw(model));
    }
    Ok(())
}
ffi!(llama_model_free(model: *mut ModelHandle) -> (), (), {
    unsafe { free(model) }
});
ffi!(llama_free_model(model: *mut ModelHandle) -> (), (), {
    unsafe { free(model) }
});
ffi!(
    llama_model_get_vocab(model: *const ModelHandle) -> *const VocabHandle,
    ptr::null(),
    { Ok(&unsafe { reference(model)? }.data.vocab) }
);
macro_rules! dimension {
    ($name:ident,$field:ident) => {
        ffi!($name(model: *const ModelHandle) -> i32, 0, {
            Ok(unsafe { reference(model)? }.data.$field)
        });
    };
}
ffi!(
    llama_model_n_ctx_train(model: *const ModelHandle) -> i32,
    0,
    { unsafe { reference(model)? }.data.context_length() }
);
dimension!(llama_model_n_embd, width);
dimension!(llama_model_n_embd_inp, width);
dimension!(llama_model_n_embd_out, width);
dimension!(llama_model_n_layer, layers);

ffi!(llama_n_ctx_train(model: *const ModelHandle) -> i32, 0, {
    unsafe { reference(model)? }.data.context_length()
});
dimension!(llama_n_embd, width);
dimension!(llama_n_layer, layers);

macro_rules! attention_dimension {
    ($name:ident,$field:ident) => {
        ffi!($name(model: *const ModelHandle) -> i32, 0, {
            let data = &unsafe { reference(model)? }.data;
            if data.model.is_none() {
                return Err(
                    "attention head dimensions are unavailable on a vocabulary-only model".into(),
                );
            }
            Ok(data.$field)
        });
    };
}
attention_dimension!(llama_model_n_head, heads);
attention_dimension!(llama_n_head, heads);
attention_dimension!(llama_model_n_head_kv, kv_heads);
ffi!(
    llama_model_n_layer_nextn(model: *const ModelHandle) -> i32,
    0,
    {
        unsafe {
            reference(model)?;
        }
        Ok(0)
    }
);
ffi!(llama_model_n_swa(model: *const ModelHandle) -> i32, 0, {
    Ok(unsafe { reference(model)? }.data.sliding_window)
});
ffi!(
    llama_model_rope_type(model: *const ModelHandle) -> i32,
    -1,
    {
        // Exact frozen public architecture classification; these values also
        // apply when the source loader stops after vocabulary-only loading.
        Ok(
            match unsafe { reference(model)? }.data.architecture.as_str() {
                "gpt2" | "mpt" | "refact" | "bloom" => -1,
                "llama" | "command-r" | "granitemoe" => 0,
                "olmoe" | "bert" | "gptneox" | "falcon" | "qwen2" | "gemma4" | "gemma"
                | "gemma2" | "gemma3" | "domynedge" | "qwen2moe" | "qwen3" | "qwen3moe"
                | "nomic-bert-moe" => 2,
                arch => Family::ALL
                    .into_iter()
                    .find(|family| family.name() == arch)
                    .ok_or("unsupported model RoPE classification")?
                    .rope_type(),
            },
        )
    }
);
ffi!(
    llama_model_rope_freq_scale_train(model: *const ModelHandle) -> f32,
    0.0,
    { Ok(unsafe { reference(model)? }.data.rope_train_scale) }
);
ffi!(
    llama_model_desc(model: *const ModelHandle, buf: *mut c_char, size: usize) -> i32,
    -1,
    { unsafe { copy_string(&reference(model)?.data.description, buf, size) } }
);
ffi!(llama_model_ftype(model: *const ModelHandle) -> i32, -1, {
    Ok(unsafe { reference(model)? }.data.ftype)
});
ffi!(llama_model_size(model: *const ModelHandle) -> u64, 0, {
    Ok(unsafe { reference(model)? }.data.bytes)
});
ffi!(llama_model_n_params(model: *const ModelHandle) -> u64, 0, {
    Ok(unsafe { reference(model)? }.data.parameters)
});
ffi!(
    llama_model_chat_template(model: *const ModelHandle, name: *const c_char) -> *const c_char,
    ptr::null(),
    {
        let name = if name.is_null() {
            None
        } else {
            // SAFETY: the foreign caller supplies a live NUL-terminated name.
            Some(unsafe { CStr::from_ptr(name) }.to_bytes())
        };
        let prefix = b"tokenizer.chat_template";
        let length = prefix
            .len()
            .checked_add(name.map_or(0, |name| name.len().saturating_add(1)))
            .ok_or("chat template name length overflow")?;
        if length > MAX_FOREIGN_ELEMENTS {
            return Err("chat template name exceeds safety limit".into());
        }
        let mut key = Vec::new();
        key.try_reserve_exact(length)
            .map_err(|_| "chat template name allocation")?;
        key.extend_from_slice(prefix);
        if let Some(name) = name {
            key.push(b'.');
            key.extend_from_slice(name);
        }
        Ok(unsafe { reference(model)? }
            .data
            .metadata
            .chat_template(&key)
            .unwrap_or(ptr::null()))
    }
);
macro_rules! flag {
    ($name:ident,$value:expr) => {
        ffi!($name(model: *const ModelHandle) -> bool, false, {
            unsafe {
                reference(model)?;
            }
            Ok($value)
        });
    };
}
// Frozen public has_encoder/has_decoder flags describe encode/decode API routing:
// BERT runs through decode in the original and reports false/true like Llama.
flag!(llama_model_has_encoder, false);
flag!(llama_model_has_decoder, true);
flag!(llama_model_is_recurrent, false);
flag!(llama_model_is_hybrid, false);
flag!(llama_model_is_diffusion, false);
ffi!(
    llama_model_decoder_start_token(model: *const ModelHandle) -> i32,
    -1,
    {
        unsafe {
            reference(model)?;
        }
        Ok(-1)
    }
);

ffi!(
    llama_model_n_cls_out(model: *const ModelHandle) -> u32,
    0,
    {
        let model = unsafe { reference(model)? };
        Ok(model.data.classifier_labels.len().max(1) as u32)
    }
);
ffi!(
    llama_model_cls_label(model: *const ModelHandle, index: u32) -> *const c_char,
    ptr::null(),
    {
        let model = unsafe { reference(model)? };
        Ok(usize::try_from(index)
            .ok()
            .and_then(|index| model.data.classifier_labels.get(index))
            .map_or(ptr::null(), |label| label.as_ptr().cast()))
    }
);

#[cfg(test)]
mod file_type_tests {
    use super::file_type_name;
    use crate::enum_names::llama_ftype_name;
    use llama_model_quant::FileType;
    use std::ffi::CStr;

    #[test]
    fn ptq_file_description_does_not_reassign_a_frozen_unknown() {
        let ptq = FileType::PTQ1_0.id() as i32;
        assert_eq!(ptq, 143);
        for (id, prefix) in [(ptq, ""), (ptq | 1024, "(guessed) ")] {
            // SAFETY: the frozen helper accepts every i32 and returns a
            // process-lifetime NUL-terminated string.
            let ptr = unsafe { llama_ftype_name(id) };
            assert!(!ptr.is_null());
            // SAFETY: the non-null pointer has the contract above.
            let standalone = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert_eq!(standalone, format!("{prefix}unknown, may not work"));
            assert_eq!(
                file_type_name(id),
                format!("{prefix}PTQ1_0 - 1.75 bpw ternary")
            );
        }
    }
}
