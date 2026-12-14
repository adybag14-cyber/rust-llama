//! Additional descriptors from ggml-org/llama.cpp 4a32c88f and
//! e1d0e16f. Frozen execution IDs are
//! never renumbered: extension IDs use the disjoint high range. A source
//! enum discriminant must be translated via its exact source revision.
use super::{Architecture, by_id};
pub static EXTENSIONS: [Architecture; 16] = [
    Architecture {
        id: 0x8000,
        cpp_enum: "LLM_ARCH_CLEF_OMNI",
        name: "clef-omni",
        source_factory: Some("llama_model_clef_omni"),
        source_files: &["src/models/clef-omni.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8001,
        cpp_enum: "LLM_ARCH_COHERE_ASR_V2",
        name: "cohere_asr_v2",
        source_factory: Some("llama_model_cohere_asr_v2"),
        source_files: &["src/models/cohere-asr-v2.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8002,
        cpp_enum: "LLM_ARCH_MINICPM5_MOE",
        name: "minicpm5_moe",
        source_factory: Some("llama_model_minicpm5_moe"),
        source_files: &["src/models/minicpm5-moe.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8003,
        cpp_enum: "LLM_ARCH_HY_V4_FLASH",
        name: "hy_v4_flash",
        source_factory: Some("llama_model_hy_v4_flash"),
        source_files: &["src/models/hy-v4-flash.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8004,
        cpp_enum: "LLM_ARCH_ZAYA1",
        name: "zaya1",
        source_factory: Some("llama_model_zaya1"),
        source_files: &["src/models/zaya1.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8005,
        cpp_enum: "LLM_ARCH_RAON1_MINI",
        name: "raon1",
        source_factory: Some("llama_model_raon1_mini"),
        source_files: &["src/models/raon1-mini.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8006,
        cpp_enum: "LLM_ARCH_MOSHI",
        name: "moshi",
        source_factory: Some("llama_model_moshi"),
        source_files: &["src/models/moshi.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8007,
        cpp_enum: "LLM_ARCH_ZONOS3",
        name: "zonos3",
        source_factory: Some("llama_model_zonos3"),
        source_files: &["src/models/zonos3.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8008,
        cpp_enum: "LLM_ARCH_KOKORO",
        name: "kokoro",
        source_factory: Some("llama_model_kokoro"),
        source_files: &["src/models/kokoro.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x8009,
        cpp_enum: "LLM_ARCH_TINY_VOCA",
        name: "tiny-voca",
        source_factory: Some("llama_model_tiny_voca"),
        source_files: &["src/models/tiny-voca.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x800a,
        cpp_enum: "LLM_ARCH_ERGO",
        name: "ergo",
        source_factory: Some("llama_model_ergo"),
        source_files: &["src/models/ergo.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x800b,
        cpp_enum: "LLM_ARCH_BIENENELFE1",
        name: "bienenelfe1",
        source_factory: Some("llama_model_bienenelfe1"),
        source_files: &["src/models/bienenelfe1.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x800c,
        cpp_enum: "LLM_ARCH_INKLING2",
        name: "inkling2",
        source_factory: Some("llama_model_inkling2"),
        source_files: &["src/models/inkling2.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x800d,
        cpp_enum: "LLM_ARCH_INKLING2_LOOP",
        name: "inkling2_loop",
        source_factory: Some("llama_model_inkling2_loop"),
        source_files: &["src/models/inkling2-loop.cpp"],
        executable_slice: None,
    },
    Architecture {
        id: 0x800e,
        cpp_enum: "LLM_ARCH_DOMYN_EDGE",
        name: "domynedge",
        source_factory: Some("llama_model_domyn_edge"),
        source_files: &["src/models/domyn-edge.cpp"],
        executable_slice: Some(super::ExecutionSlice::DomynEdgeF32),
    },
    Architecture {
        id: CLEF2_ID,
        cpp_enum: "LLM_ARCH_CLEF2",
        name: "clef2",
        source_factory: Some("llama_model_clef2"),
        source_files: &["src/models/clef2.cpp"],
        executable_slice: None,
    },
];

// src/llama-arch.h, in declaration order, including the final sentinel.
const PINNED_IDS: [u16; 188] = [
    0,      // LLM_ARCH_CLIP
    1,      // LLM_ARCH_LLAMA
    2,      // LLM_ARCH_LLAMA4
    3,      // LLM_ARCH_DECI
    4,      // LLM_ARCH_FALCON
    5,      // LLM_ARCH_BAICHUAN
    6,      // LLM_ARCH_GROK
    7,      // LLM_ARCH_GPT2
    8,      // LLM_ARCH_GPTJ
    9,      // LLM_ARCH_GPTNEOX
    10,     // LLM_ARCH_MPT
    11,     // LLM_ARCH_STARCODER
    12,     // LLM_ARCH_REFACT
    13,     // LLM_ARCH_BERT
    14,     // LLM_ARCH_MODERN_BERT
    15,     // LLM_ARCH_NOMIC_BERT
    16,     // LLM_ARCH_NOMIC_BERT_MOE
    17,     // LLM_ARCH_NEO_BERT
    18,     // LLM_ARCH_JINA_BERT_V2
    19,     // LLM_ARCH_JINA_BERT_V3
    20,     // LLM_ARCH_EUROBERT
    21,     // LLM_ARCH_BLOOM
    22,     // LLM_ARCH_STABLELM
    23,     // LLM_ARCH_QWEN
    24,     // LLM_ARCH_QWEN2
    25,     // LLM_ARCH_QWEN2MOE
    26,     // LLM_ARCH_QWEN2VL
    27,     // LLM_ARCH_SENSENOVA_U1
    28,     // LLM_ARCH_QWEN3
    29,     // LLM_ARCH_QWEN3MOE
    30,     // LLM_ARCH_FLINT
    31,     // LLM_ARCH_QWEN3NEXT
    32,     // LLM_ARCH_QWEN3VL
    33,     // LLM_ARCH_QWEN3VLMOE
    34,     // LLM_ARCH_QWEN35
    35,     // LLM_ARCH_QWEN35MOE
    36,     // LLM_ARCH_CLEF
    0x8000, // LLM_ARCH_CLEF_OMNI
    37,     // LLM_ARCH_VLLM_DECISION2
    38,     // LLM_ARCH_CLOVER_MOE
    39,     // LLM_ARCH_QWEN4EXP
    40,     // LLM_ARCH_PHI2
    41,     // LLM_ARCH_PHI3
    42,     // LLM_ARCH_PHIMOE
    43,     // LLM_ARCH_PLAMO
    44,     // LLM_ARCH_PLAMO2
    45,     // LLM_ARCH_PLAMO3
    46,     // LLM_ARCH_CODESHELL
    47,     // LLM_ARCH_ORION
    48,     // LLM_ARCH_INTERNLM2
    49,     // LLM_ARCH_MINICPM
    50,     // LLM_ARCH_MINICPM3
    51,     // LLM_ARCH_GEMMA
    52,     // LLM_ARCH_GEMMA2
    53,     // LLM_ARCH_GEMMA3
    54,     // LLM_ARCH_GEMMA3N
    55,     // LLM_ARCH_GEMMA4
    56,     // LLM_ARCH_GEMMA4_ASSISTANT
    57,     // LLM_ARCH_GEMMA_EMBEDDING
    58,     // LLM_ARCH_GEMMA_EMBEDDING2
    59,     // LLM_ARCH_STARCODER2
    60,     // LLM_ARCH_MAMBA
    61,     // LLM_ARCH_MAMBA2
    62,     // LLM_ARCH_MAPLE
    63,     // LLM_ARCH_JAMBA
    64,     // LLM_ARCH_FALCON_H1
    65,     // LLM_ARCH_XVERSE
    66,     // LLM_ARCH_COMMAND_R
    67,     // LLM_ARCH_COHERE2
    68,     // LLM_ARCH_COHERE2MOE
    69,     // LLM_ARCH_DBRX
    70,     // LLM_ARCH_OLMO
    71,     // LLM_ARCH_OLMO2
    72,     // LLM_ARCH_OLMOE
    73,     // LLM_ARCH_MUSE_GLIMMER
    74,     // LLM_ARCH_MUSE_SPARK
    75,     // LLM_ARCH_OPENELM
    76,     // LLM_ARCH_ARCTIC
    77,     // LLM_ARCH_DEEPSEEK
    78,     // LLM_ARCH_DEEPSEEK2
    79,     // LLM_ARCH_DEEPSEEK2OCR
    80,     // LLM_ARCH_DEEPSEEK32
    81,     // LLM_ARCH_DEEPSEEK4
    82,     // LLM_ARCH_DEEPSEEK41
    83,     // LLM_ARCH_XING4_0
    84,     // LLM_ARCH_CHATGLM
    85,     // LLM_ARCH_GLM4
    86,     // LLM_ARCH_GLM4_MOE
    87,     // LLM_ARCH_GLM_DSA
    88,     // LLM_ARCH_BITNET
    89,     // LLM_ARCH_T5
    90,     // LLM_ARCH_T5ENCODER
    0x8001, // LLM_ARCH_COHERE_ASR_V2
    91,     // LLM_ARCH_JAIS
    92,     // LLM_ARCH_JAIS2
    93,     // LLM_ARCH_NEMOTRON
    94,     // LLM_ARCH_NEMOTRON_H
    95,     // LLM_ARCH_NEMOTRON_H_MOE
    96,     // LLM_ARCH_METIS16
    97,     // LLM_ARCH_EXAONE
    98,     // LLM_ARCH_EXAONE4
    99,     // LLM_ARCH_EXAONE_MOE
    100,    // LLM_ARCH_RWKV6
    101,    // LLM_ARCH_RWKV6QWEN2
    102,    // LLM_ARCH_RWKV7
    103,    // LLM_ARCH_ARWKV7
    104,    // LLM_ARCH_GRANITE
    105,    // LLM_ARCH_GRANITE_MOE
    106,    // LLM_ARCH_GRANITE_HYBRID
    107,    // LLM_ARCH_GRANITE_SWITCH
    108,    // LLM_ARCH_GRANITE_SWA
    109,    // LLM_ARCH_CHAMELEON
    110,    // LLM_ARCH_WAVTOKENIZER_DEC
    111,    // LLM_ARCH_PLM
    112,    // LLM_ARCH_BAILINGMOE
    113,    // LLM_ARCH_BAILINGMOE2
    114,    // LLM_ARCH_BAILINGMOE3
    115,    // LLM_ARCH_DOTS1
    116,    // LLM_ARCH_DOTS3NOTE
    117,    // LLM_ARCH_ARCEE
    118,    // LLM_ARCH_AFMOE
    0x8002, // LLM_ARCH_MINICPM5_MOE
    119,    // LLM_ARCH_LAGUNA
    120,    // LLM_ARCH_ERNIE4_5
    121,    // LLM_ARCH_ERNIE4_5_MOE
    122,    // LLM_ARCH_HUNYUAN_MOE
    123,    // LLM_ARCH_HUNYUAN_DENSE
    124,    // LLM_ARCH_HUNYUAN_VL
    125,    // LLM_ARCH_HY_V3
    126,    // LLM_ARCH_HY_V4
    0x8003, // LLM_ARCH_HY_V4_FLASH
    127,    // LLM_ARCH_SMOLLM3
    128,    // LLM_ARCH_OPENAI_MOE
    129,    // LLM_ARCH_LFM2
    130,    // LLM_ARCH_LFM2MOE
    131,    // LLM_ARCH_LFM3
    0x8004, // LLM_ARCH_ZAYA1
    132,    // LLM_ARCH_DREAM
    133,    // LLM_ARCH_SMALLTHINKER
    134,    // LLM_ARCH_LLADA
    135,    // LLM_ARCH_LLADA_MOE
    136,    // LLM_ARCH_SEED_OSS
    137,    // LLM_ARCH_GROVEMOE
    138,    // LLM_ARCH_APERTUS
    139,    // LLM_ARCH_MINIMAX_M2
    140,    // LLM_ARCH_COGVLM
    141,    // LLM_ARCH_RND1
    142,    // LLM_ARCH_PANGU_EMBED
    143,    // LLM_ARCH_MISTRAL3
    144,    // LLM_ARCH_MISTRAL4
    145,    // LLM_ARCH_MISTRAL_LARGE4
    146,    // LLM_ARCH_PADDLEOCR
    147,    // LLM_ARCH_MIMO2
    148,    // LLM_ARCH_STEP35
    149,    // LLM_ARCH_SPARK2_5
    150,    // LLM_ARCH_LLAMA_EMBED
    151,    // LLM_ARCH_MAINCODER
    152,    // LLM_ARCH_MAION_CODER
    153,    // LLM_ARCH_KIMI_LINEAR
    154,    // LLM_ARCH_KIMI_K3
    155,    // LLM_ARCH_KIMI_K31
    0x8005, // LLM_ARCH_RAON1_MINI
    156,    // LLM_ARCH_GLM5_NEXT
    157,    // LLM_ARCH_TALKIE
    158,    // LLM_ARCH_MELLUM
    159,    // LLM_ARCH_EAGLE3
    160,    // LLM_ARCH_MINIMAX_M3
    161,    // LLM_ARCH_DFLASH
    162,    // LLM_ARCH_NANBEIGE
    163,    // LLM_ARCH_QWEN3TTS
    164,    // LLM_ARCH_POCKETTTS
    0x8006, // LLM_ARCH_MOSHI
    0x8007, // LLM_ARCH_ZONOS3
    0x8008, // LLM_ARCH_KOKORO
    0x8009, // LLM_ARCH_TINY_VOCA
    165,    // LLM_ARCH_MINIMAX_01
    166,    // LLM_ARCH_HRM_TEXT
    167,    // LLM_ARCH_K2_HORIZON
    168,    // LLM_ARCH_BEAM
    0x800a, // LLM_ARCH_ERGO
    0x800b, // LLM_ARCH_BIENENELFE1
    169,    // LLM_ARCH_KOLIBRI1
    170,    // LLM_ARCH_LIMITE
    171,    // LLM_ARCH_RICURSIVE
    0x800c, // LLM_ARCH_INKLING2
    0x800d, // LLM_ARCH_INKLING2_LOOP
    0x800e, // LLM_ARCH_DOMYN_EDGE
    172,    // LLM_ARCH_UNKNOWN
];

pub fn from_upstream_4a32c88f(id: u16) -> Option<&'static Architecture> {
    by_id(*PINNED_IDS.get(usize::from(id))?)
}
pub fn upstream_id_4a32c88f(name: &str) -> Option<u16> {
    let stable = super::by_name(name)?.id;
    PINNED_IDS
        .iter()
        .position(|&id| id == stable)
        .map(|id| id as u16)
}

// e1d0e16f inserts one entry after CLEF_OMNI. This is a source ordinal,
// not the new stable ID. The old table (including UNKNOWN) stays intact.
const CLEF2_ORDINAL: u16 = 38;
const CLEF2_ID: u16 = 0x800f;

/// Translate the e1d0e16f enum without reinterpreting any older wire IDs.
pub fn from_upstream_e1d0e16f(id: u16) -> Option<&'static Architecture> {
    if id == CLEF2_ORDINAL {
        return by_id(CLEF2_ID);
    }
    from_upstream_4a32c88f(id - u16::from(id > CLEF2_ORDINAL))
}

/// Look up a source ordinal. A recognized name does not imply graph support.
pub fn upstream_id_e1d0e16f(name: &str) -> Option<u16> {
    if name == "clef2" {
        return Some(CLEF2_ORDINAL);
    }
    let old = upstream_id_4a32c88f(name)?;
    Some(old + u16::from(old >= CLEF2_ORDINAL))
}
