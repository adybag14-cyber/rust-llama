//! Preserve the frozen wire IDs while admitting separately versioned
//! operations. Registry membership does not imply execution support.
/// Wire dialect for external numeric operation IDs. The same raw integer
/// can denote different kernels after an upstream major-version update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpDialect {
    FrozenZip,
    /// ggml-org/llama.cpp 4a32c88fe947583bd873da67a441138944e690a8.
    Upstream4a32c88f,
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum OpCode {
    NONE = 0,
    DUP = 1,
    ADD = 2,
    ADD_ID = 3,
    ADD1 = 4,
    ACC = 5,
    SUB = 6,
    MUL = 7,
    DIV = 8,
    SQR = 9,
    SQRT = 10,
    LOG = 11,
    SIN = 12,
    COS = 13,
    SUM = 14,
    SUM_ROWS = 15,
    CUMSUM = 16,
    MEAN = 17,
    ARGMAX = 18,
    COUNT_EQUAL = 19,
    REPEAT = 20,
    REPEAT_BACK = 21,
    CONCAT = 22,
    SILU_BACK = 23,
    NORM = 24,
    RMS_NORM = 25,
    RMS_NORM_BACK = 26,
    GROUP_NORM = 27,
    L2_NORM = 28,
    MUL_MAT = 29,
    MUL_MAT_ID = 30,
    OUT_PROD = 31,
    SCALE = 32,
    SET = 33,
    CPY = 34,
    CONT = 35,
    RESHAPE = 36,
    VIEW = 37,
    PERMUTE = 38,
    TRANSPOSE = 39,
    GET_ROWS = 40,
    GET_ROWS_BACK = 41,
    SET_ROWS = 42,
    DIAG = 43,
    DIAG_MASK_INF = 44,
    DIAG_MASK_ZERO = 45,
    SOFT_MAX = 46,
    SOFT_MAX_BACK = 47,
    ROPE = 48,
    ROPE_BACK = 49,
    CLAMP = 50,
    CONV_TRANSPOSE_1D = 51,
    IM2COL = 52,
    IM2COL_BACK = 53,
    IM2COL_3D = 54,
    COL2IM_1D = 55,
    CONV_2D = 56,
    CONV_3D = 57,
    CONV_2D_DW = 58,
    CONV_TRANSPOSE_2D = 59,
    POOL_1D = 60,
    POOL_2D = 61,
    POOL_2D_BACK = 62,
    UPSCALE = 63,
    PAD = 64,
    PAD_REFLECT_1D = 65,
    ROLL = 66,
    ARANGE = 67,
    TIMESTEP_EMBEDDING = 68,
    ARGSORT = 69,
    TOP_K = 70,
    LEAKY_RELU = 71,
    TRI = 72,
    FILL = 73,
    FLASH_ATTN_EXT = 74,
    FLASH_ATTN_BACK = 75,
    SSM_CONV = 76,
    SSM_SCAN = 77,
    WIN_PART = 78,
    WIN_UNPART = 79,
    GET_REL_POS = 80,
    ADD_REL_POS = 81,
    RWKV_WKV6 = 82,
    GATED_LINEAR_ATTN = 83,
    RWKV_WKV7 = 84,
    SOLVE_TRI = 85,
    GATED_DELTA_NET = 86,
    LIGHTNING_INDEXER = 87,
    DSV4_HC_COMB = 88,
    DSV4_HC_PRE = 89,
    DSV4_HC_POST = 90,
    TOP_K_MASK = 91,
    UNARY = 92,
    MAP_CUSTOM1 = 93,
    MAP_CUSTOM2 = 94,
    MAP_CUSTOM3 = 95,
    CUSTOM = 96,
    CROSS_ENTROPY_LOSS = 97,
    CROSS_ENTROPY_LOSS_BACK = 98,
    OPT_STEP_ADAMW = 99,
    OPT_STEP_SGD = 100,
    GLU = 101,
    // Rust-only tags. Use wire_id with an explicit dialect for serialization.
    SLEEP = 0x8000_0000,
    SIGMOID_BACK = 0x8000_0001,
}

impl OpCode {
    /// The original ZIP registry. Newer operators are deliberately not
    /// appended to this list or assigned existing legacy numbers.
    pub const ALL: [Self; 102] = [
        Self::NONE,
        Self::DUP,
        Self::ADD,
        Self::ADD_ID,
        Self::ADD1,
        Self::ACC,
        Self::SUB,
        Self::MUL,
        Self::DIV,
        Self::SQR,
        Self::SQRT,
        Self::LOG,
        Self::SIN,
        Self::COS,
        Self::SUM,
        Self::SUM_ROWS,
        Self::CUMSUM,
        Self::MEAN,
        Self::ARGMAX,
        Self::COUNT_EQUAL,
        Self::REPEAT,
        Self::REPEAT_BACK,
        Self::CONCAT,
        Self::SILU_BACK,
        Self::NORM,
        Self::RMS_NORM,
        Self::RMS_NORM_BACK,
        Self::GROUP_NORM,
        Self::L2_NORM,
        Self::MUL_MAT,
        Self::MUL_MAT_ID,
        Self::OUT_PROD,
        Self::SCALE,
        Self::SET,
        Self::CPY,
        Self::CONT,
        Self::RESHAPE,
        Self::VIEW,
        Self::PERMUTE,
        Self::TRANSPOSE,
        Self::GET_ROWS,
        Self::GET_ROWS_BACK,
        Self::SET_ROWS,
        Self::DIAG,
        Self::DIAG_MASK_INF,
        Self::DIAG_MASK_ZERO,
        Self::SOFT_MAX,
        Self::SOFT_MAX_BACK,
        Self::ROPE,
        Self::ROPE_BACK,
        Self::CLAMP,
        Self::CONV_TRANSPOSE_1D,
        Self::IM2COL,
        Self::IM2COL_BACK,
        Self::IM2COL_3D,
        Self::COL2IM_1D,
        Self::CONV_2D,
        Self::CONV_3D,
        Self::CONV_2D_DW,
        Self::CONV_TRANSPOSE_2D,
        Self::POOL_1D,
        Self::POOL_2D,
        Self::POOL_2D_BACK,
        Self::UPSCALE,
        Self::PAD,
        Self::PAD_REFLECT_1D,
        Self::ROLL,
        Self::ARANGE,
        Self::TIMESTEP_EMBEDDING,
        Self::ARGSORT,
        Self::TOP_K,
        Self::LEAKY_RELU,
        Self::TRI,
        Self::FILL,
        Self::FLASH_ATTN_EXT,
        Self::FLASH_ATTN_BACK,
        Self::SSM_CONV,
        Self::SSM_SCAN,
        Self::WIN_PART,
        Self::WIN_UNPART,
        Self::GET_REL_POS,
        Self::ADD_REL_POS,
        Self::RWKV_WKV6,
        Self::GATED_LINEAR_ATTN,
        Self::RWKV_WKV7,
        Self::SOLVE_TRI,
        Self::GATED_DELTA_NET,
        Self::LIGHTNING_INDEXER,
        Self::DSV4_HC_COMB,
        Self::DSV4_HC_PRE,
        Self::DSV4_HC_POST,
        Self::TOP_K_MASK,
        Self::UNARY,
        Self::MAP_CUSTOM1,
        Self::MAP_CUSTOM2,
        Self::MAP_CUSTOM3,
        Self::CUSTOM,
        Self::CROSS_ENTROPY_LOSS,
        Self::CROSS_ENTROPY_LOSS_BACK,
        Self::OPT_STEP_ADAMW,
        Self::OPT_STEP_SGD,
        Self::GLU,
    ];
    /// Internal discriminant. Frozen operations retain their historical
    /// numbers. Additional operations use non-wire tags above the high bit.
    pub const fn id(self) -> u32 {
        self as u32
    }
    /// Decode a legacy frozen ZIP ID, never an upstream ordinal.
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.id() == id)
    }
    /// Convert to an external ID without accidentally mapping a removed op
    /// to its new occupant. The pin removes ADD1 and both DIAG_MASK variants.
    pub const fn wire_id(self, dialect: OpDialect) -> Option<u32> {
        match dialect {
            OpDialect::FrozenZip => match self {
                Self::SLEEP | Self::SIGMOID_BACK => None,
                _ => Some(self.id()),
            },
            OpDialect::Upstream4a32c88f => match self {
                Self::ADD1 | Self::DIAG_MASK_INF | Self::DIAG_MASK_ZERO => None,
                Self::SLEEP => Some(99),
                Self::SIGMOID_BACK => Some(100),
                _ => match self.id() {
                    0..=3 => Some(self.id()),
                    5..=43 => Some(self.id() - 1),
                    46..=101 => Some(self.id() - 3),
                    _ => None,
                },
            },
        }
    }
    pub fn from_wire_id(dialect: OpDialect, id: u32) -> Option<Self> {
        match dialect {
            OpDialect::FrozenZip => Self::from_id(id),
            OpDialect::Upstream4a32c88f => match id {
                0..=3 => Self::from_id(id),
                4..=42 => Self::from_id(id + 1),
                43..=98 => Self::from_id(id + 3),
                99 => Some(Self::SLEEP),
                100 => Some(Self::SIGMOID_BACK),
                _ => None,
            },
        }
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum UnaryOp {
    ABS = 0,
    SGN = 1,
    NEG = 2,
    STEP = 3,
    TANH = 4,
    ELU = 5,
    RELU = 6,
    SIGMOID = 7,
    GELU = 8,
    GELU_QUICK = 9,
    SILU = 10,
    HARDSWISH = 11,
    HARDSIGMOID = 12,
    EXP = 13,
    EXPM1 = 14,
    SOFTPLUS = 15,
    GELU_ERF = 16,
    XIELU = 17,
    FLOOR = 18,
    CEIL = 19,
    ROUND = 20,
    TRUNC = 21,
}

impl UnaryOp {
    pub const ALL: [Self; 22] = [
        Self::ABS,
        Self::SGN,
        Self::NEG,
        Self::STEP,
        Self::TANH,
        Self::ELU,
        Self::RELU,
        Self::SIGMOID,
        Self::GELU,
        Self::GELU_QUICK,
        Self::SILU,
        Self::HARDSWISH,
        Self::HARDSIGMOID,
        Self::EXP,
        Self::EXPM1,
        Self::SOFTPLUS,
        Self::GELU_ERF,
        Self::XIELU,
        Self::FLOOR,
        Self::CEIL,
        Self::ROUND,
        Self::TRUNC,
    ];
    pub const fn id(self) -> u32 {
        self as u32
    }
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.id() == id)
    }
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GluOp {
    REGLU = 0,
    GEGLU = 1,
    SWIGLU = 2,
    SWIGLU_OAI = 3,
    GEGLU_ERF = 4,
    GEGLU_QUICK = 5,
    SWIGLU_CLAMP = 6,
}

impl GluOp {
    pub const ALL: [Self; 7] = [
        Self::REGLU,
        Self::GEGLU,
        Self::SWIGLU,
        Self::SWIGLU_OAI,
        Self::GEGLU_ERF,
        Self::GEGLU_QUICK,
        Self::SWIGLU_CLAMP,
    ];
    pub const fn id(self) -> u32 {
        self as u32
    }
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.id() == id)
    }
}
