//! Frozen constructor metadata and exact original-provider rotary output words.

use super::*;

fn error() -> String {
    // SAFETY: copy the live thread-local diagnostic before another ABI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test exclusively owns the bounded context pool.
        let result = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 131_072,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!result.is_null(), "{}", error());
        Self(result)
    }
    fn used(&self) -> usize {
        // SAFETY: the context remains live and exclusively owned.
        unsafe { ggml_used_mem(self.0) }
    }
    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: all four dimensions stay live during construction.
        let result = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!result.is_null(), "{}", error());
        result
    }
    fn compute(&self, target: *mut GgmlTensor) -> i32 {
        // SAFETY: all descriptors and payload owners outlive graph execution.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, target);
            assert!(error().is_empty(), "{}", error());
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }
    fn rejection(&self, target: *mut GgmlTensor) -> String {
        // Graph expansion lowers raw parameters; payload-domain checks may
        // instead reject during compute. Neither path may execute successfully.
        // SAFETY: all descriptors and payload owners outlive both checked calls.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            // Successful ABI calls preserve the prior thread-local diagnostic.
            crate::llama_rust_clear_error();
            ggml_build_forward_expand(graph, target);
            let lowering_error = error();
            if !lowering_error.is_empty() {
                return lowering_error;
            }
            let status = ggml_graph_compute_with_ctx(self.0, graph, 1);
            let message = error();
            assert_ne!(status, 0, "invalid rotary graph executed successfully");
            assert!(!message.is_empty());
            message
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the sole owning handle and all borrows have ended.
        unsafe { ggml_free(self.0) }
    }
}

#[derive(Clone, Copy, Debug)]
enum Constructor {
    Basic,
    BasicInplace,
    Custom,
    CustomInplace,
    Ext,
    ExtInplace,
    Multi,
    MultiInplace,
    ExtBack,
    MultiBack,
}
const CONSTRUCTORS: [Constructor; 10] = [
    Constructor::Basic,
    Constructor::BasicInplace,
    Constructor::Custom,
    Constructor::CustomInplace,
    Constructor::Ext,
    Constructor::ExtInplace,
    Constructor::Multi,
    Constructor::MultiInplace,
    Constructor::ExtBack,
    Constructor::MultiBack,
];
struct Parameters {
    dimensions: i32,
    mode: i32,
    original_context: i32,
    floats: [f32; 6],
    sections: [i32; 4],
}
impl Parameters {
    fn defaults() -> Self {
        Self {
            dimensions: 4,
            mode: 0,
            original_context: 0,
            floats: [10_000.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            sections: [1, 1, 1, 1],
        }
    }
}
impl Constructor {
    fn inplace(self) -> bool {
        matches!(
            self,
            Self::BasicInplace | Self::CustomInplace | Self::ExtInplace | Self::MultiInplace
        )
    }
    fn multi(self) -> bool {
        matches!(self, Self::Multi | Self::MultiInplace | Self::MultiBack)
    }
    fn factors(self) -> bool {
        !matches!(
            self,
            Self::Basic | Self::BasicInplace | Self::Custom | Self::CustomInplace
        )
    }
    fn backward(self) -> bool {
        matches!(self, Self::ExtBack | Self::MultiBack)
    }
    unsafe fn call(
        self,
        context: &Context,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        c: *mut GgmlTensor,
        p: &Parameters,
    ) -> *mut GgmlTensor {
        let [base, scale, extension, attention, fast, slow] = p.floats;
        // SAFETY: the caller supplies live descriptors; sections stay live
        // through the selected exported call and execution admission is separate.
        unsafe {
            match self {
                Self::Basic => ggml_rope(context.0, a, b, p.dimensions, p.mode),
                Self::BasicInplace => ggml_rope_inplace(context.0, a, b, p.dimensions, p.mode),
                Self::Custom => ggml_rope_custom(
                    context.0,
                    a,
                    b,
                    p.dimensions,
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::CustomInplace => ggml_rope_custom_inplace(
                    context.0,
                    a,
                    b,
                    p.dimensions,
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::Ext => ggml_rope_ext(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::ExtInplace => ggml_rope_ext_inplace(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::Multi => ggml_rope_multi(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.sections.as_ptr(),
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::MultiInplace => ggml_rope_multi_inplace(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.sections.as_ptr(),
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::ExtBack => ggml_rope_ext_back(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
                Self::MultiBack => ggml_rope_multi_back(
                    context.0,
                    a,
                    b,
                    c,
                    p.dimensions,
                    p.sections.as_ptr(),
                    p.mode,
                    p.original_context,
                    base,
                    scale,
                    extension,
                    attention,
                    fast,
                    slow,
                ),
            }
        }
    }
}

#[test]
fn all_ten_constructors_preserve_metadata_admission_and_raw_words() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        for constructor in CONSTRUCTORS {
            // BF16 is legal duplicate/view metadata, not an executable RoPE dtype.
            let mut source = GgmlTensor {
                type_: 30,
                ne: [8, 2, 1, 1],
                nb: [2, 16, 32, 32],
                flags: 15,
                ..GgmlTensor::default()
            };
            source.name[..7].copy_from_slice(&[119, 101, 105, 103, 104, 116, 115]);
            let mut positions = GgmlTensor {
                type_: 26,
                ne: [if constructor.multi() { 4 } else { 1 }, 1, 1, 1],
                nb: [usize::MAX; 4],
                ..GgmlTensor::default()
            };
            let mut factors = GgmlTensor {
                type_: 0,
                ne: [3, 2, 1, 1],
                nb: [usize::MAX; 4],
                ..GgmlTensor::default()
            };
            let before = [source, positions, factors];
            let p = Parameters {
                dimensions: -5,
                mode: if constructor.multi() { 72 } else { 6 },
                original_context: i32::MIN,
                floats: [
                    0x8000_0000,
                    0x7f80_0000,
                    0xff80_0000,
                    0x7fc0_1234,
                    0xff80_0001,
                    0x3f00_0000,
                ]
                .map(f32::from_bits),
                sections: [-1, i32::MIN, 2, i32::MAX],
            };
            // SAFETY: only live metadata is read; no input payload is required.
            unsafe {
                let result =
                    constructor.call(&context, &mut source, &mut positions, &mut factors, &p);
                assert!(!result.is_null(), "{constructor:?}: {}", error());
                let value = &*result;
                assert_eq!(
                    (value.type_, value.ne, value.nb),
                    (30, source.ne, source.nb)
                );
                assert_eq!(value.op, if constructor.backward() { 49 } else { 48 });
                assert_eq!(value.flags, 0);
                assert!(value.buffer.is_null());
                assert_eq!(value.src[0], &mut source as *mut _);
                assert_eq!(value.src[1], &mut positions as *mut _);
                assert_eq!(
                    value.src[2],
                    if constructor.factors() {
                        &mut factors
                    } else {
                        ptr::null_mut()
                    }
                );
                assert!(value.src[3..].iter().all(|source| source.is_null()));
                assert_eq!(value.data.is_null(), no_alloc || constructor.inplace());
                assert_eq!(
                    value.view_src,
                    if constructor.inplace() {
                        &mut source
                    } else {
                        ptr::null_mut()
                    }
                );
                assert_eq!(value.view_offs, 0);
                assert_eq!(
                    CStr::from_ptr(value.name.as_ptr()).to_bytes(),
                    if constructor.inplace() {
                        &b"weights (view)"[..]
                    } else {
                        &b""[..]
                    }
                );
                let mut expected = [0; 16];
                expected[1] = -5;
                expected[2] = p.mode;
                let basic = matches!(constructor, Constructor::Basic | Constructor::BasicInplace);
                expected[4] = if basic { 0 } else { i32::MIN };
                let floats = if basic {
                    Parameters::defaults().floats
                } else {
                    p.floats
                };
                for (word, number) in expected[5..11].iter_mut().zip(floats) {
                    *word = number.to_bits() as i32;
                }
                if constructor.multi() {
                    expected[11..15].copy_from_slice(&p.sections);
                }
                assert_eq!(value.op_params, expected);
            }
            assert_eq!([source, positions, factors], before);
        }
    }
}

#[test]
fn inplace_variants_keep_canonical_alias_without_payload_mutation() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut payload = [-99.0_f32, -98.0, 1.0, 2.0, 3.0, 4.0, 97.0, 98.0];
        let original_payload = payload;
        let mut base = GgmlTensor {
            type_: 0,
            ne: [8, 1, 1, 1],
            nb: [4, 32, 32, 32],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let mut source = GgmlTensor {
            type_: 0,
            ne: [4, 1, 1, 1],
            nb: [4, 40, 40, 40],
            flags: 15,
            view_src: &mut base,
            view_offs: 8,
            data: payload.as_mut_ptr().wrapping_add(2).cast(),
            ..GgmlTensor::default()
        };
        source.name[..4].copy_from_slice(&[118, 105, 101, 119]);
        let original = [base, source];
        for constructor in CONSTRUCTORS.into_iter().filter(|value| value.inplace()) {
            let mut p = Parameters::defaults();
            p.mode = if constructor.multi() { 8 } else { 0 };
            let mut positions = GgmlTensor {
                type_: 26,
                ne: [if constructor.multi() { 4 } else { 1 }, 1, 1, 1],
                ..GgmlTensor::default()
            };
            // SAFETY: canonical owner and every descriptor remain live.
            unsafe {
                let result =
                    constructor.call(&context, &mut source, &mut positions, ptr::null_mut(), &p);
                assert!(!result.is_null(), "{}", error());
                let value = &*result;
                assert_eq!(value.view_src, &mut base as *mut _);
                assert_eq!(value.view_offs, 8);
                assert_eq!(value.data, source.data);
                assert_eq!(value.nb, source.nb);
                assert_eq!(value.src[0], &mut source as *mut _);
                assert_eq!(value.flags, 0);
                assert_eq!(
                    CStr::from_ptr(value.name.as_ptr()).to_bytes(),
                    b"view (view)"
                );
                let nested =
                    constructor.call(&context, result, &mut positions, ptr::null_mut(), &p);
                assert!(!nested.is_null(), "{}", error());
                let nested_value = &*nested;
                assert_eq!(nested_value.view_src, &mut base as *mut _);
                assert_eq!(nested_value.view_offs, 8);
                assert_eq!(nested_value.data, source.data);
                assert_eq!(nested_value.src[0], result);
            }
        }
        assert_eq!([base, source], original);
        assert_eq!(payload, original_payload);
    }
}

#[test]
fn signed_factor_length_and_conditional_sections_follow_the_source() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 0,
        ne: [4, 1, 1, 1],
        ..GgmlTensor::default()
    };
    let mut positions = GgmlTensor {
        type_: 26,
        ne: [1; 4],
        ..GgmlTensor::default()
    };
    let mut factors = GgmlTensor {
        type_: 0,
        ne: [-2, -7, 0, 9],
        ..GgmlTensor::default()
    };
    let mut p = Parameters::defaults();
    p.dimensions = -5;
    // SAFETY: only c.type/c.ne[0] are read. C's signed -5/2 is -2.
    unsafe {
        assert!(
            !Constructor::Ext
                .call(&context, &mut source, &mut positions, &mut factors, &p)
                .is_null(),
            "{}",
            error()
        );
        factors.ne[0] = -3;
        let before = context.used();
        assert!(
            Constructor::Ext
                .call(&context, &mut source, &mut positions, &mut factors, &p)
                .is_null()
        );
        assert!(error().contains("frequency factors"));
        assert_eq!(context.used(), before);
        // The nonmulti source branch ignores sections; this live pointer
        // deliberately supplies only one word, not four readable words.
        let ignored = i32::MAX;
        let result = ggml_rope_multi(
            context.0,
            &mut source,
            &mut positions,
            ptr::null_mut(),
            4,
            &ignored,
            0,
            0,
            10_000.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        );
        assert!(!result.is_null(), "{}", error());
        assert_eq!((&*result).op_params[11..15], [0; 4]);
        positions.ne[0] = 4;
        let result = ggml_rope_multi(
            context.0,
            &mut source,
            &mut positions,
            ptr::null_mut(),
            4,
            ptr::null(),
            8,
            0,
            10_000.0,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        );
        assert!(!result.is_null(), "{}", error());
        assert_eq!((&*result).op_params[11..15], [0; 4]);
    }
}

#[test]
fn source_constructor_errors_precede_pool_or_descriptor_mutation() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        for case in 0..8 {
            let mut source = GgmlTensor {
                type_: 0,
                ne: [4, 1, 1, 1],
                nb: [4, 16, 16, 16],
                ..GgmlTensor::default()
            };
            let mut positions = GgmlTensor {
                type_: 26,
                ne: [1; 4],
                ..GgmlTensor::default()
            };
            let mut factors = GgmlTensor {
                type_: 0,
                ne: [2, 1, 1, 1],
                ..GgmlTensor::default()
            };
            let mut p = Parameters::defaults();
            match case {
                0 => p.mode = 1,
                1 => positions.type_ = 0,
                2 => positions.ne[1] = 2,
                3 => positions.ne[0] = 2,
                4 => p.mode = 8,
                5 => factors.type_ = 30,
                6 => factors.ne[0] = 1,
                7 => {
                    p.mode = 8;
                    source.ne[2] = i64::MAX;
                }
                _ => unreachable!(),
            }
            let before = [source, positions, factors];
            let used = context.used();
            // SAFETY: failed construction reads only live metadata.
            unsafe {
                assert!(
                    Constructor::ExtInplace
                        .call(&context, &mut source, &mut positions, &mut factors, &p)
                        .is_null(),
                    "case {case}"
                );
                assert!(error().contains("rotary"), "case {case}: {}", error());
            }
            assert_eq!(context.used(), used);
            assert_eq!([source, positions, factors], before);
        }
    }
}

#[test]
fn metadata_success_does_not_relax_execution_only_rejections() {
    for case in 0..8 {
        let context = Context::new(false);
        let source = context.tensor(0, [8, 1, 1, 1]);
        let positions = context.tensor(26, [if case == 7 { 4 } else { 1 }, 1, 1, 1]);
        let mut p = Parameters::defaults();
        match case {
            0 => p.mode = 6,
            1 => p.dimensions = -1,
            2 => p.original_context = -1,
            3 => p.dimensions = 3,
            4 => p.dimensions = 10,
            5 => p.floats[0] = f32::from_bits(0x7fc0_1234),
            6 => p.floats[3] = f32::INFINITY,
            7 => {
                p.mode = 8;
                p.sections[0] = -1;
            }
            _ => unreachable!(),
        }
        // SAFETY: fresh typed tensors own all written payload bytes.
        unsafe {
            ptr::write_bytes((*source).data, 0, ggml_nbytes(source));
            ptr::write_bytes((*positions).data, 0, ggml_nbytes(positions));
            let constructor = if case == 7 {
                Constructor::Multi
            } else {
                Constructor::Ext
            };
            let result = constructor.call(&context, source, positions, ptr::null_mut(), &p);
            assert!(!result.is_null(), "case {case}: {}", error());
            let message = context.rejection(result);
            let expected = match case {
                0 => "unsupported rotary mode",
                1 | 2 | 7 => "negative operation index or size",
                3 | 4 => {
                    "RoPE needs positive even dimensions, even width/offset and a contained rotation"
                }
                5 | 6 => "RoPE frequency parameters are outside the finite domain",
                _ => unreachable!(),
            };
            assert!(message.contains(expected), "case {case}: {message}");
            assert_eq!(
                std::slice::from_raw_parts((*source).data.cast::<u8>(), 32),
                &[0; 32]
            );
        }
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
mod original_outputs {
    use super::*;
    use std::collections::BTreeSet;

    #[cfg(target_os = "windows")]
    const FORWARD: &[u8] =
        include_bytes!("../../tensor/tests/fixtures/rope-forward/msvc/rope-forward-reference.bin");
    #[cfg(target_os = "linux")]
    const FORWARD: &[u8] =
        include_bytes!("../../tensor/tests/fixtures/rope-forward/gnu/rope-forward-reference.bin");
    #[cfg(target_os = "windows")]
    const BACKWARD: &[u8] =
        include_bytes!("../../tensor/tests/fixtures/rope-back/msvc/rope-back-reference.bin");
    #[cfg(target_os = "linux")]
    const BACKWARD: &[u8] =
        include_bytes!("../../tensor/tests/fixtures/rope-back/gnu/rope-back-reference.bin");

    struct Reader {
        bytes: &'static [u8],
        at: usize,
    }
    struct Fixture {
        kind: i32,
        ne: [i64; 4],
        nb: [usize; 4],
        bytes: &'static [u8],
    }
    impl Reader {
        fn take(&mut self, count: usize) -> &'static [u8] {
            let result = &self.bytes[self.at..self.at + count];
            self.at += count;
            result
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn wide(&mut self) -> usize {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
                .try_into()
                .unwrap()
        }
        fn string(&mut self) -> &'static str {
            let count = self.u32() as usize;
            std::str::from_utf8(self.take(count)).unwrap()
        }
        fn tensor(&mut self) -> Fixture {
            let kind = self.u32() as i32;
            let ne = std::array::from_fn(|_| self.wide().try_into().unwrap());
            let nb = std::array::from_fn(|_| self.wide());
            let count = self.wide();
            Fixture {
                kind,
                ne,
                nb,
                bytes: self.take(count),
            }
        }
    }

    fn run_original(bytes: &'static [u8], backward: bool) -> usize {
        let mut reader = Reader { bytes, at: 0 };
        assert_eq!(
            reader.take(8),
            if backward { b"GGRB0001" } else { b"GGRF0001" }
        );
        assert_eq!(reader.u32(), 780);
        let mut selected = BTreeSet::new();
        let mut executions = 0;
        for _ in 0..780 {
            let name = reader.string();
            assert_eq!(
                reader.string(),
                if backward {
                    "rope_back"
                } else {
                    "rope_forward"
                }
            );
            assert!(matches!(reader.u32(), 1 | 3));
            assert_eq!(reader.u32(), 16);
            let raw: [usize; 16] = std::array::from_fn(|_| reader.wide());
            let count = reader.u32();
            assert!(matches!(count, 2 | 3));
            let inputs = (0..count).map(|_| reader.tensor()).collect::<Vec<_>>();
            let expected = reader.tensor();
            if !selected.insert((raw[1], inputs[0].kind, count)) {
                continue;
            }
            // Select one small original case per mode/dtype/factor group.
            // The full tensor-layer fixture suites continue unchanged.
            assert!(name.contains("_d4_layout0_profile0_"), "{name}");
            assert_eq!(&raw[13..], &[0, 1, 0]);
            assert_eq!(
                &raw[2..9],
                &[
                    0,
                    10_000.0_f32.to_bits() as usize,
                    1.0_f32.to_bits() as usize,
                    0,
                    1.0_f32.to_bits() as usize,
                    0,
                    0
                ]
            );
            let p = Parameters {
                dimensions: raw[0].try_into().unwrap(),
                mode: raw[1].try_into().unwrap(),
                original_context: raw[2].try_into().unwrap(),
                floats: std::array::from_fn(|i| f32::from_bits(raw[i + 3].try_into().unwrap())),
                sections: std::array::from_fn(|i| raw[i + 9].try_into().unwrap()),
            };
            for constructor in CONSTRUCTORS {
                if constructor.backward() != backward
                    || constructor.multi() != (p.mode & 8 != 0)
                    || (!constructor.factors() && count == 3)
                {
                    continue;
                }
                let context = Context::new(false);
                let mut sources = Vec::new();
                for input in &inputs {
                    let tensor = context.tensor(input.kind, input.ne);
                    // SAFETY: selected inputs have dense payload spans;
                    // singleton trailing strides may contain original padding.
                    unsafe {
                        assert_eq!(ggml_nbytes(tensor), input.bytes.len());
                        (*tensor).nb = input.nb;
                        ptr::copy_nonoverlapping(
                            input.bytes.as_ptr(),
                            (*tensor).data.cast(),
                            input.bytes.len(),
                        );
                        ggml_set_name(tensor, c"rope_input".as_ptr());
                    }
                    sources.push(tensor);
                }
                let factor = sources.get(2).copied().unwrap_or(ptr::null_mut());
                // SAFETY: the context retains every descriptor and payload
                // through construction and one public single-worker execution.
                unsafe {
                    let before = sources.iter().map(|&value| *value).collect::<Vec<_>>();
                    let result = constructor.call(&context, sources[0], sources[1], factor, &p);
                    assert!(!result.is_null(), "{name}/{constructor:?}: {}", error());
                    assert_eq!(
                        context.compute(result),
                        0,
                        "{name}/{constructor:?}: {}",
                        error()
                    );
                    let value = &*result;
                    assert_eq!(
                        (value.type_, value.ne, value.nb),
                        (expected.kind, expected.ne, expected.nb)
                    );
                    assert_eq!(
                        std::slice::from_raw_parts(value.data.cast::<u8>(), expected.bytes.len()),
                        expected.bytes,
                        "{name}/{constructor:?}"
                    );
                    assert_eq!(value.data == (*sources[0]).data, constructor.inplace());
                    for (index, (&source, original)) in sources.iter().zip(&inputs).enumerate() {
                        assert_eq!(*source, before[index]);
                        let wanted = if index == 0 && constructor.inplace() {
                            expected.bytes
                        } else {
                            original.bytes
                        };
                        assert_eq!(
                            std::slice::from_raw_parts((*source).data.cast::<u8>(), wanted.len()),
                            wanted,
                            "{name}/{constructor:?} input {index}"
                        );
                    }
                }
                executions += 1;
            }
        }
        assert_eq!(reader.at, bytes.len());
        assert_eq!(selected.len(), 20);
        executions
    }

    #[test]
    fn forward_wrappers_match_56_independent_original_f32_f16_results() {
        assert_eq!(run_original(FORWARD, false), 56);
    }
    #[test]
    fn backward_wrappers_match_20_independent_original_f32_f16_results() {
        assert_eq!(run_original(BACKWARD, true), 20);
    }
}
