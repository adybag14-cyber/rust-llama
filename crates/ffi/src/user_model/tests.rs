//! Independent C consumer replay. Names, every descriptor, public size
//! getters, description and every requested logit are checked together.
use super::{callback::*, metadata::*, *};
use crate::batch::llama_batch_get_one;
use crate::context::*;
use crate::gguf::*;
use crate::model::*;
use crate::vocab::{llama_vocab_get_text, llama_vocab_n_tokens};
use std::mem::offset_of;

const TINY: &[u8] = include_bytes!("../../../../fixtures/ffi/native-context-model.gguf");
const PARAMS: GgufInitParams = GgufInitParams {
    no_alloc: 1,
    ctx: ptr::null_mut(),
};
fn error() -> String {
    unsafe { CStr::from_ptr(llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
struct Header(*mut GgufContext);
impl Drop for Header {
    fn drop(&mut self) {
        unsafe { gguf_free(self.0) }
    }
}
fn tiny() -> Header {
    let mut copy = TINY.to_vec();
    let p = unsafe { gguf_init_from_buffer(copy.as_ptr().cast(), copy.len(), PARAMS) };
    assert!(!p.is_null(), "{}", error());
    copy.fill(0xcc);
    Header(p)
}
fn empty(test_tokens: bool) -> Header {
    unsafe {
        let m = Header(gguf_init_empty());
        let p = m.0;
        assert!(!p.is_null());
        gguf_set_val_str(p, c"general.architecture".as_ptr(), c"llama".as_ptr());
        gguf_set_val_str(p, c"unused".as_ptr(), c"bad".as_ptr());
        gguf_set_val_u32(p, c"llama.vocab_size".as_ptr(), 2);
        assert_eq!(gguf_find_key(p, c"unused".as_ptr()), 1);
        assert_eq!(gguf_remove_key(p, c"unused".as_ptr()), 1);
        assert_eq!(gguf_remove_key(p, c"unused".as_ptr()), -1);
        gguf_set_val_u32(p, c"llama.embedding_length".as_ptr(), 256);
        gguf_set_val_u32(p, c"llama.vocab_size".as_ptr(), 128);
        assert_eq!(gguf_get_n_kv(p), 3);
        assert_eq!(gguf_find_key(p, c"llama.vocab_size".as_ptr()), 2);
        for (key, n) in [
            (c"llama.context_length", 256),
            (c"llama.block_count", 2),
            (c"llama.attention.head_count", 2),
            (c"llama.attention.head_count_kv", 2),
            (c"llama.feed_forward_length", 384),
        ] {
            gguf_set_val_u32(p, key.as_ptr(), n);
        }
        gguf_set_val_f32(p, c"llama.attention.layer_norm_rms_epsilon".as_ptr(), 1e-5);
        gguf_set_val_bool(p, c"llama.attention.causal".as_ptr(), 1);
        if test_tokens {
            gguf_set_val_str(p, c"tokenizer.ggml.model".as_ptr(), c"test".as_ptr());
            let strings = (0..128)
                .map(|i| CString::new(format!("t{i}")).unwrap())
                .collect::<Vec<_>>();
            let pointers = strings.iter().map(|s| s.as_ptr()).collect::<Vec<_>>();
            gguf_set_arr_str(
                p,
                c"tokenizer.ggml.tokens".as_ptr(),
                pointers.as_ptr(),
                pointers.len(),
            );
            let scores = [0f32; 128];
            gguf_set_arr_data(
                p,
                c"tokenizer.ggml.scores".as_ptr(),
                6,
                scores.as_ptr().cast(),
                scores.len(),
            );
        } else {
            gguf_set_val_str(p, c"tokenizer.ggml.model".as_ptr(), c"no_vocab".as_ptr());
        }
        m
    }
}
#[derive(Default)]
struct Trace {
    data: Vec<u8>,
    calls: i32,
    failed: bool,
}
impl Trace {
    fn word(&mut self, v: i32) {
        self.data.extend(v.to_le_bytes());
    }
}
// This intentionally does not use the runtime's normalization or conversion
// functions. It mirrors only the deterministic input generator, not the graph.
fn payload(name: &str, dtype: i32, count: i64) -> Vec<u8> {
    let mut seed = name.bytes().fold(1234u32, |s, x| {
        s.wrapping_mul(31).wrapping_add(u32::from(x))
    });
    let mut out = Vec::new();
    let rope = name.contains("rope");
    let norm = name.contains("norm.weight");
    for _ in 0..count {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let mag = ((seed >> 12) & 63) as u16;
        let sign = (seed as u16 & 1) << 15;
        match dtype {
            0 => {
                let v = if rope {
                    1.
                } else {
                    (f32::from(mag) - 32.) / 512. + if norm { 1. } else { 0. }
                };
                out.extend(v.to_le_bytes());
            }
            1 => out.extend(
                (if rope || norm {
                    0x3c00
                } else {
                    0x2600 + 8 * mag + sign
                })
                .to_le_bytes(),
            ),
            30 => out.extend(
                (if rope || norm {
                    0x3f80
                } else {
                    0x3d00 + mag + sign
                })
                .to_le_bytes(),
            ),
            _ => panic!("unexpected fixture dtype"),
        }
    }
    out
}
unsafe extern "C" fn fill(t: *mut GgmlTensor, user: *mut c_void) {
    let trace = unsafe { &mut *user.cast::<Trace>() };
    let completed = catch_unwind(AssertUnwindSafe(|| unsafe {
        let tensor = *t;
        let n = ggml_nelements(t);
        let bytes = ggml_nbytes(t);
        assert!(n > 0 && bytes > 0 && !tensor.buffer.is_null());
        assert!((tensor.data as usize).is_multiple_of(64));
        let name = CStr::from_ptr(ggml_get_name(t))
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            CStr::from_ptr(tensor.name.as_ptr()).to_bytes(),
            name.as_bytes()
        );
        for v in [tensor.dtype, tensor.flags, tensor.op, name.len() as i32] {
            trace.word(v);
        }
        trace.data.extend(name.as_bytes());
        for v in tensor.ne {
            trace.data.extend(v.to_le_bytes());
        }
        for v in tensor.nb {
            trace.data.extend(v.to_le_bytes());
        }
        trace.word(bytes as i32);
        trace.word(n as i32);
        let data = payload(&name, tensor.dtype, n);
        assert_eq!(data.len(), bytes);
        let cut = bytes / 2 + 1;
        ggml_backend_tensor_set(t, data.as_ptr().cast(), 0, cut);
        ggml_backend_tensor_set(t, data[cut..].as_ptr().cast(), cut, bytes - cut);
        let mut copy = vec![0u8; bytes];
        ggml_backend_tensor_get(t, copy.as_mut_ptr().cast(), 0, bytes);
        assert_eq!(copy, data);
        trace.calls += 1;
    }));
    trace.failed |= completed.is_err();
}
fn replay(meta: Header, reference: &[u8], none: bool) {
    let mut trace = Trace::default();
    unsafe {
        llama_rust_clear_error();
        let model = llama_model_init_from_user(
            meta.0.cast(),
            Some(fill),
            ptr::from_mut(&mut trace).cast(),
            LlamaModelParams::default(),
        );
        drop(meta);
        assert!(!trace.failed && !model.is_null(), "{}", error());
        assert_eq!(trace.calls, 65);
        let vocab = llama_model_get_vocab(model);
        let count = llama_vocab_n_tokens(vocab);
        if none {
            assert!(llama_vocab_get_text(vocab, 1).is_null());
            llama_rust_clear_error();
        }
        trace.word(count);
        trace.word(trace.calls);
        trace.data.extend(llama_model_size(model).to_le_bytes());
        trace.data.extend(llama_model_n_params(model).to_le_bytes());
        let mut desc = [0; 128];
        let len = llama_model_desc(model, desc.as_mut_ptr(), desc.len());
        trace.word(len);
        trace.data.extend(CStr::from_ptr(desc.as_ptr()).to_bytes());
        let ctx = llama_init_from_model(
            model,
            LlamaContextParams {
                n_ctx: 512,
                n_batch: 512,
                n_ubatch: 64,
                n_threads: 1,
                n_threads_batch: 1,
                type_k: 0,
                type_v: 0,
                flash_attn_type: 0,
                no_perf: 1,
                op_offload: 0,
                offload_kqv: 0,
                ..Default::default()
            },
        );
        assert!(!ctx.is_null(), "{}", error());
        llama_model_free(model);
        let mut total = 0;
        for len in [3, 1, 4] {
            let mut ids = (0..len)
                .map(|i| 1 + ((total + i) * 11 + 7) % (count - 2))
                .collect::<Vec<_>>();
            let mut requested = vec![1i8; len as usize];
            let mut batch = llama_batch_get_one(ids.as_mut_ptr(), len);
            batch.logits = requested.as_mut_ptr();
            assert_eq!(llama_decode(ctx, batch), 0, "{}", error());
            for i in 0..len {
                let logits = llama_get_logits_ith(ctx, i);
                assert!(!logits.is_null());
                let row = slice::from_raw_parts(logits, count as usize);
                for v in row {
                    trace.data.extend(v.to_le_bytes());
                }
                assert_eq!(llama_get_sampled_logits_count_ith(ctx, i), count as u32);
                let SamplingInput::Candidates(candidates) = sampling_values(ctx, i).unwrap() else {
                    panic!("missing sample candidates")
                };
                assert_eq!(candidates.len(), count as usize);
                assert_eq!(candidates[1].logit, *llama_get_logits_ith(ctx, i).add(1));
            }
            total += len;
        }
        llama_free(ctx);
    }
    assert_eq!(trace.data.len(), reference.len());
    assert_eq!(
        trace.data.iter().zip(reference).position(|(a, b)| a != b),
        None,
        "first differing byte"
    );
}

#[test]
fn frozen_user_struct_layout() {
    assert_eq!(size_of::<GgufInitParams>(), 16);
    assert_eq!(offset_of!(GgufInitParams, ctx), 8);
    assert_eq!(size_of::<GgmlTensor>(), 336);
    assert_eq!(offset_of!(GgmlTensor, ne), 16);
    assert_eq!(offset_of!(GgmlTensor, nb), 48);
    assert_eq!(offset_of!(GgmlTensor, flags), 148);
    assert_eq!(offset_of!(GgmlTensor, src), 152);
    assert_eq!(offset_of!(GgmlTensor, data), 248);
    assert_eq!(offset_of!(GgmlTensor, name), 256);
    assert_eq!(offset_of!(GgmlTensor, extra), 320);
}
#[test]
fn native_callback_order_types_payloads_and_outputs() {
    for (dtype, expected) in [
        (
            0,
            include_bytes!("../../../../fixtures/ffi/user-model/f32.bin"),
        ),
        (
            1,
            include_bytes!("../../../../fixtures/ffi/user-model/f16.bin"),
        ),
        (
            30,
            include_bytes!("../../../../fixtures/ffi/user-model/bf16.bin"),
        ),
    ] {
        let meta = tiny();
        if dtype != 0 {
            for name in [
                c"blk.0.attn_q.weight",
                c"blk.0.ffn_gate.weight",
                c"blk.0.ffn_down.weight",
                c"blk.1.attn_k.weight",
            ] {
                unsafe { gguf_set_tensor_type(meta.0, name.as_ptr(), dtype) };
            }
        }
        replay(meta, expected, false);
    }
}
#[test]
fn manual_gguf_test_and_no_vocab_models_have_full_output_rows() {
    let reference = if cfg!(target_env = "msvc") {
        include_bytes!("../../../../fixtures/ffi/user-model/manual-msvc.bin")
    } else {
        include_bytes!("../../../../fixtures/ffi/user-model/manual-gnu.bin")
    };
    replay(empty(true), reference, false);
    replay(empty(false), reference, true);
}
#[test]
fn virtual_vocabulary_load_requires_no_callback() {
    let m = tiny();
    unsafe {
        let p = LlamaModelParams {
            vocab_only: 1,
            ..Default::default()
        };
        let model = llama_model_init_from_user(m.0.cast(), None, ptr::null_mut(), p);
        assert!(!model.is_null(), "{}", error());
        drop(m);
        assert_eq!(llama_vocab_n_tokens(llama_model_get_vocab(model)), 512);
        assert_eq!(llama_model_n_params(model), 0);
        assert_eq!(llama_model_size(model), 0);
        llama_model_free(model);
    }
}
unsafe extern "C" fn out_of_range(t: *mut GgmlTensor, _: *mut c_void) {
    unsafe { ggml_backend_tensor_set(t, ptr::null(), usize::MAX, 1) };
}
unsafe extern "C" fn changed(t: *mut GgmlTensor, _: *mut c_void) {
    unsafe { (*t).ne[0] = 0 };
}
unsafe extern "C" fn differing(t: *mut GgmlTensor, user: *mut c_void) {
    unsafe {
        if CStr::from_ptr(ggml_get_name(t)).to_bytes() == b"rope_freqs.weight" {
            let value = &mut *user.cast::<f32>();
            *value += 1.;
            (*t).data.cast::<f32>().write(*value);
        }
    }
}
#[test]
fn invalid_handles_layout_mutation_and_bad_transfers_fail_closed() {
    let m = tiny();
    let mut value = 0f32;
    unsafe {
        let p = LlamaModelParams::default();
        let user = ptr::from_mut(&mut value).cast();
        for (set, needle) in [
            (None, "missing tensor callback"),
            (Some(changed as SetTensorData), "changed its descriptor"),
            (Some(out_of_range as SetTensorData), "transfer failed"),
            (Some(differing as SetTensorData), "factors differ"),
        ] {
            assert!(llama_model_init_from_user(m.0.cast(), set, user, p).is_null());
            assert!(error().contains(needle), "{}", error());
        }
        assert_eq!(value, 2.);
        assert!(
            llama_model_init_from_user(ptr::null_mut(), Some(fill), ptr::null_mut(), p).is_null()
        );
        assert!(gguf_init_from_buffer(TINY.as_ptr().cast(), 10, PARAMS).is_null());
        let mut ctx = ptr::null_mut();
        let mut cp = PARAMS;
        cp.ctx = &mut ctx;
        assert!(gguf_init_from_buffer(TINY.as_ptr().cast(), TINY.len(), cp).is_null());
        assert!(ctx.is_null());
        gguf_set_val_u32(m.0, c"llama.embedding_length".as_ptr(), 1 << 27);
        assert!(llama_model_init_from_user(m.0.cast(), Some(changed), user, p).is_null());
        assert!(
            error().contains("limit") || error().contains("dimension") || error().contains("size"),
            "{}",
            error()
        );
    }
}

#[test]
fn typed_setters_copy_payloads_and_keep_the_old_value_on_error() {
    unsafe {
        let m = Header(gguf_init_empty());
        let key = c"key".as_ptr();
        let mut data = [-1i32, 2, 3];
        gguf_set_arr_data(m.0, key, 5, data.as_ptr().cast(), 3);
        data.fill(0);
        gguf_set_arr_data(m.0, key, 9, data.as_ptr().cast(), 3);
        assert!(error().contains("invalid GGUF primitive"));
        gguf_set_arr_data(m.0, key, 4, ptr::null(), usize::MAX);
        gguf_set_arr_data(m.0, key, 4, ptr::null(), 1);
        gguf_set_val_bool(m.0, key, 2);
        assert_eq!(gguf_get_n_kv(m.0), 1);
        let borrow = get(m.0).unwrap();
        assert_eq!(
            borrow.value("key").unwrap().as_array().unwrap(),
            [
                llama_gguf::RawValue::I32(-1),
                llama_gguf::RawValue::I32(2),
                llama_gguf::RawValue::I32(3)
            ]
        );
        gguf_set_val_u32(m.0, key, 0);
        assert!(error().contains("during model construction"));
        drop(borrow);
        gguf_set_val_u32(m.0, key, 42);
        assert_eq!(get(m.0).unwrap().value("key").unwrap().as_u64(), Some(42));
        gguf_set_tensor_type(m.0, key, 0);
        assert!(error().contains("existing tensor"));
    }
}
