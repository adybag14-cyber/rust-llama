use super::*;
use crate::{GgufInitParams, LlamaContextParams};
use llama_model_runtime::{Input, NativeBatchToken, OutputSelection};
use std::ffi::CStr;

struct Metadata(*mut GgufContext);
impl Drop for Metadata {
    fn drop(&mut self) {
        unsafe { crate::gguf::gguf_free(self.0) };
    }
}

fn metadata() -> Metadata {
    let seed = include_bytes!("../../../fixtures/ffi/native-context-model.gguf");
    let parsed = Metadata(unsafe {
        crate::gguf::gguf_init_from_buffer(
            seed.as_ptr().cast(),
            seed.len(),
            GgufInitParams {
                no_alloc: 1,
                ctx: ptr::null_mut(),
            },
        )
    });
    assert!(!parsed.0.is_null());
    let result = Metadata(unsafe { crate::gguf::gguf_init_empty() });
    assert!(!result.0.is_null());
    unsafe { crate::gguf::gguf_set_kv(result.0, parsed.0) };
    result
}

struct CallbackState {
    tensors: Vec<*mut GgmlTensor>,
    failed: bool,
}
impl CallbackState {
    fn new() -> Self {
        Self {
            tensors: Vec::with_capacity(65),
            failed: false,
        }
    }
    fn pointer(&mut self) -> *mut c_void {
        (self as *mut Self).cast()
    }
    fn tensor(&self, name: &[u8]) -> *mut GgmlTensor {
        *self
            .tensors
            .iter()
            .find(|&&pointer| unsafe {
                CStr::from_ptr((*pointer).name.as_ptr()).to_bytes() == name
            })
            .expect("captured tensor name")
    }
}

unsafe extern "C" fn fill(pointer: *mut GgmlTensor, userdata: *mut c_void) {
    let state = unsafe { &mut *userdata.cast::<CallbackState>() };
    if pointer.is_null() || state.tensors.len() == state.tensors.capacity() {
        state.failed = true;
        return;
    }
    let tensor = unsafe { pointer.read() };
    if tensor.type_ != 0 || tensor.data.is_null() {
        state.failed = true;
        return;
    }
    let Some(count) = tensor.ne.iter().try_fold(1usize, |n, &d| {
        usize::try_from(d).ok().and_then(|d| n.checked_mul(d))
    }) else {
        state.failed = true;
        return;
    };
    if count > 16_777_216 {
        state.failed = true;
        return;
    }
    let name = unsafe { CStr::from_ptr(tensor.name.as_ptr()) }.to_bytes();
    let hash = name.iter().fold(1u32, |hash, &byte| {
        hash.wrapping_mul(33).wrapping_add(u32::from(byte))
    });
    for index in 0..count {
        let value = if name.ends_with(b".bias") {
            0.0
        } else if name.windows(4).any(|part| part == b"norm")
            || name.starts_with(b"rope_")
            || name.ends_with(b".scale")
            || name.ends_with(b".input_scale")
        {
            1.0
        } else {
            ((hash.wrapping_add((index as u32).wrapping_mul(17)) % 31) as i32 - 15) as f32 / 256.0
        };
        unsafe { tensor.data.cast::<f32>().add(index).write(value) };
    }
    state.tensors.push(pointer);
}

fn params() -> LlamaModelParams {
    LlamaModelParams {
        n_gpu_layers: 0,
        ..LlamaModelParams::default()
    }
}

fn model(metadata: &Metadata, state: &mut CallbackState) -> Box<ModelHandle> {
    let pointer = unsafe { initialize(metadata.0, Some(fill), state.pointer(), params()) }.unwrap();
    assert!(!state.failed);
    assert_eq!(state.tensors.len(), 65);
    unsafe { Box::from_raw(pointer) }
}

#[test]
fn retained_payloads_outlive_metadata_and_model_handle_and_preserve_context_cache() {
    let metadata = metadata();
    let mut state = CallbackState::new();
    let mut model = model(&metadata, &mut state);
    let user = model.data.user_model.get().unwrap();
    let buffer = Arc::downgrade(&user.arena.buffer);
    let rope: Vec<_> = state
        .tensors
        .iter()
        .copied()
        .filter(|&pointer| unsafe {
            CStr::from_ptr((*pointer).name.as_ptr()).to_bytes() == b"rope_freqs.weight"
        })
        .collect();
    assert_eq!(rope.len(), 2);
    assert_ne!(rope[0], rope[1]);
    let pointer = unsafe {
        crate::context::llama_init_from_model(
            &mut *model,
            LlamaContextParams {
                n_ctx: 64,
                n_batch: 16,
                n_ubatch: 4,
                n_threads: 1,
                n_threads_batch: 1,
                flash_attn_type: 0,
                kv_unified: 1,
                ..LlamaContextParams::default()
            },
        )
    };
    assert!(!pointer.is_null());
    let mut context = unsafe { Box::from_raw(pointer) };
    drop(metadata);
    drop(model);
    assert!(buffer.upgrade().is_some());
    let row = |position| NativeBatchToken {
        sequences: vec![0],
        position,
        input: Input::Token(2),
        output: OutputSelection::Logits,
    };
    assert_eq!(
        crate::context::execute_native_batch(&mut context, &[row(0)]).unwrap(),
        0
    );
    assert_eq!(context.decoder().unwrap().position_max(0).unwrap(), 0);
    let logits = unsafe { crate::context::llama_get_logits(&mut *context) };
    assert!(!logits.is_null());
    assert!(
        unsafe { std::slice::from_raw_parts(logits, 512) }
            .iter()
            .any(|&value| value != 0.0)
    );
    let output = unsafe { state.tensor(b"output.weight").read() };
    let count = output.ne.iter().product::<i64>() as usize;
    for index in 0..count {
        unsafe { output.data.cast::<f32>().add(index).write(0.0) };
    }
    assert_eq!(
        crate::context::execute_native_batch(&mut context, &[row(1)]).unwrap(),
        0
    );
    assert_eq!(context.decoder().unwrap().position_min(0).unwrap(), 0);
    assert_eq!(context.decoder().unwrap().position_max(0).unwrap(), 1);
    let logits = unsafe { crate::context::llama_get_logits(&mut *context) };
    assert!(
        unsafe { std::slice::from_raw_parts(logits, 512) }
            .iter()
            .all(|&value| value == 0.0)
    );
    drop(context);
    assert!(buffer.upgrade().is_none());
}

#[test]
fn invalid_retained_mutations_keep_failing_until_repaired() {
    let metadata = metadata();
    let mut state = CallbackState::new();
    let model = model(&metadata, &mut state);
    let before = model.data.current_model().unwrap();
    let scale = state.tensor(b"blk.0.attn_q.scale");
    unsafe { (*scale).data.cast::<f32>().write(f32::NAN) };
    assert!(model.data.current_model().is_err());
    assert!(model.data.current_model().is_err());
    unsafe { (*scale).data.cast::<f32>().write(1.0) };
    assert!(Arc::ptr_eq(&before, &model.data.current_model().unwrap()));
    unsafe { (*scale).op = 1 };
    assert!(model.data.current_model().is_err());
    unsafe {
        (*scale).op = 0;
        (*scale).flags |= 4
    };
    assert!(Arc::ptr_eq(&before, &model.data.current_model().unwrap()));
}

#[test]
fn invalid_typed_dimensions_and_original_layer_bound_precede_callbacks() {
    for case in 0..5 {
        let metadata = metadata();
        unsafe {
            match case {
                0 => {
                    crate::gguf::gguf_set_val_i32(metadata.0, c"llama.embedding_length".as_ptr(), 4)
                }
                1 => crate::gguf::gguf_set_val_u64(
                    metadata.0,
                    c"llama.attention.head_count".as_ptr(),
                    2,
                ),
                2 => crate::gguf::gguf_set_val_f64(
                    metadata.0,
                    c"llama.attention.layer_norm_rms_epsilon".as_ptr(),
                    0.00001,
                ),
                3 => crate::gguf::gguf_set_val_u32(metadata.0, c"llama.block_count".as_ptr(), 513),
                _ => crate::gguf::gguf_set_val_u32(
                    metadata.0,
                    c"llama.context_length".as_ptr(),
                    u32::MAX,
                ),
            }
        }
        let mut state = CallbackState::new();
        assert!(unsafe { initialize(metadata.0, Some(fill), state.pointer(), params()) }.is_err());
        assert!(state.tensors.is_empty());
        assert!(!state.failed);
    }
}

#[test]
fn public_user_factory_reports_checked_source_assertions() {
    for case in 0..3 {
        let metadata = metadata();
        let pointer = if case == 0 {
            ptr::null_mut()
        } else {
            let key = if case == 1 {
                c"llama.feed_forward_length"
            } else {
                c"llama.attention.head_count"
            };
            assert!(unsafe { crate::gguf::gguf_remove_key(metadata.0, key.as_ptr()) } >= 0);
            metadata.0
        };
        let before = unsafe { &*metadata.0 }.metadata().metadata_bytes().unwrap();
        let mut state = CallbackState::new();
        unsafe { crate::llama_rust_clear_error() };
        let result =
            unsafe { llama_model_init_from_user(pointer, Some(fill), state.pointer(), params()) };
        assert!(result.is_null());
        assert!(state.tensors.is_empty());
        assert!(!state.failed);
        assert!(
            !unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
                .to_bytes()
                .is_empty()
        );
        assert_eq!(
            before,
            unsafe { &*metadata.0 }.metadata().metadata_bytes().unwrap()
        );
    }
}

#[test]
fn wire_padding_budget_rejects_before_large_snapshot_allocation() {
    let metadata = metadata();
    unsafe {
        crate::gguf::gguf_set_val_u32(metadata.0, c"general.alignment".as_ptr(), 1_048_576);
        crate::gguf::gguf_set_val_u32(metadata.0, c"llama.block_count".as_ptr(), 80);
    }
    let source = unsafe { &*metadata.0 }.metadata();
    let owned = own_metadata(source).unwrap();
    let arena = Arena::new(plan_llama(source, &owned).unwrap()).unwrap();
    assert!(arena.buffer.len() < 4 * 1024 * 1024);
    let payload = unsafe { arena.buffer.snapshot() }.unwrap();
    let error = arena.files(&owned, &payload, 64).err().unwrap();
    assert!(error.contains("wire image exceeds"), "{error}");
}

#[test]
fn loaded_model_arena_promotion_keeps_one_owner_and_mutable_training_context() {
    let seed = include_bytes!("../../../fixtures/ffi/native-context-model.gguf");
    let files = GgufSet::from_bytes(seed.to_vec()).unwrap();
    // This exercises the loaded-image promotion seam without source files.
    let pointer = unsafe { crate::model::load_user_set(files, params(), false) }.unwrap();
    let model = unsafe { Box::from_raw(pointer) };
    let first = model.data.ensure_tensor_arena().unwrap();
    let addresses: Vec<_> = first.tensor_pointers().collect();
    assert!(!addresses.is_empty());
    assert!(Arc::ptr_eq(
        first,
        model.data.ensure_tensor_arena().unwrap()
    ));
    model.data.set_train_context(128).unwrap();
    assert_eq!(model.data.train_context(), 128);
    assert!(model.data.current_model().is_ok());
    assert_eq!(
        addresses,
        model
            .data
            .ensure_tensor_arena()
            .unwrap()
            .tensor_pointers()
            .collect::<Vec<_>>()
    );
}
