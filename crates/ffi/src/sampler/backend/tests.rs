//! Digests of independent frozen C++ captures. See BACKEND_SAMPLING.md.
use super::*;
use crate::context::*;
use llama_conformance::digest::sha256;
use std::path::Path;

#[cfg(target_env = "msvc")]
const ROWS: [&str; 11] = [
    "13f2486642af9447c49c8da1052b36f59b42c7a7102a13849070d9e3f40e0ac2",
    "3f0eb3f681b997bd5f40c907d3566d76d3ef7cf5e1d0f2d62c23e053fea537c3",
    "48f6d01af76f211aa8760a6be61174e16a074b8a1a25d9a94d2e81d5c3352c25",
    "04fa624fdb37d5ae1cdd7d654c0920110024a60d62463135abcb64a084e694c7",
    "5b7547cfc9358d0b89a0a7db9c6f18bf596699097b8f60ea8cc03a9bead5fd32",
    "3044f03410afd56fa1b6f880dcb2c23798f116f3130e437d6df9508bad02ab6e",
    "8a29d3824a918eeb7ecaca5199c0327604b329393f78db6207b8f7a1eb7b60e2",
    "67e6715381131a718900e11210183937f9c3ba556aed87e1a98893042b38a20c",
    "a6f0c5e9e82425a527a62c7e00b84cd84578ce997e03bbe293d551c7cb63d967",
    "debe2dd508a30902d72383994d698cfdbb65069b7a18bb8b0b73232e34e3b238",
    "8e1d9ea384b65ac174b124eb57e6bb7f4f4b378ca6658749611370245974ec9a",
];

#[cfg(target_env = "gnu")]
const ROWS: [&str; 11] = [
    "13f2486642af9447c49c8da1052b36f59b42c7a7102a13849070d9e3f40e0ac2",
    "2b6bd3bf52c250485185defe2763608c062081451476204bc651fb5549e42760",
    "5b957b7bcf5c5e49fd71b0d8bed45eab52afc5a8a57c067ade819549f76ff51e",
    "bbb127849eaae79066a883a483f57aeb68a88bbce55e7834c2b087212d72ae1e",
    "fddc0c09d09747f1070576e2fe732c5389455c26a44ccd3ff8bbeec183a2361d",
    "4dcf1756add92c5e101eebf146d0a61b18171840d061c600995a7eb13829665f",
    "e53e1f8a57a5eec8a77f0a1ff28ce95a92d8e322c73fe36099dd458f9a2612b2",
    "390c6fe63309f39688a3159367a29c5490b918b0cc89ee3d66a67caaa3501190",
    "04a30ef9b240033990756ca4a387382ce9010dfd76bbbb607b10590c3cb66254",
    "5a89df38f1e49d7c0c9a924029da0a98aa115ad6a91d4e4fbac3c8eddc6920ac",
    "b757ce9d8c7028fbb0c49ae0e8fb93123041ddd20baf174bf80fde88087307cf",
];

fn create(cfg: &mut [SequenceConfig]) -> *mut ContextHandle {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/native-context-model.gguf");
    let path = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let m = model::llama_model_load_from_file(
            path.as_ptr(),
            LlamaModelParams {
                n_gpu_layers: 0,
                load_mode: 0,
                use_extra_bufts: 0,
                ..Default::default()
            },
        );
        assert!(!m.is_null());
        let c = llama_init_from_model(
            m,
            LlamaContextParams {
                n_ctx: 512,
                n_batch: 16,
                n_ubatch: 4,
                n_seq_max: 4,
                n_threads: 1,
                n_threads_batch: 1,
                type_k: 0,
                type_v: 0,
                flash_attn_type: 0,
                kv_unified: 1,
                offload_kqv: 0,
                op_offload: 0,
                samplers: if cfg.is_empty() {
                    ptr::null_mut()
                } else {
                    cfg.as_mut_ptr().cast()
                },
                n_samplers: cfg.len(),
                ..Default::default()
            },
        );
        model::llama_model_free(m);
        c
    }
}

fn make(kind: usize) -> *mut LlamaSampler {
    unsafe {
        let ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
        let push = |child: *mut LlamaSampler| {
            assert!(!child.is_null());
            llama_sampler_chain_add(ch, child);
        };
        match kind {
            2 => push(llama_sampler_init_temp(0.0)),
            3 => push(llama_sampler_init_temp(0.7)),
            _ => {}
        }
        match kind {
            3 | 4 | 6 => push(llama_sampler_init_top_k(7)),
            7 => {
                push(llama_sampler_init_top_k(12));
                push(llama_sampler_init_top_k(3));
            }
            8 => {
                push(llama_sampler_init_top_k(17));
                push(llama_sampler_init_typical(0.95, 2));
            }
            9 => {
                push(llama_sampler_init_top_k(9));
                push(llama_sampler_init_top_p(0.73, 2));
            }
            10 => {
                push(llama_sampler_init_top_k(9));
                push(llama_sampler_init_min_p(0.9, 2));
            }
            _ => {}
        }
        if kind == 6 {
            push(llama_sampler_init_temp(0.7));
        }
        if matches!(kind, 4..=6 | 9 | 10) {
            push(llama_sampler_init_dist(42));
        } else {
            push(llama_sampler_init_greedy());
        }
        ch
    }
}

#[test]
fn frozen_outputs_and_partial_cpu_suffix() {
    unsafe {
        for init in [false, true] {
            for (kind, digest) in ROWS.iter().enumerate() {
                let ch = make(kind);
                let mut cfg = [SequenceConfig {
                    seq_id: 0,
                    sampler: ch,
                }];
                let c = create(if init && kind > 0 { &mut cfg } else { &mut [] });
                assert!(!c.is_null());
                if !init && kind > 0 {
                    assert!(llama_set_sampler(c, 0, ch));
                }
                let mut bytes = Vec::new();
                let mut push = |v: u32| bytes.extend(v.to_le_bytes());
                for (step, len) in [4, 1, 1].into_iter().enumerate() {
                    let mut t = [1, 2, 3, 4];
                    assert_eq!(
                        llama_decode(c, batch::llama_batch_get_one(t.as_mut_ptr(), len)),
                        0
                    );
                    let i = if len == 4 { 3 } else { -1 };
                    let token = llama_get_sampled_token_ith(c, i);
                    let l = llama_get_sampled_logits_ith(c, i);
                    let p = llama_get_sampled_probs_ith(c, i);
                    let ids = llama_get_sampled_candidates_ith(c, i);
                    let nl = llama_get_sampled_logits_count_ith(c, i);
                    let np = llama_get_sampled_probs_count_ith(c, i);
                    let ni = llama_get_sampled_candidates_count_ith(c, i);
                    let raw = llama_get_logits_ith(c, i);
                    let selected = llama_sampler_sample(ch, c, i);
                    let n = llama_perf_sampler(ch).n_sample;
                    for v in [
                        kind as u32,
                        step as u32,
                        token as u32,
                        selected as u32,
                        n as u32,
                        nl,
                        np,
                        ni,
                        (!l.is_null()) as u32,
                        (!p.is_null()) as u32,
                        (!ids.is_null()) as u32,
                        (raw == l) as u32,
                    ] {
                        push(v);
                    }
                    for (values, n) in [(l, nl), (p, np)] {
                        if !values.is_null() {
                            for &v in input_slice(values, n as usize).unwrap() {
                                push(v.to_bits());
                            }
                        }
                    }
                    let count = if ni == 0 { 512 } else { ni as usize };
                    for &id in input_slice(ids, count).unwrap() {
                        push(id as u32);
                    }
                }
                assert_eq!(&sha256(&bytes), digest, "kind {kind} init {init}");
                assert!(llama_set_sampler(c, 0, ptr::null_mut()));
                llama_free(c);
                llama_sampler_free(ch);
            }
        }
    }
}

#[test]
fn exclusive_lease_and_failed_setup_do_not_lose_children() {
    unsafe {
        let ch = make(4);
        let config = SequenceConfig {
            seq_id: 0,
            sampler: ch,
        };
        assert!(create(&mut [config, config]).is_null());
        let c = create(&mut [config]);
        assert!(!c.is_null());
        assert!(llama_set_sampler(c, 0, ch));
        assert!(!llama_set_sampler(c, 1, ch));
        assert!(!llama_set_sampler(c, -1, ch));
        assert!(llama_sampler_chain_remove(ch, 0).is_null());
        let other = make(0);
        llama_sampler_chain_add(other, ch);
        assert_eq!(llama_sampler_chain_n(other), 1);
        llama_sampler_free(ch);
        assert_eq!(llama_sampler_chain_n(ch), 2);
        assert!(llama_set_sampler(c, 0, other));
        let first = llama_sampler_chain_remove(ch, 0);
        assert!(!first.is_null());
        llama_sampler_free(first);
        llama_sampler_free(ch);
        llama_free(c);
        assert!(prefix(other).unwrap().is_none());
        llama_sampler_free(other);
    }
}

#[test]
fn sequence_mapping_reset_and_rejected_batch_preserve_state() {
    unsafe {
        let a = make(4);
        let b = make(2);
        let c = create(&mut [
            SequenceConfig {
                seq_id: 1,
                sampler: a,
            },
            SequenceConfig {
                seq_id: 0,
                sampler: b,
            },
        ]);
        assert!(!c.is_null());
        let mut tokens = [1, 1];
        let mut ids = [1, 0];
        let mut ids_ptr = [&mut ids[0] as *mut i32, &mut ids[1] as *mut i32];
        let mut counts = [1, 1];
        let mut positions = [0, 0];
        let mut flags = [1, 1];
        let batch = LlamaBatch {
            n_tokens: 2,
            token: tokens.as_mut_ptr(),
            seq_id: ids_ptr.as_mut_ptr(),
            n_seq_id: counts.as_mut_ptr(),
            pos: positions.as_mut_ptr(),
            logits: flags.as_mut_ptr(),
            ..Default::default()
        };
        assert_eq!(llama_decode(c, batch), 0);
        assert_eq!(llama_get_sampled_probs_count_ith(c, 0), 7);
        assert_eq!(llama_get_sampled_logits_count_ith(c, -1), 1);
        let saved = llama_get_sampled_token_ith(c, -2);
        assert!(saved >= 0);
        assert_eq!(llama_get_sampled_token_ith(c, 0), saved);
        *ids_ptr[1] = 1;
        positions.copy_from_slice(&[1, 2]);
        assert_eq!(llama_decode(c, batch), -1);
        assert_eq!(llama_get_sampled_token_ith(c, 0), saved);
        assert_eq!(llama_get_sampled_token_ith(c, 2), -1);
        llama_sampler_reset(a);
        assert!(llama_set_sampler(c, 1, ptr::null_mut()));
        assert!(llama_set_sampler(c, 0, a));
        let mut token = 2;
        assert_eq!(
            llama_decode(c, batch::llama_batch_get_one(&mut token, 1)),
            0
        );
        assert_eq!(llama_get_sampled_probs_count_ith(c, -1), 7);
        assert_eq!(
            llama_sampler_sample(a, c, -1),
            llama_get_sampled_token_ith(c, -1)
        );
        assert_eq!(llama_perf_sampler(a).n_sample, 1);
        llama_free(c);
        llama_sampler_free(a);
        llama_sampler_free(b);
    }
}
