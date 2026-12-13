//! Select the *reference provider* without running a model or invoking the
//! Rust ERF provider under test. See docs/GNU_MATH_PROFILES.md.
pub fn newer_gnu_math() -> bool {
    if !cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        not(target_feature = "crt-static")
    )) {
        return false;
    }
    // Two exact binary fractions. The independent system tanhf probes
    // distinguish the two captured profiles; an unknown pair fails closed.
    let words = [1.0f32 / 128.0, 1.0 / 8.0].map(|x| std::hint::black_box(x).tanh().to_bits());
    match words {
        [0x3bff_feaa, 0x3dfe_acca] => false,
        [0x3bff_feab, 0x3dfe_acc9] => true,
        _ => panic!("uncaptured GNU tanhf profile: {words:08x?}"),
    }
}
