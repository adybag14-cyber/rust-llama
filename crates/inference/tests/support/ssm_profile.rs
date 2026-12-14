//! Capture selection is independent of model outputs. The two inputs are
//! exact dyadic fractions; see docs/MAMBA2.md for the C log1pf probe.
pub fn host() -> Option<&'static str> {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "msvc"
    )) {
        return Some("msvc");
    }
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu",
        not(target_feature = "crt-static")
    )) {
        let pair = [51.0f32 / 4096.0, 176.0f32 / 4096.0]
            .map(|x| std::hint::black_box(x).ln_1p().to_bits());
        return Some(match pair {
            [0x3c4a_bd8c, 0x3d2c_52de] => "gnu",
            [0x3c4a_bd8d, 0x3d2c_52dd] => "gnu243",
            _ => panic!("uncaptured GNU log1pf provider: {pair:08x?}"),
        });
    }
    None
}
