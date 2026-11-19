//! Deterministic source packages with fixed timestamps and a content manifest.
use crate::digest::{crc32, sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SourceFile {
    pub path: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub role: &'static str,
}
#[derive(Debug, Clone, Default)]
pub struct AuditReport {
    pub rust_files: usize,
    pub rust_lines: usize,
    pub non_rust_files: usize,
    pub total_bytes: u64,
    pub errors: Vec<String>,
    pub unsafe_mentions: Vec<String>,
}

// Exact immutable evidence archives. Every regular member was independently
// checked against its preserved manifest; these contain captured data, logs
// and reviewed source provenance retained as inert .txt members. Review receipts live under evidence/2026-11-15 in the
// continuation-integration and merged-native-acceptance directories.
// Unknown compressed paths remain unclassified.
const REVIEWED_EVIDENCE_ARCHIVES: &[(&str, &str)] = &[
    (
        "evidence/2026-11-14/c-threadpool-scheduling/original-msvc-v2.tar.gz",
        "6be982fff8f6344bd0f70096cc2b40bb38aaab55bda390a52a83b9fc89ac8c5d",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/original-gnu.tar.gz",
        "75c4eb7180d8eb3d1f6f494cd796f564d2b3ee0f6687a6ec505372bc42fea929",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/rust-msvc-debug-v1.tar.gz",
        "9855f6ffa58a70d537217fb15c90c34b56aef6c96295a6dec06652b85e988d35",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/rust-gnu-debug-v1.tar.gz",
        "8e9ecf32e0c03419e52a7b2444330968df20c6479156b397d09fa6ef5ea0860c",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/msvc-baseline-final.tar.gz",
        "dfe2c64b331d795d5ca53f86571e48cfdfea8a4c5da956bc44de860050f093c1",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/gnu-baseline-final.tar.gz",
        "02978b85425b91a3eed8c2e8b2a29b75816a929eae2686d70dc2f56d186d63e5",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/msvc-scheduling-final.tar.gz",
        "43aa1b59ea94fe0dfde9b6310396ee0a37e0c6eb861d23b8c8d3379d6fe389eb",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/gnu-scheduling-final.tar.gz",
        "865a69de587e627517d4afd25fcdf5cacec7c4887726b8e051b48eb55914b03a",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/msvc-stdio-original.tar.gz",
        "c11ee32f73bf90f3587091343e1da675f465c72f1e6008dce8566eb3944c3c63",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/gnu-stdio-original.tar.gz",
        "7fdeec743d7796e574b8a46faa01f474bcbccf2f569cfbf40027a96fd92a5a34",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/msvc-stdio-final.tar.gz",
        "208f3cac2ce3ab7eaf52b5aabede2bfac436fc9d34da9a94c633e569b91352b6",
    ),
    (
        "evidence/2026-11-14/c-threadpool-scheduling/gnu-stdio-final.tar.gz",
        "448386ac9adfb7f9419e3f8c5c5606e5f49e68a5032da10e8fcb6dda8b47b804",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-native-after-v3.tar.gz",
        "fe1f1372ed8965c3cd1b50040b00a4d12d3f0d9a0022b7838571254842a1d368",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-native-before-v2.tar.gz",
        "8ba4fe7c0c46f66237df465f09fc0887383a3f6aab2d6e6275af71f8d72f4df7",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-native-original-only-v3.tar.gz",
        "9115ddcdf7ab8dda06b28702d92da57e938f26bb17ef584dd6b55632aa16f0eb",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-native-rust-test-before-v1.tar.gz",
        "73477d9cdb0776644cf461d6805b796800b5f3795bd3f677462d71ccc7aefbc0",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-native-rust-test-before-v2.tar.gz",
        "07be07eeb9874d019825a4a894eb690b0763ce908d4570c8a1a17352c06d0ef6",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/console-path-review-v1.tar.gz",
        "cdbb51ffc2462b8be2fe292ae86fdca52dc41617f2af0334778ede2289c098fa",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-gnu-v1.tar.gz",
        "85913ae70c783c039021560e7c86d9d1489ceaefbea7dbc3152ad20b9d2c70a3",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v1.tar.gz",
        "9bb462cc3e6520239785f345261b0b2e1c4bbacaadaa0c6633ce4d9c792eedf1",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v2.tar.gz",
        "8e7224cb1409ed91576d56a504f0ca3f0c4ab1b47b0fba468a68609170283652",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v3.tar.gz",
        "1e0b9428a6d4c6b51842b23d60107e4fe4769ded0e2cd9d9ad70206eca06f8df",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v4.tar.gz",
        "a783933461bb6c2c10dccfc9295a259c2b2150b4d6f4a156f982f888fcea7313",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v5.tar.gz",
        "0cafd589f8ad5d1aea6a4dbae44418a703667dc0772cbf896dd0297db00e6660",
    ),
    (
        "evidence/2026-11-14/gguf-hash-native-stdio/native-stdio-msvc-v6.tar.gz",
        "1ca41677b874a09c2597a51d1ef67238ad23ba820996e9d49f4ae28aa52e1055",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/candidate-checks.tar.gz",
        "9f03b384133c6b18b5e35e17b57fd9cd39813264b67c85bb215b8fd0f450db3e",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/metadata-original-gnu.tar.gz",
        "f371ca263d1eb433fd527a7c2aed03c161d5afae2d483435e329adf5d6b85a27",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/metadata-original-msvc.tar.gz",
        "ec64afd417dc3790408ce9203dbb21bc6be2121c892b0ed13e435d19558f6880",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/metadata-rust-gnu-release-v1.tar.gz",
        "2f51695eecbc12821cfd0a95896c5826bb1a7fee6789bdfc0ae34236cab1b0ea",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/metadata-rust-msvc-release-v1.tar.gz",
        "8fbb1d0ee34c13298401eb96f9beb1b3065bdb529ea2acb1618cf27e42bea20c",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/original-gnu.tar.gz",
        "76b995af4cb167c8a149c65bddd6e617b0e89f2b1e9ad21cb1522e3a733f36ed",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/original-msvc.tar.gz",
        "01f246915124568cc99928eb62c1d5386cb7e40ed85228b4a7c4cfef41dcdc73",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/original-requests.tar.gz",
        "46270044bb34fad9c5a86c5b1bc69aa79ccf5e56d85af4c4632d6aeb4e2e0fe9",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/rust-gnu-release-v1.tar.gz",
        "31ae16dd1da1a3717f2c4186688c6a4b9f350be2779242a42bff1ceeb70b35aa",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/rust-msvc-release-v1.tar.gz",
        "9529bba4aa78a8d0f9cd231499d47cb6d194f06b4332e775f3e1be21c6bbf382",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/vectors-original-gnu.tar.gz",
        "d2e1c9a1d859f67ddc44f310127885effc6202c6a74c01e6bcdf8b0b31969873",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/vectors-original-msvc.tar.gz",
        "6e12a5f0ef340edd9511ec6d4d2a95cdf7423b63c1c83b96fe403d28cadc0a02",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/vectors-rust-gnu-release-v1.tar.gz",
        "ad33dbbca0ea1b0252fd3f9d02a3940e65014e863947c4549aef1297593a0040",
    ),
    (
        "evidence/2026-11-15/qwen-native-context/vectors-rust-msvc-release-v1.tar.gz",
        "94783695575600a7be3344edf8340760d708189f255149253e691f1cb6ac1677",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/matrix.tar.gz",
        "4af77e834e80b15263a84b5217b1a0f3d46b5095127bf1a78b7e6cf9b3ff5b6c",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/native.tar.gz",
        "4461b7e168500453e9808672c96b2187687f312944cd7bc45007d09d8d06765c",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/qwen-native.tar.gz",
        "2b3f0c6e28c8841650153e9fb88a1cdbfa8e514e8ed49dc15f0e4d72c1010759",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/pretrained.tar.gz",
        "6d8c670298867d690fc67918db7d2ddc13a20f19facc700f128a675478e7bf40",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/qwen-pretrained.tar.gz",
        "047d91ebc4756c6beedac25591a2ba0d98bf2cd796d40e82a475a0ed03fc26d3",
    ),
    (
        "evidence/2026-11-15/merged-native-acceptance/pretrained-failed-v1.tar.gz",
        "e0bef00e85a029d7c409cbb5dad6009f3760d9a25a821a44d9387f7ef40ac4d3",
    ),
    (
        "evidence/2026-11-15/c-gguf-buffer/original-captures.tar.gz",
        "6de9247be92793b1681ddb0528452eb4b110320d57a0cef0c5e17873115c1457",
    ),
    (
        "evidence/2026-11-15/c-gguf-buffer/candidate-captures.tar.gz",
        "463e764775dd2e42f7f3da1b4f14431fb49db686a666df5fc70b2eb39c04f7bd",
    ),
    (
        "evidence/2026-11-15/c-gguf-io/original-captures.tar.gz",
        "fa92cf3e33dd940120afc3c4983ea1750bb00cbe90fb28cd94f123427f4b3ba0",
    ),
    (
        "evidence/2026-11-15/c-gguf-io/candidate-captures.tar.gz",
        "bc9b07eb44ad51ea91484ef0b19592c28f012ad69222e0c2b495969f72199b04",
    ),
    (
        "evidence/2026-11-15/c-user-model-init/original-fixtures.tar.gz",
        "69d1163831b550b6f67f6592148a6e2935bbf7e84d1e6e7d43ae5c63102c8b1f",
    ),
    (
        "evidence/2026-11-15/c-user-model-init/qualification-evidence.tar.gz",
        "9ee62741cfdd908d6fa6acd2a56da252cadc4456a422a290b4755793470a2231",
    ),
    (
        "evidence/2026-11-15/c-gguf-tensor-storage/publication/original-captures.tar.gz",
        "3aa601451968039c98d86baaa156e160a202b69b07c66583ce50ad52f2fea4f1",
    ),
    (
        "evidence/2026-11-15/c-gguf-tensor-storage/publication/candidate-captures.tar.gz",
        "f5ffa76def9581d21ec87a19dc382adc5c13de2e764b0f8bc8c6736450897652",
    ),
];

// Reviewed raw stdout/stderr and HTTP observations, including native ANSI bytes.
// Hash checks bind the complete stream; the filename extension grants no role.
const REVIEWED_NATIVE_CAPTURE_FILES: &[(&str, &str)] = &[
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-completion.response.bin",
        "42a895585323493ea89f127659eb13908f4a92a8538eefa5f4cbe673b1a30f94",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-generate.stderr.bin",
        "80f49f06298baa14920e44c60add4c7999c2336e15c9f077691850048077b9a5",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-generate.stdout.bin",
        "6eebb9de075c027566b48283ffc2b8a8b04d39adb1e6c52040010348b1d05445",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-logits.stdout.bin",
        "07c0bfedf46af9c12f867644662e876cf18f356c21e657a394116f0cbbee3e4a",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-openai.response.bin",
        "8bdac9f606a5df4be00fa6eb6864710a2ce08a7aa355bdeefc3aa53a7a3c2427",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-stream.response.bin",
        "80e927d876e8d9eedc6b19a088485827af631c584afa0dcd5347914149557238",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-completion.response.bin",
        "af0be6404ffc759cf09ccbb542a498c0018a91d3dd6859286d27ffe8478b090f",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-generate.stderr.bin",
        "a7b47581e9cbbea48742bfd4c9e73f7361167887cbbc3ec3e0e0837a3c3729af",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-generate.stdout.bin",
        "3b555af11d3058dde1e034eb21911551a34ec4b4e4695d1e7c88b7829a87e15e",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-logits.stdout.bin",
        "ca0d5e4f3ff42e02f56dd25f8e272fa246c2eff1675884151f1d79af36955b89",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-openai.response.bin",
        "8c757ef30e618440cbd325f474c5dd57d10ae5285942cd6d506d7cfa3931e5b8",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-q4-k-stream.response.bin",
        "d690e8e99e515070e42e0b98047f8111be6636e58e22a2804b97f776c863d98e",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-completion.response.bin",
        "11af4458450e816dc8045997ef6de5ec7386d44ffefbcedd6ccc1bb48cdf8d6b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-generate.stderr.bin",
        "129b27d38d0a35ff6f1d8cad574fd3511342968c07306fa0c675d6b2b55c973e",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-generate.stdout.bin",
        "b451d8a7cc6defde9cb05a0bdc0b13e9c01860479d86fce7db4d093e0793b349",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-logits.stdout.bin",
        "aab39145e8e7bc653d78a4a421f19bc85dab8547bc83cf3fc20cf2be946c28a7",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-openai.response.bin",
        "705ec155971fd80433d033f2637d8ac2db4d45ab61f7049447927ec8534cae52",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-f16-stream.response.bin",
        "158d6f92b5c3c365b77e773e2d862eae743d205b54c162e212f9d09b5cce58f2",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-completion.response.bin",
        "11af4458450e816dc8045997ef6de5ec7386d44ffefbcedd6ccc1bb48cdf8d6b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-generate.stderr.bin",
        "d7ad54af4e060046626209b56d0a41404a0108e19ef7acbc26f3e052a10f1976",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-generate.stdout.bin",
        "b451d8a7cc6defde9cb05a0bdc0b13e9c01860479d86fce7db4d093e0793b349",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-logits.stdout.bin",
        "025ec10ec1fb8101f4eee85c342a9556da0f5a5f42d3fb8a2cfa08227185eca1",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-openai.response.bin",
        "3f86b4a98c9da0a83ac4013d3caa491206fed86883ae8ef7464b97067900ee6b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma2-q4-k-stream.response.bin",
        "158d6f92b5c3c365b77e773e2d862eae743d205b54c162e212f9d09b5cce58f2",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-completion.response.bin",
        "42a895585323493ea89f127659eb13908f4a92a8538eefa5f4cbe673b1a30f94",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-generate.stderr.bin",
        "1132cd2c8845cbd0dfc953ed1716c39cf60e37f282998e3c1ad8e0ba4e582c15",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-generate.stdout.bin",
        "6eebb9de075c027566b48283ffc2b8a8b04d39adb1e6c52040010348b1d05445",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-logits.stdout.bin",
        "5f1882305c896d493413b520c651587f38fc9e2a401a816fc9ef519a2ce5585f",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-openai.response.bin",
        "49b588bf85ae89aab96c500a2611a9c86b1f6f150b4fda66c6dd744112aabb03",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-f16-stream.response.bin",
        "80e927d876e8d9eedc6b19a088485827af631c584afa0dcd5347914149557238",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-completion.response.bin",
        "af0be6404ffc759cf09ccbb542a498c0018a91d3dd6859286d27ffe8478b090f",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-generate.stderr.bin",
        "f5d7deeec4a85f9e140458d97112a20eb61643a91b11bdad8b71981d66641de6",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-generate.stdout.bin",
        "3b555af11d3058dde1e034eb21911551a34ec4b4e4695d1e7c88b7829a87e15e",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-logits.stdout.bin",
        "ca0d5e4f3ff42e02f56dd25f8e272fa246c2eff1675884151f1d79af36955b89",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-openai.response.bin",
        "432983c5cf8be1583223c9cb85360a766fa88a004652260769daeba5e8e51aca",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma-q4-k-stream.response.bin",
        "d690e8e99e515070e42e0b98047f8111be6636e58e22a2804b97f776c863d98e",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-completion.response.bin",
        "11af4458450e816dc8045997ef6de5ec7386d44ffefbcedd6ccc1bb48cdf8d6b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-generate.stderr.bin",
        "413204f7e97b2352ff5c2dd57a037537acfb43fbe5634b818ef1c6f98406c3f4",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-generate.stdout.bin",
        "b451d8a7cc6defde9cb05a0bdc0b13e9c01860479d86fce7db4d093e0793b349",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-logits.stdout.bin",
        "7161f7e69c596afca44dad9c2107d316d4c464863bf7c6d7fd6b3efbcb9c5d7c",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-openai.response.bin",
        "944952d0e531a2066c8b5071a347cb395a22557f3035f1f5bfd2168865881e96",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-f16-stream.response.bin",
        "158d6f92b5c3c365b77e773e2d862eae743d205b54c162e212f9d09b5cce58f2",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-completion.response.bin",
        "11af4458450e816dc8045997ef6de5ec7386d44ffefbcedd6ccc1bb48cdf8d6b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-generate.stderr.bin",
        "ba9bbe42421d1a57f23c1f5fb383347990f148c56fbb1cc2eeb07b1f516dfc9a",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-generate.stdout.bin",
        "b451d8a7cc6defde9cb05a0bdc0b13e9c01860479d86fce7db4d093e0793b349",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-health.response.bin",
        "a29ee2b15c494311c52521766e44af56a3ad2248e7a8ab465e5206463c13d288",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-logits.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-logits.stdout.bin",
        "f7603d2593b17a7eef8b3371d89d2b4eec8b054509e9efa5ee32d60e8a0890a7",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-openai.response.bin",
        "e04b2d2188a6724866143add993b442361e87496517002e41b7bc7046ec91da6",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-props.response.bin",
        "a5d73adaa2de12d04fe0c47652dec507c43d71bd52b0c39db11ce303c3df820b",
    ),
    (
        "evidence/2026-11-14/compact-apps/compact-app-msvc-debug-v1/gemma2-q4-k-stream.response.bin",
        "158d6f92b5c3c365b77e773e2d862eae743d205b54c162e212f9d09b5cce58f2",
    ),
    (
        "evidence/2026-11-14/gemma-pretrained/pretrained-gnu-v2-gemma-launch.stderr",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gemma-pretrained/pretrained-gnu-v2-gemma-launch.stdout",
        "752b2149d79c433f3c2702fd4c19e06f956825812087bb429a71d0b922e73196",
    ),
    (
        "evidence/2026-11-14/gemma-pretrained/pretrained-gnu-v2-gemma2-launch.stderr",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gemma-pretrained/pretrained-gnu-v2-gemma2-launch.stdout",
        "fa84497a93669ea7b510f5a5845552e504cd7d2f561662148412eb1003a4d77b",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-manifest-name.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-manifest-name.stdout.bin",
        "efbe27aa254e14517722d350c338192ed7470f98596f9aecfc34712145cdedd6",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-model-name.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-model-name.stdout.bin",
        "55f5ca0d6a194bcf0faf979b31bdf62d601f68832ff3e76c7f587a2ebdc52b83",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-dashes.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-dashes.stdout.bin",
        "b6338023c79f551c6812cceb386f64af7a2558179d85e0bcbd65624f9cc44291",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-letters.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-letters.stdout.bin",
        "b6338023c79f551c6812cceb386f64af7a2558179d85e0bcbd65624f9cc44291",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-underscore.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/best-fit-option-underscore.stdout.bin",
        "55f5ca0d6a194bcf0faf979b31bdf62d601f68832ff3e76c7f587a2ebdc52b83",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/help-unicode-executable.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/help-unicode-executable.stdout.bin",
        "501e707ecb438cbec239b31a33cac37d774665669a8c4fd48ec599df8bec3598",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/manifest-acute.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/manifest-acute.stdout.bin",
        "d8ef347fa238cae21cbfeb370ff466f7579b02ecba084966c304c5935373ea8c",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/manifest-euro.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/manifest-euro.stdout.bin",
        "0916fba86374cda7d4b53dfd8cd895c400eb0e222c33d2f4284557fa47cee3d1",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/missing-unicode-manifest.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/missing-unicode-manifest.stdout.bin",
        "48e23801c1aee16c79603b48de30060f20bb7b0b0d6ffc2f4ceab92a23e15e17",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-acute.stderr.bin",
        "1955d34bcbcbf466eff53f2cbe1126ee74199878966c7287420fd95f31a76806",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-acute.stdout.bin",
        "b6338023c79f551c6812cceb386f64af7a2558179d85e0bcbd65624f9cc44291",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-diaeresis.stderr.bin",
        "0a9a10ec4ad083e50192422643d250888a24e34a9d351246b7811d099e381750",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-diaeresis.stdout.bin",
        "b6338023c79f551c6812cceb386f64af7a2558179d85e0bcbd65624f9cc44291",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-underscore.stderr.bin",
        "b79408515beb618c43d03242329efb197d0ad9c45328be761a13e38f16ffd856",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-option-underscore.stdout.bin",
        "b6338023c79f551c6812cceb386f64af7a2558179d85e0bcbd65624f9cc44291",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-unicode-manifest.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/unknown-unicode-manifest.stdout.bin",
        "564e5924985acd8b1f435d6c6b3050b59f463efeaede74c953f3421ae19f8356",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/utf8-interpreted-narrow-model-path.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-14/gguf-hash-windows-arguments/windows-ansi-original-replay-v2/utf8-interpreted-narrow-model-path.stdout.bin",
        "829d870ed26694029c312a937fb7990c50cdca896d7354b941253843a01959c0",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/build-debug.stderr.bin",
        "1d5fb770317eb5ff916e0379d598f2a1a2c417bc52dec5d7510965dec2236d55",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/build-debug.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/clippy.stderr.bin",
        "1534ac22e614a3114339313c7320d8b1aca082e78b8d146ab40cee24c1470c02",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/clippy.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/ffi-debug.stderr.bin",
        "d9f8f933b669c142551d057bbb7ba1dce85909661897335d649e6030137aee28",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/ffi-debug.stdout.bin",
        "5710e27d021b003833d232c3850d8a419c055628bcab0b59764758d29548a23b",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/gguf-debug.stderr.bin",
        "2db89f23bc5bd0ffd3f6ef0c1593134d35b7159793852ad2780263609d5e024b",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/gguf-debug.stdout.bin",
        "b0e3bf6ef8c3e8cf58cfeaea657dc772eeb61696dd78e5c7ab24cfb19e0eb1d1",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c-replay.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c-replay.stdout.bin",
        "3dcb1484a462b35172bf7830fc9354bf3e6f946f365c706c01b6066469aa58d5",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c/0-debug.nm.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c/0-debug.nm.stdout.bin",
        "379fa2bbeb2a86a0bda8bbaea88497e518a6f9ddfead06a65d73f5cfcf5c8ec6",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c/0-debug.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/native-c/0-debug.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/rust-version.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-debug-v1/rust-version.stdout.bin",
        "f22d5e4e9ced367e774ce5bc140d9e6b1235c1882fec80d011044851f3ae6369",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-host-v1/stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-host-v1/stdout.bin",
        "47d873cb557073c819e4426ea632c8e7d2632ab0b064ebca852e298235c04e80",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/build-release.stderr.bin",
        "afe533faa22c284ae085d35c89a4465000def6224e73658923e2103613420acf",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/build-release.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/ffi-release.stderr.bin",
        "850c279daf3fdf6c6d9b9ee41385c83276c8463fa595c56f78977cf35cecc4eb",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/ffi-release.stdout.bin",
        "5710e27d021b003833d232c3850d8a419c055628bcab0b59764758d29548a23b",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/gguf-release.stderr.bin",
        "8a1359713a2843b83507331967b76988b46915cf3665e918ceb3f85787b8b174",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/gguf-release.stdout.bin",
        "88fd808ed10a81e2b6c5508528c646d36c25bf447301818baa0c33b2df4b689c",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c-replay.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c-replay.stdout.bin",
        "441eb9128e625bc1e6e9a8178a2a443c6ca9fd49ba3d0db9a0d6f2734fae4f06",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c/0-release.nm.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c/0-release.nm.stdout.bin",
        "16818c60fb7ba04a98c9e480355c5d95c91f81233f5272f95830defffbbf8a4f",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c/0-release.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/native-c/0-release.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/rust-version.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/gnu-release-v1/rust-version.stdout.bin",
        "f22d5e4e9ced367e774ce5bc140d9e6b1235c1882fec80d011044851f3ae6369",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v1/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v1/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v1/gguf-context.stderr.bin",
        "378c2c391ca499044a7912308fa1f6ea329b5a9118229fe1af19f18556df07ff",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v1/gguf-context.stdout.bin",
        "63acea1f9486ccdafc8a81efb0790d47bd6d4e0aedd752ac01732bf35a389d22",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v2/ffi-gguf.stderr.bin",
        "2c6eb7515600bb89eb84019ac67dca5869f591e92fed23953883454a8ee7d5b8",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-check-v2/ffi-gguf.stdout.bin",
        "b11272caf52f02615d63914866d14693c61fa8b5555be811f6fe9a762c56aaf6",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/clippy.stderr.bin",
        "2e11f53f71ea8b40559c547089b65eed3d1e323d32ddf1dbd26f2362c66f0cc9",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/clippy.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/ffi-debug.stderr.bin",
        "46fc64666abf165e370c63756222c1f3b4a65727fd390dbd8df10afb2ed2a738",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/ffi-debug.stdout.bin",
        "b11272caf52f02615d63914866d14693c61fa8b5555be811f6fe9a762c56aaf6",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/gguf-debug.stderr.bin",
        "d07ad3d27c8c1c90c508451c0c33d42575ed31fc6d43a13dd9cb3fc1ae155e54",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/gguf-debug.stdout.bin",
        "1ad93ac90efa645d25a2c86ca4a1419a62c4df5d58b524f889a201d28c4f2771",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/rust-version.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v1/rust-version.stdout.bin",
        "341fed434cf52bd9ba5ab2f3507dbd943a2062212028574e529fc3e7e5ecd7a8",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/build-debug.stderr.bin",
        "4c19c45cae2b89b169430a249ad020bf97b3b48843082c7114e48090d98d6116",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/build-debug.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/clippy.stderr.bin",
        "4e6059c6f9758de51b5ad12425fd599422b6db9a2604f0bf2d04ce8ad02f0aa2",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/clippy.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/ffi-debug.stderr.bin",
        "978c9638b99a7fe52c42222aeac07ac6d86db257e59b721bcd43ed7effea2397",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/ffi-debug.stdout.bin",
        "b11272caf52f02615d63914866d14693c61fa8b5555be811f6fe9a762c56aaf6",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/gguf-debug.stderr.bin",
        "9ef00cd363d59d35a2ff3e3409976f941d0c3526551e833eeb632424dac9b9c4",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/gguf-debug.stdout.bin",
        "88fd808ed10a81e2b6c5508528c646d36c25bf447301818baa0c33b2df4b689c",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/native-c-replay.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/native-c-replay.stdout.bin",
        "5330232f41adf081a3ec40391672851bd8437743180e92df54ae8031a08dd91e",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/native-c/0-debug.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/native-c/0-debug.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/rust-version.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-debug-v2/rust-version.stdout.bin",
        "341fed434cf52bd9ba5ab2f3507dbd943a2062212028574e529fc3e7e5ecd7a8",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/build-release.stderr.bin",
        "c0ec2d9bad366964f6bfe288e6e095737ecc8115a8b3af27d14bd5e0aee409aa",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/build-release.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/ffi-release.stderr.bin",
        "3eab22e533b308196c4ca00633b86f65fa3b5fecd7db51ecb0fb28fb6a3eeeb5",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/ffi-release.stdout.bin",
        "bdcc56108d042d8d5a65e421b315a6eafdb01ff32c4c015a045c4c76a6bfbad2",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/format.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/format.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/gguf-release.stderr.bin",
        "2505bb0693d9e0609b1b33bc25bf3e618649847360527f4cb3c19d79353b4fd8",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/gguf-release.stdout.bin",
        "fd7b28802ebc76e5f9a2c47d89abc9aa6c2fd08b6ed89eec1fcc66255a4eaada",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/native-c-replay.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/native-c-replay.stdout.bin",
        "cf82a60d06795597e7c47b86062439ebf266e5cd230363e26b8fef444be17e20",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/native-c/0-release.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/native-c/0-release.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/rust-version.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/msvc-release-v1/rust-version.stdout.bin",
        "341fed434cf52bd9ba5ab2f3507dbd943a2062212028574e529fc3e7e5ecd7a8",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/compile.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/compile.stdout.bin",
        "8f7890f92278e59617aa73dcba5817c7693933e1ea62b3f3688c2c949a667562",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/configure.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/configure.stdout.bin",
        "eda24ed6b5171b5e6ab7946c95848a2101891331bed3e0cac61fc02380bbc745",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/original-capture.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-gnu-v1/original-capture.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/compile.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/compile.stdout.bin",
        "dd25ba38c9a149bac6a10d3332cc6e8be6686866aeaa0ce05a6bd5cf811e637f",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/configure.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/configure.stdout.bin",
        "8418ed774fb3a18dae95801331cc6c24e3efb7c1f9b77afe83afe7c5c12f31de",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/original-capture.stderr.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    (
        "evidence/2026-11-15/c-gguf-metadata/original-msvc-v1/original-capture.stdout.bin",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
];
fn reviewed_evidence_sha256(path: &str) -> Option<&'static str> {
    REVIEWED_EVIDENCE_ARCHIVES
        .iter()
        .chain(REVIEWED_NATIVE_CAPTURE_FILES)
        .find_map(|&(name, sha256)| (name == path).then_some(sha256))
}

// This is the unchanged frozen tokenizer asset used by Mamba's builtin path.
// Admit only its exact source identity, never a directory-wide binary rule.
fn reviewed_tokenizer_data_sha256(path: &str) -> Option<&'static str> {
    match path {
        "crates/convert/src/data/ggml-vocab-gpt-neox.gguf" => {
            Some("ae593a7f9b8bb174ed4f5019e41530463e4dac7aa06e42dee8aa650d2bdac53d")
        }
        _ => None,
    }
}

pub fn role(path: &str) -> Option<&'static str> {
    if reviewed_tokenizer_data_sha256(path).is_some() {
        return Some("hash-pinned original tokenizer data");
    }
    if reviewed_evidence_sha256(path).is_some() {
        return Some("hash-pinned native observations");
    }
    if path.ends_with(".rs") {
        return Some("Rust implementation or test");
    }
    if matches!(
        path,
        "Cargo.toml"
            | "Cargo.lock"
            | "rust-toolchain.toml"
            | ".gitignore"
            | ".gitattributes"
            | ".cargo/config.toml"
    ) || path.ends_with("/Cargo.toml")
    {
        return Some("declarative build configuration");
    }
    if matches!(
        path,
        "LICENSE"
            | "LICENSE-UPSTREAM"
            | "NOTICE"
            | "README.md"
            | "PROGRESS.md"
            | "SHA256SUMS"
            | "docs/imports/t05-t08/LICENSE"
            | "docs/imports/t09-t12/LICENSE"
            | "docs/imports/t09-t12/NOTICE"
            | "crates/llama-behavior/LICENSE-MIT.txt"
            | "crates/llama-behavior/LICENSE-LLAMA-CPP.txt"
            | "crates/llama-behavior/LICENSE-MICROSOFT-STL.txt"
            | "crates/cpu-threadpool/LICENSE-LLAMA-CPP.txt"
            | "crates/tensor/LICENSE-MIT.txt"
            | "crates/tensor/LICENSE-LLAMA-CPP.txt"
            | "crates/tensor/LICENSE-MICROSOFT-STL.txt"
            | "licenses/unicode-normalization-alignments-0.1.12/COPYRIGHT"
            | "licenses/unicode-normalization-alignments-0.1.12/LICENSE-APACHE"
            | "licenses/unicode-normalization-alignments-0.1.12/LICENSE-MIT"
            | "crates/convert/tests/fixtures/hf-qwen/Qwen2.5-0.5B-Instruct-LICENSE"
            | "crates/convert/tests/fixtures/hf-qwen/Qwen3-0.6B-LICENSE"
            | "crates/convert/tests/fixtures/hf-qwen/TOKENIZERS-LICENSE"
            | "crates/convert/tests/fixtures/hf-qwen/UNICODE-LICENSE"
            | "crates/convert/tests/fixtures/hf-qwen/TRANSFORMERS-LICENSE"
    ) || path.ends_with(".md")
    {
        return Some("documentation or license");
    }
    if (path.starts_with("evidence/")
        || path.starts_with("ledger/")
        || path.starts_with("release/")
        || path.starts_with("docs/"))
        && matches!(
            Path::new(path).extension().and_then(|s| s.to_str()),
            Some("json" | "jsonl" | "tsv" | "csv" | "txt" | "log" | "sha256")
        )
    {
        return Some("provenance, inventory or validation data");
    }
    // These exact original F32 tensors keep their existing wire-format names.
    // Size/hash/provenance are declared in the loss-partition fixture manifest.
    if matches!(
        path,
        "crates/tensor/tests/fixtures/llama_loss_partitions/callback0-logits.f32le"
            | "crates/tensor/tests/fixtures/llama_loss_partitions/callback1-logits.f32le"
    ) {
        return Some("frozen original F32 loss reduction fixture data");
    }
    if (path.starts_with("fixtures/") || path.contains("/fixtures/"))
        && matches!(
            Path::new(path).extension().and_then(|s| s.to_str()),
            Some(
                "json"
                    | "jsonl"
                    | "tsv"
                    | "csv"
                    | "txt"
                    | "gbnf"
                    | "jinja"
                    | "bin"
                    | "gguf"
                    | "ppm"
                    | "pgm"
                    | "pnm"
                    | "bmp"
                    | "wav"
                    | "hex"
                    | "png"
                    | "rgb"
            )
        )
    {
        return Some("test input or independent golden data");
    }
    // Only these four hash-declared original reports use lossless compression.
    // Arbitrary compressed files remain outside the source-package allowlist.
    if matches!(
        path,
        "crates/checkpoint/tests/fixtures/original-edges-linux-report.json.zlib"
            | "crates/checkpoint/tests/fixtures/original-edges-windows-report.json.zlib"
            | "crates/checkpoint/tests/fixtures/original-linux-report.json.zlib"
            | "crates/checkpoint/tests/fixtures/original-windows-report.json.zlib"
    ) {
        return Some("pinned compressed independent checkpoint reference data");
    }
    if path == "crates/model-runtime/tests/data/ggml_reference.tsv" {
        return Some("frozen GGML synthetic model graph numerical reference data");
    }
    // These four tiny ELF objects are synthetic parser/rewriter inputs and
    // outputs, hash-pinned in docs/fixture-manifest.tsv. They are never loaded as
    // product implementations. Other ELF/executable paths remain unclassified.
    if matches!(
        path,
        "crates/vendor-remote/tests/fixtures/hexagon32-input.elf"
            | "crates/vendor-remote/tests/fixtures/hexagon32-reference-swiv.elf"
            | "crates/vendor-remote/tests/fixtures/hexagon64-input.elf"
            | "crates/vendor-remote/tests/fixtures/hexagon64-reference-swiv.elf"
    ) {
        return Some("pinned synthetic ELF parser/rewriter fixture; not executable product code");
    }
    if path == "crates/vendor-remote/examples/reference/inputs.sha256" {
        return Some("frozen external reference input hash inventory");
    }
    if path == ".github/workflows/ci.yml" {
        return Some("declarative CI entry point; substantive tasks are Rust");
    }
    None
}
pub(crate) fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.chars().any(char::is_control)
        && Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}
pub fn gather(root: &Path) -> io::Result<Vec<SourceFile>> {
    fn visit(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
        for item in fs::read_dir(dir)? {
            let item = item?;
            let path = item.path();
            let rel = path.strip_prefix(root).unwrap();
            // Recomputed when an extracted source package is packaged again.
            if rel == Path::new("PACKAGE_MANIFEST.tsv") {
                continue;
            }
            let name = item.file_name();
            let ty = item.file_type()?;
            let top_level = rel.components().count() == 1;
            if top_level && (ty.is_dir() || ty.is_file()) && name == ".git" {
                continue;
            }
            // A name alone must not hide source. Recognize only root Cargo
            // caches with Cargo's standard cache-directory signature.
            if top_level
                && ty.is_dir()
                && name
                    .to_str()
                    .is_some_and(|name| name == "target" || name.starts_with("target-"))
                && fs::read(path.join("CACHEDIR.TAG")).is_ok_and(|tag| {
                    tag.starts_with(b"Signature: 8a477f597d28d172789f06886806bc55")
                })
            {
                continue;
            }
            if ty.is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("source symlink rejected: {}", rel.display()),
                ));
            }
            if ty.is_dir() {
                visit(root, &path, out)?;
            } else if ty.is_file() {
                out.push(rel.to_owned());
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "special source file rejected",
                ));
            }
        }
        Ok(())
    }
    let mut paths = Vec::new();
    visit(root, root, &mut paths)?;
    paths.sort();
    let mut out = Vec::new();
    for path in paths {
        let name = path
            .to_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "source path must be UTF-8"))?
            .replace('\\', "/");
        if !safe_name(&name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsafe archive path",
            ));
        }
        let len = fs::metadata(root.join(&path))?.len();
        if len > 64 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("source file exceeds 64 MiB: {name}"),
            ));
        }
        let bytes = fs::read(root.join(&path))?;
        out.push(SourceFile {
            sha256: sha256(&bytes),
            bytes,
            role: role(&name).unwrap_or("UNCLASSIFIED"),
            path: name,
        });
    }
    Ok(out)
}
pub fn audit(files: &[SourceFile]) -> AuditReport {
    let mut out = AuditReport::default();
    for file in files {
        out.total_bytes += file.bytes.len() as u64;
        if let Some(expected) = reviewed_tokenizer_data_sha256(&file.path)
            && (file.sha256 != expected || crate::digest::sha256(&file.bytes) != expected)
        {
            out.errors.push(format!(
                "reviewed tokenizer data SHA-256 drift: {}",
                file.path
            ));
        }
        if let Some(expected) = reviewed_evidence_sha256(&file.path)
            && (file.sha256 != expected || crate::digest::sha256(&file.bytes) != expected)
        {
            out.errors
                .push(format!("reviewed evidence SHA-256 drift: {}", file.path));
        }
        if file.role == "UNCLASSIFIED" {
            out.errors
                .push(format!("unclassified non-Rust item: {}", file.path));
        }
        if file.path.ends_with(".rs") {
            out.rust_files += 1;
            let text = String::from_utf8_lossy(&file.bytes);
            out.rust_lines += text.lines().count();
            for (i, line) in text.lines().enumerate() {
                let code = line.trim();
                if !code.starts_with("//")
                    && (code.starts_with("unsafe ") || code.contains(" unsafe "))
                    && (code.contains("unsafe {")
                        || code.contains("unsafe fn ")
                        || code.contains("unsafe impl ")
                        || code.contains("unsafe extern "))
                {
                    out.unsafe_mentions.push(format!("{}:{}", file.path, i + 1));
                }
                if (code.contains("include_str!") || code.contains("include_bytes!"))
                    && [".cpp\"", ".c\"", ".py\"", ".js\"", ".cu\"", ".wgsl\""]
                        .iter()
                        .any(|suffix| code.contains(suffix))
                {
                    out.errors.push(format!(
                        "foreign implementation include candidate at {}:{}",
                        file.path,
                        i + 1
                    ));
                }
            }
        } else {
            out.non_rust_files += 1;
        }
    }
    out
}
pub fn non_rust_allowlist(files: &[SourceFile]) -> String {
    let mut out = String::from("path\trole\tsha256\n");
    for f in files {
        if !f.path.ends_with(".rs") {
            out.push_str(&format!("{}\t{}\t{}\n", f.path, f.role, f.sha256));
        }
    }
    out
}

/// Check an extracted checkpoint's integrity, including missing or added files.
/// Build caches and the generated manifest itself are intentionally excluded.
pub fn verify_extracted_manifest(root: &Path) -> io::Result<Vec<String>> {
    let manifest = fs::read_to_string(root.join("PACKAGE_MANIFEST.tsv"))?;
    let mut expected = std::collections::BTreeMap::new();
    if manifest.lines().next() != Some("sha256\tbytes\tpath") {
        return Err(zip_error("invalid package manifest header"));
    }
    for line in manifest.lines().skip(1) {
        let parts: Vec<_> = line.split('\t').collect();
        if parts.len() != 3 || !safe_name(parts[2]) {
            return Err(zip_error("invalid package manifest row"));
        }
        let bytes: usize = parts[1]
            .parse()
            .map_err(|_| zip_error("invalid manifest byte count"))?;
        if parts[0].len() != 64 || !parts[0].bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(zip_error("invalid manifest digest"));
        }
        if expected
            .insert(parts[2].to_string(), (parts[0].to_string(), bytes))
            .is_some()
        {
            return Err(zip_error("duplicate package manifest path"));
        }
    }
    if expected.is_empty() {
        return Err(zip_error("empty package manifest"));
    }
    let mut errors = Vec::new();
    for file in gather(root)? {
        match expected.remove(&file.path) {
            None => errors.push(format!("unlisted file: {}", file.path)),
            Some((hash, len)) => {
                if hash != file.sha256 || len != file.bytes.len() {
                    errors.push(format!("changed file: {}", file.path));
                }
            }
        }
    }
    for path in expected.keys() {
        errors.push(format!("missing file: {path}"));
    }
    Ok(errors)
}
fn u16le(w: &mut impl Write, n: u16) -> io::Result<()> {
    w.write_all(&n.to_le_bytes())
}
fn u32le(w: &mut impl Write, n: u32) -> io::Result<()> {
    w.write_all(&n.to_le_bytes())
}
fn zip_error(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s)
}
#[derive(Debug, Clone)]
pub struct PackageReport {
    pub files: usize,
    pub source_bytes: u64,
    pub zip_bytes: u64,
    pub sha256: String,
}
pub fn write_zip(root: &Path, output: &Path) -> io::Result<PackageReport> {
    let mut files = gather(root)?;
    let report = audit(&files);
    if !report.errors.is_empty() {
        return Err(zip_error(&report.errors.join("\n")));
    }
    let mut manifest = String::from("sha256\tbytes\tpath\n");
    for f in &files {
        manifest.push_str(&format!("{}\t{}\t{}\n", f.sha256, f.bytes.len(), f.path));
    }
    files.push(SourceFile {
        path: "PACKAGE_MANIFEST.tsv".into(),
        sha256: sha256(manifest.as_bytes()),
        bytes: manifest.into_bytes(),
        role: "generated integrity manifest",
    });
    files.sort_by(|a, b| a.path.cmp(&b.path));
    if files.windows(2).any(|w| w[0].path == w[1].path) {
        return Err(zip_error("duplicate ZIP path"));
    }
    if files.len() > u16::MAX as usize {
        return Err(zip_error("ZIP64 entry count unsupported"));
    }
    if output.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists; choose a new checkpoint name",
        ));
    }
    let parent = output.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let partial = output.with_extension("zip.partial");
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)?;
    let result = (|| {
        let mut offset = 0u64;
        let mut directory = Vec::new();
        for f in &files {
            let name = f.path.as_bytes();
            let name_len =
                u16::try_from(name.len()).map_err(|_| zip_error("ZIP filename too long"))?;
            let size = u32::try_from(f.bytes.len())
                .map_err(|_| zip_error("ZIP64 file size unsupported"))?;
            let start = u32::try_from(offset).map_err(|_| zip_error("ZIP64 offset unsupported"))?;
            let crc = crc32(&f.bytes);
            u32le(&mut writer, 0x04034b50)?;
            u16le(&mut writer, 20)?;
            u16le(&mut writer, 0x800)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0x21)?;
            u32le(&mut writer, crc)?;
            u32le(&mut writer, size)?;
            u32le(&mut writer, size)?;
            u16le(&mut writer, name_len)?;
            u16le(&mut writer, 0)?;
            writer.write_all(name)?;
            writer.write_all(&f.bytes)?;
            offset += 30 + u64::from(name_len) + u64::from(size);
            directory.push((name, name_len, size, start, crc));
        }
        let central_start =
            u32::try_from(offset).map_err(|_| zip_error("ZIP64 central offset unsupported"))?;
        for (name, name_len, size, start, crc) in directory {
            u32le(&mut writer, 0x02014b50)?;
            u16le(&mut writer, (3 << 8) | 20)?;
            u16le(&mut writer, 20)?;
            u16le(&mut writer, 0x800)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0x21)?;
            u32le(&mut writer, crc)?;
            u32le(&mut writer, size)?;
            u32le(&mut writer, size)?;
            u16le(&mut writer, name_len)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0)?;
            u16le(&mut writer, 0)?;
            u32le(&mut writer, 0o100644 << 16)?;
            u32le(&mut writer, start)?;
            writer.write_all(name)?;
            offset += 46 + u64::from(name_len);
        }
        let central_size = u32::try_from(offset - u64::from(central_start))
            .map_err(|_| zip_error("ZIP64 directory size unsupported"))?;
        u32le(&mut writer, 0x06054b50)?;
        u16le(&mut writer, 0)?;
        u16le(&mut writer, 0)?;
        u16le(&mut writer, files.len() as u16)?;
        u16le(&mut writer, files.len() as u16)?;
        u32le(&mut writer, central_size)?;
        u32le(&mut writer, central_start)?;
        u16le(&mut writer, 0)?;
        writer.flush()?;
        writer.sync_all()?;
        Ok(())
    })();
    drop(writer);
    if let Err(e) = result {
        let _ = fs::remove_file(&partial);
        return Err(e);
    }
    // The caller owns this output path. A hard-link install refuses races that
    // create it between the existence check and finalization.
    fs::hard_link(&partial, output)?;
    fs::remove_file(&partial)?;
    let (zip_bytes, hash) = crate::digest::hash_reader(File::open(output)?)?;
    Ok(PackageReport {
        files: files.len(),
        source_bytes: report.total_bytes,
        zip_bytes,
        sha256: hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fn temp() -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "llama-package-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }
    #[test]
    fn archive_reproducible_and_no_caches() {
        let t = temp();
        let r = t.join("src");
        fs::create_dir_all(r.join("target")).unwrap();
        fs::write(r.join("README.md"), b"checkpoint").unwrap();
        fs::write(r.join("target/secret.bin"), b"cache").unwrap();
        fs::write(
            r.join("target/CACHEDIR.TAG"),
            b"Signature: 8a477f597d28d172789f06886806bc55\n",
        )
        .unwrap();
        let a = write_zip(&r, &t.join("a.zip")).unwrap();
        let b = write_zip(&r, &t.join("b.zip")).unwrap();
        assert_eq!(a.sha256, b.sha256);
        assert_eq!(a.files, 2);
        assert!(write_zip(&r, &t.join("a.zip")).is_err());
        fs::remove_dir_all(t).unwrap();
    }
    #[test]
    fn source_audit_rejects_foreign_code() {
        let f = SourceFile {
            path: "crates/app/main.cpp".into(),
            bytes: b"int main() {}".to_vec(),
            sha256: String::new(),
            role: "UNCLASSIFIED",
        };
        assert_eq!(audit(&[f]).errors.len(), 1);
        assert!(!safe_name("../escape"));
        assert!(!safe_name("/abs"));
        assert!(!safe_name("a\\b"));
        assert!(!safe_name("C:/windows"));
    }
    #[test]
    fn manifest_detects_same_length_corruption_and_extra_files() {
        let t = temp();
        fs::write(t.join("README.md"), "hello").unwrap();
        let manifest = format!("sha256\tbytes\tpath\n{}\t5\tREADME.md\n", sha256(b"hello"));
        fs::write(t.join("PACKAGE_MANIFEST.tsv"), manifest).unwrap();
        assert!(verify_extracted_manifest(&t).unwrap().is_empty());
        fs::write(t.join("README.md"), "jello").unwrap();
        assert_eq!(
            verify_extracted_manifest(&t).unwrap(),
            ["changed file: README.md"]
        );
        fs::write(t.join("extra.md"), "extra").unwrap();
        assert_eq!(verify_extracted_manifest(&t).unwrap().len(), 2);
        fs::remove_dir_all(t).unwrap();
    }
    #[test]
    fn cache_exclusions_require_root_location_and_cargo_signature() {
        let t = temp();
        fs::create_dir_all(t.join("target-marked")).unwrap();
        fs::write(
            t.join("target-marked/CACHEDIR.TAG"),
            b"Signature: 8a477f597d28d172789f06886806bc55\n",
        )
        .unwrap();
        fs::write(t.join("target-marked/build.cpp"), b"generated cache").unwrap();
        fs::create_dir_all(t.join("target-unmarked")).unwrap();
        fs::write(t.join("target-unmarked/hidden.cpp"), b"int hidden;").unwrap();
        fs::create_dir_all(t.join("crates/target-marked")).unwrap();
        fs::write(
            t.join("crates/target-marked/CACHEDIR.TAG"),
            b"Signature: 8a477f597d28d172789f06886806bc55\n",
        )
        .unwrap();
        fs::write(t.join("crates/target-marked/hidden.cpp"), b"int hidden;").unwrap();
        let files = gather(&t).unwrap();
        assert!(!files.iter().any(|f| f.path.starts_with("target-marked/")));
        assert!(files.iter().any(|f| f.path == "target-unmarked/hidden.cpp"));
        assert!(
            files
                .iter()
                .any(|f| f.path == "crates/target-marked/hidden.cpp")
        );
        assert!(!audit(&files).errors.is_empty());
        fs::remove_dir_all(t).unwrap();
    }

    #[test]
    fn special_data_roles_do_not_allow_arbitrary_foreign_implementations() {
        for path in [
            "LICENSE-UPSTREAM",
            "docs/imports/t05-t08/LICENSE",
            "docs/imports/t09-t12/NOTICE",
            "crates/llama-behavior/LICENSE-MIT.txt",
            "crates/llama-behavior/LICENSE-LLAMA-CPP.txt",
            "crates/llama-behavior/LICENSE-MICROSOFT-STL.txt",
            "crates/cpu-threadpool/LICENSE-LLAMA-CPP.txt",
            "crates/tensor/LICENSE-MIT.txt",
            "crates/tensor/LICENSE-LLAMA-CPP.txt",
            "crates/tensor/LICENSE-MICROSOFT-STL.txt",
            ".github/workflows/ci.yml",
            "fixtures/inference/ggml-vocab-llama-spm.gguf",
            "crates/vendor-remote/tests/fixtures/hexagon32-input.elf",
            "crates/checkpoint/tests/fixtures/original-edges-linux-report.json.zlib",
            "crates/checkpoint/tests/fixtures/original-edges-windows-report.json.zlib",
            "crates/checkpoint/tests/fixtures/original-linux-report.json.zlib",
            "crates/checkpoint/tests/fixtures/original-windows-report.json.zlib",
        ] {
            assert!(role(path).is_some(), "{path}");
        }
        for path in [
            "crates/runtime/runtime.cpp",
            "fixtures/unreviewed.elf",
            "fixtures/old.dll",
            "fixtures/unreviewed.json.zlib",
            "crates/checkpoint/tests/fixtures/unreviewed-report.json.zlib",
            "crates/checkpoint/tests/fixtures/original-linux-report.json.zlib.extra",
            "crates/other/tests/fixtures/original-linux-report.json.zlib",
            "crates/checkpoint/src/original-linux-report.json.zlib",
            ".github/workflows/unknown.yml",
            "docs/imports/old/LICENSE.cpp",
            "crates/llama-behavior/LICENSE-UNREVIEWED.txt",
            "crates/tensor/LICENSE-UNREVIEWED.txt",
        ] {
            assert!(role(path).is_none(), "{path}");
        }
    }
    #[test]
    fn reviewed_evidence_is_byte_bound_and_does_not_admit_unknown_paths() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for &(path, expected) in REVIEWED_EVIDENCE_ARCHIVES
            .iter()
            .chain(REVIEWED_NATIVE_CAPTURE_FILES)
        {
            let bytes = fs::read(root.join(path)).unwrap();
            let mut file = SourceFile {
                path: path.into(),
                sha256: crate::digest::sha256(&bytes),
                bytes,
                role: role(path).unwrap(),
            };
            assert_eq!(file.sha256, expected, "{path}");
            assert!(audit(std::slice::from_ref(&file)).errors.is_empty());
            file.bytes.push(0);
            // Even a forged precomputed digest cannot bypass the byte check.
            assert!(!audit(std::slice::from_ref(&file)).errors.is_empty());
        }
        for path in [
            "evidence/2026-11-14/c-threadpool-scheduling/unreviewed.tar.gz",
            "evidence/2026-11-14/c-threadpool-scheduling/original-gnu.tar.gz.extra",
            "evidence/other/original-gnu.tar.gz",
            "crates/runtime/original-gnu.tar.gz",
            "evidence/2026-11-14/gguf-hash-native-stdio/unreviewed.tar.gz",
            "evidence/2026-11-14/compact-apps/unreviewed.response.bin",
            "evidence/2026-11-14/compact-apps/compact-app-gnu-debug-v1/gemma-f16-health.response.bin.extra",
            "evidence/other/gemma-f16-health.response.bin",
            "crates/runtime/gemma-f16-health.response.bin",
        ] {
            assert!(role(path).is_none(), "{path}");
        }
    }

    #[test]
    fn builtin_tokenizer_data_is_byte_bound_without_directory_admission() {
        let path = "crates/convert/src/data/ggml-vocab-gpt-neox.gguf";
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let bytes = fs::read(root.join(path)).unwrap();
        assert_eq!(bytes.len(), 1_771_431);
        assert_eq!(&bytes[..8], b"GGUF\x03\x00\x00\x00");
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0);
        let mut file = SourceFile {
            path: path.into(),
            sha256: crate::digest::sha256(&bytes),
            bytes,
            role: role(path).unwrap(),
        };
        assert_eq!(file.sha256, reviewed_tokenizer_data_sha256(path).unwrap());
        assert!(audit(std::slice::from_ref(&file)).errors.is_empty());
        file.bytes[16] ^= 1;
        // A same-length edit is rejected even with the old precomputed digest.
        assert!(!audit(std::slice::from_ref(&file)).errors.is_empty());
        for unreviewed in [
            "crates/convert/src/data/unreviewed.gguf",
            "crates/convert/src/data/ggml-vocab-gpt-neox.gguf.extra",
            "crates/other/src/data/ggml-vocab-gpt-neox.gguf",
        ] {
            assert!(role(unreviewed).is_none(), "{unreviewed}");
        }
    }
}
