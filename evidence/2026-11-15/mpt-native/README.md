# MPT native C context qualification

The original MSVC and GNU libraries independently captured 190 requests over 63
small structural MPT models before the Rust component was admitted. Their
outcomes remain separate: 135 executed, 25 executed with a decode error, five
model rejections, 22 source assertions and three other source process failures
per platform. Source process failures are observations; they are not converted
into claims that the model format is invalid.

Four Rust libraries (MSVC/GNU, debug/release) each repeat 154 complete original
requests and 36 explicit checked boundaries. The complete native census is 760
requests: 616 exact replays and 144 checked boundaries. Each library compares
7,569 output files / 56,020,195 bytes, including 1,217,024 logit words and 36,020
embedding words, with its same-platform original reference. Full state,
snapshot and session bytes are included in these comparisons.

The 154 replay requests comprise 48 baseline lifecycles, 97 physical cache and
storage cases, and nine cancellation/invalid-token cases. The 36 checked
boundaries comprise 15 model cases, 18 Q/K normalization reservation cases,
one nonflash worker case and two evaluation-callback cases. Six selected Rust
tests cover those groups and preservation of an existing destination for the
unsupported MPT model saver. Complete FFI, MPT high-level integration and model
runtime suites run in both build modes, with strict compiled test censuses and
Clippy. The exact selected execution totals are recorded in manifest.json.

The admitted C weight cap remains 2 GiB and temporary vectors remain capped at
32 MiB. Nonflash execution remains one worker; Q/K-normalized MPT reserves one
microbatch token and one sequence. No C exports are added: the isolated base plus
this component retains 310 exports. This structural fixture does not qualify
pretrained MPT C inference. The first failed original capture is retained: its
Q/K-normalized baseline reserved four sequences and hit the frozen reshape
assertion. The version2 corpus fixes that baseline and separately captures all
18 reservation boundaries, without changing or deleting the version1 evidence.
The first Rust qualification is also retained as failed: its existing high-level
integration test still expected three source-valid MPT contexts to be rejected.
The reviewed test-only correction now requires successful construction. It does
not change runtime implementation, original expectation bytes, or any later
checkpoint, cancellation, and embedding assertions. Both admission receipts and
the exact correction source bundle remain included in this evidence.

The first recovery publication attempt is retained as failed. It reached the
additional host toolchain audit after both native-profile audits, then rejected
the qualified GNU nm path because the inherited path helper maps /home but not
/usr. No evidence files had been published. The version2 recovery publisher
maps that exact qualified nm file through the same Ubuntu provider and retains
the absolute-path, no-link and full-file hash requirements.

Every copied JSON/log/text receipt is preserved byte-for-byte with its original
path, length and SHA-256. Reviewed helpers and the unchanged native caller are
included as inert .txt source copies. The complete candidate and original output
inventories are pinned in manifest.json. Expected output bytes are deduplicated
in fixtures/ffi/mpt-context/data-msvc.bin and data-gnu.bin; raw native output files
remain in C:/Users/adyba/rust-llama-reference/mpt-native-20261115. Packaging
revalidates all exact comparisons and hashes the actual four DLL/SO artifacts;
it does not compile or execute a library, caller or test.
