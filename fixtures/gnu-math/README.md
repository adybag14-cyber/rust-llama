# Frozen GNU tanh profile

The original GNU CPU profile was measured with glibc 2.35. A hosted Ubuntu
26.04 runner reproduced three Gemma failures when Rust inherited its newer
system tanhf. With the same existing Rust executables and original C++ caller,
an isolated glibc 2.43 runtime reproduced the exact CI failure words in both
debug and release. An external legacy-tanh shim restored all six Rust test
executions and both complete original Gemma2 JSON files to their frozen bytes.
The experiment changed no existing model, input, expected output or tolerance.

`glibc-2.35-reference.u32le.bin` is the unchanged independent system-libm
capture made before the Rust arithmetic was written. Each 12-byte record is
three little-endian U32 words: input F32 bits, tanhf output bits, expm1f output
bits. There are 165,496 distinct inputs, including every F16 encoding promoted
to F32, exponent/mantissa boundaries, dense finite values, branch neighborhoods
and deterministic raw-bit samples. Signed zeros, subnormals, infinities and NaN
payloads are retained. The probe uses nearest-even and disables FTZ/DAZ.

The maintained Rust implementation reproduces the measured tanh calculation
and its private expm1 helper. It intentionally preserves the frozen result,
which can differ in the last bit from newer correctly rounded implementations.
The environment contract does not include errno or floating exception flags.
Other native targets retain their existing platform tanh path. This corpus
does not claim exhaustive coverage of all 2^32 inputs or all other libm calls.

The two `.c.txt` library files are inert licensed provenance from glibc commit
f94f6d8a3572840d3ba42ab9ace3ea522c99c0c2. The probe and Python driver are also
inert provenance. No C code, external helper, preload or downloaded library is
part of the Rust product build or runtime. The complete original/private library
identities, ownership receipts, compiler commands, source guards and comparison
results are in `provider-diagnosis.json`. Executables and private system libraries
remain in the external reference workspace.
