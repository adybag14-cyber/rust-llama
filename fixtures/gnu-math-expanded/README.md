# Independent expanded GNU math reference

These original GNU libm captures were frozen before the expanded Rust erf,
log1p, exponential and softplus implementation was written. The unchanged
glibc 2.35 provider supplied every expected word. A separately extracted
glibc 2.43 provider supplied diagnosis only. No expected value came from a
Rust candidate, and no existing fixture or tolerance was changed.

`glibc-2.35-primary.u32le.bin` has 262,459 distinct input records: all 165,496
prior tanh inputs, exact logical inputs from fifteen existing tensor row-policy
cases, and neighborhoods of source branch boundaries. The logical-coordinate
reader respects strides and excludes padding. `glibc-2.35-intermediate.u32le.bin`
has 388,118 records from the union of original old/new exp outputs and scaled
ERF arguments. Both providers replayed that union independently, establishing
the composed outputs without a candidate implementation.

Each 32-byte record contains eight little-endian U32 words: input F32 bits,
erff, expf, log1pf, log1pf(expf), softplus, input times F32 0x3f3504f3, and erff
of that scaled input. Softplus returns input above 20 and otherwise uses the
recorded composition. Signed zeros, infinities, subnormals and NaN payloads
are retained. The probe enforces nearest-even rounding and gradual underflow.
Neither errno nor floating exception flags is part of the arithmetic contract.
The two files contain 650,577 records in total; this is not exhaustive F32
coverage and does not establish portability of unrelated libm functions.

The 2.43 diagnosis found 5,978 primary erff differences, 4,075 log1pf differences,
and zero expf differences. All 2,456 primary softplus changes are attributed to
log1pf: crossing new exp with old log1p restores every original word. The
preserved failed first Rust qualification exposed the same thirteen softplus
differences in the existing strided F32 random case. Its source and failure
remain external evidence; they were not used to choose replacement outputs.

Sun s_erff.c and s_log1pf.c are exact inert source provenance from glibc commit
f94f6d8a3572840d3ba42ab9ace3ea522c99c0c2 and retain their permissive notice.
The exponential translation uses MIT Arm optimized-routines v21.02, commit
6798b507248ad22a289d40668848fc49b2ca5c29: the four Arm source/header files and
complete MIT license are retained. The LGPL comparison files mentioned in the
capture manifest remain external documentary references and are not copied
or translated into the Rust implementation.

The selected original expf address is libm offset 0x7aba0. Its preserved
disassembly records five binary64 fused operations, separate squaring and
scaling, and final F32 narrowing. Rust uses explicit single-rounding mul_add
for those operations. Source equality alone did not determine contraction.
The C probe, Python controller and library source files here are inert text;
none is compiled or loaded by the product. Native binaries and private runtime
libraries remain outside the repository. Full provider identities, input
bindings, source snapshots, capture counts and owned cleanup receipts are in
`original-provider-report.json`.
