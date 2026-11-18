# GGML chunk quantization and table ownership

This slice implements `ggml_quantize_init`, `ggml_quantize_free`,
`ggml_quantize_requires_imatrix` and `ggml_quantize_chunk` in Rust. The frozen
source archive is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The declarations are in `ggml.h` 2993–3019, the public switches and offsets in
`ggml.c` 8175–8292, and the row algorithms and table owners in
`ggml-quants.c`.

## Exact source dispatch

The chunk entry point has the same 29 format arms as the original:

| Group | Chunk formats |
| --- | --- |
| Scalar storage | F32, F16, BF16, F8_E4M3 |
| Legacy packed | Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 |
| K packed | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| IQ packed | IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M |
| Other packed | TQ1_0, TQ2_0, MXFP4, NVFP4 |

The activation codecs Q8_1/Q8_K and integer/F64 conversions remain separate;
they have no frozen chunk arm and are rejected before foreign reads or writes.
`ggml_quantize_requires_imatrix` is true only for IQ2_XXS, IQ2_XS and IQ1_S,
including on zero-row calls. IQ1_M accepts absent importance. The raw-enum query
returns false for other values. The original init switch has no work for types
without a dynamic table, including unknown integer values; it does not imply
that chunk encoding supports those values.

`start` counts F32 input elements and must align to a complete block and row.
The destination starts at `(start / columns) * row_bytes`; the return value is
the encoded size of this chunk, excluding that offset. Each row uses the same
unshifted importance vector of `columns` floats. Legacy weighted variance is
calculated over the entire row. Eleven source formats ignore importance:
Q1_0/Q2_0/Q8_0, TQ1_0/TQ2_0, MXFP4/NVFP4/F8_E4M3 and F32/F16/BF16. Their unused
importance pointer is not dereferenced or validated by this entry point.

The implementation calls the maintained Rust encoders and preserves a distinct
IQ4_NL source choice. The public chunk function uses the refined `ntry=7` search
even with null importance. The existing unweighted reference-row codec uses
`ntry=-1`; its arithmetic and existing fixtures remain unchanged. The new
`llama_quant::quantize_chunk_row` selects the chunk behavior explicitly.

## Actual initialization and freeing

The former permanent `OnceLock` owners are replaced with one synchronized
registry of six immutable table objects: IQ2_XXS, IQ2_XS, IQ2_S, shared
IQ1_S/IQ1_M, IQ3_XXS and IQ3_S. This matches the original four IQ1/IQ2 entries and
two IQ3 entries. Initialization builds the original integer grid, direct map and
neighbor shells only when that entry is absent. Normal row encoders acquire
these same tables automatically.

Freeing atomically removes every cached owner. An encoder already reading a
table holds an `Arc` lease until its row completes; it cannot read freed memory.
A later acquisition builds a fresh table. With no active leases, freeing drops
the table allocations before returning. With active rows, detached generations
are released when their last reader ends. Repeated init and free are valid.
There is no empty placeholder lifecycle API.

Table publication occurs only after a complete successful build. Mutex poison
recovery relies on that narrow invariant: every published entry is complete and
immutable, and removing ownership cannot produce a partial table. Builders keep
their fallible vector allocations private until publication. The ordinary Rust
allocator-abort limitation stated in the crate's foreign contract still applies.

## Checked foreign-call boundary

The wrapper accepts positive row widths, nonnegative starts/counts, complete
blocks, at most 16,777,216 source elements per chunk and row, and checked pointer
offset/span arithmetic through `ISIZE_MAX`. Storage is currently limited to
little-endian hosts. For an empty chunk, it still performs source-required table
initialization and the required-importance null check, but does not read payloads
or form source/destination slices.

Nonempty calls require live aligned F32 input and active importance allocations.
Writable destination bytes remain exclusive and disjoint from the active input
and importance ranges. Offset prefixes are not encoded. Every row is staged
before the one final foreign write, so a bad later row, invalid active weight,
unsupported type or allocation error leaves the entire destination unchanged.
The chunk stage is at most 64 MiB; the existing row encoder owns its own bounded
temporary allocations. Table memory and concurrent active leases are separate.

The existing checked codec domains still apply: packed inputs and fitted scales
must be representable; active importance must be finite and nonnegative. Scalar
IEEE conversion retains its defined signed-zero, infinity and NaN behavior.
IQ1's original exceptional out-of-bounds neighbor fallback stays a checked
`UnrepresentableScale` error. The unrefined IQ4_NL reference's undefined near-zero
payload handling is unchanged and does not define the refined chunk path.

## Independent evidence and current qualification

The ordinary fixture
`tests/fixtures/ggml-quantize-original.bin` is packed losslessly from two separate
original provider reports. All 95 observation dictionaries and 48 raw-enum
queries were identical across the pinned x64 MSVC and GNU scalar providers.
Both complete report and loaded-provider pins remain in
`tests/fixtures/ggml-quantize-provenance.json`; the fixture catalogue is
`docs/ggml-quantize-fixture-manifest.tsv` at the repository root.

The corpus covers all 29 formats, offsets and two-row chunks, required/optional/
ignored importance, 29 zero-row calls, four scalar IEEE cases, repeated init/free
and seven automatic reinitializations. It preserves 382,112 source bytes, 47,376
importance bytes and 39,694 destination bytes at each of the before/after stages.
The ordinary Rust replay checks the fixture SHA, every query, lifecycle sequence,
all exact encoded and preserved destination bytes, complete source/importance
owners, guards and final EOF. Private allocation sizes were not observed by the
original caller. Separate Rust ownership tests check all six actual cache owners,
shared IQ1 ownership, release/rebuild, a live reader across free, and recovery
from an interrupted unpublished build.

At this source handoff, both original captures and lossless packing have passed.
Rust compilation, strict linting, the ordinary replay and public replay remain
root-owned qualification steps. This evidence does not close release, optimized
backend, model-policy, architecture, throughput or broad port gates.

The maintained standalone IQ1 reference encoder uses its previously qualified
UCRT equal-value ordering. The separate native IQ1 chunk policy and its completed
original captures are detailed below. The V1 reports, fixture and ordinary reader
remain unchanged; the new supplement is stored separately.

## Native IQ1 chunk ordering

The frozen `iq1_sort_helper` compares only finite F32 values. IQ1_S sorts 32
float/index pairs and IQ1_M sorts 16 pairs, each eight bytes; fitting accumulates
weighted prefix sums in that returned order (`ggml-quants.c` 4516–4524,
4589–4601 and 4779–4786). Equal keys can therefore change the final packed bytes
when a C runtime returns a different valid order.

The chunk-only IQ1 path selects these independently observed profiles:

| Target | Pair ordering | Recorded runtime SHA-256 |
| --- | --- | --- |
| x86_64 Windows MSVC | Existing UCRT median-of-three/selection policy | `dedb7611e1abc1ff3852dcac3d4c93a048d729e25b061973b9969f22698f14ca` |
| x86_64 GNU/Linux | Stable ascending finite keys; equal keys retain original index order | `b2cf6c33b74d2f22543b7a469a75b538911e690f769d0b238843a49465b83793` |

For the pinned GNU library, read-only disassembly confirms that `qsort` jumps to
`qsort_r`; these 128/256-byte pair arrays use stack scratch, without the allocation
failure fallback. The recursive merge selects the left item for comparator
results less than or equal to zero in both aligned and generic-copy paths. A
bounded strict-comparison insertion sort reproduces that stable order in safe
Rust, including equal signed zeros. Neither Rust policy calls a platform sort.
This is a frozen-provider contract; it does not claim a C-standard tie guarantee
or qualification of arbitrary libc versions. Other target profiles return
`UnsupportedNativeIq1ChunkProfile` for native IQ1 row encoding. Zero-row public
calls still follow their existing no-payload lifecycle behavior.

Both original tied-value captures passed 24 complete chunks and 32 actual CRT
controls. The Windows control resolved `qsort` from the original library's loaded
PE import address table; the GNU control resolved it through the original ELF
dependency handle. Twenty-four sort controls differ between profiles. Exactly
one chunk, `iq1-19-ties-2-weights-1`, differs in six destination bytes; both
original byte sequences are preserved. The other 23 complete observations are
identical. Source/importance data and return metadata agree for every case.

`ggml-quantize-iq1-{msvc,gnu}.bin` retain all 24 complete observations per profile,
including 196,608 source bytes, 32,768 importance bytes and 10,368 destination
bytes at each before/after stage. `iq1-chunk-sort-{msvc,gnu}.bin` retain every input
word and returned index from the 32 controls. Their pins and exact report/provider
provenance are in `tests/fixtures/ggml-quantize-iq1-provenance.json` and the separate
repository catalogue `docs/ggml-quantize-iq1-fixture-manifest.tsv`.

Four additional ordinary tests check native pair ordering, the existing UCRT
order on both hosts, preserved importance validation, all 24 complete matching
profile C-ABI chunks with guards and untouched inputs, and all 24 MSVC results
through the standalone reference-row APIs on both hosts. The old 640-control
sort test, fitting arithmetic, standalone entry points and V1 corpus are retained.
These tests and exact public replay are pending root-owned compilation and
qualification at this source handoff. This follow-on adds no export or gate
status change.
