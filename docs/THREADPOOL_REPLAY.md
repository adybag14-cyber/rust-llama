# Native CPU threadpool replay

The paired [archived references](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/ffi/threadpool)
were captured from the source CPU library without OpenMP. The
[fixture manifest](threadpool-c-fixture-manifest.tsv) pins the original
files. The two profiles carry the same schedule, not a shared output
oracle. Neither profile is selected by looking for the closer answer.

Each matching x86-64 target (Windows MSVC or Linux GNU) runs:

- The frozen parameter layout, six initializations and nine equivalence
  decisions. The current ABI returns a byte for each C boolean.
- Thirteen decoder cases and twelve BERT encoder cases, with five
  successive calls each. The calls exercise generation and batch pools,
  pause and resume, worker count changes, detachment and reattachment.
- All 73,216 decoder logit words and 528 encoder embedding words,
  in order without gaps, compared by raw bits. Flash-enabled decoder
  cases check the worker partition totals separately.
- A lifetime check: free a public pool after attachment, then decode
  through the context that retains its own worker reference.

The test adapts the draft's typed handle to the current opaque handle.
It does not replace the owner registry, create threads at specific
priorities, set CPU affinities or claim throughput equivalence.

~~~sh
cargo test --locked --offline -p llama-ffi threadpool -- --test-threads=1
cargo test --release --locked --offline -p llama-ffi threadpool -- --test-threads=1
~~~

A framing-only test also runs on other targets. It checks the paired
plans, stage widths, offsets and configuration transitions; it is not
a numerical replay. Check that both native reference tests actually
ran on each matching host.
