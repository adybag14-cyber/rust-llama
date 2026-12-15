# Bounded GGML reflection, dimensions and clocks

This integration adapts the Rust [November implementation](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/crates/ffi/src)
to the current descriptor and callback registry. The new exports describe
data and operations. They neither allocate graphs nor indicate that a
backend can execute the named operation. In particular:

* Type slots 0 through 43, their removed entries, operation names and
  precision tags belong to the frozen C header. The independently
  supported PTQ1_0 extension does not become an old enum entry.
* Pure queries require a live, aligned and fully initialized descriptor
  of the declared ABI size. On the qualified 64-bit targets the structure
  is 336 bytes with alignment 8. Shape queries never follow the data,
  buffer, source or view pointers. Size queries preserve defined native
  wrapping rather than promising the result can be allocated. Undefined
  signed arithmetic is rejected.
* A query result is **not** an allocation or an access capability.
  `ggml_nbytes`, its padded form, and `ggml_nelements` use the independent
  stored extent for live training tensors and for the invoking thread's
  active callback tensor. Passing a different tensor during a callback
  remains an error, including a byte-for-byte copy. Public queries outside
  those owners can describe caller-owned live C structures. Do **not**
  pass a retired, fabricated or dangling pointer. Backend transfers and
  `ggml_get_name` still require a registered owner.
* Only the raw layout queries use the descriptor's own shape and strides.
  Precision accessors select fixed parameter slots; writes require
  exclusive access, never change the data field and do not authorize
  edits to a registered descriptor. The model and training owners still
  reject tampering.
* The optional output slots of `ggml_unravel_index` can overlap one
  another or writable i64 fields of an exclusive caller-owned
  descriptor. This narrow exception reads the
  dimensions first, checks the requested outputs, then writes in axis
  order. Provide a valid writable aligned i64 at every non-null output.
* The microsecond and millisecond calls describe the same monotonic
  clock on Windows and 64-bit Linux. Their epochs are platform-specific,
  not UTC. Absolute values from different processes or systems should
  not be compared.

For removed slots, the fractional type size follows the original
invalid floating division on x86-64 under ordinary default FP controls;
this does not change the control mode. Other targets only promise a NaN.
Inspect the thread-local error after a checked call, clearing any prior
error first. A null pointer, zero, false or NaN alone is not a universal
error indicator.

## Exercise the public boundary

~~~sh
cargo test -p llama-ffi --offline --locked ggml_
cargo test -p llama-ffi --offline --locked descriptor_guards
~~~

The imported tests cover metadata slot tables, inactive type slots,
signed and padded dimensions, noncanonical layouts, raw precision-bit
preservation and alias ordering. Separate tests distinguish registered
extent reads from out-of-owner transfers. These are scoped domain checks,
not a claim of full graph, training, accelerator or C++ compatibility.
