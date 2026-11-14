# Phi conversion acceptance

The acceptance.json record binds the independent frozen-source captures,
native package environments, final Rust validation commands and raw receipts.
Final ordinary acceptance uses validation/{windows,linux}/{clippy,debug,release}.
The retained full pretrained receipts are in the adjacent pretrained directory.
They predate the final corpus extension; acceptance.json records the exact
UINT64 arithmetic delta, source-identity distinction and final affected-case
rechecks. No duplicate large pretrained conversion is represented or required.
Earlier runs remain under prior-validation, and initial capture-driver failures
remain under capture-attempts. Those records are not substituted for final
acceptance.

The ordinary corpus compares every output byte by full length and SHA-256.
The independent official Phi-2 check verifies fourteen unchanged inputs before
and after producing three exact full files on each native profile. All model
weights and GGUF outputs remain external.

See docs/PHI_HF_CONVERSION.md and crates/convert/PHI_NOTICES.md for the exact
admitted scope, source identities, licenses and unverified Phi-3 pretrained
weight boundary. The full project release gates remain open.
