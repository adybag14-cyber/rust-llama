# Gemma converter source and fixture notices

Gemma/Gemma2 metadata, vocabulary behavior, normalization-weight adjustment
and tensor aliases follow the user-provided frozen llama.cpp archive:
SHA-256 2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.
The complete source MIT license is retained in
tests/fixtures/gemma-conversion/LICENSE.MIT.txt. Relevant original files
are conversion/gemma.py, conversion/base.py, gguf-py/gguf/tensor_mapping.py,
gguf-py/gguf/constants.py, gguf-py/gguf/gguf_writer.py and gguf-py/gguf/vocab.py.

Configuration defaults and AutoConfig constructor semantics were captured
from Transformers 4.57.6:

- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma/configuration_gemma.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gemma2/configuration_gemma2.py

Transformers and SentencePiece reference semantics retain their Apache-2.0
license. The complete text is in
tests/fixtures/gemma-conversion/LICENSE.APACHE-2.0.txt.

The unchanged public Gemma tokenizer/configuration data is from
unsloth/gemma-2-2b-it at revision
457f2e15bf550c227ce6ad86e2ec108d3e42c106. It is provided under the Gemma
Terms of Use, including the Section 3.2 restrictions incorporated from the
Gemma Prohibited Use Policy. These terms govern use and redistribution of
that data. The fixture directory preserves LICENSE.GEMMA.txt,
GEMMA_PROHIBITED_USE_POLICY.txt, GEMMA_NOTICE.txt and the unchanged
GEMMA2_MODEL_CARD.txt. public-sidecar-acquisition.json records file
identities, immutable URLs and full-term retrieval provenance. The Rust
implementation itself remains under the repository license.

All bundled numerical weights are synthetic. Synthetic configuration
variants are clearly identified by their case names and capture definitions.
The original Gemma SentencePiece identity was verified against public
official API metadata; no gated file retrieval or credential use occurred.
This extension does not claim pretrained HF-weight conversion.

Native original-source capture programs, Python packages and builds remain
outside the maintained product. No foreign runtime, new build script or
registry dependency is introduced. See docs/GEMMA_HF_CONVERSION.md and the
adjacent fixture README for the independent evidence and exact boundaries.
