# MPT converter source and fixture notices

MPT configuration handling, GGUF metadata, tensor aliases and vocabulary
fallback follow the user-provided frozen llama.cpp archive:
SHA-256 2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.

The complete source MIT license is retained in
tests/fixtures/mpt-conversion/LICENSE.MIT.txt. Relevant original files are
conversion/mpt.py, conversion/base.py, gguf-py/gguf/tensor_mapping.py,
gguf-py/gguf/constants.py, gguf-py/gguf/gguf_writer.py and gguf-py/gguf/vocab.py.
The adjacent provenance.json records their immutable file identities.

Configuration defaults and AutoConfig constructor semantics were captured
from Transformers 4.57.6:

- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/mpt/configuration_mpt.py

Transformers and SentencePiece reference semantics retain their Apache-2.0
license. The complete text is in
tests/fixtures/mpt-conversion/LICENSE.APACHE-2.0.txt.

The GPT-2 BPE data reused by synthetic tests comes from
openai-community/gpt2 at revision
607a30d783dfa663caf39e06633721c8d4cfcd7e. It retains the GPT-2 Modified MIT
license in LICENSE.GPT2.txt. gpt2-sidecar-provenance.json identifies the
unchanged base sidecars; individual request variants disclose their modified
configuration/tokenizer data through the source input manifest.

The separate unchanged pretrained checkpoint is
hishab/titulm-mpt-1b-v1.0 at revision
f12166bd26a3097ef84c606b2e79827674d53869. Its original model card identifies
the Apache-2.0 license. TITULM_MODEL_CARD.txt is retained unchanged and
pretrained-acquisition.json records immutable URLs and verified Git/LFS
identities. The numerical checkpoint and converted full model files remain
external; neither is redistributed in the fixture pack.

All bundled numerical weights are synthetic. The real checkpoint is used
only by the explicitly ignored pretrained replay test. It is distinct from
ordinary synthetic regression coverage.

Native original-source capture programs, Python packages and builds remain
outside the maintained product. No foreign runtime, new build script or
registry dependency is introduced. See docs/MPT_HF_CONVERSION.md and the
adjacent fixture README for evidence and conversion boundaries.
