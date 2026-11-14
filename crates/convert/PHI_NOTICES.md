# Phi converter source and fixture notices

The Phi-2/Phi-3 metadata, generated RoPE tensors, vocabulary behavior and
tensor aliases follow the user-provided frozen llama.cpp archive with SHA-256
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.
The complete source MIT license is retained in
tests/fixtures/phi-conversion/LICENSE.MIT.txt. The source behavior is in
conversion/phi.py and conversion/base.py; mapping data is from
gguf-py/gguf/tensor_mapping.py and gguf-py/gguf/constants.py.

Configuration defaults and AutoConfig semantics follow Transformers 4.57.6:

- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/phi/configuration_phi.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/phi3/configuration_phi3.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/codegen/tokenization_codegen_fast.py

Transformers, Tokenizers and SentencePiece reference semantics are
Apache-2.0 licensed. The complete Apache-2.0 license is retained in
tests/fixtures/phi-conversion/LICENSE.APACHE-2.0.txt.
The GPT-2 tokenizer data reused by the synthetic corpus retains its separate
Modified MIT license in LICENSE.GPT2.txt; gpt2-sidecar-provenance.json
identifies its pinned revision, URLs and unchanged base sidecars.

Official Microsoft Phi-2 and Phi-3 checkpoint sidecars retain their MIT
licenses and original model cards. The Phi-2 acquisition manifest identifies
the unchanged checkpoint at revision
810d367871c1d460086d9f82db8696f2e0a0fcd0. LICENSE.PHI2.txt,
PHI2_NOTICE.txt and PHI2_MODEL_CARD.txt preserve its complete notices.
The corresponding Phi-3 sidecar manifest, LICENSE.PHI3.txt and
PHI3_MODEL_CARD.txt preserve its source identities and notices.

Numerical weights in the ordinary corpus are synthetic. The complete official
Phi-2 pretrained checkpoint and all generated GGUF outputs remain external.
Phi-3 sidecar coverage does not establish unchanged pretrained HF weight
conversion. Native original-source capture programs, Python packages and
builds remain outside the maintained product. This extension introduces no
foreign runtime or registry dependency.
