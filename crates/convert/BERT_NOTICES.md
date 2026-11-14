# BERT converter source and fixture notices

Dense BERT metadata, tensor aliases, filtering, classifier-label behavior and
vocabulary output follow the user-provided frozen llama.cpp archive:
SHA-256 2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.
Relevant original files include conversion/bert.py, conversion/base.py,
gguf-py/gguf/tensor_mapping.py, gguf-py/gguf/constants.py,
gguf-py/gguf/gguf_writer.py and gguf-py/gguf/vocab.py.
The complete original MIT license is retained in
tests/fixtures/bert-conversion/LICENSE.MIT.txt.

Configuration defaults and tokenizer-class behavior were independently
captured from Transformers 4.57.6. WordPiece, BERT normalization,
pretokenization and decoding were captured from Tokenizers 0.22.2.
Complete Apache-2.0 texts and upstream license/notice files are retained as
LICENSE.APACHE-2.0.txt, TRANSFORMERS-LICENSE.txt and TOKENIZERS-LICENSE.txt.
Captured scalar data and the shared canonical decomposition retain
UNICODE-LICENSE.txt. The runtime does not borrow the Rust host's evolving
Unicode tables for this contract.

The unchanged public tokenizer/model-card data is from BAAI/bge-small-en-v1.5
revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a. Its retained model card
declares MIT and links the FlagEmbedding project. LICENSE.BGE-MIT.txt retains
the complete project MIT text, copyright (c) 2022 staoxiao, acquired from
FlagOpen/FlagEmbedding revision 897baa67c0ffddbfccf4e6776ff55310d67809d4.
bge-license-provenance.json records the immutable API/blob identity.
Acquisition manifests retain checkpoint file hashes and immutable URLs.
No pretrained weights are distributed in this repository.

Bundled numerical tensors are synthetic. Ignored integration tests separately
verify the unchanged external pretrained checkpoint and an exact original
native BERT embedding reference. Original Python/C++ capture programs,
packages and native builds remain outside the maintained product. No foreign
runtime, build script or registry dependency is introduced. The added
llama-inference dependency is a workspace dev dependency for that acceptance
test only.

See docs/BERT_HF_CONVERSION.md and the fixture README for source identities,
independent capture details, measured profiles and explicit boundaries.
