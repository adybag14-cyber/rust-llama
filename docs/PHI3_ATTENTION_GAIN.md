# Phi-3 long-context attention gain

A legacy scaling tag alone does not determine the Phi-3 attention gain.
The frozen Transformers 4.57.6 Phi3Config maps a validated root
`rope_scaling.type` of `su` or `yarn` to LongRoPE. On raw fallback the
source converter still uses the YaRN formula. Treating both as raw gives a
GGUF file of the right size with the wrong attention scale.

For a context extension ratio `s > 1` and original context `n`, the two
branches are `sqrt(1 + ln(s) / ln(n))` and `1 + 0.1 ln(s)`. The converter
keeps all working arithmetic in F64 until the GGUF F32 value is written.
A different key, nested override, invalid source config or explicit
`rope_parameters` does not qualify for this alias. This correction recognizes
only the current explicit Phi-3 input family. It does not grant automatic
tokenizer fallback or general checkpoint support.

## Independent replay

Original records: [draft #1, Phi archive](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/crates/convert/tests/fixtures/phi-conversion).
The case IDs are zero-based indices in both `windows` and `linux` arrays.
Both historical profiles agree for every selected source file, command,
expected length and digest, or refusal. Use
`cargo test --locked -p llama-convert phi3` for the focused regressions.

* Original `pipeline.json` SHA-256:
  `8c8748eea05f935482136a8ae266ff3eba99c5722721927e91200b9d5a63ad32`.
* Original `pipeline.bin` SHA-256:
  `b1f9848d6833bce7cc3054703ab59f5b17f2e4f29fc33e94dd1757941ee9ca73`.
* The [index](../crates/convert/tests/fixtures/phi3-gain/cases.tsv) gives
  offsets into the **repacked** input blob. In index order, copy each
  selected `config.json` byte range from its original manifest record.
  Append the common synthetic `model.safetensors`, tokenizer and tokenizer
  config unchanged, once. The test authenticates every file, the full blob
  and recipe, then checks six entire GGUF files (379,776 bytes), both YaRN
  spellings through the binary, and five independent refusal controls.
  `model_name` is `Tiny phi3 Converter Fixture`; QKV fusion and vocabulary-only
  conversion are disabled. No input is a pretrained weight checkpoint.
* On the uncorrected converter, record 183 had 46,976 bytes but SHA-256
  `3e1a21fef43d462e7472789367a93d779f6f0219d84941c64bc5a6da50e11b7a`.
  The independent target is
  `66b15b6f3f20e59716c6367ae84f5fbd69238b02f724d7510ad56e400425aa31`.
  Records 177 and 180 share the latter target, while raw 184 intentionally
  differs from raw 178 and 181.

## Provenance

This patch adapts the draft's validation rules to the current converter.
The [source config](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/phi3/configuration_phi3.py)
is Apache-2.0. The reference conversion follows the frozen llama.cpp archive
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`,
particularly conversion/phi.py. The case directory retains the original
MIT and Apache-2.0 notices, along with the Microsoft Phi-3 attribution
and model card for context. No network or additional dependencies are used.

For license text, only the 21 line endings in LICENSE.PHI3.txt were
converted from CRLF to LF. The words and punctuation are unchanged.
Replacing each LF with CRLF recovers the exact 1,105-byte notice:
SHA-256 c49419617a6070bcb197cfe272f7007fdec3e790dbb529cb995473bd69c0bd51.
No conversion input, reference output, or other license was changed.

For the plain-text model card, trailing spaces were stripped from
69 lines. To reconstruct the
original Git blob 0ecd5b319e9e5351dc07abf6a66a6673a5988304, append the
listed number of ASCII spaces to each 1-indexed line before its LF:

~~~text
50:1 51:1 52:1 53:1 59:2 61:2 63:2 65:1 67:1 68:1 69:1 70:1 71:1 108:1
124:1 145:1 146:1 148:1 149:1 150:2 151:2 152:2 153:2 154:1 156:1
158:1 159:1 160:1 161:1 162:1 163:1 165:1 166:1 167:1 168:1 169:1
171:1 172:1 173:1 174:1 175:1 176:1 178:1 179:1 188:3 189:1 190:1
191:2 192:3 197:1 198:3 199:1 219:1 220:1 221:1 236:1 240:1 265:1
279:3 282:1 284:2 286:3 288:2 290:2 292:1 293:1 294:1 295:1 313:2
~~~
