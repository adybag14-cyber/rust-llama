---
base_model: google/gemma-2b
extra_gated_button_content: Acknowledge license
extra_gated_heading: Access Gemma on Hugging Face
extra_gated_prompt: To access Gemma on Hugging Face, you’re required to review and
  agree to Google’s usage license. To do this, please ensure you’re logged-in to Hugging
  Face and click below. Requests are processed immediately.
language:
- en
library_name: transformers
license: gemma
quantized_by: mradermacher
---
## About

<!-- ### quantize_version: 2 -->
<!-- ### output_tensor_quantised: 1 -->
<!-- ### convert_type: hf -->
<!-- ### vocab_type:  -->
<!-- ### tags:  -->
static quants of https://huggingface.co/google/gemma-2b

<!-- provided-files -->
weighted/imatrix quants are available at https://huggingface.co/mradermacher/gemma-2b-i1-GGUF
## Usage

If you are unsure how to use GGUF files, refer to one of [TheBloke's
READMEs](https://huggingface.co/TheBloke/KafkaLM-70B-German-V0.1-GGUF) for
more details, including on how to concatenate multi-part files.

## Provided Quants

(sorted by size, not necessarily quality. IQ-quants are often preferable over similar sized non-IQ quants)

| Link | Type | Size/GB | Notes |
|:-----|:-----|--------:|:------|
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q2_K.gguf) | Q2_K | 1.3 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q3_K_S.gguf) | Q3_K_S | 1.4 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q3_K_M.gguf) | Q3_K_M | 1.5 | lower quality |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q3_K_L.gguf) | Q3_K_L | 1.6 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.IQ4_XS.gguf) | IQ4_XS | 1.6 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q4_0_4_4.gguf) | Q4_0_4_4 | 1.7 | fast on arm, low quality |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q4_K_S.gguf) | Q4_K_S | 1.7 | fast, recommended |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q4_K_M.gguf) | Q4_K_M | 1.7 | fast, recommended |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q5_K_S.gguf) | Q5_K_S | 1.9 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q5_K_M.gguf) | Q5_K_M | 1.9 |  |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q6_K.gguf) | Q6_K | 2.2 | very good quality |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.Q8_0.gguf) | Q8_0 | 2.8 | fast, best quality |
| [GGUF](https://huggingface.co/mradermacher/gemma-2b-GGUF/resolve/main/gemma-2b.f16.gguf) | f16 | 5.1 | 16 bpw, overkill |

Here is a handy graph by ikawrakow comparing some lower-quality quant
types (lower is better):

![image.png](https://www.nethype.de/huggingface_embed/quantpplgraph.png)

And here are Artefact2's thoughts on the matter:
https://gist.github.com/Artefact2/b5f810600771265fc1e39442288e8ec9

## FAQ / Model Request

See https://huggingface.co/mradermacher/model_requests for some answers to
questions you might have and/or if you want some other model quantized.

## Thanks

I thank my company, [nethype GmbH](https://www.nethype.de/), for letting
me use its servers and providing upgrades to my workstation to enable
this work in my free time.

<!-- end -->
