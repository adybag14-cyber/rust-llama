//! StableLM stores an ordered list of *individual* scale vectors per head.
//! Keep only validated component views until the whole list is available.
use super::{Component, Config, Error, Limits, OutputType, Result, Tensor, make_tensor, reserve};

#[derive(Default)]
pub(super) struct Groups(Vec<Group>);
struct Group {
    index: usize,
    query: bool,
    rows: Vec<(usize, Component)>,
}

fn index(text: &str) -> Result<usize> {
    if text.is_empty()
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(Error::Invalid("invalid per-head norm index"));
    }
    text.parse()
        .map_err(|_| Error::Limit("per-head norm index"))
}

impl Groups {
    pub(super) fn insert(
        &mut self,
        config: &Config,
        name: &str,
        mut part: Component,
        output: OutputType,
        limits: &Limits,
    ) -> Result<Option<Tensor>> {
        let invalid = || Error::Invalid("incorrect StableLM per-head norm");
        let (block, name) = name
            .strip_prefix("model.layers.")
            .and_then(|s| s.split_once(".self_attn."))
            .ok_or_else(invalid)?;
        let (projection, head) = name
            .strip_suffix(".weight")
            .and_then(|s| s.split_once("_layernorm.norms."))
            .ok_or_else(invalid)?;
        let query = match projection {
            "q" => true,
            "k" => false,
            _ => return Err(invalid()),
        };
        let (block, head) = (index(block)?, index(head)?);
        let count = if query {
            config.head_count()?
        } else {
            config.kv_head_count()?.ok_or_else(invalid)?
        };
        let hidden = crate::util::u32_value(config.required(&["hidden_size"])?)? as usize;
        let dim = hidden
            .checked_div(config.head_count()?)
            .ok_or_else(invalid)?;
        if block >= config.layers || head >= count || dim == 0 || part.shape != [dim as u64] {
            return Err(invalid());
        }
        // Add the stack dimension to each source before concatenating views.
        reserve(&mut part.shape, 1, "StableLM norm shape")?;
        part.shape.insert(0, 1);
        let group = if let Some(i) = self
            .0
            .iter()
            .position(|g| g.index == block && g.query == query)
        {
            i
        } else {
            reserve(&mut self.0, 1, "StableLM norm groups")?;
            self.0.push(Group {
                index: block,
                query,
                rows: Vec::new(),
            });
            self.0.len() - 1
        };
        let rows = &mut self.0[group].rows;
        reserve(rows, 1, "StableLM norm views")?;
        rows.push((head, part));
        if rows.len() != count {
            return Ok(None);
        }
        let mut rows = self.0.swap_remove(group).rows;
        rows.sort_unstable_by_key(|(i, _)| *i);
        let mut parts = Vec::new();
        reserve(&mut parts, count, "StableLM stacked norms")?;
        for (index, (head, part)) in rows.into_iter().enumerate() {
            if index != head {
                return Err(invalid());
            }
            parts.push(part);
        }
        let kind = if query { "ATTN_Q_NORM" } else { "ATTN_K_NORM" };
        make_tensor(
            format!("blk.{block}.attn_{projection}_norm.weight"),
            kind,
            parts,
            output,
            limits,
        )
        .map(Some)
    }
    pub(super) fn finish(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Error::Invalid("incomplete StableLM norm stack"))
        }
    }
}

pub(super) fn decoder_name(name: &str, config: &Config) -> Result<Option<super::Mapped>> {
    use super::{Architecture::*, TensorName, map_name};
    if config.family.code_family() {
        const EXTRA: &[TensorName] = &[
            TensorName {
                key: "transformer.wpe",
                canonical: "position_embd",
                kind: "POS_EMBD",
                block: false,
            },
            TensorName {
                key: "position_embd",
                canonical: "position_embd",
                kind: "POS_EMBD",
                block: false,
            },
            TensorName {
                key: "transformer.h.{bid}.ln_attn",
                canonical: "blk.{bid}.attn_norm_2",
                kind: "ATTN_NORM_2",
                block: true,
            },
            TensorName {
                key: "blk.{bid}.attn_norm_2",
                canonical: "blk.{bid}.attn_norm_2",
                kind: "ATTN_NORM_2",
                block: true,
            },
            TensorName {
                key: "transformer.h.{bid}.attn.q",
                canonical: "blk.{bid}.attn_q",
                kind: "ATTN_Q",
                block: true,
            },
            TensorName {
                key: "transformer.blocks.{bid}.attn.q_ln",
                canonical: "blk.{bid}.attn_q_norm",
                kind: "ATTN_Q_NORM",
                block: true,
            },
            TensorName {
                key: "transformer.blocks.{bid}.attn.k_ln",
                canonical: "blk.{bid}.attn_k_norm",
                kind: "ATTN_K_NORM",
                block: true,
            },
        ];
        if let Some(m) = map_name(name, config.layers, EXTRA)? {
            let allowed = match m.kind {
                "POS_EMBD" => matches!(config.family, StarCoder | Mpt),
                "ATTN_NORM_2" => config.family == Falcon,
                "ATTN_Q" => config.family == Refact,
                "ATTN_Q_NORM" | "ATTN_K_NORM" => config.family == Mpt,
                _ => false,
            };
            return Ok(allowed.then_some(m));
        }
        if config.family == Mpt
            && let Some(base) = name.strip_suffix(".scales")
        {
            const ACT: &[TensorName] = &[
                TensorName {
                    key: "transformer.blocks.{bid}.ffn.act",
                    canonical: "blk.{bid}.ffn.act.scales",
                    kind: "FFN_ACT",
                    block: true,
                },
                TensorName {
                    key: "blk.{bid}.ffn",
                    canonical: "blk.{bid}.ffn.act.scales",
                    kind: "FFN_ACT",
                    block: true,
                },
            ];
            if base.ends_with(".bias") || base.ends_with(".weight") {
                return Err(Error::Invalid("invalid MPT scale suffix"));
            }
            return map_name(base, config.layers, ACT);
        }
    }
    if matches!(config.family, Olmo2 | SeedOss) {
        const POST: &[TensorName] = &[
            TensorName {
                key: "model.layers.{bid}.post_attention_layernorm",
                canonical: "blk.{bid}.post_attention_norm",
                kind: "ATTN_POST_NORM",
                block: true,
            },
            TensorName {
                key: "model.layers.{bid}.post_feedforward_layernorm",
                canonical: "blk.{bid}.post_ffw_norm",
                kind: "FFN_POST_NORM",
                block: true,
            },
            TensorName {
                key: "blk.{bid}.post_attention_norm",
                canonical: "blk.{bid}.post_attention_norm",
                kind: "ATTN_POST_NORM",
                block: true,
            },
            TensorName {
                key: "blk.{bid}.post_ffw_norm",
                canonical: "blk.{bid}.post_ffw_norm",
                kind: "FFN_POST_NORM",
                block: true,
            },
        ];
        if let Some(m) = map_name(name, config.layers, POST)? {
            if config.family == SeedOss && m.kind != "ATTN_POST_NORM" {
                return Ok(None);
            }
            return Ok(Some(m));
        }
    }
    let mapped = map_name(name, config.layers, config.family.tensor_names())?;
    if let Some(m) = &mapped
        && (config.family.decoder_bpe()
            || matches!(
                config.family,
                Arcee | Nemotron | MiniCpm | Granite | Mistral3 | Orion
            ))
    {
        let allowed = match m.kind {
            "TOKEN_EMBD" | "OUTPUT" | "ATTN_QKV" | "ATTN_Q" | "ATTN_K" | "ATTN_V" | "ATTN_OUT"
            | "FFN_UP" | "FFN_DOWN" => true,
            "OUTPUT_NORM" => config.family != Olmo,
            "ATTN_NORM" => !matches!(config.family, Olmo | Olmo2),
            "FFN_NORM" => !matches!(config.family, Olmo | Olmo2 | SeedOss | Falcon),
            "ATTN_Q_NORM" | "ATTN_K_NORM" => {
                matches!(config.family, Olmo2 | StableLm | MainCoder | Mpt)
            }
            "FFN_GATE" => !matches!(
                config.family,
                Phi2 | Phi3
                    | StarCoder2
                    | Arcee
                    | Nemotron
                    | StarCoder
                    | Falcon
                    | CodeShell
                    | Mpt
                    | Jais2
            ),
            "ROPE_FREQS" => matches!(
                config.family,
                Exaone | StarCoder2 | StableLm | Granite | MiniCpm | Mistral3 | Arcee
            ),
            _ => false,
        };
        if !allowed {
            return Ok(None);
        }
    }
    Ok(mapped)
}
