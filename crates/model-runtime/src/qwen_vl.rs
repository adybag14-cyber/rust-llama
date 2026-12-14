//! Qwen2-VL and Qwen3-VL language backbones. The vision tower is external:
//! accepts already-projected embedding rows, not image pixels or patch IDs.
use crate::{
    AdapterSet, Error, Fingerprint, Model, MoeKind, Result,
    llama::{KvLayer, LayerProjection},
    math, registry,
    rope::Angles,
};

#[derive(Debug, Clone)]
pub struct QwenVlModel {
    base: Box<Model>,
    sections: [usize; 4],
    projected_width: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    fingerprint: u64,
}

impl QwenVlModel {
    /// Bind the axis layout to a validated language model. Each section
    /// counts pairs, not individual channels. A projected row is the base
    /// embedding followed by one residual per initial DeepStack layer.
    pub fn new(base: Model, sections: [usize; 4], deepstack: usize) -> Result<Self> {
        let (heads, kv_heads, head_dim) = match &base {
            Model::Qwen2(m) if deepstack == 0 => {
                let c = m.config();
                (c.heads, c.kv_heads, c.head_dim()?)
            }
            Model::Qwen3(m) => {
                let c = m.config();
                (c.heads, c.kv_heads, c.head_dim()?)
            }
            Model::Moe(m) if m.kind() == MoeKind::Qwen3 => {
                let c = m.config();
                (c.heads, c.kv_heads, c.head_dim()?)
            }
            _ => {
                return Err(Error::InvalidConfig(
                    "incompatible Qwen-VL backbone or residuals".into(),
                ));
            }
        };
        if sections[..3].contains(&0)
            || sections.into_iter().try_fold(0usize, usize::checked_add) != Some(head_dim / 2)
        {
            return Err(Error::InvalidConfig(
                "invalid Qwen-VL rotary sections".into(),
            ));
        }
        if deepstack > base.layer_count() {
            return Err(Error::InvalidConfig(
                "more residuals than Qwen-VL layers".into(),
            ));
        }
        let projected_width = base
            .width()
            .checked_mul(deepstack + 1)
            .filter(|n| *n <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| Error::InvalidConfig("Qwen-VL projected width overflow".into()))?;
        let mut id = Fingerprint::new();
        id.bytes(b"qwen-vl-tyxz-v1");
        id.bytes(&base.fingerprint().to_le_bytes());
        for n in sections {
            id.usize(n);
        }
        id.usize(deepstack);
        Ok(Self {
            base: Box::new(base),
            sections,
            projected_width,
            heads,
            kv_heads,
            head_dim,
            fingerprint: id.finish(),
        })
    }

    pub fn architecture(&self) -> &'static registry::Architecture {
        &registry::ARCHITECTURES[match self.base.as_ref() {
            Model::Qwen2(_) => 26,
            Model::Qwen3(_) => 32,
            Model::Moe(_) => 33,
            _ => unreachable!("validated Qwen-VL backbone"),
        }]
    }

    pub fn projected_width(&self) -> usize {
        self.projected_width
    }
    pub fn sections(&self) -> [usize; 4] {
        self.sections
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub(crate) fn language(&self) -> &Model {
        &self.base
    }
    pub(crate) fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn angles(&self, coordinates: [usize; 4]) -> Result<Angles> {
        let plan = match self.base.as_ref() {
            Model::Qwen2(m) => &m.rope,
            Model::Qwen3(m) => &m.rope,
            Model::Moe(m) => &m.rope,
            _ => unreachable!("validated Qwen-VL backbone"),
        };
        let interleaved = !matches!(self.base.as_ref(), Model::Qwen2(_));
        let mut result = plan.at(coordinates[0] as f32)?;
        for axis in 1..4 {
            if coordinates[axis] == coordinates[0] {
                continue;
            }
            let other = plan.at(coordinates[axis] as f32)?;
            for (pair, value) in result.0.iter_mut().enumerate() {
                if section_axis(interleaved, self.sections, pair) == axis {
                    *value = other.0[pair];
                }
            }
        }
        Ok(result)
    }

    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        residuals: &[f32],
        coordinates: [usize; 4],
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let angles = self.angles(coordinates)?;
        let mut rows = residuals.chunks_exact(self.base.width());
        let scale = (self.head_dim as f32).sqrt().recip();
        for (i, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let LayerProjection { query, key, value } = match self.base.as_ref() {
                Model::Qwen2(m) => m.project_layer(i, &hidden, &angles, adapters)?,
                Model::Qwen3(m) => m.project_layer(i, &hidden, &angles, adapters)?,
                Model::Moe(m) => m.project_layer(i, &hidden, &angles, adapters)?,
                _ => unreachable!("validated Qwen-VL backbone"),
            };
            kv.keys.extend(key);
            kv.values.extend(value);
            let attention = math::attention(
                &query,
                &kv.keys,
                &kv.values,
                self.heads,
                self.kv_heads,
                self.head_dim,
                scale,
            )?;
            hidden = match self.base.as_ref() {
                Model::Qwen2(m) => m.finish_layer(i, hidden, &attention, adapters)?,
                Model::Qwen3(m) => m.finish_layer(i, hidden, &attention, adapters)?,
                Model::Moe(m) => m.finish_layer(i, hidden, &attention, adapters, cancel)?,
                _ => unreachable!("validated Qwen-VL backbone"),
            };
            // Text uses the unaugmented embedding. Projected residuals enter
            // after each early FFN, before the next layer's attention norm.
            if let Some(residual) = rows.next() {
                math::add(&mut hidden, residual);
            }
        }
        match self.base.as_ref() {
            Model::Qwen2(m) => m.finish_hidden(&hidden, adapters),
            Model::Qwen3(m) => m.finish_hidden(&hidden, adapters),
            Model::Moe(m) => m.finish_hidden(&hidden, adapters),
            _ => unreachable!("validated Qwen-VL backbone"),
        }
    }
}

// ggml-cpu/ops.cpp mrope_cache_init: all axes advance frequency on
// *every* pair. An exhausted interleaved axis selects Z, not T.
fn section_axis(interleaved: bool, sections: [usize; 4], pair: usize) -> usize {
    if interleaved {
        let axis = pair % 3;
        return if pair / 3 < sections[axis] { axis } else { 3 };
    }
    let mut end = 0;
    for (axis, count) in sections.into_iter().enumerate() {
        end += count;
        if pair < end {
            return axis;
        }
    }
    unreachable!("sections span exactly half the validated head dimension")
}

#[cfg(test)]
mod tests {
    use super::section_axis;
    #[test]
    fn exhausted_interleaved_sections_route_to_the_fourth_position() {
        let tail = (57..64)
            .map(|i| section_axis(true, [24, 20, 20, 0], i))
            .collect::<Vec<_>>();
        assert_eq!(tail, [0, 1, 2, 0, 3, 3, 0]);
        assert_eq!(
            [0, 1, 2, 3, 4, 5].map(|i| section_axis(false, [1, 2, 2, 1], i)),
            [0, 1, 1, 2, 2, 3]
        );
    }
}
