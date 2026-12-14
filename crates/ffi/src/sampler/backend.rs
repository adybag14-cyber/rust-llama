//! Sequence-attached sampling. Execute the graph-ready prefix on the Rust
//! CPU tensor backend and leave the first unsupported stage and its suffix
//! to the ordinary sampler. The C caller owns the chain throughout.
use super::*;
use llama_model_runtime::{NativeBatchToken, OutputSelection, TokenOutput};
use llama_tensor::{Graph, Op, SortOrder, Tensor};

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SequenceConfig {
    pub seq_id: i32,
    pub sampler: *mut LlamaSampler,
}

pub(super) fn prefix(sampler: *const LlamaSampler) -> Result<Option<usize>> {
    Ok(registry()
        .lock()
        .map_err(|_| "sampler registry poisoned")?
        .get(&(sampler as usize))
        .ok_or("unknown sampler")?
        .backend_prefix)
}

// A borrowed chain must retain its children and their configurations. Reset,
// accept and clone are safe; free, reparenting and copy-into are not.
pub(super) fn require_mutable(sampler: *const LlamaSampler) -> Result<()> {
    let r = registry().lock().map_err(|_| "sampler registry poisoned")?;
    let mut ancestor = Some(sampler as usize);
    while let Some(key) = ancestor {
        let entry = r.get(&key).ok_or("unknown sampler")?;
        if entry.backend_prefix.is_some() {
            return Err("detach the sampler before changing its chain".into());
        }
        ancestor = entry.owner;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Stage {
    Greedy,
    Distribution(*mut LlamaSampler),
    Temperature(f32),
    TopK(usize),
    TopP(f32),
    MinP(f32),
    Identity,
}

struct Attachment {
    key: usize,
    stages: Vec<Stage>,
}

impl Drop for Attachment {
    fn drop(&mut self) {
        if let Ok(mut r) = registry().lock()
            && let Some(entry) = r.get_mut(&self.key)
        {
            entry.backend_prefix = None;
        }
    }
}

impl Attachment {
    unsafe fn borrow(chain: *mut LlamaSampler, width: usize) -> Result<Self> {
        let children = unsafe { chain_children(chain)? };
        if children.is_empty() {
            return Err("backend sampling requires a nonempty chain".into());
        }
        let mut n = width;
        let mut stages = Vec::new();
        for child in children {
            if native_index(unsafe { handle(child)? }.iface).is_none() {
                break;
            }
            let stage = match unsafe { state(child)? } {
                State::Builtin(b) => match *b.sampler.config() {
                    Config::Greedy => Stage::Greedy,
                    Config::Dist { .. } => Stage::Distribution(child),
                    Config::TopK { k } if k > 0 => {
                        n = n.min(k as usize);
                        Stage::TopK(n)
                    }
                    Config::TopP { p, .. } if p < 1.0 => Stage::TopP(p),
                    Config::MinP { p, .. } if p > 0.0 && p < 1.0 => Stage::MinP(p),
                    Config::Temperature { temperature } => {
                        if temperature <= 0.0 {
                            n = 1;
                        }
                        Stage::Temperature(temperature)
                    }
                    _ => break,
                },
                State::Empty(_) => Stage::Identity,
                _ => break,
            };
            stages.push(stage);
            if matches!(stage, Stage::Greedy | Stage::Distribution(_)) {
                break;
            }
        }
        let key = chain as usize;
        let mut r = registry().lock().map_err(|_| "sampler registry poisoned")?;
        let entry = r.get_mut(&key).ok_or("unknown chain")?;
        if entry.owner.is_some() || entry.backend_prefix.is_some() {
            return Err("a context requires its own unowned sampler chain".into());
        }
        entry.backend_prefix = Some(stages.len());
        Ok(Self { key, stages })
    }
}

#[derive(Default)]
pub(crate) struct Row {
    pub(crate) logits: Vec<f32>,
    pub(crate) probs: Vec<f32>,
    pub(crate) ids: Vec<i32>,
    pub(crate) token: Option<i32>,
}

fn tensor(x: &[f32], op: Op) -> Result<Tensor> {
    let mut g = Graph::new();
    let a = g.input(Tensor::from_f32([x.len(), 1, 1, 1], x).map_err(|e| e.to_string())?);
    let b = g.op(op, &[a]).map_err(|e| e.to_string())?;
    g.evaluate(b).map_err(|e| e.to_string())
}

fn integers(x: &[f32], op: Op) -> Result<Vec<i32>> {
    tensor(x, op)?.to_i32().map_err(|e| e.to_string())
}

fn floats(x: &[f32], op: Op) -> Result<Vec<f32>> {
    tensor(x, op)?.to_f32().map_err(|e| e.to_string())
}

// Draw in a copy. A later failure (even on a different sequence) must not
// advance any RNG when decode rolls back.
struct Draw<'a> {
    destination: &'a mut Sampler,
    updated: Sampler,
}

impl<'a> Draw<'a> {
    fn stage(child: &'a mut *mut LlamaSampler, draws: &mut Vec<Self>) -> Result<f32> {
        // Attachment holds an exclusive, registry-checked lease on the parent
        // and its children. No callbacks run while evaluating the graph.
        let State::Builtin(b) = (unsafe { state_mut(*child)? }) else {
            return Err("backend distribution handle changed type".into());
        };
        let mut updated = b.sampler.clone();
        let draw = updated
            .backend_uniform()
            .ok_or("backend distribution RNG missing")?;
        draws.push(Self {
            destination: &mut b.sampler,
            updated,
        });
        Ok(draw)
    }
}

impl Row {
    fn id(&self, i: usize) -> i32 {
        self.ids.get(i).copied().unwrap_or(i as i32)
    }

    fn gather(&mut self, indices: &[i32]) {
        self.logits = indices.iter().map(|&i| self.logits[i as usize]).collect();
        self.ids = indices.iter().map(|&i| self.id(i as usize)).collect();
    }

    fn apply<'a>(
        logits: &[f32],
        stages: &'a mut [Stage],
        draws: &mut Vec<Draw<'a>>,
    ) -> Result<Self> {
        let mut row = Self {
            logits: logits.to_vec(),
            ..Self::default()
        };
        for stage in stages {
            match *stage {
                Stage::Identity => {}
                Stage::Greedy => {
                    let i = integers(&row.logits, Op::ArgMax)?[0];
                    row.token = Some(row.id(i as usize));
                }
                Stage::Temperature(t) if t <= 0.0 => {
                    row.gather(&integers(&row.logits, Op::ArgMax)?);
                }
                Stage::Temperature(t) => {
                    row.logits = floats(
                        &row.logits,
                        Op::Scale {
                            scale: 1.0 / t,
                            bias: 0.0,
                        },
                    )?;
                }
                Stage::TopK(count) => {
                    row.gather(&integers(&row.logits, Op::TopK { count })?);
                }
                // Both filters mask rather than truncate. The frozen backend
                // does not apply the CPU sampler's min_keep adjustment.
                Stage::TopP(p) => {
                    row.gather(&integers(
                        &row.logits,
                        Op::Argsort {
                            order: SortOrder::Descending,
                        },
                    )?);
                    let probs = floats(&row.logits, Op::Softmax { scale: 1.0 })?;
                    let cdf = floats(&probs, Op::CumSum)?;
                    let crossing = cdf.iter().filter(|&&v| v < p).count().min(cdf.len() - 1);
                    row.logits[crossing + 1..].fill(f32::NEG_INFINITY);
                }
                Stage::MinP(p) => {
                    let best = integers(&row.logits, Op::ArgMax)?[0];
                    let threshold = row.logits[best as usize] + p.ln();
                    for v in &mut row.logits {
                        if *v <= threshold {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                }
                Stage::Distribution(ref mut child) => {
                    row.probs = floats(&row.logits, Op::Softmax { scale: 1.0 })?;
                    let cdf = floats(&row.probs, Op::CumSum)?;
                    let u = Draw::stage(child, draws)?;
                    let n = cdf.iter().filter(|&&v| v > u).count().max(1);
                    row.token = Some(row.id(cdf.len() - n));
                }
            }
        }
        Ok(row)
    }

    pub(crate) fn candidates(&self) -> Vec<LlamaTokenData> {
        self.logits
            .iter()
            .enumerate()
            .map(|(i, &logit)| LlamaTokenData {
                id: self.id(i),
                logit,
                p: self.probs.get(i).copied().unwrap_or_default(),
            })
            .collect()
    }
}

pub(crate) struct Sampling {
    attachments: BTreeMap<i32, Attachment>,
    rows: Vec<Option<Row>>,
    vocabulary: usize,
    identity: Vec<i32>,
    sequence_limit: i32,
}

impl Sampling {
    pub(crate) fn has_attachments(&self) -> bool {
        !self.attachments.is_empty()
    }
    pub(crate) fn discard_rows(&mut self) {
        self.rows.clear();
    }
    pub(crate) unsafe fn new(
        p: &LlamaContextParams,
        vocabulary: usize,
        encoder: bool,
    ) -> Result<Self> {
        let sequence_limit = if p.kv_unified != 0 {
            256
        } else {
            p.n_seq_max as i32
        };
        let mut sampling = Self {
            attachments: BTreeMap::new(),
            rows: Vec::new(),
            vocabulary,
            identity: Vec::new(),
            sequence_limit,
        };
        if p.n_samplers > sequence_limit as usize || (encoder && p.n_samplers != 0) {
            return Err("invalid number of decoder sampler configurations".into());
        }
        if p.n_samplers != 0 {
            let entries =
                unsafe { input_slice(p.samplers.cast::<SequenceConfig>(), p.n_samplers)? };
            for cfg in entries {
                if cfg.sampler.is_null() || sampling.attachments.contains_key(&cfg.seq_id) {
                    return Err("duplicate or empty sampler configuration".into());
                }
                unsafe {
                    sampling.set(cfg.seq_id, cfg.sampler)?;
                }
            }
        }
        Ok(sampling)
    }

    pub(crate) unsafe fn set(&mut self, id: i32, chain: *mut LlamaSampler) -> Result<bool> {
        if !(0..self.sequence_limit).contains(&id) {
            return Err("sampler sequence is out of range".into());
        }
        if chain.is_null() {
            return Ok(self.attachments.remove(&id).is_some());
        }
        if !(1..=MAX_CANDIDATES).contains(&self.vocabulary) {
            return Err("invalid sampling vocabulary size".into());
        }
        if self
            .attachments
            .get(&id)
            .is_some_and(|a| a.key == chain as usize)
        {
            return Ok(false);
        }
        let attachment = unsafe { Attachment::borrow(chain, self.vocabulary)? };
        self.attachments.insert(id, attachment);
        Ok(true)
    }

    pub(crate) fn row(&self, i: usize) -> Option<&Row> {
        self.rows.get(i).and_then(Option::as_ref)
    }

    pub(crate) fn row_mut(&mut self, i: usize) -> Option<&mut Row> {
        self.rows.get_mut(i).and_then(Option::as_mut)
    }

    pub(crate) fn candidate_pointer(&mut self, i: usize) -> Result<*mut i32> {
        if let Some(row) = self.row_mut(i).filter(|r| !r.ids.is_empty()) {
            return Ok(row.ids.as_mut_ptr());
        }
        if self.vocabulary > MAX_CANDIDATES {
            return Err("candidate count exceeds the backend limit".into());
        }
        if self.identity.is_empty() {
            self.identity = (0..self.vocabulary as i32).collect();
        }
        Ok(self.identity.as_mut_ptr())
    }

    pub(crate) fn prepare(&self, batch: &[NativeBatchToken]) -> Result<()> {
        if self.attachments.is_empty() {
            return Ok(());
        }
        let mut seen = [false; 256];
        let mut n = 0;
        for token in batch {
            if !matches!(
                token.output,
                OutputSelection::Logits | OutputSelection::Both
            ) {
                continue;
            }
            let Some(&id) = token
                .sequences
                .iter()
                .find(|id| self.attachments.contains_key(id))
            else {
                continue;
            };
            if token.sequences.len() != 1 || std::mem::replace(&mut seen[id as usize], true) {
                return Err(
                    "backend sampling requires one unshared output per attached sequence".into(),
                );
            }
            n += 1;
        }
        // Two generations of payloads, plus an independently evaluated unary
        // graph and gather scratch for a single row. Do not charge inactive IDs.
        let retained = self
            .rows
            .iter()
            .flatten()
            .map(|r| 4 * (r.logits.capacity() + r.ids.capacity() + r.probs.capacity()))
            .sum::<usize>();
        let bytes = retained + (12 * n + 128) * self.vocabulary;
        if bytes > 512 * 1024 * 1024 {
            return Err("attached sampling exceeds 512 MiB".into());
        }
        Ok(())
    }

    pub(crate) fn execute(
        &mut self,
        batch: &[NativeBatchToken],
        outputs: &[TokenOutput],
    ) -> Result<()> {
        if self.attachments.is_empty() {
            self.rows.clear();
            return Ok(());
        }
        let mut rows = Vec::with_capacity(outputs.len());
        let mut draws = Vec::new();
        let mut by_seq = [None; 256];
        for output in outputs {
            let Some(logits) = output.logits.as_deref() else {
                continue;
            };
            let id = batch[output.batch_index].sequences[0];
            if self.attachments.contains_key(&id)
                && by_seq[id as usize].replace((rows.len(), logits)).is_some()
            {
                return Err("duplicate output for attached sampler".into());
            }
            rows.push(None);
        }
        for (&id, attachment) in &mut self.attachments {
            if let Some((index, logits)) = by_seq[id as usize] {
                rows[index] = Some(Row::apply(logits, &mut attachment.stages, &mut draws)?);
            }
        }
        // No C callbacks or changes to the registry since staging. Each child
        // belongs to exactly one chain and at most one row.
        for draw in draws {
            *draw.destination = draw.updated;
        }
        self.rows = rows;
        Ok(())
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod tests;
