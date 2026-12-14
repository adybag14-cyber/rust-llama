//! Shared model snapshots and an exclusive training lease. New contexts
//! cannot silently race a trainer or inherit stale pre-training weights.
use super::*;
use crate::model::ModelData;
use llama_model_runtime::Model;

#[derive(Default)]
pub(crate) struct Publication {
    model: Option<Arc<Model>>,
    contexts: usize,
    writing: bool,
}

impl ModelData {
    pub(crate) fn runtime(&self) -> Result<Arc<Model>> {
        if let Some(model) = &self
            .publication
            .lock()
            .map_err(|_| "model publication poisoned")?
            .model
        {
            return Ok(Arc::clone(model));
        }
        self.model
            .as_ref()
            .ok_or("no loaded model")?
            .runtime_model()
            .map_err(|e| e.to_string())
    }
    pub(crate) fn context_length(&self) -> Result<i32> {
        let p = self
            .publication
            .lock()
            .map_err(|_| "model publication poisoned")?;
        Ok(p.model
            .as_ref()
            .map_or(self.train_context, |m| m.max_context() as i32))
    }
}

/// Held for every native context, including the training context. Closes
/// the creation/initialization race even for two concurrent constructors.
pub(crate) struct Lease {
    data: Arc<ModelData>,
    training: bool,
}

impl Lease {
    pub(crate) fn new(data: &Arc<ModelData>) -> Result<Self> {
        let mut state = data
            .publication
            .lock()
            .map_err(|_| "model publication poisoned")?;
        if state.writing {
            return Err(
                "release the active training context before creating another context".into(),
            );
        }
        state.contexts = state
            .contexts
            .checked_add(1)
            .ok_or("context count overflow")?;
        Ok(Self {
            data: Arc::clone(data),
            training: false,
        })
    }

    pub(crate) fn publish(&mut self, model: &Arc<Model>) -> Result<()> {
        let mut state = self
            .data
            .publication
            .lock()
            .map_err(|_| "model publication poisoned")?;
        if state.contexts != 1 || state.writing != self.training {
            return Err("training requires exclusive use of the model by a single context".into());
        }
        self.training = true;
        state.writing = true;
        state.model = Some(Arc::clone(model));
        Ok(())
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self
            .data
            .publication
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.contexts -= 1;
        if self.training {
            state.writing = false;
        }
    }
}
