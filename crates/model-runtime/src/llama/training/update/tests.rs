use super::*;
use crate::{AdapterSet, fixtures::tiny_llama};

const X: [u32; 8] = [1, 4, 2, 3, 5, 0, 6, 4];
const Y: [u32; 8] = [4, 2, 3, 5, 0, 6, 4, 1];

fn schedule() -> Schedule {
    Schedule {
        context: 8,
        batch: 8,
        microbatch: 8,
    }
}

fn scalar_loss(model: &LlamaModel) -> f64 {
    // Independent sequential inference, not the training tape or its loss.
    let mut cache = vec![
        crate::llama::KvLayer {
            keys: Vec::new(),
            values: Vec::new()
        };
        model.layer_count()
    ];
    let mut sum = 0.0_f64;
    for (i, (&token, &label)) in X.iter().zip(&Y).enumerate() {
        let (_, scores) = model
            .step(
                model.embedding(token).unwrap(),
                i,
                &mut cache,
                &AdapterSet::default(),
                &mut || false,
            )
            .unwrap();
        let denominator = scores.iter().map(|&s| f64::from(s).exp()).sum::<f64>();
        sum += denominator.ln() - f64::from(scores[label as usize]);
    }
    sum / X.len() as f64
}

#[test]
fn derivatives_track_independent_sequential_finite_differences() {
    let m = tiny_llama().unwrap();
    let mut trainer = Trainer::new(&Model::Llama(m.clone()), schedule(), Optimizer::Sgd, |_| {
        Ok(true)
    })
    .unwrap();
    let before = scalar_loss(&m);
    trainer
        .sequence(
            &X,
            &Y,
            true,
            || Ok(Parameters::default()),
            |report, _| {
                assert!((f64::from(report.loss) - before).abs() < 1e-6);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(trainer.gradients.len(), 34);
    let step = 1.0 / 1024.0;
    for (name, gradient) in &trainer.gradients {
        let (i, &derivative) = gradient
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        let changed = |amount: f32| {
            let mut perturbed = m.clone();
            let mut p = destination(&mut perturbed, name).unwrap();
            let mut values = p.values().unwrap().to_vec();
            values[i] += amount;
            p.replace(values).unwrap();
            scalar_loss(&perturbed)
        };
        let numeric = (changed(step) - changed(-step)) / f64::from(2.0 * step);
        assert!(
            (f64::from(derivative) - numeric).abs() < 0.00010,
            "{name} [{i}]: {derivative} vs {numeric}"
        );
    }
}

#[test]
fn callbacks_filters_and_accumulators_are_not_the_static_graph_convention() {
    let source = Model::Llama(tiny_llama().unwrap());
    let mut trainer = Trainer::new(&source, schedule(), Optimizer::Sgd, |p| {
        Ok(p.name == "output.weight")
    })
    .unwrap();
    let snapshot = trainer.model().clone();
    let rate = 0.125;
    let step = || {
        Ok(Parameters {
            sgd_alpha: rate,
            ..Parameters::default()
        })
    };
    let output = |m: &Model| m.weight("output.weight").unwrap().values().to_vec();
    trainer.sequence(&X, &Y, true, step, |_, _| Ok(())).unwrap();
    let first = trainer.model().clone();
    let first_g = trainer.gradients["output.weight"].clone();
    assert_eq!(output(&snapshot), output(&source));
    assert_ne!(output(&first), output(&source));
    trainer
        .sequence(
            &X,
            &Y,
            false,
            || panic!("evaluation queried learning rate"),
            |_, _| Ok(()),
        )
        .unwrap();
    assert!(Arc::ptr_eq(&first, trainer.model()));
    assert_eq!(trainer.updates(), 1);
    let mut fresh = Trainer::new(&first, schedule(), Optimizer::Sgd, |p| {
        Ok(p.name == "output.weight")
    })
    .unwrap();
    fresh.sequence(&X, &Y, true, step, |_, _| Ok(())).unwrap();
    trainer.sequence(&X, &Y, true, step, |_, _| Ok(())).unwrap();
    let second = output(trainer.model());
    for (i, w) in output(&first).into_iter().enumerate() {
        let fresh_g = fresh.gradients["output.weight"][i];
        assert_eq!(second[i], w - rate * (first_g[i] + fresh_g));
    }
    assert_eq!(
        trainer.model().weight("token_embd.weight"),
        source.weight("token_embd.weight")
    );
}

#[test]
fn failed_adam_or_incomplete_accumulation_does_not_poison_next_update() {
    let source = Model::Llama(tiny_llama().unwrap());
    let new = || {
        Trainer::new(
            &source,
            Schedule {
                microbatch: 2,
                ..schedule()
            },
            Optimizer::AdamW,
            |p| Ok(p.name.starts_with("output")),
        )
        .unwrap()
    };
    let mut a = new();
    let snapshot = a.model().clone();
    let mut bad = Y;
    bad[7] = u32::MAX;
    assert!(
        a.sequence(&X, &bad, true, || panic!(), |_, _| panic!())
            .is_err()
    );
    assert!(
        a.sequence(
            &X,
            &Y,
            true,
            || panic!(),
            |_, _| Err(invalid("report aborted"))
        )
        .is_err()
    );
    assert!(
        a.sequence(
            &X,
            &Y,
            true,
            || Ok(Parameters {
                beta2: 1.0,
                ..Parameters::default()
            }),
            |_, _| Ok(())
        )
        .is_err()
    );
    assert_eq!(a.updates(), 0);
    assert!(Arc::ptr_eq(&snapshot, a.model()));
    let mut b = new();
    for t in [&mut a, &mut b] {
        let (mut rates, mut events) = (0, 0);
        t.sequence(
            &X,
            &Y,
            true,
            || {
                rates += 1;
                Ok(Parameters::default())
            },
            |r, _| {
                events += 1;
                assert_eq!(r.predictions.len(), 2);
                assert_eq!(r.logits.len(), 14);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!((t.updates(), rates, events), (1, 1, 4));
    }
    assert_eq!(a.model().fingerprint(), b.model().fingerprint());
}

#[test]
fn rejects_tied_quantized_split_layer_and_oversized_schedules_before_running() {
    let mut m = tiny_llama().unwrap();
    let all = |model: LlamaModel, s| {
        Trainer::new(&Model::Llama(model), s, Optimizer::AdamW, |_| Ok(true))
    };
    for (n, b, u) in [
        (0, 8, 8),
        (8, 0, 1),
        (8, 8, 0),
        (8, 7, 1),
        (8, 8, 3),
        (8, 8, 4),
        (8193, 8193, 8193),
        (usize::MAX, 1, 1),
    ] {
        assert!(
            all(
                m.clone(),
                Schedule {
                    context: n,
                    batch: b,
                    microbatch: u
                }
            )
            .is_err()
        );
    }
    assert!(
        Trainer::new(
            &Model::Llama(m.clone()),
            schedule(),
            Optimizer::Sgd,
            |_| Ok(false)
        )
        .is_err()
    );
    let mut tied = m.clone();
    tied.weights.output = None;
    assert!(all(tied, schedule()).is_err());
    m.weights.output =
        Some(Matrix::from_quantized(7, 4, llama_quant::DType::F16, vec![0; 56]).unwrap());
    assert!(all(m, schedule()).is_err());
}
