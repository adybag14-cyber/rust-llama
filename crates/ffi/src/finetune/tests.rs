use super::*;

fn args(extra: &[&str]) -> Vec<OsString> {
    ["-m", "model.gguf", "-o", "result.gguf", "-f", "dataset.txt"]
        .into_iter()
        .chain(extra.iter().copied())
        .map(OsString::from)
        .collect()
}

#[test]
fn rejects_unsafe_or_ambiguous_arguments() {
    for invalid in [
        &["-p", "second input"][..],
        &["-m", "another"],
        &["-o", "another"],
        &["-epochs", "0"],
        &["-epochs", "1025"],
        &["-opt", "adam"],
        &["-ub", "0"],
        &["-c", "8193"],
        &["--val-split", "1"],
        &["--val-split", "-1"],
        &["-wd", "NaN"],
        &["-lr", "inf"],
        &["-lr", "0"],
        &["-lr-min", "1"],
        &["-decay-epochs", "2"],
        &["-ngl", "1"],
        &["-fa", "on"],
        &["-t", "2"],
        &["-b"],
        &["--unknown", "value"],
    ] {
        assert!(options::parse(args(invalid)).is_err(), "{invalid:?}");
    }
    assert!(options::parse(Vec::new()).is_err());
    let mut help = Vec::new();
    run(["--help".into()], &mut help).unwrap();
    assert!(String::from_utf8(help).unwrap().contains("llama-finetune"));
}

#[test]
fn window_count_validation_rounding_and_resource_gates() {
    let mut opts = options::parse(args(&[])).unwrap().unwrap();
    assert_eq!(opts.optimizer, Optimizer::AdamW);
    assert_eq!(opts.learning_rate(1), 1e-5);
    assert_eq!(opts.epochs, 2);
    for n in [0, 255, 256, 257, 384, 385, 512] {
        assert!(Dataset::new(256, n, &opts).is_err(), "n={n}");
    }
    let d = Dataset::new(256, 513, &opts).unwrap();
    assert_eq!((d.width, d.stride, d.windows, d.split), (256, 128, 2, 1));
    let d = Dataset::new(256, 256 + 1 + 128 * 21 + 127, &opts).unwrap();
    assert_eq!((d.windows, d.split), (21, 19));
    opts.validation = 0.0;
    let d = Dataset::new(256, 385, &opts).unwrap();
    assert_eq!((d.windows, d.split), (1, 1));
    assert!(Dataset::new(256, usize::MAX, &opts).is_err());
    assert!(Dataset::new(1024, 4096, &opts).is_err());
    opts.micro = 1024;
    assert!(Dataset::new(1024, 4096, &opts).is_ok());
    opts.batch = 256;
    assert!(Dataset::new(1024, 4096, &opts).is_err());
}

#[test]
fn exponential_decay_uses_epoch_start_and_clamps_at_minimum() {
    let opts = options::parse(args(&[
        "-lr",
        "0.25",
        "-lr-min",
        "0.015625",
        "-decay-epochs",
        "2",
        "-epochs",
        "4",
        "-opt",
        "sGd",
    ]))
    .unwrap()
    .unwrap();
    assert_eq!(opts.optimizer, Optimizer::Sgd);
    let rates: Vec<_> = (0..4).map(|i| opts.learning_rate(i)).collect();
    assert_eq!(rates, [0.25, 0.0625, 0.015625, 0.015625]);
}

#[test]
fn dry_run_reads_the_real_model_and_does_not_create_a_checkpoint() {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/ffi/native-context-model.gguf"
    );
    let mut opts = options::parse(args(&[])).unwrap().unwrap();
    opts.model = PathBuf::from(model);
    opts.output = opts.model.clone();
    opts.context = 256;
    opts.corpus = Corpus::Prompt("river run fox 12\n".repeat(64));
    opts.dry_run = true;
    assert!(
        train(opts, &mut Vec::new())
            .unwrap_err()
            .contains("output exists")
    );
    let target =
        std::env::temp_dir().join(format!("no-llama-ft-{}-dry-run.gguf", std::process::id()));
    let params = [
        "-m".into(),
        OsString::from(model),
        "-o".into(),
        target.clone().into_os_string(),
        "-p".into(),
        "river run fox 12\n".repeat(64).into(),
        "-c".into(),
        "129".into(),
        "--dry-run".into(),
    ];
    let mut result = Vec::new();
    run(params, &mut result).unwrap();
    let text = String::from_utf8(result).unwrap();
    assert!(text.contains("context=256 stride=128"));
    assert!(text.contains("Dry run: no updates"));
    assert!(!target.exists());
    for text in ["", "abc\0def", "abc\u{1a}", &"a".repeat(MAX_TEXT + 1)] {
        assert!(read_text(&Corpus::Prompt(text.to_owned())).is_err());
    }
}
