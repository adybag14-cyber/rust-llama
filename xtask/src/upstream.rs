//! Compare an unpacked official source tree without changing either ledger,
//! compiling foreign code, or treating the frozen backend list as a live one.
use crate::{Result, require_len, root};
use llama_conformance::{digest::sha256, inventory};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
    path::Path,
};

type Registry = BTreeMap<String, BTreeSet<String>>;

fn insert(registry: &mut Registry, kind: &str, name: &str) -> Result<()> {
    let kind = match kind {
        "public_function_candidate" if name.starts_with("llama_") => {
            "llama_header_function_candidate"
        }
        "public_function_candidate" => "ggml_header_function_candidate",
        "architecture"
        | "backend"
        | "dtype"
        | "glu"
        | "model_source"
        | "multimodal_builder"
        | "native_chat_template"
        | "operation"
        | "unary" => kind,
        _ => return Ok(()),
    };
    if name.is_empty() || name.chars().any(char::is_control) {
        return Err(format!("invalid {kind} name").into());
    }
    let normalized = if kind == "backend" {
        name.to_ascii_lowercase()
    } else {
        name.to_owned()
    };
    registry
        .entry(kind.to_owned())
        .or_default()
        .insert(normalized);
    Ok(())
}

fn backends(registry: &mut Registry, cmake: &str) -> Result<()> {
    for line in cmake.lines() {
        let code = line.split('#').next().unwrap_or_default().trim();
        if let Some(value) = code.strip_prefix("ggml_add_backend(") {
            let value = value
                .strip_suffix(')')
                .ok_or("unexpected backend registration")?
                .trim();
            if !value
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_')
            {
                return Err("nonliteral backend registration".into());
            }
            insert(registry, "backend", value)?;
        }
    }
    if !registry.get("backend").is_some_and(|v| v.contains("cpu")) {
        return Err("upstream CPU registration unavailable; check extraction rules".into());
    }
    Ok(())
}

fn files(path: &Path) -> Result<(BTreeMap<String, String>, u64)> {
    let text = fs::read_to_string(path)?;
    let mut rows = BTreeMap::new();
    let mut total = 0_u64;
    for line in text.lines().skip(1) {
        let mut cells = line.split('\t');
        let path = cells.next().ok_or("missing original path")?;
        let bytes = cells.next().ok_or("missing original size")?.parse()?;
        total = total
            .checked_add(bytes)
            .ok_or("original byte total overflow")?;
        let hash = cells.next().ok_or("missing original hash")?;
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || rows.insert(path.to_owned(), hash.to_owned()).is_some()
        {
            return Err("duplicate path or malformed original SHA-256".into());
        }
    }
    Ok((rows, total))
}

fn report(reference: &Path, ledger: &Path) -> Result<String> {
    if reference.join(".git").try_exists()? {
        return Err("supply a clean git archive extraction, not a Git checkout".into());
    }
    let (original, total) = files(&ledger.join("baseline-files.tsv"))?;
    let mut before = Registry::new();
    for line in fs::read_to_string(ledger.join("baseline-registries.tsv"))?
        .lines()
        .skip(1)
    {
        let mut fields = line.split('\t');
        insert(
            &mut before,
            fields.next().ok_or("missing registry kind")?,
            fields.next().ok_or("missing registry name")?,
        )?;
    }
    let mut current = inventory::scan(reference)?;
    current.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    let mut after = Registry::new();
    let mut operations = BTreeMap::new();
    for row in inventory::registries(reference)? {
        if row.kind == "operation" && operations.insert(row.line, row.name.clone()).is_some() {
            return Err(
                "multiple GGML operations on one line: recheck declaration ordering".into(),
            );
        }
        if row.kind != "backend" {
            insert(&mut after, &row.kind, &row.name)?;
        }
    }
    backends(
        &mut after,
        &fs::read_to_string(reference.join("ggml/src/CMakeLists.txt"))?,
    )?;
    for required in [
        "architecture",
        "dtype",
        "operation",
        "llama_header_function_candidate",
    ] {
        if !after.contains_key(required) {
            return Err(format!("missing upstream {required} registry").into());
        }
    }
    let mut inventory_bytes = String::new();
    let mut equal = 0;
    let mut changed = 0;
    let mut size = 0_u64;
    for file in &current {
        size = size
            .checked_add(file.bytes)
            .ok_or("reference byte total overflow")?;
        writeln!(
            inventory_bytes,
            "{}\0{}\0{}",
            file.path, file.bytes, file.sha256
        )?;
        match original.get(&file.path) {
            Some(hash) if *hash == file.sha256 => equal += 1,
            Some(_) => changed += 1,
            None => {}
        }
    }
    let mut text = String::new();
    writeln!(text, "original-zip-sha256\t{}", inventory::BASELINE_SHA256)?;
    writeln!(
        text,
        "reference-manifest-sha256\t{}",
        sha256(inventory_bytes.as_bytes())
    )?;
    writeln!(text, "original-files\t{}\tbytes\t{total}", original.len())?;
    writeln!(text, "reference-files\t{}\tbytes\t{size}", current.len())?;
    writeln!(
        text,
        "identical\t{equal}\tchanged\t{changed}\tremoved\t{}\tadded\t{}",
        original.len() - equal - changed,
        current.len() - equal - changed
    )?;
    writeln!(text, "registry\toriginal\treference\tboth\tremoved\tadded")?;
    let kinds: BTreeSet<_> = before.keys().chain(after.keys()).collect();
    let empty = BTreeSet::new();
    let mut changes = String::new();
    for kind in kinds {
        let a = before.get(kind).unwrap_or(&empty);
        let b = after.get(kind).unwrap_or(&empty);
        let common = a.intersection(b).count();
        writeln!(
            text,
            "{kind}\t{}\t{}\t{common}\t{}\t{}",
            a.len(),
            b.len(),
            a.len() - common,
            b.len() - common
        )?;
        for name in a.difference(b) {
            writeln!(changes, "removed\t{kind}\t{name}")?;
        }
        for name in b.difference(a) {
            writeln!(changes, "added\t{kind}\t{name}")?;
        }
    }
    text.push_str("change\tregistry\tname\n");
    text.push_str(&changes);
    // This is declaration order, not a general C enum evaluator. The selected
    // pin starts at zero and has no subsequent explicit assignments. Exhaustive
    // ggml_op_name probes independently checked these ordinals on both hosts.
    for (ordinal, name) in operations.values().enumerate() {
        writeln!(text, "operation-order\t{ordinal}\t{name}")?;
    }
    Ok(text)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    require_len(args, 1, 2)?;
    let snapshot = report(Path::new(&args[0]), &root().join("ledger"))?;
    if let Some(path) = args.get(1) {
        if fs::read_to_string(path)?.replace("\r\n", "\n") != snapshot {
            return Err("upstream content or registry drift; compare the unpinned report before updating the reviewed lock".into());
        }
        println!("Clean upstream manifest and registry delta match {path}.");
    } else {
        print!("{snapshot}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_registration_and_normalization_not_frozen_backend_constants() {
        let mut entries = Registry::new();
        backends(
            &mut entries,
            "# ggml_add_backend(X)\nggml_add_backend(CPU)\n ggml_add_backend(New_1) # one\n",
        )
        .unwrap();
        assert_eq!(
            entries["backend"],
            BTreeSet::from(["cpu".to_string(), "new_1".to_string()])
        );
        assert!(backends(&mut Registry::new(), "ggml_add_backend(CUDA)").is_err());
        assert!(backends(&mut entries, "ggml_add_backend(NON LITERAL)").is_err());
    }
    #[test]
    fn candidates_are_not_a_binary_export_inventory() {
        let mut entries = Registry::new();
        for name in ["llama_x", "ggml_y", "gguf_z", "gguf_z"] {
            insert(&mut entries, "public_function_candidate", name).unwrap();
        }
        assert_eq!(entries["llama_header_function_candidate"].len(), 1);
        assert_eq!(entries["ggml_header_function_candidate"].len(), 2);
        assert!(insert(&mut entries, "operation", "invalid\tfield").is_err());
    }
}
