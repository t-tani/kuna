//! (kuna `hintstate`) The hint state a whole-program batch leaves crosses into
//! a second load of the same program: the batch runs with its parks on (the
//! corpus driver, `decompile_targets_with` with `park_recovered_proto`), the
//! state is normalized and exported, a second `ConsoleProgram` of the same
//! binary imports it, and its export is the same state. Two batches of the
//! same binary export the same state.
//!
//! `KUNA_HINTSTATE_BINARY=<path>` runs the same round trip over another binary
//! and prints the state's JSON size and the export and import times.

use std::path::PathBuf;
use std::time::Instant;

use kuna_console::engine::{bootstrap_from_object, ConsoleProgram};
use kuna_console::project::{decompile_targets_with, DecompileOptions};
use kuna_decomp::kuna_hintstate::{self, HintState};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn fixture(name: &str) -> PathBuf {
    repo_root().join("decompiler/crates/kuna-analysis/tests/fixtures").join(name)
}

fn load(binary: &PathBuf) -> ConsoleProgram {
    let specs = vec![repo_root().join("specs").to_str().unwrap().to_string()];
    let mut prog = bootstrap_from_object(binary.to_str().unwrap(), "", &specs)
        .expect("bootstrap fixture with built processor specs");
    prog.commit_pending_analysis().expect("analysis commit succeeds");
    prog
}

/// Load, mark the load state, run the batch with parks on, normalize.
fn batch(binary: &PathBuf) -> (ConsoleProgram, Vec<kuna_hintstate::Dropped>) {
    let mut prog = load(binary);
    kuna_hintstate::mark_load_state(prog.arch_mut());
    let targets = prog.function_entries_executable();
    let opts = DecompileOptions { park_recovered_proto: true, single_target: targets.len() == 1, ..Default::default() };
    decompile_targets_with(&mut prog, targets, &opts);
    let drops = kuna_hintstate::normalize(prog.arch_mut());
    (prog, drops)
}

/// The round trip over one binary; returns the exported state.
fn round_trip(binary: &PathBuf) -> HintState {
    let (mut a, drops) = batch(binary);
    eprintln!("{}: normalize dropped {drops:?}", binary.display());
    assert_eq!(kuna_hintstate::normalize(a.arch_mut()), Vec::new(), "normalize is idempotent");
    let t = Instant::now();
    let h = kuna_hintstate::export(a.arch());
    let export_time = t.elapsed();
    assert!(h.dropped.is_empty(), "{:?}", h.dropped);
    assert_eq!(kuna_hintstate::export(a.arch()), h, "export reads the state, it does not move it");

    let json = serde_json::to_vec(&h).unwrap();
    let back: HintState = serde_json::from_slice(&json).unwrap();
    assert_eq!(back, h);

    let mut b = load(binary);
    let t = Instant::now();
    kuna_hintstate::import(b.arch_mut(), &back).expect("a normalized state imports into a fresh load");
    let import_time = t.elapsed();
    assert_eq!(kuna_hintstate::export(b.arch()), h, "the imported state exports as itself");
    assert_eq!(kuna_hintstate::normalize(b.arch_mut()), Vec::new());
    eprintln!(
        "{}: {} structs, {} protos, {} callret, {} refused, {} narrowret, {} parks, json {} bytes, export {:?}, import {:?}",
        binary.display(),
        h.structs.len(),
        h.protos.len(),
        h.callret.len(),
        h.refused.len(),
        h.narrowret.len(),
        h.symbol_parks.len(),
        json.len(),
        export_time,
        import_time,
    );
    h
}

#[test]
fn regparm_symbol_parks_cross_with_their_convention() {
    let h = round_trip(&fixture("protoorder_regparm_i386"));
    assert!(!h.symbol_parks.is_empty(), "the regparm branch parks on the symbol table");
    assert!(h.symbol_parks.values().all(|p| p.model.as_deref() == Some("__regparm3")), "{:?}", h.symbol_parks);
}

#[test]
fn renaming_a_function_leaves_the_state_byte_for_byte() {
    let (mut a, _) = batch(&fixture("protoorder_regparm_i386"));
    let before = serde_json::to_vec(&kuna_hintstate::export(a.arch())).unwrap();
    let h = kuna_hintstate::export(a.arch());
    assert!(!h.symbol_parks.is_empty());
    let arch = a.arch_mut();
    for k in h.symbol_parks.keys() {
        let space = std::rc::Rc::clone(arch.manage().get_space_by_name(&k.space).unwrap());
        let entry = kuna_base::address::Address::new(space, k.offset);
        let (sid, _) = arch.symboltab.find_function_across_scopes(&entry).unwrap();
        arch.symboltab.rename_symbol(sid, &format!("renamed_{:x}", k.offset)).unwrap();
    }
    let after = serde_json::to_vec(&kuna_hintstate::export(a.arch())).unwrap();
    assert_eq!(before, after);
    // An import names each park after the symbol as the fresh load has it.
    let mut b = load(&fixture("protoorder_regparm_i386"));
    kuna_hintstate::import(b.arch_mut(), &h).unwrap();
    assert_eq!(serde_json::to_vec(&kuna_hintstate::export(b.arch())).unwrap(), before);
}

#[test]
fn minted_structures_and_their_readers_cross() {
    let h = round_trip(&fixture("structsynthchain_x86_64"));
    assert!(h.structs.len() >= 2, "{:?}", h.structs);
    assert!(!h.protos.is_empty());
}

#[test]
fn element_pointer_statements_cross() {
    let h = round_trip(&fixture("elemptr_gcc_O2_x86_64"));
    assert!(!h.protos.is_empty() || !h.elemptr.stated.is_empty());
}

#[test]
fn two_batches_of_one_binary_export_the_same_state() {
    let binary = fixture("structsynthchain_x86_64");
    let (a, _) = batch(&binary);
    let (b, _) = batch(&binary);
    assert_eq!(kuna_hintstate::export(a.arch()), kuna_hintstate::export(b.arch()));
}

#[test]
fn a_named_binary_crosses_too() {
    let Some(path) = std::env::var_os("KUNA_HINTSTATE_BINARY") else {
        eprintln!("KUNA_HINTSTATE_BINARY unset: skipped");
        return;
    };
    round_trip(&PathBuf::from(path));
}
