use std::path::PathBuf;
use std::rc::Rc;

use kuna_decomp::architecture::Architecture;
use kuna_sleigh::translate::Translate;
use kuna_sleigh::{globalcontext::ContextInternal, sleigh::Sleigh};

use crate::listing::{Listing, ListingDetail, RefKind};
use crate::loadimage_object::ObjectLoadImage;

/// `tests/fixtures/gpswitch_mips32_be`: `dispatch` at 0x400110 with its
/// `.cpload` prologue, `sltiu v0, a0, 7; beqz v0` guard, the table's page
/// from the GOT slot at `gp - 0x7fe8`, seven `.gpword` entries at 0x400220
/// and the `jr v0` at 0x40013c; `_start` at 0x4001dc.
const DISPATCH: u64 = 0x400110;
const JR: u64 = 0x40013c;
const START: u64 = 0x4001dc;
const CASES: [u64; 7] = [0x40015c, 0x400168, 0x400178, 0x400184, 0x400190, 0x400144, 0x400150];

fn walk(seeds: &[u64]) -> Listing {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let path = root.join("decompiler/crates/kuna-analysis/tests/fixtures/gpswitch_mips32_be");
    let path = path.to_str().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    let sla = std::fs::read(root.join("specs/Ghidra/Processors/MIPS/data/languages/mips32be.sla"))
        .expect("the gpswitch test requires built MIPS specs");
    let loader = ObjectLoadImage::from_bytes_silent(path, &bytes).unwrap();
    let mut engine = Sleigh::new(Box::new(loader), Box::new(ContextInternal::new()));
    engine.initialize_from_sla(&sla).unwrap();
    engine.set_context_default("RELP", 1);
    engine.set_context_default("PAIR_INSTRUCTION_FLAG", 0);
    let mut loader = ObjectLoadImage::from_bytes_silent(path, &bytes).unwrap();
    loader.attach_to_space(Rc::clone(engine.base().manager().get_default_code_space().unwrap()));
    engine.set_loader(Box::new(loader));
    let arch = Architecture::new("MIPS:BE:32:default:default", engine);
    Listing::build_with_meta_without_image(&file, &arch, arch.translate(), seeds, seeds, &[], ListingDetail::FULL)
}

/// The gp-relative table behind the GOT slot is the function's own: every
/// case is reached from the `jr`, decoded under `dispatch`, and no case is
/// a function entry.
#[test]
fn a_gp_relative_table_behind_a_got_slot_dispatches_to_its_cases() {
    let listing = walk(&[START, DISPATCH]);
    let mut jumps: Vec<u64> = listing
        .refs_from(JR)
        .iter()
        .filter(|r| r.kind == RefKind::Code)
        .map(|r| r.to)
        .collect();
    jumps.sort_unstable();
    let mut cases = CASES.to_vec();
    cases.sort_unstable();
    assert_eq!(jumps, cases, "the dispatch's case edges");
    for case in CASES {
        assert!(listing.is_instruction_start(case), "{case:#x} undecoded");
        assert!(listing.function_at(case).is_none(), "{case:#x} became a function");
    }
    assert!(listing.function_at(DISPATCH).is_some());
    // The word after the table is the end of `.rodata`, not an eighth case.
    assert!(!listing.is_instruction_start(0x409230));
}

/// The `$gp` the seed carries is the prologue's, computed from `t9 = entry`,
/// and the image's `_gp` from `.reginfo` is the same value here.
#[test]
fn the_seed_is_the_prologues_gp_and_the_images_reginfo_agrees() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let bytes = std::fs::read(root.join("decompiler/crates/kuna-analysis/tests/fixtures/gpswitch_mips32_be")).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    assert_eq!(super::image_gp(&file), Some(0x409230));
}

/// The pieces of the read, one by one: the pool's slot word, the seed, and
/// the dispatch read over a fully decoded image.
#[test]
fn the_dispatch_read_sees_the_slot_the_seed_and_the_table() {
    use crate::listing::kuna_poolref::PoolImage;
    use crate::listing::kuna_switchtable::{register_targets, Reach};
    use crate::listing::xrefs::{decode, in_range, FullCapture};
    use kuna_num::opcodes::OpCode;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let path = root.join("decompiler/crates/kuna-analysis/tests/fixtures/gpswitch_mips32_be");
    let path = path.to_str().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let file = object::File::parse(&*bytes).unwrap();
    let sla = std::fs::read(root.join("specs/Ghidra/Processors/MIPS/data/languages/mips32be.sla")).unwrap();
    let loader = ObjectLoadImage::from_bytes_silent(path, &bytes).unwrap();
    let mut engine = Sleigh::new(Box::new(loader), Box::new(ContextInternal::new()));
    engine.initialize_from_sla(&sla).unwrap();
    engine.set_context_default("RELP", 1);
    engine.set_context_default("PAIR_INSTRUCTION_FLAG", 0);
    let mut loader = ObjectLoadImage::from_bytes_silent(path, &bytes).unwrap();
    loader.attach_to_space(Rc::clone(engine.base().manager().get_default_code_space().unwrap()));
    engine.set_loader(Box::new(loader));
    let arch = Architecture::new("MIPS:BE:32:default:default", engine);
    let translate = arch.translate();
    let code_space = Rc::clone(arch.manage().get_default_code_space().unwrap());
    let data_space = arch.manage().get_default_data_space().cloned();
    let pool = PoolImage::new(&file).expect("pool");
    assert_eq!(pool.word_at(0x401248), Some(0x400000), "the GOT slot reads");
    let tables = super::MipsTables::new(&file, &arch, &pool).expect("mips tables");
    tables.enter(DISPATCH);
    let seed = tables.gp.seed(translate, &code_space, data_space.as_ref(), &pool, Some(DISPATCH));
    assert_eq!(seed.map(|(_, v)| v), Some(super::Val::Const(0x409230)), "the seed");
    let exec = [(0x400110u64, 0x400220u64)];
    let decoded = |at: u64| at % 4 == 0 && in_range(&exec, at) && at != 0x400124;
    let mut cap = FullCapture::default();
    decode(translate, JR, &code_space, &mut cap).unwrap();
    let ops: Vec<String> = cap.ops().iter().map(|op| format!("{:?}", op.opcode)).collect();
    let branch = cap.ops().iter().find(|op| op.opcode == OpCode::CPUI_BRANCHIND).and_then(|op| op.ins.first().cloned()).expect("branchind");
    let preserved: Vec<(u64, u64)> = Vec::new();
    let reach = Reach { max_entries: 1024, preserved: &preserved, settled: false, named: None, next_table: None, gp: Some(&tables.gp), entry: Some(DISPATCH), entered: None, drained: false, within: None };
    let read = register_targets(translate, &code_space, data_space.as_ref(), &decoded, JR, &branch, &pool, &exec, &reach);
    assert_eq!((read.cases.len(), read.stated, read.gap), (7, Some(7), None), "ops {ops:?}, read {read:?}");
}
