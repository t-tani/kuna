//! Tests for the hint state as data: a state rebuilt in a fresh program
//! exports as itself, minted structures with nested and self pointers come
//! back member for member, what cannot cross is dropped and reported, and an
//! address space or a name the program does not have fails the import.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use kuna_base::address::Address;
use kuna_base::error::{KunaError, KunaResult};
use kuna_base::space::{addrspace_flags, spacetype, AddrSpace, ConstantSpace};
use kuna_sleigh::globalcontext::ContextInternal;
use kuna_sleigh::loadimage::LoadImage;
use kuna_sleigh::sleigh::Sleigh;

use super::*;
use crate::dtype::{type_metatype, Datatype, DatatypeKind, TypeField};
use crate::kuna_callrettype::StatedReturn;
use crate::kuna_elemptr::{Obj, SeedParts, Stated};
use crate::kuna_narrowret::NarrowReturn;
use crate::kuna_protoorder::RecoveredTypes;

struct NoImage;

impl LoadImage for NoImage {
    fn get_file_name(&self) -> &str {
        "none"
    }
    fn load_fill(&mut self, _: &mut [u8], _: &Address) -> KunaResult<()> {
        Err(KunaError::data_unavail("none"))
    }
    fn get_arch_type(&self) -> Vec<u8> {
        Vec::new()
    }
    fn adjust_vma(&mut self, _: i64) {}
}

const RAM: i32 = 1;
const REG: i32 = 2;

/// A program with a `ram` and a `register` space and the core types a real
/// load gives its factory, as freshly loaded.
fn program() -> Architecture {
    let mut sleigh = Sleigh::new(Box::new(NoImage), Box::new(ContextInternal::new()));
    let base = sleigh.base_mut();
    base.insert_space(Rc::new(ConstantSpace::new())).unwrap();
    for (name, index) in [("ram", RAM), ("register", REG)] {
        let space = AddrSpace::new(spacetype::IPTR_PROCESSOR, name, false, 8, 1, index, addrspace_flags::hasphysical, 1, 1);
        base.insert_space(Rc::new(space)).unwrap();
    }
    let arch = Architecture::new("test:LE:64", sleigh);
    let f = arch.types_impl();
    f.set_default_alignment_map();
    f.set_max_basetype_size(8);
    f.set_size_of_pointer(8);
    for (name, size, meta, chartp) in [
        ("undefined", 1, type_metatype::TYPE_UNKNOWN, false),
        ("undefined4", 4, type_metatype::TYPE_UNKNOWN, false),
        ("undefined8", 8, type_metatype::TYPE_UNKNOWN, false),
        ("char", 1, type_metatype::TYPE_INT, true),
        ("uint4", 4, type_metatype::TYPE_UINT, false),
        ("int8", 8, type_metatype::TYPE_INT, false),
        ("bool", 1, type_metatype::TYPE_BOOL, false),
    ] {
        f.set_core_type(name, size, meta, chartp).unwrap();
    }
    f.cache_core_types().unwrap();
    arch
}

fn addr(arch: &Architecture, space: i32, off: u64) -> Address {
    Address::new(Rc::clone(arch.manage().get_space(space).unwrap()), off)
}

fn base(arch: &Architecture, size: i32, meta: type_metatype) -> Rc<Datatype> {
    arch.types().get_base(size, meta).unwrap()
}

fn ptr(arch: &Architecture, to: Rc<Datatype>) -> Rc<Datatype> {
    arch.types().get_type_pointer(8, to, 1).unwrap()
}

/// Mint `struct_<n>` the way `structsynth`'s ledger does: the shell, a
/// pointer to it for every offset in `selfs`, then the members.
fn mint(arch: &Architecture, n: u32, size: i32, members: Vec<(i32, Rc<Datatype>)>, selfs: &[i32]) -> Rc<Datatype> {
    let types = arch.types();
    let shell = types.get_type_struct(&format!("struct_{n}")).unwrap();
    let mut fields: Vec<TypeField> = members
        .into_iter()
        .enumerate()
        .map(|(i, (off, ct))| TypeField::new(i as i32, off, format!("field_0x{off:x}"), ct))
        .collect();
    for &off in selfs {
        fields.push(TypeField::new(fields.len() as i32, off, format!("field_0x{off:x}"), ptr(arch, Rc::clone(&shell))));
    }
    fields.sort_by_key(|f| f.offset);
    types.set_fields_struct_raw(&shell, fields, Vec::new(), size, 1, 0).unwrap()
}

/// The shell `struct_<n>`'s self pointers point at.
fn shell_of(done: &Rc<Datatype>) -> Rc<Datatype> {
    let DatatypeKind::Struct { field, .. } = &done.kind else { panic!("not a structure") };
    field
        .iter()
        .find_map(|f| f.field_type.get_ptr_to().filter(|p| p.get_name() == done.get_name() && p.is_incomplete()))
        .expect("a self pointer")
}

fn key(arch: &Architecture, space: i32, off: u64) -> (i32, u64) {
    (arch.manage().get_space(space).unwrap().get_index(), off)
}

/// A batch's leftovers over every store: a node record pointing at itself, a
/// list record pointing at a node, a lone shell, and entries naming them in
/// every typed position.
fn populated() -> Architecture {
    let mut arch = program();
    populate(&mut arch);
    arch
}

fn populate(arch: &mut Architecture) {
    let int8 = base(&arch, 8, type_metatype::TYPE_INT);
    let uint4 = base(&arch, 4, type_metatype::TYPE_UINT);
    let char_t = base(&arch, 1, type_metatype::TYPE_INT);
    let node = mint(&arch, 0, 24, vec![(0x10, Rc::clone(&int8))], &[0, 8]);
    let code = arch.types().get_type_code().unwrap();
    let list = mint(
        &arch,
        1,
        24,
        vec![(0, ptr(&arch, Rc::clone(&node))), (8, Rc::clone(&uint4)), (0x10, ptr(&arch, code))],
        &[],
    );
    arch.types().get_type_struct("struct_2").unwrap();
    let const_char = arch.types().get_qualified_type(Rc::clone(&char_t), crate::kuna_typequal::CONST).unwrap();
    let rel = arch
        .types()
        .get_type_pointer_rel(ptr(&arch, Rc::clone(&list)), Rc::clone(&uint4), 8)
        .unwrap();
    let ram_ptr = arch
        .types()
        .get_type_pointer_with_space(Rc::clone(&char_t), Rc::clone(arch.manage().get_space(RAM).unwrap()), "")
        .unwrap();
    let placeholder = Rc::new(Datatype::new(4, type_metatype::TYPE_UNKNOWN));
    let rax = addr(&arch, REG, 0);
    let rdi = addr(&arch, REG, 0x38);
    let rsi = addr(&arch, REG, 0x30);
    let f1 = key(&arch, RAM, 0x1000);
    let f2 = key(&arch, RAM, 0x2000);
    let f3 = key(&arch, RAM, 0x3000);
    arch.kuna_protoorder_types.insert(
        f1,
        Rc::new(RecoveredTypes {
            inputs: vec![
                (rdi.clone(), 8, ptr(&arch, Rc::clone(&list))),
                (rsi.clone(), 8, ptr(&arch, shell_of(&node))),
                (addr(&arch, REG, 0x10), 8, ptr(&arch, Rc::clone(&const_char))),
                (addr(&arch, REG, 0x08), 8, Rc::clone(&rel)),
                (addr(&arch, REG, 0x80), 8, Rc::clone(&ram_ptr)),
                (addr(&arch, REG, 0x88), 4, Rc::clone(&placeholder)),
            ],
            arity_sound: true,
            output: Some((rax.clone(), 8, ptr(&arch, Rc::clone(&node)))),
            result: Some((rax.clone(), 8)),
            vararg_tail: vec![rsi.clone()],
            reads: vec![(rdi.clone(), 8)],
            passes: vec![(rsi.clone(), 8)],
            priors: vec![(rdi.clone(), 8, ptr(&arch, Rc::clone(&const_char)))],
            made: vec![false, true, false, false, false, false],
        }),
    );
    arch.kuna_callret_types.insert(f2, Rc::new(StatedReturn { addr: rax.clone(), size: 8, ct: ptr(&arch, Rc::clone(&list)), made: true }));
    arch.kuna_callret_refused.insert((f3, f2));
    arch.kuna_narrowret.insert(f3, Rc::new(NarrowReturn { addr: rax.clone(), size: 1, ct: Some(base(&arch, 1, type_metatype::TYPE_BOOL)) }));
    arch.kuna_narrowret.insert(f1, Rc::new(NarrowReturn { addr: rax.clone(), size: 4, ct: None }));
    let vr = &mut arch.kuna_voidret;
    vr.returns.insert(f2, crate::kuna_voidret::Returns::Float);
    vr.storage.insert(f2, (rax.clone(), 8));
    vr.readers.entry(f2).or_default().insert(f3);
    vr.held.insert((f3, f2), crate::kuna_voidret::Held { pointer: true, float: false, arithmetic: true, signed: false });
    vr.params.insert(f1, vec![Some(false), None, Some(true)]);
    vr.ops.insert(f1, 42);
    vr.words.insert(f3, (rax.clone(), 4, true));
    vr.float_bits.insert(f2);
    let stated = BTreeMap::from([(f1, Stated { params: vec![(rdi.clone(), 8)], ret: true })]);
    let parts = SeedParts {
        no_objects: false,
        stated,
        blocked: BTreeMap::from([(0x2000, BTreeSet::from([Obj::Held(0x5000)]))]),
        adopt: BTreeMap::from([(0x3000, BTreeMap::from([(Obj::Table(0x6000), ("1:int".to_string(), true))]))]),
        settled: BTreeMap::from([(Obj::Table(0x6000), ("1:int".to_string(), true))]),
        disputed: BTreeSet::from([Obj::Held(0x5000)]),
    };
    arch.kuna_elemptr = crate::kuna_elemptr::Ledger::from_seed_parts(parts);
}

#[test]
fn a_state_rebuilt_in_a_fresh_program_exports_as_itself() {
    let mut a = populated();
    assert_eq!(normalize(&mut a), Vec::new(), "every entry of the batch can cross");
    let h = export(&a);
    assert!(h.dropped.is_empty(), "{:?}", h.dropped);
    assert_eq!(h.structs.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["struct_0", "struct_1", "struct_2"]);
    assert_eq!(h.protos.len(), 1);
    assert_eq!(h.protos.values().next().unwrap().inputs.len(), 6);

    let mut b = program();
    import(&mut b, &h).unwrap();
    assert_eq!(export(&b), h);
    assert_eq!(normalize(&mut b), Vec::new(), "an imported state is already normal");
    assert_eq!(export(&b), h);

    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(serde_json::from_str::<HintState>(&json).unwrap(), h);
}

#[test]
fn minted_structures_come_back_member_for_member_with_their_pointers() {
    let a = populated();
    let h = export(&a);
    let mut b = program();
    import(&mut b, &h).unwrap();
    for name in ["struct_0", "struct_1"] {
        let old = a.types().find_by_name(name).unwrap().unwrap();
        let old = if old.is_incomplete() { find_done(&a, name) } else { old };
        let new = find_done(&b, name);
        let (DatatypeKind::Struct { field: of, .. }, DatatypeKind::Struct { field: nf, .. }) = (&old.kind, &new.kind) else {
            panic!("{name} is not a structure")
        };
        assert_eq!(old.get_size(), new.get_size());
        assert_eq!(of.len(), nf.len(), "{name}");
        for (o, n) in of.iter().zip(nf) {
            assert_eq!((o.offset, &o.name, o.ident), (n.offset, &n.name, n.ident), "{name}");
            assert!(shape_equal(&o.field_type, &n.field_type), "{name}.{}", o.name);
        }
    }
    // The node's self pointers point at the rebuilt node's own shell, and the
    // list's first member at the rebuilt node's completed body.
    let node = find_done(&b, "struct_0");
    let shell = shell_of(&node);
    assert_eq!(shell.get_name(), "struct_0");
    let list = find_done(&b, "struct_1");
    let DatatypeKind::Struct { field, .. } = &list.kind else { unreachable!() };
    assert!(Rc::ptr_eq(&field[0].field_type.get_ptr_to().unwrap(), &node));
    // The recovered input typed with the node's shell pointer rebuilt onto
    // the same shell.
    let stated = b.kuna_protoorder_types.values().next().unwrap();
    assert!(Rc::ptr_eq(&stated.inputs[1].2.get_ptr_to().unwrap(), &shell));
    assert!(crate::kuna_structsynth::ledger::is_minted(&node));
}

/// The completed body of `name` in `arch`'s factory.
fn find_done(arch: &Architecture, name: &str) -> Rc<Datatype> {
    arch.types_impl()
        .dependent_order()
        .into_iter()
        .find(|t| t.get_name() == name && !t.is_incomplete())
        .unwrap_or_else(|| panic!("no completed {name}"))
}

/// Two types of two factories alike in shape: names, sizes, metatypes, and
/// what they point at, by name for a structure.
fn shape_equal(a: &Rc<Datatype>, b: &Rc<Datatype>) -> bool {
    if a.get_name() != b.get_name() || a.get_size() != b.get_size() || a.get_metatype() != b.get_metatype() {
        return false;
    }
    if a.get_metatype() == type_metatype::TYPE_STRUCT {
        return a.is_incomplete() == b.is_incomplete();
    }
    match (a.get_ptr_to(), b.get_ptr_to()) {
        (Some(x), Some(y)) => shape_equal(&x, &y),
        (None, None) => true,
        _ => false,
    }
}

#[test]
fn what_cannot_cross_is_dropped_reported_and_destroyed() {
    let mut a = populated();
    let list = find_done(&a, "struct_1");
    let partial = a.types().get_type_partial_struct(Rc::clone(&list), 8, 4).unwrap();
    let f4 = key(&a, RAM, 0x4000);
    let rax = addr(&a, REG, 0);
    // An entry typed with a partial structure has no definition. (A pointer
    // to one is built on its stripped form, which has.)
    a.kuna_callret_types.insert(f4, Rc::new(StatedReturn { addr: rax.clone(), size: 4, ct: Rc::clone(&partial), made: false }));
    // A structure with such a member is dropped, and so is a structure
    // pointing at it and every entry naming either.
    let bad = mint(&a, 3, 16, vec![(0, Rc::clone(&partial))], &[]);
    let outer = mint(&a, 4, 16, vec![(0, ptr(&a, Rc::clone(&bad)))], &[]);
    let f5 = key(&a, RAM, 0x5000);
    a.kuna_narrowret.insert(f5, Rc::new(NarrowReturn { addr: rax.clone(), size: 8, ct: Some(ptr(&a, outer)) }));

    let unnormalized = export(&a);
    let reported: BTreeSet<(&str, &str)> =
        unnormalized.dropped.iter().map(|d| (d.store.as_str(), d.key.as_str())).collect();
    assert!(reported.contains(&("callret", "ram:0x4000")), "{reported:?}");
    assert!(reported.contains(&("structs", "struct_3")) && reported.contains(&("structs", "struct_4")), "{reported:?}");
    assert!(reported.contains(&("narrowret", "ram:0x5000")), "{reported:?}");
    assert!(!unnormalized.callret.keys().any(|k| k.offset == 0x4000));

    let drops = normalize(&mut a);
    let got: BTreeSet<(String, String)> = drops.iter().map(|d| (d.store.clone(), d.key.clone())).collect();
    let want: BTreeSet<(String, String)> = [
        ("callret", "ram:0x4000"),
        ("narrowret", "ram:0x5000"),
        ("structs", "struct_3"),
        ("structs", "struct_4"),
    ]
    .into_iter()
    .map(|(s, k)| (s.to_string(), k.to_string()))
    .collect();
    assert_eq!(got, want);
    assert!(!a.kuna_callret_types.contains_key(&f4) && !a.kuna_narrowret.contains_key(&f5));
    assert!(a.types().find_by_name("struct_3").unwrap().is_none(), "a dropped structure is destroyed");
    assert!(a.types().find_by_name("struct_4").unwrap().is_none());
    assert_eq!(normalize(&mut a), Vec::new(), "normalize is idempotent");

    let h = export(&a);
    assert!(h.dropped.is_empty());
    let mut b = program();
    import(&mut b, &h).unwrap();
    assert_eq!(export(&b), h);
}

#[test]
fn a_named_type_the_load_did_not_create_cannot_cross() {
    let mut a = program();
    mark_load_state(&mut a);
    populate(&mut a);
    let late = a.types().get_type_struct("PEB").unwrap();
    let f6 = key(&a, RAM, 0x6000);
    let rax = addr(&a, REG, 0);
    a.kuna_callret_types.insert(f6, Rc::new(StatedReturn { addr: rax, size: 8, ct: ptr(&a, late), made: false }));
    let drops = normalize(&mut a);
    assert_eq!(drops.len(), 1, "{drops:?}");
    assert_eq!((drops[0].store.as_str(), drops[0].key.as_str()), ("callret", "ram:0x6000"));
    assert!(drops[0].why.contains("PEB"), "{}", drops[0].why);
}

#[test]
fn an_unknown_address_space_fails_the_import() {
    let mut h = export(&populated());
    let (k, v) = h.callret.pop_first().unwrap();
    h.callret.insert(Addr { space: "nowhere".to_string(), offset: k.offset }, v);
    let err = import(&mut program(), &h).unwrap_err();
    assert!(err.explain().contains("unknown address space \"nowhere\""), "{}", err.explain());
}

#[test]
fn import_refuses_a_program_a_batch_already_ran_on() {
    let h = export(&populated());
    let mut b = program();
    b.kuna_callret_refused.insert((key(&b, RAM, 1), key(&b, RAM, 2)));
    let err = import(&mut b, &h).unwrap_err();
    assert!(err.explain().contains("refused"), "{}", err.explain());
}

#[test]
fn import_refuses_a_minted_name_the_program_already_holds() {
    let h = export(&populated());
    let mut b = program();
    b.types().get_type_struct("struct_1").unwrap();
    let err = import(&mut b, &h).unwrap_err();
    assert!(err.explain().contains("struct_1 is already held"), "{}", err.explain());
}

/// A deterministic stand-in for SHA-256: FNV-1a over four lanes.
fn test_hash(bytes: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for lane in 0..4u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ lane;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        out[lane as usize * 8..lane as usize * 8 + 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

#[test]
fn a_fingerprint_moves_only_with_its_entity() {
    let h = export(&populated());
    let fp = fingerprints(&h, &test_hash);
    assert_eq!(fp, fingerprints(&h.clone(), &test_hash), "deterministic");
    assert_eq!(fp.entities.keys().copied().collect::<Vec<_>>(), [0x1000, 0x2000, 0x3000]);

    let mut changed = h.clone();
    changed.narrowret.get_mut(&Addr { space: "ram".to_string(), offset: 0x3000 }).unwrap().at.size = 2;
    let moved = fingerprints(&changed, &test_hash);
    assert_ne!(moved.entities[&0x3000], fp.entities[&0x3000]);
    assert_eq!(moved.entities[&0x1000], fp.entities[&0x1000]);
    assert_eq!(moved.entities[&0x2000], fp.entities[&0x2000]);
    assert_eq!((moved.structs, moved.elemptr), (fp.structs, fp.elemptr));

    // A refusal belongs to the caller and the callee.
    let mut refused = h.clone();
    refused.refused.clear();
    let without = fingerprints(&refused, &test_hash);
    assert_ne!(without.entities[&0x3000], fp.entities[&0x3000]);
    assert_ne!(without.entities[&0x2000], fp.entities[&0x2000]);
    assert_eq!(without.entities[&0x1000], fp.entities[&0x1000]);

    let mut aggregate = h;
    aggregate.elemptr.disputed.clear();
    assert_ne!(fingerprints(&aggregate, &test_hash).elemptr, fp.elemptr);
}

#[test]
fn the_entities_naming_a_structure_are_the_ones_whose_types_reach_it() {
    let h = export(&populated());
    assert_eq!(entities_naming(&h, &["struct_1".to_string()]), BTreeSet::from([0x1000, 0x2000]));
    assert_eq!(entities_naming(&h, &["struct_0".to_string()]), BTreeSet::from([0x1000]));
    assert_eq!(entities_naming(&h, &["struct_2".to_string()]), BTreeSet::new());
}

#[test]
fn a_structure_that_changes_under_its_name_moves_every_fingerprint_reaching_it() {
    let h = export(&populated());
    let fp = fingerprints(&h, &test_hash);
    let mut grown = h.clone();
    let node = grown.structs.iter_mut().find(|s| s.name == "struct_0").unwrap();
    let body = node.body.as_mut().unwrap();
    body.size = 32;
    body.fields.push(FieldDef {
        ident: body.fields.len() as i32,
        offset: 0x18,
        name: "field_0x18".to_string(),
        ty: TypeDef::Placeholder { size: 8 },
    });
    let moved = fingerprints(&grown, &test_hash);
    // 0x1000 names the node directly; 0x2000 names the list, whose first
    // member points at the node; 0x3000 names no structure.
    assert_ne!(moved.entities[&0x1000], fp.entities[&0x1000]);
    assert_ne!(moved.entities[&0x2000], fp.entities[&0x2000]);
    assert_eq!(moved.entities[&0x3000], fp.entities[&0x3000]);
    assert_ne!(moved.structs, fp.structs);
}
