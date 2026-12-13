//! (kuna `hintstate`) The hint state as data: everything a whole-program batch
//! leaves in the park stores for the functions decompiled after it, written
//! down so another process that loads the same program can take it in.
//!
//! # What it holds
//!
//! The stores a batch with the default options parks into and a later
//! decompile reads:
//!
//! * `kuna_protoorder_types`, each callee's recovered parameter types;
//! * the symbol-table prototypes `kuna_protoorder::park_recovered` parks in its
//!   regparm and `lock` branches, with the convention filed for the address --
//!   told apart from a declaration by `Architecture::kuna_parked_protos`;
//! * `kuna_callret_types` and `kuna_callret_refused`;
//! * `kuna_narrowret`;
//! * the whole `kuna_voidret` ledger;
//! * what `kuna_elemptr::seed` reads ([`crate::kuna_elemptr::SeedParts`]);
//! * every `struct_N` `structsynth` minted, completed body or lone shell.
//!
//! The ledgers only a callee-first driver records (`callbacktype`,
//! `calleevote` apart from its load-time `closed` set, `callerargs`,
//! `gottailcall`, `structflow`) are not carried; a state exported while one holds anything
//! reports it in [`HintState::dropped`].
//!
//! Every key and every address goes by its space's NAME, resolved again on
//! import; an unknown space fails the import. Every map is ordered, so a state
//! and its serialization depend on nothing but the stores' contents. Maps are
//! serialized as sequences of pairs, so the JSON form needs no string keys.
//!
//! # The laws
//!
//! [`normalize`] drops from the live state everything another process could
//! not rebuild exactly -- an entry holding a type with no definition (see
//! [`types`]), or one whose rebuild in the live factory is not the same type --
//! and reports each drop. Afterwards the live state is what [`import`] of its
//! [`export`] gives a freshly loaded program, and so
//! `export(import(export(normalized))) == export(normalized)`, and `normalize`
//! drops nothing the second time.
//!
//! The rules it applies:
//!
//! * an entry is kept whole or dropped whole: a recovered prototype one of
//!   whose types is unportable is dropped, not narrowed;
//! * a minted structure with a member that cannot be written down is DROPPED,
//!   with every structure whose members name it and every entry whose types
//!   reach it, and it is destroyed in the live factory (with every type built
//!   on it, as `shard::forget_minted` destroys one), so the name is free in
//!   both processes. Its number stays a gap: the ledger's scan, which stops at
//!   the first free name, then sees the same structures on both sides;
//! * the `elemptr` ledger keeps exactly what its seed reads: `normalize` clears
//!   its verdicts and its recording flag, as `import` leaves them;
//! * a parked entry whose prototype never reached the symbol table (no
//!   function symbol at the address) is forgotten, with the convention filed
//!   for it; a parked prototype whose own name is not the symbol's takes the
//!   symbol's, as an import names it.
//!
//! A named type is portable when another load creates it too. A driver that
//! calls [`mark_load_state`] once the load finished makes that exact: a named
//! type the load did not create (`pebnames`' `PEB` interned on first use) is
//! then unportable, and a `struct_N` the load held (a declared header type) is
//! a named type, not a minted one. Unmarked, every named type counts as
//! portable, and `import` fails on one the fresh load lacks; it also refuses a
//! minted name the loaded program already holds, naming the clash.
//!
//! [`normalize`] may intern, in the live factory, the rebuilt form of a type it
//! then finds different from the original (an anonymous pointer or array):
//! a fresh process interns that form on its first use as well.
//!
//! # Fingerprints
//!
//! [`canonical`] writes one byte string per function entry (every entry of
//! every store keyed by it; an entry keyed by a pair goes to both functions)
//! and one each for the coarse keys `Structs` (the minted set) and `Elemptr`
//! (the ledger's global aggregates `no_objects`, `settled`, `disputed`), in a
//! tagged length-prefixed encoding ([`canon`]) of the ordered data. An
//! entity's string also holds the definition of every minted structure its
//! entries name, through any depth of member (a structure already on the way
//! is not followed again), so a structure whose layout changes under the same
//! name moves the fingerprint of every function whose hints name it.
//!
//! No function's NAME is part of a state: the symbol-table parks leave the
//! prototype's own name out, so a rename that keeps the function's role
//! leaves the export byte for byte as it was.
//! [`fingerprints`] hashes them with a hash the caller supplies: the engine
//! carries no SHA-256, and the wrapper does.

mod canon;
mod stores;
pub mod types;

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use kuna_base::error::{KunaError, KunaResult};
use serde::{Deserialize, Serialize};

use crate::infra::architecture::Architecture;
use crate::kuna_structsynth::shard::{self, AtLoad};
pub use canon::{canonical, entities_naming, fingerprints, Canonical, Fingerprints};
use stores::Spaces;
use types::{Builder, Encoder, Minted};
pub use types::{FieldDef, StructBody, StructDef, TypeDef};

/// The format version [`export`] writes and [`import`] accepts.
pub const VERSION: u32 = 1;

/// An address: its space by name, and the offset in it.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Addr {
    pub space: String,
    pub offset: u64,
}

/// A storage location: an address and a width in bytes.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Loc {
    pub addr: Addr,
    pub size: i32,
}

/// `kuna_protoorder::RecoveredTypes`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct ProtoTypes {
    pub inputs: Vec<(Loc, TypeDef)>,
    pub arity_sound: bool,
    pub output: Option<(Loc, TypeDef)>,
    pub result: Option<Loc>,
    pub vararg_tail: Vec<Addr>,
    pub reads: Vec<Loc>,
    pub passes: Vec<Loc>,
    pub priors: Vec<(Loc, TypeDef)>,
    pub made: Vec<bool>,
}

/// `kuna_callrettype::StatedReturn`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct StatedRet {
    pub at: Loc,
    pub ty: TypeDef,
    pub made: bool,
}

/// `kuna_narrowret::NarrowReturn`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct NarrowRet {
    pub at: Loc,
    pub ty: Option<TypeDef>,
}

/// `kuna_voidret::Returns`.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Returns {
    Void,
    Float,
    Other,
}

/// `kuna_voidret::Held`.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
pub struct Held {
    pub pointer: bool,
    pub float: bool,
    pub arithmetic: bool,
    pub signed: bool,
}

/// The whole `kuna_voidret::Ledger`, field for field.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug, Default)]
pub struct VoidRet {
    #[serde(with = "pairs")]
    pub read: BTreeMap<Addr, Vec<Loc>>,
    #[serde(with = "pairs")]
    pub readers: BTreeMap<Addr, BTreeSet<Addr>>,
    #[serde(with = "pairs")]
    pub forced: BTreeMap<Addr, Loc>,
    #[serde(with = "pairs")]
    pub returns: BTreeMap<Addr, Returns>,
    #[serde(with = "pairs")]
    pub storage: BTreeMap<Addr, Loc>,
    #[serde(with = "pairs")]
    pub held: BTreeMap<(Addr, Addr), Held>,
    #[serde(with = "pairs")]
    pub ops: BTreeMap<Addr, u64>,
    #[serde(with = "pairs")]
    pub float_refused: BTreeMap<Addr, BTreeSet<Addr>>,
    pub withdrawn: BTreeSet<Addr>,
    #[serde(with = "pairs")]
    pub float_sources: BTreeMap<Addr, BTreeSet<Addr>>,
    pub float_bits: BTreeSet<Addr>,
    pub own_float: BTreeSet<Addr>,
    pub bits_withdrawn: BTreeSet<Addr>,
    #[serde(with = "pairs")]
    pub bits_callers: BTreeMap<Addr, BTreeSet<Addr>>,
    pub unset: BTreeSet<Addr>,
    #[serde(with = "pairs")]
    pub params: BTreeMap<Addr, Vec<Option<bool>>>,
    pub displacing: BTreeSet<Addr>,
    #[serde(with = "pairs")]
    pub used: BTreeMap<Addr, Vec<Loc>>,
    #[serde(with = "pairs")]
    pub handed: BTreeMap<Addr, BTreeSet<Addr>>,
    #[serde(with = "pairs")]
    pub words: BTreeMap<Addr, (Loc, bool)>,
    #[serde(with = "pairs")]
    pub wide: BTreeMap<Addr, Loc>,
    pub wide_due: BTreeSet<Addr>,
    pub unsettled: BTreeSet<Addr>,
}

/// `kuna_elemptr::Obj`: a global or a table, by its address (the ledger keeps
/// no space for it).
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum ElemObj {
    Held(u64),
    Table(u64),
}

/// One settled or adopted element sign: the element's shape and whether it is
/// signed.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ElemSign {
    pub obj: ElemObj,
    pub elem: String,
    pub signed: bool,
}

/// `kuna_elemptr::Stated`.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct ElemStated {
    pub params: Vec<Loc>,
    pub ret: bool,
}

/// What `kuna_elemptr::seed` reads ([`crate::kuna_elemptr::SeedParts`]). The
/// per-function maps key by entry offset, as the ledger does.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug, Default)]
pub struct Elemptr {
    pub no_objects: bool,
    #[serde(with = "pairs")]
    pub stated: BTreeMap<Addr, ElemStated>,
    #[serde(with = "pairs")]
    pub blocked: BTreeMap<u64, BTreeSet<ElemObj>>,
    #[serde(with = "pairs")]
    pub adopt: BTreeMap<u64, Vec<ElemSign>>,
    pub settled: Vec<ElemSign>,
    pub disputed: BTreeSet<ElemObj>,
}

/// `fspec::ParameterPieces`; `addr` is `None` for the invalid address.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct ParamDef {
    pub addr: Option<Addr>,
    pub ty: Option<TypeDef>,
    pub flags: u32,
}

/// A prototype `park_recovered` parked on a function symbol: the
/// `fspec::PrototypePieces` and the name of the convention filed for the
/// address, when one was. The function's own name (`PrototypePieces::name`)
/// is not carried: an import takes the name the symbol at the address has
/// then, so renaming a function does not change the state.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct SymbolPark {
    pub model: Option<String>,
    pub outtype: Option<TypeDef>,
    pub intypes: Vec<TypeDef>,
    pub innames: Vec<String>,
    pub first_var_arg_slot: i32,
    pub output_storage: Option<ParamDef>,
    pub input_storage: Vec<(i32, ParamDef)>,
    pub library_table: bool,
}

/// One entry left out of a state, and why.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Dropped {
    /// The store (`protoorder`, `callret`, `structs`, ...).
    pub store: String,
    /// The entry, readably (`ram:0x1234`, `struct_3`, `*` for a whole store).
    pub key: String,
    pub why: String,
}

/// Everything a batch leaves for the functions decompiled after it, as plain
/// data. Function keys are entry addresses.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug, Default)]
pub struct HintState {
    pub version: u32,
    /// Every minted `struct_N`, in name order.
    pub structs: Vec<StructDef>,
    #[serde(with = "pairs")]
    pub protos: BTreeMap<Addr, ProtoTypes>,
    #[serde(with = "pairs")]
    pub callret: BTreeMap<Addr, StatedRet>,
    /// `(caller, callee)`.
    pub refused: BTreeSet<(Addr, Addr)>,
    #[serde(with = "pairs")]
    pub narrowret: BTreeMap<Addr, NarrowRet>,
    pub voidret: VoidRet,
    pub elemptr: Elemptr,
    #[serde(with = "pairs")]
    pub symbol_parks: BTreeMap<Addr, SymbolPark>,
    /// What [`export`] could not write down. Empty for a state exported after
    /// [`normalize`]; [`import`] ignores it.
    pub dropped: Vec<Dropped>,
}

/// A `BTreeMap` serialized as a sequence of `(key, value)` pairs.
mod pairs {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer, K: Serialize, V: Serialize>(m: &BTreeMap<K, V>, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(m.iter())
    }

    pub fn deserialize<'de, D, K, V>(d: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
    {
        Ok(Vec::<(K, V)>::deserialize(d)?.into_iter().collect())
    }
}

/// Record what the factory holds now as what every load of this program
/// holds: call it once the load finished and before any decompile, in the
/// process that will [`normalize`] and [`export`].
pub fn mark_load_state(arch: &mut Architecture) {
    arch.kuna_hint_load = Some(Rc::new(AtLoad::of(arch.types_impl())));
}

/// Write down the live hint state. What cannot be written down is left out
/// and listed in [`HintState::dropped`].
pub fn export(arch: &Architecture) -> HintState {
    let at_load = arch.kuna_hint_load.as_deref();
    let all = Minted::of_factory(arch.types_impl(), at_load);
    let (structs, kept, lost) = types::plan_structs(&all, at_load, None);
    let enc = Encoder::new(at_load, &kept, None);
    let mut h = HintState { version: VERSION, structs, ..HintState::default() };
    let (drops, _) = stores::scan(arch, &Spaces(arch.manage()), &enc, &mut h);
    h.dropped = lost
        .into_iter()
        .map(|(key, why)| Dropped { store: "structs".to_string(), key, why })
        .chain(drops.into_iter().map(|d| d.report))
        .collect();
    h
}

/// Install `h` into a freshly loaded program, on which no decompile has run.
/// Refuses a program whose park stores already hold anything or whose
/// factory already holds one of the minted names. On an error the program is
/// left partly installed and must be discarded.
pub fn import(arch: &mut Architecture, h: &HintState) -> KunaResult<()> {
    if h.version != VERSION {
        return Err(KunaError::lowlevel(format!("hint state: version {} (this engine reads {VERSION})", h.version)));
    }
    if let Some(store) = stores::first_nonempty(arch) {
        return Err(KunaError::lowlevel(format!("hint state: the {store} store is not in its load state")));
    }
    let at_load = arch.kuna_hint_load.clone();
    let minted = types::install_structs(arch.types(), arch.manage(), &h.structs, at_load.as_deref())?;
    let built = {
        let b = Builder { types: arch.types(), manage: arch.manage(), minted: &minted };
        stores::build(arch, &b, &Spaces(arch.manage()), h, at_load.as_deref())?
    };
    stores::install(arch, built);
    Ok(())
}

/// Drop from the live state everything [`import`] could not rebuild exactly in
/// another process, and report each drop. See the module documentation for
/// the rules.
pub fn normalize(arch: &mut Architecture) -> Vec<Dropped> {
    let at_load = arch.kuna_hint_load.clone();
    let (lost, drops, renamed) = {
        let all = Minted::of_factory(arch.types_impl(), at_load.as_deref());
        let check = Builder { types: arch.types(), manage: arch.manage(), minted: &all };
        let (_, kept, lost) = types::plan_structs(&all, at_load.as_deref(), Some(&check));
        let enc = Encoder::new(at_load.as_deref(), &kept, Some(&check));
        let mut scratch = HintState::default();
        let (drops, renamed) = stores::scan(arch, &Spaces(arch.manage()), &enc, &mut scratch);
        (lost, drops, renamed)
    };
    let mut out: Vec<Dropped> = Vec::new();
    if !lost.is_empty() {
        let names: Vec<String> = lost.iter().map(|(n, _)| n.clone()).collect();
        if let Err(why) = shard::forget_structs(arch.types_impl(), names) {
            out.push(Dropped { store: "structs".to_string(), key: "*".to_string(), why: format!("destroying: {why}") });
        }
        out.extend(lost.into_iter().map(|(key, why)| Dropped { store: "structs".to_string(), key, why }));
    }
    let lives: Vec<stores::Live> = drops.iter().map(|d| d.live.clone()).collect();
    stores::apply_drops(arch, &lives);
    stores::rename_parks(arch, &renamed);
    out.extend(drops.into_iter().map(|d| d.report));
    out
}

#[cfg(test)]
mod tests;
