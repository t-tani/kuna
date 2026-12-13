//! (kuna `hintstate`) The park stores, each to and from its plain-data form.
//!
//! [`scan`] writes every live store down through an [`Encoder`] and lists each
//! entry it cannot write down as a [`Drop`]: the report and the live entry, so
//! `normalize` can remove exactly what `export` leaves out. [`build`] rebuilds
//! every entry of a state in a freshly loaded program before [`install`]
//! changes anything but the minted structures.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use kuna_base::address::Address;
use kuna_base::error::{KunaError, KunaResult};
use kuna_base::space::AddrSpaceManager;
use kuna_base::types::{int4, uintb};

use super::types::{Builder, Encoder, TypeDef};
use super::{
    Addr, Dropped, ElemObj, ElemSign, ElemStated, Elemptr, Held, HintState, Loc, NarrowRet, ParamDef, ProtoTypes,
    Returns, StatedRet, SymbolPark, VoidRet,
};
use crate::dtype::Datatype;
use crate::fspec::{ParameterPieces, ProtoModel, PrototypePieces};
use crate::infra::architecture::Architecture;
use crate::kuna_callrettype::{Refusal, StatedReturn};
use crate::kuna_elemptr::{Obj, SeedParts, Stated};
use crate::kuna_narrowret::NarrowReturn;
use crate::kuna_protoorder::RecoveredTypes;
use crate::kuna_structsynth::shard::AtLoad;

/// A store key: `(space index, offset)`.
type Key = (int4, uintb);

/// Addresses by space name, through one program's space manager.
pub(super) struct Spaces<'a>(pub &'a AddrSpaceManager);

impl Spaces<'_> {
    fn key(&self, (index, offset): Key) -> Result<Addr, String> {
        let space = self.0.get_space(index).ok_or_else(|| format!("no address space with index {index}"))?;
        Ok(Addr { space: space.get_name().to_string(), offset })
    }

    fn address_of(&self, (index, offset): Key) -> Option<Address> {
        self.0.get_space(index).map(|s| Address::new(Rc::clone(s), offset))
    }

    fn show(&self, k: Key) -> String {
        match self.0.get_space(k.0) {
            Some(s) => format!("{}:{:#x}", s.get_name(), k.1),
            None => format!("space#{}:{:#x}", k.0, k.1),
        }
    }

    fn addr(&self, a: &Address) -> Result<Addr, String> {
        let space = a.get_space().ok_or_else(|| "an invalid address".to_string())?;
        Ok(Addr { space: space.get_name().to_string(), offset: a.get_offset() })
    }

    fn loc(&self, a: &Address, size: int4) -> Result<Loc, String> {
        Ok(Loc { addr: self.addr(a)?, size })
    }

    fn locs(&self, v: &[(Address, int4)]) -> Result<Vec<Loc>, String> {
        v.iter().map(|(a, s)| self.loc(a, *s)).collect()
    }

    fn set(&self, s: &BTreeSet<Key>) -> Result<BTreeSet<Addr>, String> {
        s.iter().map(|&k| self.key(k)).collect()
    }

    fn map<V, W>(&self, m: &BTreeMap<Key, V>, f: impl Fn(&V) -> Result<W, String>) -> Result<BTreeMap<Addr, W>, String> {
        m.iter().map(|(&k, v)| Ok((self.key(k)?, f(v)?))).collect()
    }

    fn space_in(&self, name: &str) -> KunaResult<&Rc<kuna_base::space::AddrSpace>> {
        self.0
            .get_space_by_name(name)
            .ok_or_else(|| KunaError::lowlevel(format!("hint state: unknown address space {name:?}")))
    }

    fn key_in(&self, a: &Addr) -> KunaResult<Key> {
        Ok((self.space_in(&a.space)?.get_index(), a.offset))
    }

    fn addr_in(&self, a: &Addr) -> KunaResult<Address> {
        Ok(Address::new(Rc::clone(self.space_in(&a.space)?), a.offset))
    }

    fn loc_in(&self, l: &Loc) -> KunaResult<(Address, int4)> {
        Ok((self.addr_in(&l.addr)?, l.size))
    }

    fn locs_in(&self, v: &[Loc]) -> KunaResult<Vec<(Address, int4)>> {
        v.iter().map(|l| self.loc_in(l)).collect()
    }

    fn set_in(&self, s: &BTreeSet<Addr>) -> KunaResult<BTreeSet<Key>> {
        s.iter().map(|a| self.key_in(a)).collect()
    }

    fn map_in<V, W>(&self, m: &BTreeMap<Addr, V>, f: impl Fn(&V) -> KunaResult<W>) -> KunaResult<BTreeMap<Key, W>> {
        m.iter().map(|(a, v)| Ok((self.key_in(a)?, f(v)?))).collect()
    }
}

/// The live entry a [`Drop`] stands for.
#[derive(Clone, Debug)]
pub(super) enum Live {
    Proto(Key),
    CallRet(Key),
    Refused(Refusal),
    Narrow(Key),
    VoidRet,
    ElemStated(Key),
    Park(Key),
    /// A store the state does not carry, holding entries.
    Inert,
}

/// One entry left out, and where it lives.
#[derive(Clone, Debug)]
pub(super) struct Drop {
    pub live: Live,
    pub report: Dropped,
}

fn drop(live: Live, store: &str, key: String, why: String) -> Drop {
    Drop { live, report: Dropped { store: store.to_string(), key, why } }
}

/// Write every live store into `h`, returning what could not be written down,
/// in report order, and the parked entries whose prototype names the function
/// otherwise than its symbol does now.
pub(super) fn scan(arch: &Architecture, sp: &Spaces, enc: &Encoder, h: &mut HintState) -> (Vec<Drop>, Vec<Key>) {
    let mut drops = Vec::new();
    let mut renamed = Vec::new();
    for (&k, v) in &arch.kuna_protoorder_types {
        match sp.key(k).and_then(|a| Ok((a, proto_out(sp, enc, v)?))) {
            Ok((a, v)) => {
                h.protos.insert(a, v);
            }
            Err(why) => drops.push(drop(Live::Proto(k), "protoorder", sp.show(k), why)),
        }
    }
    for (&k, v) in &arch.kuna_callret_types {
        let out = sp
            .key(k)
            .and_then(|a| Ok((a, StatedRet { at: sp.loc(&v.addr, v.size)?, ty: enc.encode(&v.ct)?, made: v.made })));
        match out {
            Ok((a, v)) => {
                h.callret.insert(a, v);
            }
            Err(why) => drops.push(drop(Live::CallRet(k), "callret", sp.show(k), why)),
        }
    }
    for &r in &arch.kuna_callret_refused {
        match sp.key(r.0).and_then(|a| Ok((a, sp.key(r.1)?))) {
            Ok(pair) => {
                h.refused.insert(pair);
            }
            Err(why) => drops.push(drop(Live::Refused(r), "refused", format!("{} -> {}", sp.show(r.0), sp.show(r.1)), why)),
        }
    }
    for (&k, v) in &arch.kuna_narrowret {
        let out = sp.key(k).and_then(|a| {
            let ty = v.ct.as_ref().map(|t| enc.encode(t)).transpose()?;
            Ok((a, NarrowRet { at: sp.loc(&v.addr, v.size)?, ty }))
        });
        match out {
            Ok((a, v)) => {
                h.narrowret.insert(a, v);
            }
            Err(why) => drops.push(drop(Live::Narrow(k), "narrowret", sp.show(k), why)),
        }
    }
    match voidret_out(sp, &arch.kuna_voidret) {
        Ok(v) => h.voidret = v,
        Err(why) => drops.push(drop(Live::VoidRet, "voidret", "*".to_string(), why)),
    }
    let parts = arch.kuna_elemptr.seed_parts();
    h.elemptr = elemptr_out(&parts);
    for (&k, st) in &parts.stated {
        match sp.key(k).and_then(|a| Ok((a, ElemStated { params: sp.locs(&st.params)?, ret: st.ret }))) {
            Ok((a, v)) => {
                h.elemptr.stated.insert(a, v);
            }
            Err(why) => drops.push(drop(Live::ElemStated(k), "elemptr", sp.show(k), why)),
        }
    }
    for &k in &arch.kuna_parked_protos {
        match park_out(arch, sp, enc, k) {
            Ok((a, v, stale)) => {
                h.symbol_parks.insert(a, v);
                if stale {
                    renamed.push(k);
                }
            }
            Err(why) => drops.push(drop(Live::Park(k), "symbol_parks", sp.show(k), why)),
        }
    }
    for store in inert_nonempty(arch) {
        drops.push(drop(Live::Inert, store, "*".to_string(), "a store only a callee-first run records holds entries".to_string()));
    }
    drops.sort_by(|a, b| a.report.cmp(&b.report));
    (drops, renamed)
}

fn proto_out(sp: &Spaces, enc: &Encoder, r: &RecoveredTypes) -> Result<ProtoTypes, String> {
    let typed = |(a, s, ct): &(Address, int4, Rc<Datatype>)| Ok::<_, String>((sp.loc(a, *s)?, enc.encode(ct)?));
    Ok(ProtoTypes {
        inputs: r.inputs.iter().map(typed).collect::<Result<_, _>>()?,
        arity_sound: r.arity_sound,
        output: r.output.as_ref().map(typed).transpose()?,
        result: r.result.as_ref().map(|(a, s)| sp.loc(a, *s)).transpose()?,
        vararg_tail: r.vararg_tail.iter().map(|a| sp.addr(a)).collect::<Result<_, _>>()?,
        reads: sp.locs(&r.reads)?,
        passes: sp.locs(&r.passes)?,
        priors: r.priors.iter().map(typed).collect::<Result<_, _>>()?,
        made: r.made.clone(),
    })
}

fn param_out(sp: &Spaces, enc: &Encoder, p: &ParameterPieces) -> Result<ParamDef, String> {
    Ok(ParamDef {
        addr: if p.addr.is_invalid() { None } else { Some(sp.addr(&p.addr)?) },
        ty: p.type_.as_ref().map(|t| enc.encode(t)).transpose()?,
        flags: p.flags,
    })
}

/// The park at `k`, and whether its prototype's own name differs from the
/// symbol's.
fn park_out(arch: &Architecture, sp: &Spaces, enc: &Encoder, k: Key) -> Result<(Addr, SymbolPark, bool), String> {
    let a = sp.key(k)?;
    let addr = sp.address_of(k).ok_or_else(|| "no such address space".to_string())?;
    let p = arch
        .symboltab
        .function_proto_pieces_across_scopes(&addr)
        .ok_or_else(|| "the parked prototype never reached a function symbol".to_string())?;
    let stale = symbol_name(arch, &addr).is_some_and(|n| n != p.name);
    if p.kuna_library_names.is_some() {
        return Err("carries a built-in library's parameter names".to_string());
    }
    let park = SymbolPark {
        model: arch.function_prototype_model_at(&addr).map(|m| m.get_name().to_string()),
        outtype: p.outtype.as_ref().map(|t| enc.encode(t)).transpose()?,
        intypes: p.intypes.iter().map(|t| enc.encode(t)).collect::<Result<_, _>>()?,
        innames: p.innames.clone(),
        first_var_arg_slot: p.first_var_arg_slot,
        output_storage: p.output_storage.as_ref().map(|o| param_out(sp, enc, o)).transpose()?,
        input_storage: p
            .input_storage
            .iter()
            .map(|(i, o)| Ok::<_, String>((*i, param_out(sp, enc, o)?)))
            .collect::<Result<_, _>>()?,
        library_table: p.kuna_library_table,
    };
    Ok((a, park, stale))
}

/// The name of the function symbol at `addr`, now.
fn symbol_name<'a>(arch: &'a Architecture, addr: &Address) -> Option<&'a str> {
    let (sid, _) = arch.symboltab.find_function_across_scopes(addr)?;
    Some(arch.symboltab.symbol(sid).name.as_str())
}

/// Give every parked prototype in `keys` the name its function's symbol has
/// now, as an import names it.
pub(super) fn rename_parks(arch: &mut Architecture, keys: &[Key]) {
    for &k in keys {
        let Some(addr) = Spaces(arch.manage()).address_of(k) else { continue };
        let Some(name) = symbol_name(arch, &addr).map(str::to_string) else { continue };
        let Some(mut pieces) = arch.symboltab.function_proto_pieces_across_scopes(&addr).cloned() else { continue };
        pieces.name = name;
        arch.set_function_prototype_pieces_at(&addr, pieces);
    }
}

fn returns_out(r: crate::kuna_voidret::Returns) -> Returns {
    match r {
        crate::kuna_voidret::Returns::Void => Returns::Void,
        crate::kuna_voidret::Returns::Float => Returns::Float,
        crate::kuna_voidret::Returns::Other => Returns::Other,
    }
}

fn returns_in(r: Returns) -> crate::kuna_voidret::Returns {
    match r {
        Returns::Void => crate::kuna_voidret::Returns::Void,
        Returns::Float => crate::kuna_voidret::Returns::Float,
        Returns::Other => crate::kuna_voidret::Returns::Other,
    }
}

fn voidret_out(sp: &Spaces, l: &crate::kuna_voidret::Ledger) -> Result<VoidRet, String> {
    let sets = |m: &BTreeMap<Key, BTreeSet<Key>>| sp.map(m, |s| sp.set(s));
    let locs = |m: &BTreeMap<Key, Vec<(Address, int4)>>| sp.map(m, |v| sp.locs(v));
    let loc = |m: &BTreeMap<Key, (Address, int4)>| sp.map(m, |(a, s)| sp.loc(a, *s));
    Ok(VoidRet {
        read: locs(&l.read)?,
        readers: sets(&l.readers)?,
        forced: loc(&l.forced)?,
        returns: sp.map(&l.returns, |r| Ok(returns_out(*r)))?,
        storage: loc(&l.storage)?,
        held: l
            .held
            .iter()
            .map(|(&(r, c), h)| {
                let held = Held { pointer: h.pointer, float: h.float, arithmetic: h.arithmetic, signed: h.signed };
                Ok(((sp.key(r)?, sp.key(c)?), held))
            })
            .collect::<Result<_, String>>()?,
        ops: sp.map(&l.ops, |&n| Ok(n as u64))?,
        float_refused: sets(&l.float_refused)?,
        withdrawn: sp.set(&l.withdrawn)?,
        float_sources: sets(&l.float_sources)?,
        float_bits: sp.set(&l.float_bits)?,
        own_float: sp.set(&l.own_float)?,
        bits_withdrawn: sp.set(&l.bits_withdrawn)?,
        bits_callers: sets(&l.bits_callers)?,
        unset: sp.set(&l.unset)?,
        params: sp.map(&l.params, |v| Ok(v.clone()))?,
        displacing: sp.set(&l.displacing)?,
        used: locs(&l.used)?,
        handed: sets(&l.handed)?,
        words: sp.map(&l.words, |(a, s, b)| Ok((sp.loc(a, *s)?, *b)))?,
        wide: loc(&l.wide)?,
        wide_due: sp.set(&l.wide_due)?,
        unsettled: sp.set(&l.unsettled)?,
    })
}

fn voidret_in(sp: &Spaces, v: &VoidRet) -> KunaResult<crate::kuna_voidret::Ledger> {
    let sets = |m: &BTreeMap<Addr, BTreeSet<Addr>>| sp.map_in(m, |s| sp.set_in(s));
    let locs = |m: &BTreeMap<Addr, Vec<Loc>>| sp.map_in(m, |v| sp.locs_in(v));
    let loc = |m: &BTreeMap<Addr, Loc>| sp.map_in(m, |l| sp.loc_in(l));
    Ok(crate::kuna_voidret::Ledger {
        read: locs(&v.read)?,
        readers: sets(&v.readers)?,
        forced: loc(&v.forced)?,
        returns: sp.map_in(&v.returns, |r| Ok(returns_in(*r)))?,
        storage: loc(&v.storage)?,
        held: v
            .held
            .iter()
            .map(|((r, c), h)| {
                let held = crate::kuna_voidret::Held {
                    pointer: h.pointer,
                    float: h.float,
                    arithmetic: h.arithmetic,
                    signed: h.signed,
                };
                Ok(((sp.key_in(r)?, sp.key_in(c)?), held))
            })
            .collect::<KunaResult<_>>()?,
        ops: sp.map_in(&v.ops, |&n| Ok(n as usize))?,
        float_refused: sets(&v.float_refused)?,
        withdrawn: sp.set_in(&v.withdrawn)?,
        float_sources: sets(&v.float_sources)?,
        float_bits: sp.set_in(&v.float_bits)?,
        own_float: sp.set_in(&v.own_float)?,
        bits_withdrawn: sp.set_in(&v.bits_withdrawn)?,
        bits_callers: sets(&v.bits_callers)?,
        unset: sp.set_in(&v.unset)?,
        params: sp.map_in(&v.params, |p| Ok(p.clone()))?,
        displacing: sp.set_in(&v.displacing)?,
        used: locs(&v.used)?,
        handed: sets(&v.handed)?,
        words: sp.map_in(&v.words, |(l, b)| {
            let (a, s) = sp.loc_in(l)?;
            Ok((a, s, *b))
        })?,
        wide: loc(&v.wide)?,
        wide_due: sp.set_in(&v.wide_due)?,
        unsettled: sp.set_in(&v.unsettled)?,
    })
}

fn obj_out(o: Obj) -> ElemObj {
    match o {
        Obj::Held(a) => ElemObj::Held(a),
        Obj::Table(a) => ElemObj::Table(a),
    }
}

fn obj_in(o: ElemObj) -> Obj {
    match o {
        ElemObj::Held(a) => Obj::Held(a),
        ElemObj::Table(a) => Obj::Table(a),
    }
}

fn signs_out(s: &crate::kuna_elemptr::Signs) -> Vec<ElemSign> {
    s.iter().map(|(&o, (elem, signed))| ElemSign { obj: obj_out(o), elem: elem.clone(), signed: *signed }).collect()
}

fn signs_in(s: &[ElemSign]) -> crate::kuna_elemptr::Signs {
    s.iter().map(|x| (obj_in(x.obj), (x.elem.clone(), x.signed))).collect()
}

/// The ledger's parts other than `stated`, which [`scan`] writes entry by entry.
fn elemptr_out(p: &SeedParts) -> Elemptr {
    Elemptr {
        no_objects: p.no_objects,
        stated: BTreeMap::new(),
        blocked: p.blocked.iter().map(|(&f, b)| (f, b.iter().copied().map(obj_out).collect())).collect(),
        adopt: p.adopt.iter().map(|(&f, a)| (f, signs_out(a))).collect(),
        settled: signs_out(&p.settled),
        disputed: p.disputed.iter().copied().map(obj_out).collect(),
    }
}

fn elemptr_in(sp: &Spaces, e: &Elemptr) -> KunaResult<SeedParts> {
    Ok(SeedParts {
        no_objects: e.no_objects,
        stated: sp.map_in(&e.stated, |st| Ok(Stated { params: sp.locs_in(&st.params)?, ret: st.ret }))?,
        blocked: e.blocked.iter().map(|(&f, b)| (f, b.iter().copied().map(obj_in).collect())).collect(),
        adopt: e.adopt.iter().map(|(&f, a)| (f, signs_in(a))).collect(),
        settled: signs_in(&e.settled),
        disputed: e.disputed.iter().copied().map(obj_in).collect(),
    })
}

/// The ledgers only a callee-first run records that hold anything.
fn inert_nonempty(arch: &Architecture) -> Vec<&'static str> {
    let cb = &arch.kuna_callbacktype;
    let cv = &arch.kuna_calleevote;
    let ca = &arch.kuna_callerargs;
    let gt = &arch.kuna_gottailcall;
    let sf = &arch.kuna_structflow;
    [
        ("structflow", sf.summaries.is_empty() && sf.decided.is_empty()),
        ("callbacktype", cb.by_caller.is_empty() && cb.own.is_empty()),
        ("calleevote", cv.sites.is_empty() && cv.own.is_empty() && cv.stated.is_empty()),
        (
            "callerargs",
            ca.sites.is_empty()
                && ca.own.is_empty()
                && ca.expected.is_empty()
                && ca.stated.is_empty()
                && ca.recorded.is_empty()
                && ca.taken.is_empty(),
        ),
        (
            "gottailcall",
            gt.callable.is_empty()
                && gt.waiting.is_empty()
                && gt.taken.borrow().is_empty()
                && gt.followed.borrow().is_empty()
                && gt.refused.is_empty()
                && gt.planned.is_empty()
                && gt.seen.is_empty(),
        ),
    ]
    .into_iter()
    .filter(|(_, empty)| !empty)
    .map(|(store, _)| store)
    .collect()
}

/// The first carried store that is not as a load leaves it, if any.
pub(super) fn first_nonempty(arch: &Architecture) -> Option<&'static str> {
    let voidret_empty =
        voidret_out(&Spaces(arch.manage()), &arch.kuna_voidret).is_ok_and(|v| v == VoidRet::default());
    [
        ("protoorder", arch.kuna_protoorder_types.is_empty()),
        ("callret", arch.kuna_callret_types.is_empty()),
        ("refused", arch.kuna_callret_refused.is_empty()),
        ("narrowret", arch.kuna_narrowret.is_empty()),
        ("voidret", voidret_empty),
        ("elemptr", arch.kuna_elemptr.is_pristine()),
        ("symbol_parks", arch.kuna_parked_protos.is_empty()),
    ]
    .into_iter()
    .find(|(_, empty)| !empty)
    .map(|(store, _)| store)
}

/// A symbol-table park, rebuilt.
type Park = (Key, Address, PrototypePieces, Option<Rc<ProtoModel>>);

/// Every entry of a state, rebuilt in the importing program.
pub(super) struct Built {
    protos: Vec<(Key, Rc<RecoveredTypes>)>,
    callret: Vec<(Key, Rc<StatedReturn>)>,
    refused: Vec<Refusal>,
    narrow: Vec<(Key, Rc<NarrowReturn>)>,
    voidret: crate::kuna_voidret::Ledger,
    elemptr: SeedParts,
    parks: Vec<Park>,
}

/// Rebuild every entry of `h` against `arch`, which is not changed.
pub(super) fn build(
    arch: &Architecture,
    b: &Builder,
    sp: &Spaces,
    h: &HintState,
    at_load: Option<&AtLoad>,
) -> KunaResult<Built> {
    let ty = |d: &TypeDef| b.build_checked(d, at_load);
    let typed = |(l, d): &(Loc, TypeDef)| {
        let (a, s) = sp.loc_in(l)?;
        Ok::<_, KunaError>((a, s, ty(d)?))
    };
    let protos = h
        .protos
        .iter()
        .map(|(a, p)| {
            let r = RecoveredTypes {
                inputs: p.inputs.iter().map(typed).collect::<KunaResult<_>>()?,
                arity_sound: p.arity_sound,
                output: p.output.as_ref().map(typed).transpose()?,
                result: p.result.as_ref().map(|l| sp.loc_in(l)).transpose()?,
                vararg_tail: p.vararg_tail.iter().map(|a| sp.addr_in(a)).collect::<KunaResult<_>>()?,
                reads: sp.locs_in(&p.reads)?,
                passes: sp.locs_in(&p.passes)?,
                priors: p.priors.iter().map(typed).collect::<KunaResult<_>>()?,
                made: p.made.clone(),
            };
            Ok((sp.key_in(a)?, Rc::new(r)))
        })
        .collect::<KunaResult<_>>()?;
    let callret = h
        .callret
        .iter()
        .map(|(a, v)| {
            let (addr, size) = sp.loc_in(&v.at)?;
            Ok((sp.key_in(a)?, Rc::new(StatedReturn { addr, size, ct: ty(&v.ty)?, made: v.made })))
        })
        .collect::<KunaResult<_>>()?;
    let refused = h.refused.iter().map(|(c, e)| Ok((sp.key_in(c)?, sp.key_in(e)?))).collect::<KunaResult<_>>()?;
    let narrow = h
        .narrowret
        .iter()
        .map(|(a, v)| {
            let (addr, size) = sp.loc_in(&v.at)?;
            let ct = v.ty.as_ref().map(ty).transpose()?;
            Ok((sp.key_in(a)?, Rc::new(NarrowReturn { addr, size, ct })))
        })
        .collect::<KunaResult<_>>()?;
    let parks = h.symbol_parks.iter().map(|(a, p)| park_in(arch, sp, &ty, a, p)).collect::<KunaResult<_>>()?;
    Ok(Built {
        protos,
        callret,
        refused,
        narrow,
        voidret: voidret_in(sp, &h.voidret)?,
        elemptr: elemptr_in(sp, &h.elemptr)?,
        parks,
    })
}

fn param_in(
    sp: &Spaces,
    ty: &dyn Fn(&TypeDef) -> KunaResult<Rc<Datatype>>,
    p: &ParamDef,
) -> KunaResult<ParameterPieces> {
    Ok(ParameterPieces {
        addr: match &p.addr {
            Some(a) => sp.addr_in(a)?,
            None => Address::new_invalid(),
        },
        type_: p.ty.as_ref().map(ty).transpose()?,
        flags: p.flags,
    })
}

fn park_in(
    arch: &Architecture,
    sp: &Spaces,
    ty: &dyn Fn(&TypeDef) -> KunaResult<Rc<Datatype>>,
    a: &Addr,
    p: &SymbolPark,
) -> KunaResult<Park> {
    let addr = sp.addr_in(a)?;
    let at = || format!("{}:{:#x}", a.space, a.offset);
    let Some(name) = symbol_name(arch, &addr).map(str::to_string) else {
        return Err(KunaError::lowlevel(format!("hint state: no function symbol at {} for its parked prototype", at())));
    };
    if arch.symboltab.function_proto_pieces_across_scopes(&addr).is_some() {
        return Err(KunaError::lowlevel(format!("hint state: {} already holds a declared prototype", at())));
    }
    let model = p
        .model
        .as_ref()
        .map(|m| {
            arch.get_model(m)
                .cloned()
                .ok_or_else(|| KunaError::lowlevel(format!("hint state: no prototype model {m:?} for {}", at())))
        })
        .transpose()?;
    let pieces = PrototypePieces {
        name,
        outtype: p.outtype.as_ref().map(ty).transpose()?,
        intypes: p.intypes.iter().map(ty).collect::<KunaResult<_>>()?,
        innames: p.innames.clone(),
        first_var_arg_slot: p.first_var_arg_slot,
        output_storage: p.output_storage.as_ref().map(|o| param_in(sp, ty, o)).transpose()?,
        input_storage: p
            .input_storage
            .iter()
            .map(|(i, o)| Ok((*i, param_in(sp, ty, o)?)))
            .collect::<KunaResult<_>>()?,
        kuna_library_names: None,
        kuna_library_table: p.library_table,
        // Evidence a declaration carries; a park is recovery's.
        void_prototype_source: None,
    };
    Ok((sp.key_in(a)?, addr, pieces, model))
}

/// Put every rebuilt entry into the program's stores, parking each prototype
/// through the calls `park_recovered` makes.
pub(super) fn install(arch: &mut Architecture, built: Built) {
    arch.kuna_protoorder_types.extend(built.protos);
    arch.kuna_callret_types.extend(built.callret);
    arch.kuna_callret_refused.extend(built.refused);
    arch.kuna_narrowret.extend(built.narrow);
    arch.kuna_voidret = built.voidret;
    arch.kuna_elemptr = crate::kuna_elemptr::Ledger::from_seed_parts(built.elemptr);
    for (key, addr, pieces, model) in built.parks {
        if let Some(model) = model {
            arch.set_function_prototype_model_at(&addr, model);
        }
        arch.set_function_prototype_pieces_at(&addr, pieces);
        arch.kuna_parked_protos.insert(key);
    }
}

/// Remove every entry of `lives` from the live stores, and leave the
/// `elemptr` ledger holding only what its seed reads.
pub(super) fn apply_drops(arch: &mut Architecture, lives: &[Live]) {
    let mut stated_gone: BTreeSet<Key> = BTreeSet::new();
    for live in lives {
        match live {
            Live::Proto(k) => {
                arch.kuna_protoorder_types.remove(k);
            }
            Live::CallRet(k) => {
                arch.kuna_callret_types.remove(k);
            }
            Live::Refused(r) => {
                arch.kuna_callret_refused.remove(r);
            }
            Live::Narrow(k) => {
                arch.kuna_narrowret.remove(k);
            }
            Live::VoidRet => arch.kuna_voidret = Default::default(),
            Live::ElemStated(k) => {
                stated_gone.insert(*k);
            }
            Live::Park(k) => {
                if let Some(addr) = Spaces(arch.manage()).address_of(*k) {
                    arch.forget_function_prototype_at(&addr);
                }
                arch.kuna_parked_protos.remove(k);
            }
            Live::Inert => {}
        }
    }
    let mut parts = arch.kuna_elemptr.seed_parts();
    parts.stated.retain(|k, _| !stated_gone.contains(k));
    arch.kuna_elemptr = crate::kuna_elemptr::Ledger::from_seed_parts(parts);
}
