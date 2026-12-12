//! (kuna `hintstate`) Types as data: how a type a park value or a minted
//! structure's member holds is written down in one process and rebuilt in
//! another's factory.
//!
//! [`TypeDef`] extends `structsynth`'s `TypeRecipe` precedent
//! (`kuna_structsynth::shard`) with the cases a park value needs: a minted
//! `struct_N` by name (its completed body or the incomplete shell its own
//! members point at), a pointer into a named address space, a relative
//! pointer, a qualified (`const`/`volatile`) layer and the anonymous code type.
//! A type with no definition -- a partial type, a function type carrying a
//! prototype, a space-base, an unnamed aggregate, a named type the load did not
//! create -- is UNPORTABLE: [`Encoder::encode`] says why, and the entry holding
//! it is dropped and reported, never silently kept or rewritten.
//!
//! "Rebuilt identically" is checked, not assumed. In the exporting process
//! [`Encoder`] with a [`Builder`] attached rebuilds every type it encodes in
//! the live factory and compares the result with the original field by field
//! ([`same`]); a type whose rebuild differs is unportable. In the importing
//! process every rebuilt type is encoded again and must give back its
//! definition.
//!
//! Minted structures are installed shell first: every `struct_N` of the state
//! gets its incomplete shell, in name order, and only then is each completed
//! -- after the structures its members point at, so a member may point at an
//! earlier structure's completed body or at any structure's shell (the self
//! pointer `ledger::mint` builds).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use kuna_base::error::{KunaError, KunaResult};
use kuna_base::space::AddrSpaceManager;
use serde::{Deserialize, Serialize};

use crate::dtype::{type_metatype, Datatype, DatatypeKind, TypeFactory, TypeField};
use crate::kuna_structsynth::ledger;
use crate::kuna_structsynth::shard::AtLoad;

/// How deep a definition follows pointers, arrays and qualifiers.
const MAX_DEPTH: u32 = 16;

/// A type, as another process rebuilds it.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum TypeDef {
    /// A type the factory holds by name, checked by id, metatype and size.
    Named { name: String, id: u64, meta: i32, size: i32 },
    /// A minted `struct_N` of the state: its completed body, or (`shell`) the
    /// incomplete shell a self-pointing member points at.
    Minted { name: String, shell: bool },
    /// `to *`, of `size` bytes addressing `wordsize` units; `space` names the
    /// address space a space-qualified pointer points into.
    Pointer { size: i32, wordsize: u32, space: Option<String>, to: Box<TypeDef> },
    /// `elem[count]`.
    Array { count: i32, elem: Box<TypeDef> },
    /// `Datatype::new(size, TYPE_UNKNOWN)`, the unnamed placeholder.
    Placeholder { size: i32 },
    /// The anonymous code type (`TypeFactory::get_type_code`).
    Code,
    /// The ephemeral relative pointer `getTypePointerRel(parent *, to, offset)`.
    PointerRel { size: i32, wordsize: u32, parent: Box<TypeDef>, to: Box<TypeDef>, offset: i32 },
    /// `base` under the C qualifiers `qualifiers` (`kuna_typequal`).
    Qualified { qualifiers: u8, base: Box<TypeDef> },
}

impl TypeDef {
    /// Does the definition reach a minted structure named one of `names`?
    pub fn mentions(&self, names: &[String]) -> bool {
        match self {
            TypeDef::Minted { name, .. } => names.iter().any(|n| n == name),
            TypeDef::Pointer { to, .. } => to.mentions(names),
            TypeDef::Array { elem, .. } => elem.mentions(names),
            TypeDef::PointerRel { parent, to, .. } => parent.mentions(names) || to.mentions(names),
            TypeDef::Qualified { base, .. } => base.mentions(names),
            TypeDef::Named { .. } | TypeDef::Placeholder { .. } | TypeDef::Code => false,
        }
    }

    /// Every minted structure the definition names, body or shell.
    pub fn minted_names(&self, out: &mut BTreeSet<String>) {
        match self {
            TypeDef::Minted { name, .. } => {
                out.insert(name.clone());
            }
            TypeDef::Pointer { to, .. } => to.minted_names(out),
            TypeDef::Array { elem, .. } => elem.minted_names(out),
            TypeDef::PointerRel { parent, to, .. } => {
                parent.minted_names(out);
                to.minted_names(out);
            }
            TypeDef::Qualified { base, .. } => base.minted_names(out),
            TypeDef::Named { .. } | TypeDef::Placeholder { .. } | TypeDef::Code => {}
        }
    }

    /// The minted structures whose COMPLETED body the definition reaches.
    fn completed_structs(&self, out: &mut BTreeSet<String>) {
        match self {
            TypeDef::Minted { name, shell: false } => {
                out.insert(name.clone());
            }
            TypeDef::Pointer { to, .. } => to.completed_structs(out),
            TypeDef::Array { elem, .. } => elem.completed_structs(out),
            TypeDef::PointerRel { parent, to, .. } => {
                parent.completed_structs(out);
                to.completed_structs(out);
            }
            TypeDef::Qualified { base, .. } => base.completed_structs(out),
            _ => {}
        }
    }
}

/// One member of a minted structure.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct FieldDef {
    pub ident: i32,
    pub offset: i32,
    pub name: String,
    pub ty: TypeDef,
}

/// A completed minted structure's body, with the scalars the rebuilt one must
/// show.
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct StructBody {
    pub size: i32,
    pub alignment: i32,
    pub align_size: i32,
    pub flags: u32,
    pub fields: Vec<FieldDef>,
}

/// One minted `struct_N`. `body` is `None` for a shell no member list ever
/// completed (a mint whose completion failed still holds its name).
#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct StructDef {
    pub name: String,
    pub body: Option<StructBody>,
}

/// The number `N` of `struct_N`, for name order.
pub(super) fn slot_number(name: &str) -> u64 {
    name.strip_prefix("struct_").and_then(|n| n.parse().ok()).unwrap_or(u64::MAX)
}

/// One minted name: its incomplete shell and its completed body, as the
/// factory holds them.
#[derive(Clone, Default, Debug)]
pub(super) struct Slot {
    pub shell: Option<Rc<Datatype>>,
    pub done: Option<Rc<Datatype>>,
}

/// The minted structures a definition may name.
#[derive(Clone, Default, Debug)]
pub(super) struct Minted {
    pub slots: BTreeMap<String, Slot>,
}

impl Minted {
    /// Every minted structure `types` holds that the load did not: completed
    /// bodies and the shells something still reaches.
    pub fn of_factory(types: &crate::dtype::TypeFactoryImpl, at_load: Option<&AtLoad>) -> Minted {
        let mut slots: BTreeMap<String, Slot> = BTreeMap::new();
        for ct in types.dependent_order() {
            if !is_minted_struct(&ct, at_load) {
                continue;
            }
            let slot = slots.entry(ct.get_name().to_string()).or_default();
            let place = if ct.is_incomplete() { &mut slot.shell } else { &mut slot.done };
            place.get_or_insert(ct);
        }
        Minted { slots }
    }

    /// Only the names in `keep`.
    pub fn restricted(&self, keep: &BTreeSet<String>) -> Minted {
        Minted { slots: self.slots.iter().filter(|(n, _)| keep.contains(*n)).map(|(n, s)| (n.clone(), s.clone())).collect() }
    }
}

/// Is `ct` a structure `structsynth` minted, and not one the load held under
/// a `struct_N` name?
fn is_minted_struct(ct: &Datatype, at_load: Option<&AtLoad>) -> bool {
    matches!(ct.kind, DatatypeKind::Struct { .. })
        && ledger::is_minted(ct)
        && !at_load.is_some_and(|l| l.held().iter().any(|n| n == ct.get_name()))
}

/// Writes types down; with a [`Builder`] attached, only those whose rebuild in
/// the same factory is the same type ([`same`]).
pub(super) struct Encoder<'a> {
    pub at_load: Option<&'a AtLoad>,
    pub minted: &'a Minted,
    pub check: Option<&'a Builder<'a>>,
    memo: RefCell<BTreeMap<*const Datatype, Result<TypeDef, String>>>,
}

impl<'a> Encoder<'a> {
    pub fn new(at_load: Option<&'a AtLoad>, minted: &'a Minted, check: Option<&'a Builder<'a>>) -> Self {
        Encoder { at_load, minted, check, memo: RefCell::new(BTreeMap::new()) }
    }

    /// The definition of `ct`, or why it has none.
    pub fn encode(&self, ct: &Rc<Datatype>) -> Result<TypeDef, String> {
        // The memo is keyed by address: every type it holds is kept alive by
        // the stores being encoded for as long as the encoder lives.
        if let Some(known) = self.memo.borrow().get(&Rc::as_ptr(ct)) {
            return known.clone();
        }
        let res = self.encode_depth(ct, 0).and_then(|def| match self.check {
            Some(b) => {
                let built = b.build(&def).map_err(|e| format!("{}: {}", describe(ct), e))?;
                if same(ct, &built, 0) {
                    Ok(def)
                } else {
                    Err(format!("{}: a rebuild is not the same type", describe(ct)))
                }
            }
            None => Ok(def),
        });
        self.memo.borrow_mut().insert(Rc::as_ptr(ct), res.clone());
        res
    }

    fn encode_depth(&self, ct: &Rc<Datatype>, depth: u32) -> Result<TypeDef, String> {
        if depth > MAX_DEPTH {
            return Err(format!("{}: nested deeper than {MAX_DEPTH}", describe(ct)));
        }
        let sub = |t: &Rc<Datatype>| self.encode_depth(t, depth + 1).map(Box::new);
        if let Some(base) = ct.qualified_base() {
            return Ok(TypeDef::Qualified { qualifiers: ct.c_qualifiers(), base: sub(base)? });
        }
        if !ct.get_name().is_empty() {
            if is_minted_struct(ct, self.at_load) {
                let slot = self
                    .minted
                    .slots
                    .get(ct.get_name())
                    .ok_or_else(|| format!("{}: names a structure the state does not carry", ct.get_name()))?;
                let shell = ct.is_incomplete();
                let held = if shell { &slot.shell } else { &slot.done };
                if !held.as_ref().is_some_and(|h| Rc::ptr_eq(h, ct)) {
                    return Err(format!("{}: not the structure the factory holds under that name", ct.get_name()));
                }
                return Ok(TypeDef::Minted { name: ct.get_name().to_string(), shell });
            }
            if self.at_load.is_some_and(|l| !l.holds(ct.get_id())) {
                return Err(format!("{}: a named type the load did not create", ct.get_name()));
            }
            return Ok(TypeDef::Named {
                name: ct.get_name().to_string(),
                id: ct.get_id(),
                meta: ct.get_metatype().as_i32(),
                size: ct.get_size(),
            });
        }
        match &ct.kind {
            DatatypeKind::Pointer { ptrto, spaceid, truncate, wordsize } => {
                if truncate.is_some() && spaceid.is_none() {
                    return Err("a truncated pointer".to_string());
                }
                Ok(TypeDef::Pointer {
                    size: ct.get_size(),
                    wordsize: *wordsize,
                    space: spaceid.as_ref().map(|s| s.get_name().to_string()),
                    to: sub(ptrto)?,
                })
            }
            DatatypeKind::Array { arrayof, arraysize } => Ok(TypeDef::Array { count: *arraysize, elem: sub(arrayof)? }),
            DatatypeKind::PointerRel { ptrto, wordsize, stripped: Some(_), parent, offset } => Ok(TypeDef::PointerRel {
                size: ct.get_size(),
                wordsize: *wordsize,
                parent: sub(parent)?,
                to: sub(ptrto)?,
                offset: *offset,
            }),
            DatatypeKind::Code { proto: None } => Ok(TypeDef::Code),
            _ if ct.is_unknown_placeholder() => Ok(TypeDef::Placeholder { size: ct.get_size() }),
            _ => Err(describe(ct)),
        }
    }

    /// The body of a completed minted structure, or why one of its members
    /// cannot be written down.
    pub fn body(&self, ct: &Rc<Datatype>) -> Result<StructBody, String> {
        let DatatypeKind::Struct { field, bitfield } = &ct.kind else {
            return Err(format!("{}: not a structure", ct.get_name()));
        };
        if !bitfield.is_empty() {
            return Err(format!("{}: holds bit fields", ct.get_name()));
        }
        let fields = field
            .iter()
            .map(|f| {
                let ty = self.encode(&f.field_type).map_err(|e| format!("{}.{}: {e}", ct.get_name(), f.name))?;
                Ok(FieldDef { ident: f.ident, offset: f.offset, name: f.name.clone(), ty })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(StructBody { size: ct.get_size(), alignment: ct.alignment, align_size: ct.align_size, flags: ct.flags, fields })
    }
}

/// A short name for a type in a report.
fn describe(ct: &Datatype) -> String {
    let what = match &ct.kind {
        DatatypeKind::Base | DatatypeKind::Void | DatatypeKind::Unknown => "a base type",
        DatatypeKind::Pointer { .. } => "a pointer",
        DatatypeKind::Array { .. } => "an array",
        DatatypeKind::Struct { .. } => "an unnamed structure",
        DatatypeKind::Union { .. } => "an unnamed union",
        DatatypeKind::Enum { .. } => "an unnamed enumeration",
        DatatypeKind::Code { proto: Some(_) } => "a function type with a prototype",
        DatatypeKind::Code { proto: None } => "a code type",
        DatatypeKind::Spacebase { .. } => "a space-base type",
        DatatypeKind::PartialStruct { .. } => "a partial structure",
        DatatypeKind::PartialUnion { .. } => "a partial union",
        DatatypeKind::PartialEnum { .. } => "a partial enumeration",
        DatatypeKind::PointerRel { .. } => "a named-form relative pointer without a name",
    };
    if ct.get_name().is_empty() {
        format!("{what} of {} bytes", ct.get_size())
    } else {
        format!("{} ({what})", ct.get_name())
    }
}

/// Rebuilds definitions in a factory.
pub(super) struct Builder<'a> {
    pub types: &'a dyn TypeFactory,
    pub manage: &'a AddrSpaceManager,
    pub minted: &'a Minted,
}

impl Builder<'_> {
    /// The type `def` defines, in this factory.
    pub fn build(&self, def: &TypeDef) -> Result<Rc<Datatype>, String> {
        let e = |err: KunaError| err.explain().to_string();
        Ok(match def {
            TypeDef::Named { name, id, meta, size } => {
                let ct = self.types.find_by_name(name).map_err(e)?.ok_or_else(|| format!("{name}: no such type"))?;
                if ct.get_id() != *id || ct.get_metatype().as_i32() != *meta || ct.get_size() != *size {
                    return Err(format!("{name}: held with another id, metatype or size"));
                }
                ct
            }
            TypeDef::Minted { name, shell } => {
                let slot = self.minted.slots.get(name).ok_or_else(|| format!("{name}: not installed"))?;
                let held = if *shell { &slot.shell } else { &slot.done };
                Rc::clone(held.as_ref().ok_or_else(|| format!("{name}: not completed"))?)
            }
            TypeDef::Pointer { size, wordsize, space: None, to } => {
                self.types.get_type_pointer(*size, self.build(to)?, *wordsize).map_err(e)?
            }
            TypeDef::Pointer { space: Some(space), to, .. } => {
                let spc = self
                    .manage
                    .get_space_by_name(space)
                    .ok_or_else(|| format!("unknown address space {space:?}"))?;
                self.types.get_type_pointer_with_space(self.build(to)?, Rc::clone(spc), "").map_err(e)?
            }
            TypeDef::Array { count, elem } => self.types.get_type_array(*count, self.build(elem)?).map_err(e)?,
            TypeDef::Placeholder { size } => Rc::new(Datatype::new(*size, type_metatype::TYPE_UNKNOWN)),
            TypeDef::Code => self.types.get_type_code().map_err(e)?,
            TypeDef::PointerRel { size, wordsize, parent, to, offset } => {
                let parent_ptr = self.types.get_type_pointer(*size, self.build(parent)?, *wordsize).map_err(e)?;
                self.types.get_type_pointer_rel(parent_ptr, self.build(to)?, *offset).map_err(e)?
            }
            TypeDef::Qualified { qualifiers, base } => {
                self.types.get_qualified_type(self.build(base)?, *qualifiers).map_err(e)?
            }
        })
    }

    /// [`Self::build`], and the rebuilt type must write down as `def` again.
    pub fn build_checked(&self, def: &TypeDef, at_load: Option<&AtLoad>) -> KunaResult<Rc<Datatype>> {
        let ct = self.build(def).map_err(KunaError::lowlevel)?;
        let again = Encoder::new(at_load, self.minted, None).encode(&ct);
        if again.as_ref() != Ok(def) {
            return Err(KunaError::lowlevel(format!("hint state: {def:?} rebuilds as {again:?}")));
        }
        Ok(ct)
    }
}

/// Are `a` and `b` the same type: one object, or equal in every field and
/// through every type they are built on?
pub(super) fn same(a: &Rc<Datatype>, b: &Rc<Datatype>, depth: u32) -> bool {
    if Rc::ptr_eq(a, b) {
        return true;
    }
    if depth > MAX_DEPTH
        || a.id != b.id
        || a.size != b.size
        || a.flags != b.flags
        || a.name != b.name
        || a.display_name != b.display_name
        || a.metatype != b.metatype
        || a.submeta != b.submeta
        || a.alignment != b.alignment
        || a.align_size != b.align_size
        || a.c_qualifiers() != b.c_qualifiers()
    {
        return false;
    }
    let opt = |x: Option<&Rc<Datatype>>, y: Option<&Rc<Datatype>>| match (x, y) {
        (None, None) => true,
        (Some(x), Some(y)) => same(x, y, depth + 1),
        _ => false,
    };
    if !opt(a.qualified_base(), b.qualified_base()) || !opt(a.get_typedef(), b.get_typedef()) {
        return false;
    }
    match (&a.kind, &b.kind) {
        (DatatypeKind::Base, DatatypeKind::Base)
        | (DatatypeKind::Void, DatatypeKind::Void)
        | (DatatypeKind::Unknown, DatatypeKind::Unknown)
        | (DatatypeKind::Code { proto: None }, DatatypeKind::Code { proto: None }) => true,
        (
            DatatypeKind::Pointer { ptrto: p1, spaceid: s1, truncate: t1, wordsize: w1 },
            DatatypeKind::Pointer { ptrto: p2, spaceid: s2, truncate: t2, wordsize: w2 },
        ) => {
            w1 == w2
                && s1.as_ref().map(|s| s.get_name()) == s2.as_ref().map(|s| s.get_name())
                && opt(t1.as_ref(), t2.as_ref())
                && same(p1, p2, depth + 1)
        }
        (DatatypeKind::Array { arrayof: e1, arraysize: n1 }, DatatypeKind::Array { arrayof: e2, arraysize: n2 }) => {
            n1 == n2 && same(e1, e2, depth + 1)
        }
        (
            DatatypeKind::PointerRel { ptrto: p1, wordsize: w1, stripped: s1, parent: r1, offset: o1 },
            DatatypeKind::PointerRel { ptrto: p2, wordsize: w2, stripped: s2, parent: r2, offset: o2 },
        ) => {
            w1 == w2
                && o1 == o2
                && opt(s1.as_ref(), s2.as_ref())
                && same(p1, p2, depth + 1)
                && same(r1, r2, depth + 1)
        }
        _ => false,
    }
}

/// Decide which minted structures can be written down: each whose every
/// member has a definition (checked by `check` when given) and names only
/// structures that can be written down themselves. Returns the definitions in
/// name order, the structures kept, and `(name, why)` for each one left out.
pub(super) fn plan_structs(
    all: &Minted,
    at_load: Option<&AtLoad>,
    check: Option<&Builder>,
) -> (Vec<StructDef>, Minted, Vec<(String, String)>) {
    let mut keep: BTreeSet<String> = all.slots.keys().cloned().collect();
    let mut out: Vec<(String, String)> = Vec::new();
    loop {
        let minted = all.restricted(&keep);
        let enc = Encoder::new(at_load, &minted, check);
        let mut defs = Vec::new();
        let mut lost = Vec::new();
        for (name, slot) in &minted.slots {
            match &slot.done {
                None => defs.push(StructDef { name: name.clone(), body: None }),
                Some(done) => match enc.body(done) {
                    Ok(body) => defs.push(StructDef { name: name.clone(), body: Some(body) }),
                    Err(why) => lost.push((name.clone(), why)),
                },
            }
        }
        if lost.is_empty() {
            defs.sort_by_key(|d| slot_number(&d.name));
            return (defs, minted, out);
        }
        for (name, why) in lost {
            keep.remove(&name);
            out.push((name, why));
        }
    }
}

/// Install `defs` into `types`: every shell first, in name order, then each
/// body after the bodies its members point at, checking that each rebuilt
/// structure writes down as its definition. Refuses a name the factory already
/// holds.
pub(super) fn install_structs(
    types: &dyn TypeFactory,
    manage: &AddrSpaceManager,
    defs: &[StructDef],
    at_load: Option<&AtLoad>,
) -> KunaResult<Minted> {
    let mut order: Vec<&StructDef> = defs.iter().collect();
    order.sort_by_key(|d| slot_number(&d.name));
    let mut minted = Minted::default();
    for d in &order {
        if !d.name.starts_with("struct_") || slot_number(&d.name) == u64::MAX {
            return Err(KunaError::lowlevel(format!("hint state: {:?} is not a struct_N name", d.name)));
        }
        if types.find_by_name(&d.name)?.is_some() {
            return Err(KunaError::lowlevel(format!(
                "hint state: {} is already held by the loaded program (a declared type of that name?)",
                d.name
            )));
        }
        let shell = types.get_type_struct(&d.name)?;
        minted.slots.insert(d.name.clone(), Slot { shell: Some(shell), done: None });
    }
    let by_name: BTreeMap<&str, &StructDef> = order.iter().map(|d| (d.name.as_str(), *d)).collect();
    let mut visiting: BTreeSet<String> = BTreeSet::new();
    for d in &order {
        complete(types, manage, &by_name, d, at_load, &mut minted, &mut visiting)?;
    }
    Ok(minted)
}

fn complete(
    types: &dyn TypeFactory,
    manage: &AddrSpaceManager,
    by_name: &BTreeMap<&str, &StructDef>,
    def: &StructDef,
    at_load: Option<&AtLoad>,
    minted: &mut Minted,
    visiting: &mut BTreeSet<String>,
) -> KunaResult<()> {
    let Some(body) = &def.body else { return Ok(()) };
    if minted.slots.get(&def.name).is_some_and(|s| s.done.is_some()) {
        return Ok(());
    }
    if !visiting.insert(def.name.clone()) {
        return Err(KunaError::lowlevel(format!("hint state: {} is part of a cycle of completed members", def.name)));
    }
    let mut needs = BTreeSet::new();
    for f in &body.fields {
        f.ty.completed_structs(&mut needs);
    }
    for n in needs {
        let dep = by_name
            .get(n.as_str())
            .ok_or_else(|| KunaError::lowlevel(format!("hint state: {} names {n}, which it does not carry", def.name)))?;
        complete(types, manage, by_name, dep, at_load, minted, visiting)?;
    }
    let fields = {
        let b = Builder { types, manage, minted };
        body.fields
            .iter()
            .map(|f| Ok(TypeField::new(f.ident, f.offset, f.name.clone(), b.build_checked(&f.ty, at_load)?)))
            .collect::<KunaResult<Vec<TypeField>>>()?
    };
    let shell = minted.slots[&def.name].shell.clone().expect("every shell is installed first");
    let done = types.set_fields_struct_raw(&shell, fields, Vec::new(), body.size, 1, 0)?;
    minted.slots.get_mut(&def.name).expect("installed").done = Some(Rc::clone(&done));
    let again = Encoder::new(at_load, minted, None).body(&done);
    if again.as_ref() != Ok(body) || !ledger::is_minted(&done) {
        return Err(KunaError::lowlevel(format!("hint state: {} rebuilds as {again:?}", def.name)));
    }
    visiting.remove(&def.name);
    Ok(())
}
