//! (kuna `hintstate`) The canonical encoding of a hint state, per entity.
//!
//! [`Canon`] is a `serde` serializer that writes every value as a one-byte tag
//! followed by its content: integers widened to 8 little-endian bytes,
//! strings and byte strings length-prefixed, sequences, maps, tuples and
//! structures with their element count, structure fields with their names,
//! enum variants with their index. A state holds ordered containers only, so
//! the bytes depend on nothing but its contents.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::ser::{self, Serialize};

use super::types::{StructDef, TypeDef};
use super::{Addr, HintState, ProtoTypes, SymbolPark};

/// One canonical byte string per function entry, and one for each coarse key.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Canonical {
    /// Per entry offset: every entry of every store keyed by that function
    /// (an entry keyed by a caller and a callee belongs to both).
    pub entities: BTreeMap<u64, Vec<u8>>,
    /// The minted `struct_N` set.
    pub structs: Vec<u8>,
    /// The `elemptr` aggregates every function reads: `no_objects`,
    /// `settled`, `disputed`.
    pub elemptr: Vec<u8>,
}

/// [`Canonical`], hashed.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Fingerprints {
    pub entities: BTreeMap<u64, [u8; 32]>,
    pub structs: [u8; 32],
    pub elemptr: [u8; 32],
}

/// The canonical bytes of `v`.
pub(super) fn bytes<T: Serialize + ?Sized>(v: &T) -> Vec<u8> {
    let mut c = Canon { out: Vec::new() };
    v.serialize(&mut c).expect("every hint-state value has a canonical encoding");
    c.out
}


/// Per-entity byte strings under construction, and the minted structures
/// each entity's entries name.
#[derive(Default)]
struct Entities {
    map: BTreeMap<u64, Vec<u8>>,
    names: BTreeMap<u64, BTreeSet<String>>,
}

impl Entities {
    /// Append `(tag, key, item)` to the string of every entity in `of`, and
    /// note the minted structures `types` (the types `item` holds) name.
    fn put<K: Serialize + ?Sized, T: Serialize + ?Sized>(
        &mut self,
        of: &[u64],
        tag: &str,
        key: &K,
        item: &T,
        types: &[&TypeDef],
    ) {
        let rec = bytes(&(tag, key, item));
        let mut named = BTreeSet::new();
        for t in types {
            t.minted_names(&mut named);
        }
        let mut seen: Vec<u64> = Vec::with_capacity(of.len());
        for &e in of {
            if !seen.contains(&e) {
                seen.push(e);
                self.map.entry(e).or_default().extend_from_slice(&rec);
                if !named.is_empty() {
                    self.names.entry(e).or_default().extend(named.iter().cloned());
                }
            }
        }
    }
}

/// The types a recovered prototype holds.
fn proto_types(p: &ProtoTypes) -> Vec<&TypeDef> {
    p.inputs.iter().chain(&p.output).chain(&p.priors).map(|(_, t)| t).collect()
}

/// The types a symbol-table park holds.
fn park_types(p: &SymbolPark) -> Vec<&TypeDef> {
    p.outtype
        .iter()
        .chain(p.intypes.iter())
        .chain(p.output_storage.as_ref().and_then(|o| o.ty.as_ref()))
        .chain(p.input_storage.iter().filter_map(|(_, o)| o.ty.as_ref()))
        .collect()
}

/// `roots` and every minted structure the bodies of those reach, through
/// any depth of member; a structure already collected is not followed again,
/// which cuts the cycles self and mutual pointers make.
fn struct_closure<'h>(h: &'h HintState, roots: &BTreeSet<String>) -> Vec<&'h StructDef> {
    let by_name: BTreeMap<&str, &StructDef> = h.structs.iter().map(|d| (d.name.as_str(), d)).collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut work: Vec<String> = roots.iter().cloned().collect();
    while let Some(name) = work.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(body) = by_name.get(name.as_str()).and_then(|d| d.body.as_ref()) else { continue };
        let mut next = BTreeSet::new();
        for f in &body.fields {
            f.ty.minted_names(&mut next);
        }
        work.extend(next.into_iter().filter(|n| !seen.contains(n)));
    }
    let mut defs: Vec<&StructDef> = seen.iter().filter_map(|n| by_name.get(n.as_str()).copied()).collect();
    defs.sort_by_key(|d| super::types::slot_number(&d.name));
    defs
}

/// The canonical encoding of `h`: per entity and per coarse key. The list of
/// drops is not part of it.
///
/// An entity's string ends with the definition of every minted structure its
/// entries name, directly or through the members of another, so a structure
/// that changes its layout under an unchanged name moves the fingerprint of
/// every entity whose hints name it.
pub fn canonical(h: &HintState) -> Canonical {
    let mut e = Entities::default();
    for (k, v) in &h.protos {
        e.put(&[k.offset], "protoorder", k, v, &proto_types(v));
    }
    for (k, v) in &h.callret {
        e.put(&[k.offset], "callret", k, v, &[&v.ty]);
    }
    for pair in &h.refused {
        e.put(&[pair.0.offset, pair.1.offset], "refused", pair, &(), &[]);
    }
    for (k, v) in &h.narrowret {
        e.put(&[k.offset], "narrowret", k, v, &v.ty.iter().collect::<Vec<_>>());
    }
    let vr = &h.voidret;
    macro_rules! maps {
        ($($field:ident),*) => {$(
            for (k, v) in &vr.$field {
                e.put(&[k.offset], concat!("voidret.", stringify!($field)), k, v, &[]);
            }
        )*};
    }
    macro_rules! sets {
        ($($field:ident),*) => {$(
            for k in &vr.$field {
                e.put(&[k.offset], concat!("voidret.", stringify!($field)), k, &(), &[]);
            }
        )*};
    }
    maps!(read, readers, forced, returns, storage, ops, float_refused, float_sources, bits_callers, params, used, handed, words, wide);
    sets!(withdrawn, float_bits, own_float, bits_withdrawn, unset, displacing, wide_due, unsettled);
    for (pair, v) in &vr.held {
        e.put(&[pair.0.offset, pair.1.offset], "voidret.held", pair, v, &[]);
    }
    for (k, v) in &h.elemptr.stated {
        e.put(&[k.offset], "elemptr.stated", k, v, &[]);
    }
    for (f, v) in &h.elemptr.blocked {
        e.put(&[*f], "elemptr.blocked", f, v, &[]);
    }
    for (f, v) in &h.elemptr.adopt {
        e.put(&[*f], "elemptr.adopt", f, v, &[]);
    }
    for (k, v) in &h.symbol_parks {
        e.put(&[k.offset], "symbol_parks", k, v, &park_types(v));
    }
    let Entities { mut map, names } = e;
    for (entity, roots) in &names {
        let out = map.entry(*entity).or_default();
        for def in struct_closure(h, roots) {
            out.extend_from_slice(&bytes(&("struct", def)));
        }
    }
    Canonical {
        entities: map,
        structs: bytes(&h.structs),
        elemptr: bytes(&(h.elemptr.no_objects, &h.elemptr.settled, &h.elemptr.disputed)),
    }
}

/// [`canonical`], each string hashed by `hash` (the wrapper passes SHA-256).
pub fn fingerprints(h: &HintState, hash: &dyn Fn(&[u8]) -> [u8; 32]) -> Fingerprints {
    let c = canonical(h);
    Fingerprints {
        entities: c.entities.iter().map(|(&e, b)| (e, hash(b))).collect(),
        structs: hash(&c.structs),
        elemptr: hash(&c.elemptr),
    }
}

/// The function entries whose entries in `h` name one of the minted
/// structures `struct_names` directly, through any pointer, array or
/// qualifier of the types they hold.
pub fn entities_naming(h: &HintState, struct_names: &[String]) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    if struct_names.is_empty() {
        return out;
    }
    let mut hit = |k: &Addr, types: Vec<&TypeDef>| {
        if types.iter().any(|t| t.mentions(struct_names)) {
            out.insert(k.offset);
        }
    };
    for (k, p) in &h.protos {
        hit(k, proto_types(p));
    }
    for (k, v) in &h.callret {
        hit(k, vec![&v.ty]);
    }
    for (k, v) in &h.narrowret {
        hit(k, v.ty.iter().collect());
    }
    for (k, p) in &h.symbol_parks {
        hit(k, park_types(p));
    }
    out
}

// --- the serializer -----------------------------------------------------------

#[derive(Debug)]
pub(super) struct CanonError(String);

impl fmt::Display for CanonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CanonError {}

impl ser::Error for CanonError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        CanonError(msg.to_string())
    }
}

pub(super) struct Canon {
    out: Vec<u8>,
}

mod tag {
    pub const BOOL: u8 = 1;
    pub const INT: u8 = 2;
    pub const UINT: u8 = 3;
    pub const FLOAT: u8 = 4;
    pub const CHAR: u8 = 5;
    pub const STR: u8 = 6;
    pub const BYTES: u8 = 7;
    pub const NONE: u8 = 8;
    pub const SOME: u8 = 9;
    pub const UNIT: u8 = 10;
    pub const UNIT_VARIANT: u8 = 11;
    pub const NEWTYPE_VARIANT: u8 = 12;
    pub const SEQ: u8 = 13;
    pub const TUPLE: u8 = 14;
    pub const TUPLE_VARIANT: u8 = 15;
    pub const MAP: u8 = 16;
    pub const STRUCT: u8 = 17;
    pub const STRUCT_VARIANT: u8 = 18;
}

impl Canon {
    fn u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn tagged(&mut self, t: u8, v: u64) {
        self.out.push(t);
        self.u64(v);
    }

    fn text(&mut self, t: u8, b: &[u8]) {
        self.tagged(t, b.len() as u64);
        self.out.extend_from_slice(b);
    }

    /// Open a counted compound: the tag, the variant index when there is one,
    /// and a count patched in by [`Compound::end`].
    fn open(&mut self, t: u8, variant: Option<u32>) -> Compound<'_> {
        self.out.push(t);
        if let Some(i) = variant {
            self.u64(u64::from(i));
        }
        let at = self.out.len();
        self.u64(0);
        Compound { c: self, at, count: 0 }
    }
}

pub(super) struct Compound<'a> {
    c: &'a mut Canon,
    at: usize,
    count: u64,
}

impl Compound<'_> {
    fn item<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        self.count += 1;
        v.serialize(&mut *self.c)
    }

    fn field<T: Serialize + ?Sized>(&mut self, name: &str, v: &T) -> Result<(), CanonError> {
        self.c.text(tag::STR, name.as_bytes());
        self.item(v)
    }

    fn finish(self) -> Result<(), CanonError> {
        self.c.out[self.at..self.at + 8].copy_from_slice(&self.count.to_le_bytes());
        Ok(())
    }
}

impl<'a> ser::Serializer for &'a mut Canon {
    type Ok = ();
    type Error = CanonError;
    type SerializeSeq = Compound<'a>;
    type SerializeTuple = Compound<'a>;
    type SerializeTupleStruct = Compound<'a>;
    type SerializeTupleVariant = Compound<'a>;
    type SerializeMap = Compound<'a>;
    type SerializeStruct = Compound<'a>;
    type SerializeStructVariant = Compound<'a>;

    fn serialize_bool(self, v: bool) -> Result<(), CanonError> {
        self.tagged(tag::BOOL, u64::from(v));
        Ok(())
    }
    fn serialize_i8(self, v: i8) -> Result<(), CanonError> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i16(self, v: i16) -> Result<(), CanonError> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i32(self, v: i32) -> Result<(), CanonError> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i64(self, v: i64) -> Result<(), CanonError> {
        self.tagged(tag::INT, v as u64);
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> Result<(), CanonError> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u16(self, v: u16) -> Result<(), CanonError> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u32(self, v: u32) -> Result<(), CanonError> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u64(self, v: u64) -> Result<(), CanonError> {
        self.tagged(tag::UINT, v);
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> Result<(), CanonError> {
        self.serialize_f64(f64::from(v))
    }
    fn serialize_f64(self, v: f64) -> Result<(), CanonError> {
        self.tagged(tag::FLOAT, v.to_bits());
        Ok(())
    }
    fn serialize_char(self, v: char) -> Result<(), CanonError> {
        self.tagged(tag::CHAR, u64::from(u32::from(v)));
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Result<(), CanonError> {
        self.text(tag::STR, v.as_bytes());
        Ok(())
    }
    fn serialize_bytes(self, v: &[u8]) -> Result<(), CanonError> {
        self.text(tag::BYTES, v);
        Ok(())
    }
    fn serialize_none(self) -> Result<(), CanonError> {
        self.out.push(tag::NONE);
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> Result<(), CanonError> {
        self.out.push(tag::SOME);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), CanonError> {
        self.out.push(tag::UNIT);
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), CanonError> {
        self.serialize_unit()
    }
    fn serialize_unit_variant(self, _: &'static str, index: u32, _: &'static str) -> Result<(), CanonError> {
        self.tagged(tag::UNIT_VARIANT, u64::from(index));
        Ok(())
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, v: &T) -> Result<(), CanonError> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        v: &T,
    ) -> Result<(), CanonError> {
        self.tagged(tag::NEWTYPE_VARIANT, u64::from(index));
        v.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::SEQ, None))
    }
    fn serialize_tuple(self, _: usize) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::TUPLE, None))
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::TUPLE, None))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::TUPLE_VARIANT, Some(index)))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::MAP, None))
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::STRUCT, None))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Compound<'a>, CanonError> {
        Ok(self.open(tag::STRUCT_VARIANT, Some(index)))
    }
}

impl ser::SerializeSeq for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        self.item(v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeTuple for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        self.item(v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeTupleStruct for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        self.item(v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeTupleVariant for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        self.item(v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeMap for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, k: &T) -> Result<(), CanonError> {
        self.item(k)
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), CanonError> {
        v.serialize(&mut *self.c)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeStruct for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, name: &'static str, v: &T) -> Result<(), CanonError> {
        self.field(name, v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}

impl ser::SerializeStructVariant for Compound<'_> {
    type Ok = ();
    type Error = CanonError;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, name: &'static str, v: &T) -> Result<(), CanonError> {
        self.field(name, v)
    }
    fn end(self) -> Result<(), CanonError> {
        self.finish()
    }
}
