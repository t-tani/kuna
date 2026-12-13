//! (kuna) `gpswitch` — the `$gp` a MIPS function dispatches through, so a
//! gp-relative jump table whose address sits in a GOT slot reads in the Listing.
//!
//! # The gap
//!
//! `-mabicalls` code (every MIPS Linux userland object, and a `-static` glibc
//! link just the same) lowers a `switch` to a table of `.gpword`s and reaches
//! it through the GOT:
//!
//! ```text
//! lw    a0, %got(tab)(gp)      ; the table's page, from a GOT slot
//! addiu a0, a0, %lo(tab)
//! addu  v0, a0, idx*4
//! lw    v0, 0(v0)              ; entry = case - _gp
//! addu  v0, v0, gp
//! jr    v0
//! ```
//!
//! Both halves of that chain stand on `$gp`, which no instruction near the
//! dispatch materialises: the function computes it once at its entry (`lui gp,
//! %hi(_gp_disp); addiu gp, gp, %lo(_gp_disp); addu gp, gp, t9`) and reloads it
//! from its frame after every call. [`super::kuna_switchtable`]'s slice stops
//! at the reload, so the fold knows neither the slot nor the base, the walk
//! dies at the `jr`, and the case bodies become a gap the aggressive
//! instruction finder fills with functions: glibc's `vfscanf` in a stripped
//! static image came out as 50 functions, 49 of them its own case bodies.
//!
//! # The rule
//!
//! `$gp` is a function-wide invariant of the o32/n32 ABI: a `-mabicalls`
//! function computes it from `$t9`, which the caller set to the function's own
//! entry, and every later write to it is a reload of that value. So the value
//! is read once per function by folding the entry's first instructions with
//! `t9 = entry`, through the same lattice the dispatch slice uses, and seeded
//! into the slice as known at the dispatch: a value the fold has, not one it
//! looks for, so the slice never asks for `$gp`'s writer. A function whose
//! entry writes `$gp` with something the fold cannot value gets no seed. A
//! function whose entry leaves `$gp` alone (non-PIC code, where `_start` sets
//! it once for the whole program) is seeded with the linker's `_gp`, from the
//! `ri_gp_value` of `.reginfo` or the `PT_MIPS_REGINFO` segment — what
//! `MIPS_ElfExtension` reads as `_mips_gp_value`.
//!
//! The GOT slot the chain loads is readable because the loader proved it
//! constant ([`super::kuna_poolref::PoolImage`] carries the primary GOT's
//! resolved slots and a static link's whole `.got` next to the read-only
//! sections), which is what turns `lw a0, %got(tab)(gp)` into the table's
//! address and `addu v0, v0, gp` into a delta table measured from `_gp`.
//!
//! Both walks read a dispatch this way: the reference walk (`xrefs.rs`)
//! through `Reach::gp` with the body's entry, the function-discovery walk
//! (`walk.rs`) through [`MipsTables`], which is told each function's entry as
//! the walk enters it. The dispatch instruction itself, `jr`, runs a
//! `CALLOTHER` for the ISA-mode bit and masks it off (`v0 & ~1`); the fold
//! treats the user operation as writing nothing but its output and follows
//! the alignment mask (`kuna_switchtable.rs`).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use kuna_base::space::AddrSpace;
use kuna_decomp::architecture::Architecture;
use kuna_num::opcodes::OpCode;
use kuna_sleigh::translate::Translate;
use object::read::elf::ProgramHeader;
use object::{Object, ObjectSection, ObjectSymbol};

use super::kuna_poolref::PoolImage;
use super::kuna_switchtable::{
    fold, invalidate, key_of, preserved_registers, register_targets, Key, Reach, TableRead, Val, DEFAULT_MAX_ENTRIES,
};
use super::xrefs::{decode, FullCapture};

/// `PT_MIPS_REGINFO`: the `.reginfo` section's program header.
const PT_MIPS_REGINFO: u32 = 0x7000_0000;
/// `ri_gp_value`'s offset in an `Elf32_RegInfo`.
const RI_GP_VALUE: usize = 20;
/// How many instructions of a function's entry the `$gp` computation spans:
/// `.cpload` is three, n32's `.cpsetup` four, and gcc schedules a stack
/// adjustment or a save between them.
const PROLOGUE_INSNS: usize = 8;

/// The `$gp` of each function of a MIPS image, by entry.
pub(super) struct Gp {
    gp: Key,
    t9: Key,
    image: Option<u64>,
    entries: RefCell<HashMap<u64, Option<u64>>>,
}

impl Gp {
    /// `None` off MIPS, and on a 64-bit image (n64 jump tables are
    /// `.gpdword`s, which the delta read does not cover).
    pub(super) fn new(
        file: &object::File,
        translate: &dyn Translate,
        data: Option<&Rc<AddrSpace>>,
    ) -> Option<Self> {
        if file.architecture() != object::Architecture::Mips || file.is_64() {
            return None;
        }
        let reg = |name: &str| key_of(&translate.get_register_data(name).ok()?, data);
        Some(Gp {
            gp: reg("gp")?,
            t9: reg("t9")?,
            image: image_gp(file),
            entries: RefCell::new(HashMap::new()),
        })
    }

    /// The `(register, value)` `$gp` holds throughout the function entered at
    /// `entry`, or at every function when no entry is known, or `None` when
    /// nothing states it.
    pub(super) fn seed(
        &self,
        translate: &dyn Translate,
        code_space: &Rc<AddrSpace>,
        data: Option<&Rc<AddrSpace>>,
        pool: &PoolImage,
        entry: Option<u64>,
    ) -> Option<(Key, Val)> {
        let value = match entry {
            Some(entry) => *self
                .entries
                .borrow_mut()
                .entry(entry)
                .or_insert_with(|| self.at_entry(translate, code_space, data, pool, entry)),
            None => self.image,
        };
        value.map(|gp| (self.gp, Val::Const(gp)))
    }

    /// `$gp` after the entry's prologue: what the first instructions compute
    /// from `t9 = entry`; the image's `_gp` when they leave `$gp` alone.
    fn at_entry(
        &self,
        translate: &dyn Translate,
        code_space: &Rc<AddrSpace>,
        data: Option<&Rc<AddrSpace>>,
        pool: &PoolImage,
        entry: u64,
    ) -> Option<u64> {
        let mut vals: Vec<(Key, Val)> = vec![(self.t9, Val::Const(entry))];
        let mut written = false;
        let mut cap = FullCapture::default();
        let mut cur = entry;
        for _ in 0..PROLOGUE_INSNS {
            let len = decode(translate, cur, code_space, &mut cap)?;
            for op in cap.ops() {
                let folded = fold(op, &vals, data, pool);
                let Some(out) = &op.out else { continue };
                let key = key_of(out, data);
                written |= key.is_some_and(|k| k == self.gp);
                invalidate(&mut vals, key);
                if let (Some(key), Some(val)) = (key, folded) {
                    vals.push((key, val));
                }
            }
            if !super::kuna_switchtable::falls_through(cap.ops()) {
                break;
            }
            cur = cur.checked_add(u64::from(len))?;
        }
        if !written {
            return self.image;
        }
        match vals.iter().rev().find(|(key, _)| *key == self.gp) {
            Some((_, Val::Const(gp))) => Some(*gp),
            _ => None,
        }
    }
}

/// Whether MIPS tables are read in `file`: a linked 32-bit MIPS image.
pub(crate) fn applies(file: &object::File<'_>) -> bool {
    file.architecture() == object::Architecture::Mips
        && !file.is_64()
        && file.kind() != object::ObjectKind::Relocatable
}

/// The function-discovery walk's reader for a MIPS dispatch: the immutable
/// image a table is read from, the `$gp` of the function being walked, and
/// the dispatch read [`super::kuna_a64switch::A64Tables`] makes.
pub(crate) struct MipsTables<'a> {
    pool: &'a PoolImage<'a>,
    data_space: Option<Rc<AddrSpace>>,
    preserved: Vec<(u64, u64)>,
    max_entries: usize,
    gp: Gp,
    entry: Cell<Option<u64>>,
}

impl<'a> MipsTables<'a> {
    /// The reader over the walk's image `pool`, for an image where
    /// [`applies`] holds.
    pub(crate) fn new(file: &object::File, arch: &Architecture, pool: &'a PoolImage<'a>) -> Option<Self> {
        let data_space = arch.manage().get_default_data_space().cloned();
        let gp = Gp::new(file, arch.translate(), data_space.as_ref())?;
        let max_entries = match arch.max_jumptable_size as usize {
            0 => DEFAULT_MAX_ENTRIES,
            n => n,
        };
        Some(MipsTables { pool, data_space, preserved: preserved_registers(arch), max_entries, gp, entry: Cell::new(None) })
    }

    /// The walk is about to decode the function entered at `entry`: its
    /// `$gp` is the one every dispatch until the next call seeds.
    pub(super) fn enter(&self, entry: u64) {
        self.entry.set(Some(entry));
    }

    /// The case bodies of the computed jump at `from` and the case count its
    /// range check states; nothing for a jump that is not a table dispatch.
    pub(super) fn targets(
        &self,
        translate: &dyn Translate,
        code_space: &Rc<AddrSpace>,
        exec: &[(u64, u64)],
        decoded: &dyn Fn(u64) -> bool,
        from: u64,
    ) -> TableRead {
        let mut cap = FullCapture::default();
        if decode(translate, from, code_space, &mut cap).is_none() {
            return TableRead::default();
        }
        let Some(branch) =
            cap.ops().iter().find(|op| op.opcode == OpCode::CPUI_BRANCHIND).and_then(|op| op.ins.first().cloned())
        else {
            return TableRead::default();
        };
        let reach = Reach {
            max_entries: self.max_entries,
            preserved: &self.preserved,
            settled: false,
            named: None,
            next_table: None,
            gp: Some(&self.gp),
            entry: self.entry.get(),
            entered: None,
            drained: false,
            within: None,
        };
        let read = register_targets(
            translate, code_space, self.data_space.as_ref(), decoded, from, &branch, self.pool, exec, &reach,
        );
        if read.unbounded {
            return TableRead::default();
        }
        read
    }
}

/// The linker's `_gp`: `ri_gp_value` of `.reginfo` or of the `PT_MIPS_REGINFO`
/// segment (a sectionless image), else the `_gp` symbol.
fn image_gp(file: &object::File) -> Option<u64> {
    let reginfo = file
        .section_by_name(".reginfo")
        .and_then(|section| section.data().ok())
        .or_else(|| match file {
            object::File::Elf32(elf) => {
                let endian = elf.endian();
                let header = elf.elf_program_headers().iter().find(|ph| ph.p_type(endian) == PT_MIPS_REGINFO)?;
                let offset = usize::try_from(header.p_offset(endian)).ok()?;
                let size = usize::try_from(header.p_filesz(endian)).ok()?;
                elf.data().get(offset..offset.checked_add(size)?)
            }
            _ => None,
        });
    if let Some(bytes) = reginfo.and_then(|bytes| bytes.get(RI_GP_VALUE..RI_GP_VALUE + 4)) {
        let word = <[u8; 4]>::try_from(bytes).ok()?;
        let gp = if file.is_little_endian() { u32::from_le_bytes(word) } else { u32::from_be_bytes(word) };
        return Some(u64::from(gp));
    }
    file.symbols().find(|symbol| symbol.name() == Ok("_gp")).map(|symbol| symbol.address())
}

#[cfg(test)]
mod tests;
