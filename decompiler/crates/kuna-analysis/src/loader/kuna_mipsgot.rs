//! (kuna `dynrelocs`) The MIPS primary GOT: its layout as one view for every
//! reader ([`Got`]), the entries a linked image's dynamic linker fills with an
//! address the image itself defines, reported constant so a load from one
//! folds ([`const_ranges`]): `lw $25,%call16(add64)($gp); jalr $25` becomes a
//! call to `add64`, and `lw $2,%got(counter)($gp); lw $2,%lo(counter)($2)` a
//! read of `counter`; the import slots the linker left 0 whose run-time value
//! is in the image ([`plt_slot_fixups`]) or is not ([`import_slots`]); and the
//! `.got` of a static link ([`static_got_range`]).
//!
//! A MIPS dynamic image relocates its primary GOT with no relocation records
//! (glibc's `elf_machine_got_rel`). Its first `DT_MIPS_LOCAL_GOTNO` entries are
//! local: page or full link-time addresses, to which the run-time loader adds
//! the load bias. Entry 0 is the lazy resolver's address and entry 1, when its
//! top bit is set, the module pointer (a GNU extension); both are written at
//! run time and stay variable. The global entries that follow map one-to-one
//! onto `.dynsym` from `DT_MIPS_GOTSYM` to `DT_MIPS_SYMTABNO`; for a symbol the
//! image defines, the loader stores the address its lookup binds the name to,
//! which the linker wrote as the symbol's value. kuna maps the image at its
//! link-time addresses, so each of these slots already holds its run-time
//! value; none is written by program code.
//!
//! A default-visibility definition in a shared object can be interposed: the
//! lookup may bind the name to another object's definition first. The fold
//! still names the symbol the call or access binds by, and gives it the body
//! this image carries, as `dynrelocs` does for a `GLOB_DAT` slot of a defined
//! symbol and `pltlocal` for a PLT stub.
//!
//! An undefined function's slot holds its `.MIPS.stubs` lazy-binding stub,
//! which `elf_plt` names and folds, or 0. A non-PIC executable (binutils >=
//! 2.19 `-mno-shared`, every lld link) calls its imports through a real `.plt`
//! with `R_MIPS_JUMP_SLOT` relocations and has no stubs; an import a PIC object
//! of the same link also calls through `%call16` owns a 0 slot whose run-time
//! value is that PLT entry, so [`plt_slot_fixups`] writes the entry there and
//! reports the slot constant, the fixup `dynrelocs` applies for a `JUMP_SLOT`
//! of a defined symbol. A 0 slot with neither stub nor PLT entry (an
//! address-taken or weak import, an imported object) is filled by the run-time
//! loader from another image: [`import_slots`] lists it with its name, and
//! `elfgotimports` paints it an external reference as it does a `GLOB_DAT`
//! slot, so a call reads `(*hook)(a0)` and a load `*stdout`, never a null.
//!
//! Common, absolute, TLS and `STT_GNU_IFUNC` symbols, and a slot whose
//! contents are not the symbol's value, are skipped. Secondary GOTs of a
//! multi-GOT image are relocated by `R_MIPS_REL32` records instead and are not
//! covered.
//!
//! Every fact is read through [`Got::read`], which takes the tags from
//! `PT_DYNAMIC` (what the run-time loader reads; `.dynamic` when an image has
//! the section but no segment), the symbols from `.dynsym` or, without a
//! section table, from `DT_SYMTAB` up to `DT_MIPS_SYMTABNO`, and the slots from
//! the allocated section holding `DT_PLTGOT` or the `PT_LOAD` behind it, so a
//! sectionless image answers like a sectioned one.

use std::collections::HashMap;

use object::read::{Object, ObjectSection};
use object::Architecture;

use super::elf_dynseg::{self, DynSym};
use super::kuna_dynrelocs::{DynRelocWrite, DynRelocs};

/// `STT_OBJECT`.
const STT_OBJECT: u8 = 1;
/// `STT_FUNC`.
const STT_FUNC: u8 = 2;
/// `STT_TLS`.
const STT_TLS: u8 = 6;
/// `STT_GNU_IFUNC`.
const STT_GNU_IFUNC: u8 = 10;

const DT_PLTGOT: u64 = 3;
const DT_MIPS_LOCAL_GOTNO: u64 = 0x7000_000a;
const DT_MIPS_SYMTABNO: u64 = 0x7000_0011;
const DT_MIPS_GOTSYM: u64 = 0x7000_0013;

/// The primary GOT of a linked MIPS image.
pub(crate) struct Got<'a> {
    base: u64,
    local: u64,
    gotsym: u64,
    symtabno: Option<u64>,
    ptr: u64,
    le: bool,
    /// From `base` to the end of the section or segment holding it, so no
    /// entry is read past the table however large the counts claim.
    bytes: &'a [u8],
    symbols: Vec<DynSym>,
}

/// One global-window entry: the symbol, its slot's address and contents.
pub(crate) struct GlobalEntry<'a> {
    pub symbol: &'a DynSym,
    pub slot: u64,
    pub content: u64,
}

/// The raw file of a parsed ELF, which `object::File` keeps.
pub(crate) fn elf_bytes<'a>(file: &object::File<'a>) -> Option<&'a [u8]> {
    match file {
        object::File::Elf32(elf) => Some(elf.data()),
        object::File::Elf64(elf) => Some(elf.data()),
        _ => None,
    }
}

impl<'a> Got<'a> {
    /// The GOT of a linked MIPS ELF; `None` off MIPS, for a relocatable object,
    /// or without `DT_PLTGOT`/`DT_MIPS_LOCAL_GOTNO`/`DT_MIPS_GOTSYM`.
    pub(crate) fn read(file: &object::File<'a>) -> Option<Got<'a>> {
        if !is_linked_mips(file) {
            return None;
        }
        let bytes = elf_bytes(file)?;
        let tags = elf_dynseg::dynamic_tags(bytes).or_else(|| {
            let data = file.section_by_name(".dynamic")?.data().ok()?;
            Some(elf_dynseg::dynamic_entries(data, file.is_64(), file.is_little_endian()))
        })?;
        let get = |t: u64| tags.iter().rev().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
        let base = get(DT_PLTGOT)?;
        let mut symbols: Vec<DynSym> = file.dynamic_symbols().filter_map(|s| DynSym::from_object(&s)).collect();
        if symbols.is_empty() {
            symbols = elf_dynseg::dynamic_symbols(bytes);
        }
        Some(Got {
            base,
            local: get(DT_MIPS_LOCAL_GOTNO)?,
            gotsym: get(DT_MIPS_GOTSYM)?,
            symtabno: get(DT_MIPS_SYMTABNO),
            ptr: if file.is_64() { 8 } else { 4 },
            le: file.is_little_endian(),
            bytes: got_bytes(file, bytes, base)?,
            symbols,
        })
    }

    pub(crate) fn ptr(&self) -> u64 {
        self.ptr
    }

    fn slot_of(&self, index: u64) -> u64 {
        self.base.wrapping_add(index.wrapping_mul(self.ptr))
    }

    fn word(&self, index: u64) -> Option<u64> {
        let at = usize::try_from(index.checked_mul(self.ptr)?).ok()?;
        Some(uint(self.bytes.get(at..at.checked_add(self.ptr as usize)?)?, self.le))
    }

    /// The local entries after the reserved ones (the resolver, and the module
    /// pointer when entry 1 has its top bit set), ascending; only the readable.
    pub(crate) fn local_slots(&self) -> Vec<u64> {
        if self.local <= 1 {
            return Vec::new();
        }
        let module_ptr = self.word(1).is_some_and(|w| w >> (self.ptr * 8 - 1) != 0);
        let first = if module_ptr { 2 } else { 1 };
        (first..self.local).map_while(|i| self.word(i).map(|_| self.slot_of(i))).collect()
    }

    /// The global window: every symbol from `DT_MIPS_GOTSYM` to
    /// `DT_MIPS_SYMTABNO` whose slot is readable, in symbol order.
    pub(crate) fn globals(&self) -> impl Iterator<Item = GlobalEntry<'_>> + '_ {
        self.symbols.iter().filter_map(move |symbol| {
            if symbol.index < self.gotsym || self.symtabno.is_some_and(|n| symbol.index >= n) {
                return None;
            }
            let index = self.local.checked_add(symbol.index - self.gotsym)?;
            Some(GlobalEntry { symbol, slot: self.slot_of(index), content: self.word(index)? })
        })
    }
}

fn is_linked_mips(file: &object::File) -> bool {
    file.format() == object::BinaryFormat::Elf
        && matches!(file.architecture(), Architecture::Mips | Architecture::Mips64 | Architecture::Mips64_N32)
        && file.kind() != object::ObjectKind::Relocatable
}

/// The bytes from `base` to the end of the allocated section holding it, or of
/// the `PT_LOAD` behind it when the image has no section table.
fn got_bytes<'a>(file: &object::File<'a>, bytes: &'a [u8], base: u64) -> Option<&'a [u8]> {
    const SHF_ALLOC: u64 = 2;
    let sec = file.sections().find(|s| {
        matches!(s.flags(), object::SectionFlags::Elf { sh_flags } if sh_flags & SHF_ALLOC != 0)
            && base >= s.address()
            && base - s.address() < s.size()
    });
    match sec {
        Some(sec) => sec.data().ok()?.get(usize::try_from(base - sec.address()).ok()?..),
        None => elf_dynseg::load_bytes_from(bytes, base),
    }
}

/// A stub-less undefined function import: the slot an older binutils or lld
/// leaves 0, and the dynamic linker fills.
fn is_stubless_import(entry: &GlobalEntry) -> bool {
    entry.symbol.is_undefined() && entry.content == 0 && entry.symbol.kind() != STT_TLS
}

/// `[start, stop]` (inclusive) of every primary-GOT slot whose run-time value is
/// an address the image defines, ascending and coalesced. Empty off-MIPS, for a
/// relocatable object, or without the `DT_MIPS_*` tags.
pub fn const_ranges(file: &object::File) -> Vec<(u64, u64)> {
    let Some(got) = Got::read(file) else { return Vec::new() };
    let mut slots = got.local_slots();
    for entry in got.globals() {
        if entry.symbol.in_section()
            && !matches!(entry.symbol.kind(), STT_TLS | STT_GNU_IFUNC)
            && entry.content == entry.symbol.value
        {
            slots.push(entry.slot);
        }
    }
    coalesce(slots, got.ptr)
}

/// `[start, stop]` inclusive ranges of `ptr`-byte slots, ascending, adjacent
/// slots joined.
pub(crate) fn coalesce(mut slots: Vec<u64>, ptr: u64) -> Vec<(u64, u64)> {
    slots.sort_unstable();
    slots.dedup();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for slot in slots {
        let stop = slot + (ptr - 1);
        match out.last_mut() {
            Some(last) if last.1.wrapping_add(1) == slot => last.1 = stop,
            _ => out.push((slot, stop)),
        }
    }
    out
}

/// The 0 slots of undefined functions that own a `.plt` entry, written with
/// that entry and reported constant: the dynamic linker binds such a slot to
/// the import's canonical address, which in a non-PIC executable is its PLT
/// entry, and the call through it then folds to the named entry. The entries
/// are the ones `elf_plt` decoded from the PLT (they report the `.got.plt`
/// slot they read; a lazy stub does not). Empty when the image has no PLT or
/// no such slot.
pub(crate) fn plt_slot_fixups(file: &object::File, bytes: &[u8]) -> DynRelocs {
    let mut out = DynRelocs::default();
    let Some(got) = Got::read(file) else { return out };
    let plt: HashMap<Vec<u8>, u64> = super::elf_plt::resolve_plt_imports(file, bytes)
        .into_iter()
        .filter_map(|sym| sym.slot.map(|_| (sym.name, sym.addr)))
        .collect();
    if plt.is_empty() {
        return out;
    }
    for entry in got.globals() {
        if !is_stubless_import(&entry) || entry.symbol.kind() != STT_FUNC {
            continue;
        }
        if let Some(&target) = plt.get(&entry.symbol.name) {
            out.writes.push(DynRelocWrite { vma: entry.slot, value: target, width: got.ptr as u8 });
            out.const_ranges.push((entry.slot, entry.slot + (got.ptr - 1)));
        }
    }
    out
}

/// `(slot, name)` for every global-window slot of an undefined symbol that holds
/// 0 and has no PLT entry: the words the run-time loader fills from another
/// image. Empty off MIPS.
pub(crate) fn import_slots(file: &object::File, bytes: &[u8]) -> Vec<(u64, Vec<u8>)> {
    let Some(got) = Got::read(file) else { return Vec::new() };
    let written: std::collections::HashSet<u64> =
        plt_slot_fixups(file, bytes).writes.into_iter().map(|w| w.vma).collect();
    got.globals()
        .filter(|entry| is_stubless_import(entry) && !written.contains(&entry.slot))
        .filter(|entry| matches!(entry.symbol.kind(), STT_FUNC | STT_OBJECT | 0))
        .map(|entry| (entry.slot, entry.symbol.name.clone()))
        .collect()
}

/// `[start, stop]` of the `.got` of a statically linked MIPS image: no
/// `PT_DYNAMIC` and no `.dynamic`, so the linker resolved every entry and
/// nothing rewrites one at run time; a PIC static program (`-mabicalls
/// -static`: static glibc, NetBSD) still calls and addresses through it.
/// `None` for a dynamic image, a relocatable object, or without the section.
pub(crate) fn static_got_range(file: &object::File) -> Option<(u64, u64)> {
    const SHF_ALLOC: u64 = 2;
    if !is_linked_mips(file) || file.section_by_name(".dynamic").is_some() {
        return None;
    }
    if elf_bytes(file).and_then(elf_dynseg::dynamic_tags).is_some() {
        return None;
    }
    let got = file.section_by_name(".got")?;
    if !matches!(got.flags(), object::SectionFlags::Elf { sh_flags } if sh_flags & SHF_ALLOC != 0) || got.size() == 0 {
        return None;
    }
    Some((got.address(), got.address().checked_add(got.size() - 1)?))
}

fn uint(bytes: &[u8], le: bool) -> u64 {
    let fold = |acc: u64, b: &u8| (acc << 8) | u64::from(*b);
    if le {
        bytes.iter().rev().fold(0, fold)
    } else {
        bytes.iter().fold(0, fold)
    }
}

#[cfg(test)]
mod tests;
