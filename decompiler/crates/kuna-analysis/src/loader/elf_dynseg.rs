//! (kuna) ELF import markup read out of `PT_DYNAMIC` — the segment-only twin of
//! the section-driven inputs [`crate::loader::elf_plt`] normally uses.
//!
//! ## The gap
//!
//! Every route by which kuna learns an import's name is keyed on the section
//! table: `object`'s `dynamic_relocations()` builds its iterator by scanning the
//! `SectionTable` for `SHT_REL`/`SHT_RELA`, `dynamic_symbols()` reads `.dynsym`
//! as a section, and [`elf_plt`](crate::loader::elf_plt) locates the stubs
//! themselves by `.plt`/`.plt.sec`/`.plt.got` section name. An ELF with no
//! usable section table therefore gets its bytes and none of its import markup,
//! and a call to `puts@plt` renders `(*dat_7f98)()`.
//!
//! Nothing about that information is section-bound: `PT_DYNAMIC` names the
//! symbol table, the string table and both relocation tables by virtual address,
//! which is exactly how the run-time loader finds them. This module reads them
//! that way.
//!
//! ## What it produces
//!
//! [`dynamic_imports`] returns `got_slot_vma → import_name` built from every
//! symbol-bearing entry of `DT_JMPREL` and `DT_RELA`/`DT_REL` — the same map
//! `elf_plt::build_got_name_map` builds from `dynamic_relocations()`, from the
//! same bytes by a different route — plus `DT_PLTGOT`, which is the i386
//! `_GLOBAL_OFFSET_TABLE_` anchor its PIE stub decoder needs.
//!
//! [`exec_segments`] returns the executable `PT_LOAD` windows the stubs live in.
//! The PLT is *not* reconstructed as a range: there is no section name left to
//! find it by, and guessing a sub-range of an executable segment is how a stub
//! gets named off by one entry. The fallback checks are
//! architecture-specific. The x86-64 fallback additionally checks the linker
//! entry layout and excludes known function bodies before naming a stub.
//!
//! [`dynamic_tags`], [`dynamic_symbols`] and [`load_bytes_from`]
//! are the same segment-only route for the readers that are positional rather
//! than relocation-driven: the MIPS primary GOT (`kuna_mipsgot`), whose layout
//! `DT_MIPS_*` states and whose symbols `DT_SYMTAB` lists up to
//! `DT_MIPS_SYMTABNO`, and the defined functions a sectionless image otherwise
//! has no name for.
//!
//! Total and non-panicking: a truncated, hostile or simply sectionless-and-static
//! file yields `None`/empty and leaves the caller's behavior unchanged.

use std::collections::{HashMap, HashSet};

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PF_X: u32 = 1;

const DT_NULL: u64 = 0;
const DT_PLTRELSZ: u64 = 2;
const DT_PLTGOT: u64 = 3;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_SYMENT: u64 = 11;
const DT_REL: u64 = 17;
const DT_RELSZ: u64 = 18;
const DT_PLTREL: u64 = 20;
const DT_JMPREL: u64 = 23;
const DT_GNU_HASH: u64 = 0x6fff_fef5;
const DT_MIPS_SYMTABNO: u64 = 0x7000_0011;

/// `SHN_LORESERVE`: the first `st_shndx` that names no section.
const SHN_LORESERVE: u16 = 0xff00;

/// One dynamic symbol as the segment reader (or, through
/// [`DynSym::from_object`], the section reader) presents it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DynSym {
    /// Index in the dynamic symbol table.
    pub index: u64,
    /// `@VERSION` stripped; never empty.
    pub name: Vec<u8>,
    /// `st_info`: `ELF_ST_TYPE` in the low nibble.
    pub st_info: u8,
    /// `st_shndx`.
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

impl DynSym {
    /// `ELF_ST_TYPE`.
    pub fn kind(&self) -> u8 {
        self.st_info & 0xf
    }

    /// `SHN_UNDEF`: an import placeholder.
    pub fn is_undefined(&self) -> bool {
        self.shndx == 0
    }

    /// Defined in one of the image's sections: not undefined, absolute, common
    /// or any other reserved index.
    pub fn in_section(&self) -> bool {
        self.shndx != 0 && self.shndx < SHN_LORESERVE
    }

    /// The same symbol as `object`'s section reader hands it out.
    pub fn from_object<'a>(sym: &impl object::read::ObjectSymbol<'a>) -> Option<DynSym> {
        use object::{SymbolFlags, SymbolSection};
        let name = match sym.name_bytes() {
            Ok(n) if !n.is_empty() => super::elf_plt::strip_version(n),
            _ => return None,
        };
        let SymbolFlags::Elf { st_info, .. } = sym.flags() else { return None };
        let shndx = match sym.section() {
            SymbolSection::Undefined => 0,
            SymbolSection::Section(index) => u16::try_from(index.0).unwrap_or(SHN_LORESERVE),
            SymbolSection::Absolute => 0xfff1,
            SymbolSection::Common => 0xfff2,
            _ => SHN_LORESERVE,
        };
        Some(DynSym { index: sym.index().0 as u64, name, st_info, shndx, value: sym.address(), size: sym.size() })
    }
}

/// The import facts recoverable from the dynamic segment alone.
pub(crate) struct DynImports {
    /// GOT slot VMA → imported symbol name (`@VERSION` stripped), from every
    /// symbol-bearing dynamic relocation.
    pub got_to_name: HashMap<u64, Vec<u8>>,
    /// JUMP_SLOT and anonymous IRELATIVE slots that identify x86-64 PLT linkage.
    /// A nonzero JUMP_SLOT addend marks the indirect jump instruction.
    pub plt_slots: HashMap<u64, u64>,
    /// `DT_PLTGOT` — the GOT base, i.e. `_GLOBAL_OFFSET_TABLE_`. `None` when the
    /// image declares no PLT GOT.
    pub pltgot: Option<u64>,
    /// The TLS descriptor resolver entry and the GOT slot it jumps through.
    pub tlsdesc: Option<(u64, u64)>,
}

/// A parsed ELF header + program-header table, enough to translate a VMA to a
/// file offset. Built by [`Image::parse`]; every accessor is bounds-checked.
struct Image<'a> {
    bytes: &'a [u8],
    is64: bool,
    le: bool,
    /// `(p_type, p_flags, p_offset, p_vaddr, p_filesz)` per program header.
    phdrs: Vec<(u32, u32, u64, u64, u64)>,
}

impl<'a> Image<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 64 || &bytes[..4] != b"\x7fELF" {
            return None;
        }
        let is64 = match bytes[4] {
            1 => false,
            2 => true,
            _ => return None,
        };
        let le = match bytes[5] {
            1 => true,
            2 => false,
            _ => return None,
        };
        let mut img = Image { bytes, is64, le, phdrs: Vec::new() };
        let (phoff, phentsize, phnum) = if is64 {
            (img.u64at(0x20)?, img.u16at(0x36)? as usize, img.u16at(0x38)? as usize)
        } else {
            (img.u32at(0x1c)? as u64, img.u16at(0x2a)? as usize, img.u16at(0x2c)? as usize)
        };
        if phentsize < if is64 { 56 } else { 32 } {
            return None;
        }
        for i in 0..phnum {
            let ph = (phoff as usize).checked_add(i.checked_mul(phentsize)?)?;
            let p_type = img.u32at(ph)?;
            let (flags, off, vaddr, filesz) = if is64 {
                (img.u32at(ph + 4)?, img.u64at(ph + 8)?, img.u64at(ph + 0x10)?, img.u64at(ph + 0x20)?)
            } else {
                (
                    img.u32at(ph + 24)?,
                    img.u32at(ph + 4)? as u64,
                    img.u32at(ph + 8)? as u64,
                    img.u32at(ph + 16)? as u64,
                )
            };
            img.phdrs.push((p_type, flags, off, vaddr, filesz));
        }
        Some(img)
    }

    fn u16at(&self, o: usize) -> Option<u16> {
        let b: [u8; 2] = self.bytes.get(o..o + 2)?.try_into().ok()?;
        Some(if self.le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    }

    fn u32at(&self, o: usize) -> Option<u32> {
        let b: [u8; 4] = self.bytes.get(o..o + 4)?.try_into().ok()?;
        Some(if self.le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    }

    fn u64at(&self, o: usize) -> Option<u64> {
        let b: [u8; 8] = self.bytes.get(o..o + 8)?.try_into().ok()?;
        Some(if self.le { u64::from_le_bytes(b) } else { u64::from_be_bytes(b) })
    }

    /// Pointer-width word (`Elf32_Addr`/`Elf64_Addr`) at a file offset.
    fn wordat(&self, o: usize) -> Option<u64> {
        if self.is64 {
            self.u64at(o)
        } else {
            self.u32at(o).map(u64::from)
        }
    }

    /// File offset of a virtual address, per the `PT_LOAD` map. `None` when no
    /// loadable segment has that address backed by file bytes.
    fn off_of(&self, vma: u64) -> Option<usize> {
        for &(p_type, _, off, vaddr, filesz) in &self.phdrs {
            if p_type != PT_LOAD || filesz == 0 {
                continue;
            }
            if vma >= vaddr && vma - vaddr < filesz {
                return usize::try_from(off.checked_add(vma - vaddr)?).ok();
            }
        }
        None
    }

    /// The NUL-terminated string at `vma`, capped at 4 KiB.
    fn cstr_at(&self, vma: u64) -> Option<&'a [u8]> {
        let off = self.off_of(vma)?;
        let tail = self.bytes.get(off..)?;
        bounded_name(tail)
    }
}

fn bounded_name(tail: &[u8]) -> Option<&[u8]> {
    let end = memchr::memchr(0, &tail[..tail.len().min(4096)])?;
    Some(&tail[..end])
}

/// Executable `PT_LOAD` windows as `(vma, file bytes)`, in program-header order.
///
/// Empty for a non-ELF or header-truncated input. `p_memsz` beyond `p_filesz` is
/// zero-fill, so only the file-backed part is returned — a stub decoder has
/// nothing to read past it.
pub(crate) fn exec_segments(bytes: &[u8]) -> Vec<(u64, &[u8])> {
    let Some(img) = Image::parse(bytes) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &(p_type, flags, off, vaddr, filesz) in &img.phdrs {
        if p_type != PT_LOAD || flags & PF_X == 0 || filesz == 0 {
            continue;
        }
        let (Ok(off), Ok(filesz)) = (usize::try_from(off), usize::try_from(filesz)) else {
            continue;
        };
        if let Some(data) = bytes.get(off..off.saturating_add(filesz)) {
            out.push((vaddr, data));
        }
    }
    out
}

/// Read the dynamic segment's import markup: `got_slot → name` plus `DT_PLTGOT`.
///
/// `None` when the file is not an ELF, has no `PT_DYNAMIC`, or names no symbol
/// and string table (a statically linked image). An empty `got_to_name` on a
/// present dynamic segment is a legitimate answer — the image imports nothing.
pub(crate) fn dynamic_imports(bytes: &[u8]) -> Option<DynImports> {
    let img = Image::parse(bytes)?;
    let tags = dynamic_tags(bytes)?;

    let get = |t: u64| tags.iter().rev().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
    let pltgot = get(DT_PLTGOT);
    let tlsdesc = get(object::elf::DT_TLSDESC_PLT as u64).zip(get(object::elf::DT_TLSDESC_GOT as u64));
    let mut plt_slots = HashMap::new();
    let (Some(symtab), Some(strtab)) = (get(DT_SYMTAB), get(DT_STRTAB)) else {
        return Some(DynImports { got_to_name: HashMap::new(), plt_slots, pltgot, tlsdesc });
    };
    // `DT_SYMENT` is mandatory alongside `DT_SYMTAB`, and an image that omits it or
    // declares a stride shorter than the symbol it strides over is not readable at
    // all; the ABI size is the only defensible reading.
    let abi_syment = if img.is64 { 24 } else { 16 };
    let syment = get(DT_SYMENT).filter(|&s| s >= abi_syment).unwrap_or(abi_syment);

    let mut got_to_name: HashMap<u64, Vec<u8>> = HashMap::new();
    let x86 = img.u16at(18) == Some(object::elf::EM_X86_64);
    visit_relocations(&img, &get, |_, r_offset, r_info, addend| {
        let sym = if img.is64 { r_info >> 32 } else { r_info >> 8 };
        let kind = if img.is64 { r_info as u32 } else { u32::from(r_info as u8) };
        if x86 {
            match (kind, sym) {
                (object::elf::R_X86_64_IRELATIVE, 0) => { plt_slots.insert(r_offset, 0); }
                (object::elf::R_X86_64_JUMP_SLOT, 1..) => { plt_slots.insert(r_offset, addend); }
                _ => {}
            }
        }
        if sym == 0 {
            return;
        }
        let Some(st_off) =
            sym.checked_mul(syment).and_then(|d| symtab.checked_add(d)).and_then(|v| img.off_of(v))
        else {
            return;
        };
        let Some(st_name) = img.u32at(st_off) else {
            return;
        };
        if st_name == 0 {
            return;
        }
        let Some(name) = strtab.checked_add(u64::from(st_name)).and_then(|v| img.cstr_at(v)) else {
            return;
        };
        if name.is_empty() {
            return;
        }
        got_to_name.entry(r_offset).or_insert_with(|| super::elf_plt::strip_version(name));

    });
    Some(DynImports { got_to_name, plt_slots, pltgot, tlsdesc })
}

/// Shared REL/RELA traversal for symbol naming and import binding.
fn visit_relocations(img: &Image, get: &impl Fn(u64) -> Option<u64>, mut visit: impl FnMut(usize, u64, u64, u64)) {
    // `DT_JMPREL` is read first because its `JUMP_SLOT` entries are the stub
    // targets and `DT_RELA`/`DT_REL` may cover the same slots in a `-z now` image
    // whose linker folded the two tables.  `DT_PLTREL` says which of the two entry
    // layouts it uses and is mandatory beside it; guessing reads an `r_offset` out
    // of the middle of a different field, so an image without it is skipped.
    let jmprel = match get(DT_PLTREL) {
        Some(DT_RELA) => (get(DT_JMPREL), get(DT_PLTRELSZ), true),
        Some(DT_REL) => (get(DT_JMPREL), get(DT_PLTRELSZ), false),
        _ => (None, None, true),
    };
    for (base, size, rela) in
        [jmprel, (get(DT_RELA), get(DT_RELASZ), true), (get(DT_REL), get(DT_RELSZ), false)]
    {
        let (Some(base), Some(size)) = (base, size) else {
            continue;
        };
        visit_reloc_table(img, base, size, rela, &mut visit);
    }

}

/// The `(d_tag, d_un)` pairs of the `PT_DYNAMIC` segment, up to `DT_NULL`.
/// `None` for a non-ELF or an image without the segment (a static link).
pub(crate) fn dynamic_tags(bytes: &[u8]) -> Option<Vec<(u64, u64)>> {
    let img = Image::parse(bytes)?;
    let (_, _, off, _, filesz) = *img.phdrs.iter().find(|&&(t, ..)| t == PT_DYNAMIC)?;
    let off = usize::try_from(off).ok()?;
    let filesz = usize::try_from(filesz).ok()?;
    let data = bytes.get(off..off.checked_add(filesz)?.min(bytes.len()))?;
    Some(dynamic_entries(data, img.is64, img.le))
}

/// The `(d_tag, d_un)` pairs of `.dynamic`-shaped bytes, up to `DT_NULL`.
pub(crate) fn dynamic_entries(data: &[u8], is64: bool, le: bool) -> Vec<(u64, u64)> {
    let width = if is64 { 8 } else { 4 };
    let word = |b: &[u8]| -> u64 {
        let fold = |acc: u64, b: &u8| (acc << 8) | u64::from(*b);
        if le { b.iter().rev().fold(0, fold) } else { b.iter().fold(0, fold) }
    };
    let mut out = Vec::new();
    for entry in data.chunks_exact(width * 2) {
        let (tag, val) = (word(&entry[..width]), word(&entry[width..]));
        if tag == DT_NULL {
            break;
        }
        out.push((tag, val));
    }
    out
}

/// The dynamic symbols of an image, from `DT_SYMTAB`/`DT_STRTAB` through the
/// `PT_LOAD` map, index 1 onwards; a symbol with no name is left out.
///
/// The table's length is not a dynamic tag: it is `DT_MIPS_SYMTABNO` on MIPS,
/// the `nchain` of `DT_HASH`, or one past the highest index a `DT_GNU_HASH`
/// chain reaches. Empty when none of the three is there, when there is no
/// `PT_DYNAMIC` or the file is not an ELF.
pub(crate) fn dynamic_symbols(bytes: &[u8]) -> Vec<DynSym> {
    let Some(img) = Image::parse(bytes) else { return Vec::new() };
    let Some(tags) = dynamic_tags(bytes) else { return Vec::new() };
    let get = |t: u64| tags.iter().rev().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
    let (Some(symtab), Some(strtab)) = (get(DT_SYMTAB), get(DT_STRTAB)) else { return Vec::new() };
    let abi_syment = if img.is64 { 24 } else { 16 };
    let syment = get(DT_SYMENT).filter(|&s| s >= abi_syment).unwrap_or(abi_syment);
    let count = get(DT_MIPS_SYMTABNO)
        .or_else(|| img.off_of(get(DT_HASH)?.checked_add(4)?).and_then(|off| img.u32at(off)).map(u64::from))
        .or_else(|| gnu_hash_count(&img, get(DT_GNU_HASH)?));
    let Some(count) = count else { return Vec::new() };
    let count = count.min(bytes.len() as u64 / syment);
    let mut out = Vec::new();
    for index in 1..count {
        let Some(off) = index.checked_mul(syment).and_then(|d| symtab.checked_add(d)).and_then(|v| img.off_of(v))
        else {
            break;
        };
        let (Some(st_name), Some(value), Some(size), Some(st_info), Some(shndx)) = (if img.is64 {
            (img.u32at(off), img.u64at(off + 8), img.u64at(off + 16), bytes.get(off + 4).copied(), img.u16at(off + 6))
        } else {
            (img.u32at(off), img.u32at(off + 4).map(u64::from), img.u32at(off + 8).map(u64::from), bytes.get(off + 12).copied(), img.u16at(off + 14))
        }) else {
            break;
        };
        if st_name == 0 {
            continue;
        }
        let Some(name) = strtab.checked_add(u64::from(st_name)).and_then(|v| img.cstr_at(v)) else { continue };
        if name.is_empty() {
            continue;
        }
        out.push(DynSym { index, name: super::elf_plt::strip_version(name), st_info, shndx, value, size });
    }
    out
}

/// One past the highest symbol index a `DT_GNU_HASH` table's chains reach.
fn gnu_hash_count(img: &Image, table: u64) -> Option<u64> {
    let off = img.off_of(table)?;
    let (nbuckets, symoffset, bloom_size) = (img.u32at(off)?, img.u32at(off + 4)?, img.u32at(off + 8)?);
    let bloom_word = if img.is64 { 8usize } else { 4 };
    let buckets = off.checked_add(16)?.checked_add((bloom_size as usize).checked_mul(bloom_word)?)?;
    let chains = buckets.checked_add((nbuckets as usize).checked_mul(4)?)?;
    let mut last = symoffset.max(1) as u64;
    for b in 0..nbuckets as usize {
        let mut index = img.u32at(buckets + b * 4)?;
        if index < symoffset {
            continue;
        }
        loop {
            last = last.max(u64::from(index) + 1);
            let chain = chains.checked_add(((index - symoffset) as usize).checked_mul(4)?)?;
            if img.u32at(chain)? & 1 != 0 {
                break;
            }
            index = index.checked_add(1)?;
        }
    }
    Some(last)
}

/// The file bytes from `vma` to the end of the `PT_LOAD` that backs it.
pub(crate) fn load_bytes_from(bytes: &[u8], vma: u64) -> Option<&[u8]> {
    let img = Image::parse(bytes)?;
    for &(p_type, _, off, vaddr, filesz) in &img.phdrs {
        if p_type != PT_LOAD || filesz == 0 || vma < vaddr || vma - vaddr >= filesz {
            continue;
        }
        let start = usize::try_from(off.checked_add(vma - vaddr)?).ok()?;
        let end = usize::try_from(off.checked_add(filesz)?).ok()?;
        return bytes.get(start..end.min(bytes.len()));
    }
    None
}

/// Visit each complete relocation's file offset, slot, info and explicit addend.
fn visit_reloc_table(img: &Image, base: u64, size: u64, rela: bool, visit: &mut impl FnMut(usize, u64, u64, u64)) {
    let entsz: u64 = match (img.is64, rela) {
        (true, true) => 24,
        (true, false) => 16,
        (false, true) => 12,
        (false, false) => 8,
    };
    let n = size / entsz;
    // A corrupt `DT_*SZ` must not turn into an unbounded walk; no real table has
    // more entries than the file has bytes to hold them.
    let n = n.min(img.bytes.len() as u64 / entsz.max(1));
    for i in 0..n {
        let Some(off) = i.checked_mul(entsz).and_then(|d| base.checked_add(d)).and_then(|v| img.off_of(v))
        else {
            return;
        };
        let (Some(r_offset), Some(r_info)) =
            (img.wordat(off), img.wordat(off + if img.is64 { 8 } else { 4 }))
        else {
            return;
        };
        let addend = if rela {
            let Some(value) = img.wordat(off + if img.is64 {16} else {8}) else { return };
            value
        } else { 0 };
        visit(off, r_offset, r_info, addend);
    }
}

/// The GOT slots of relocation type `r_type` whose dynamic symbol is
/// **undefined** in this image, `(slot VMA, name)`, read from the dynamic
/// segment alone (`DT_JMPREL`, `DT_RELA`, `DT_REL`, through `DT_SYMTAB` /
/// `DT_STRTAB` and the `PT_LOAD` map). What [`crate::loader::kuna_elfgotimports`]
/// needs when the section table is gone: a `-z now` musl link calls its
/// imports through `GLOB_DAT` slots with no PLT at all (`call *slot`), and
/// a sectionless image hands `object` no relocation section to read.
///
/// The slot is the import's address only when the relocation's addend is
/// zero: a `RELA` entry's `r_addend`, a `REL` entry's word in the file.
/// `sym + 8` (a word pointing into an imported object) is not the import,
/// and naming it so would read `*slot` as the import itself.
pub(crate) fn undefined_slots_of_type(bytes: &[u8], r_type: u32) -> Vec<(u64, Vec<u8>)> {
    let Some(img) = Image::parse(bytes) else { return Vec::new() };
    let Some(tags) = dynamic_tags(bytes) else { return Vec::new() };
    let get = |t: u64| tags.iter().rev().find(|&&(tag, _)| tag == t).map(|&(_, v)| v);
    let (Some(symtab), Some(strtab)) = (get(DT_SYMTAB), get(DT_STRTAB)) else { return Vec::new() };
    let abi_syment = if img.is64 { 24 } else { 16 };
    let syment = get(DT_SYMENT).filter(|&s| s >= abi_syment).unwrap_or(abi_syment);
    let jmprel = match get(DT_PLTREL) {
        Some(DT_RELA) => (get(DT_JMPREL), get(DT_PLTRELSZ), true),
        Some(DT_REL) => (get(DT_JMPREL), get(DT_PLTRELSZ), false),
        _ => (None, None, true),
    };
    let mut out: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for (base, size, rela) in [jmprel, (get(DT_RELA), get(DT_RELASZ), true), (get(DT_REL), get(DT_RELSZ), false)] {
        let (Some(base), Some(size)) = (base, size) else { continue };
        let entsz: u64 = match (img.is64, rela) {
            (true, true) => 24,
            (true, false) => 16,
            (false, true) => 12,
            (false, false) => 8,
        };
        let n = (size / entsz).min(img.bytes.len() as u64 / entsz.max(1));
        for i in 0..n {
            let Some(off) = i.checked_mul(entsz).and_then(|d| base.checked_add(d)).and_then(|v| img.off_of(v)) else {
                break;
            };
            let (Some(r_offset), Some(r_info)) = (img.wordat(off), img.wordat(off + if img.is64 { 8 } else { 4 })) else {
                break;
            };
            let (sym, kind) = if img.is64 { (r_info >> 32, (r_info & 0xffff_ffff) as u32) } else { (r_info >> 8, (r_info & 0xff) as u32) };
            if kind != r_type || sym == 0 || !seen.insert(r_offset) {
                continue;
            }
            let addend = if rela {
                img.wordat(off + if img.is64 { 16 } else { 8 })
            } else {
                img.off_of(r_offset).and_then(|slot| img.wordat(slot))
            };
            if addend != Some(0) {
                continue;
            }
            let Some(st_off) = sym.checked_mul(syment).and_then(|d| symtab.checked_add(d)).and_then(|v| img.off_of(v)) else {
                continue;
            };
            let shndx = if img.is64 { img.u16at(st_off + 6) } else { img.u16at(st_off + 14) };
            if shndx != Some(0) {
                continue;
            }
            let Some(st_name) = img.u32at(st_off).filter(|&n| n != 0) else { continue };
            let Some(name) = strtab.checked_add(u64::from(st_name)).and_then(|v| img.cstr_at(v)) else { continue };
            if !name.is_empty() {
                out.push((r_offset, super::elf_plt::strip_version(name)));
            }
        }
    }
    out.sort_unstable_by_key(|(slot, _)| *slot);
    out
}

mod bindings;
pub(crate) use bindings::{bindings, Bindings};

#[cfg(test)]
mod tests;
