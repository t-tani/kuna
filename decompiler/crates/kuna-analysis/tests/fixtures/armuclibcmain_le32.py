#!/usr/bin/env python3
"""Generate `armuclibcmain_le32` — a stripped `-mthumb` ARM32 executable on
uClibc's crt1 shape, with one exported Thumb function symbol.

The shape of a uClibc firmware executable (`in.telnetd`, `dhcpd`): an A32
`_start` loads `main` from a PC-relative pool word whose bit 0 is set (a Thumb
`main`) and tail-jumps to the `__uClibc_main` PLT stub with `b`, not `bl`;
`main` opens with a Thumb prologue the `ARM_LE_patterns.xml` pairs match and
calls, with a Thumb `bl`, a helper below it that no pattern and no symbol
names; the one exported function symbol is Thumb (odd); `DT_FINI` names an
A32 function placed after that symbol. Three engine facts meet here: the
pattern's `<setcontext name="TMode" value="1"/>`, the crt1 hand-off's mode
bit, and the mode a `bl` carries to its callee once a symbol paint exists.

No cross toolchain is needed; the ELF is assembled here byte by byte.
Regenerate with:

    python3 armuclibcmain_le32.py

Layout (one RWX PT_LOAD at 0x10000, file offset == vma - 0x10000):

  .dynsym  @0x100a0   null, UND `__uClibc_main`, FUNC `helper` @0x10191
  .dynstr  @0x100d0
  .rel.plt @0x100f0   R_ARM_JUMP_SLOT on the GOT slot
  .plt     @0x10150   SHF_EXECINSTR, one decodable stub
  .text    @0x10160   SHF_EXECINSTR
      0x10160  _start:  ldr r0,[pc,#8]     -> the pool word at 0x10170
      0x10164           b 0x10150          -> `__uClibc_main`
      0x10168           bx lr
      0x10170           .word 0x10181      <- `main` | 1 (Thumb)
      0x10174  callee:  push {r4,lr}; movs r0,#0x2a; pop {r4,pc}   (Thumb)
      0x1017c           bx lr                                      (Thumb)
      0x10180  main:    push {r4,lr}; sub sp,#8; bl callee;
                        add sp,#8; movs r0,#0; pop {r4,pc}         (Thumb)
      0x10190  helper:  movs r0,#7; bx lr                          (Thumb)
      0x10198  fini:    bx lr                                      (A32)
  .got.plt @0x10200   SHF_WRITE
  .dynamic @0x10210   DT_FINI = 0x10198
"""
import struct, os

BASE = 0x10000
PLT_VMA = 0x10150
TEXT_VMA = 0x10160
START_VMA = TEXT_VMA
POOL_VMA = 0x10170
CALLEE_VMA = 0x10174
MAIN_VMA = 0x10180
HELPER_VMA = 0x10190
FINI_VMA = 0x10198
TEXT_END = 0x1019C
GOTPLT_VMA = 0x10200
DYNSYM_VMA = 0x100A0
DYNSTR_VMA = 0x100D0
RELPLT_VMA = 0x100F0
DYNAMIC_VMA = 0x10210

R_ARM_JUMP_SLOT = 22
SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_DYNAMIC = 1, 2, 3, 6
SHT_REL, SHT_DYNSYM = 9, 11
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 0x1, 0x2, 0x4
TEXT_SHNDX = 5


def b(at, target):
    """`b <target>` (A32); the ARM PC is two instructions ahead."""
    off = (target - (at + 8)) >> 2
    return 0xEA000000 | (off & 0x00FFFFFF)


def ldr_pc_r0(at, target):
    """`ldr r0,[pc,#imm]` (A32)."""
    imm = target - (at + 8)
    assert 0 <= imm < 0x1000, hex(imm)
    return 0xE59F0000 | imm


def thumb_bl(at, target):
    """`bl <target>` (Thumb-2 T1), as the two little-endian halfwords."""
    off = target - (at + 4)
    assert off % 2 == 0 and -(1 << 24) <= off < (1 << 24), hex(off)
    s = (off >> 24) & 1
    i1 = (off >> 23) & 1
    i2 = (off >> 22) & 1
    j1 = (~i1 ^ s) & 1
    j2 = (~i2 ^ s) & 1
    imm10 = (off >> 12) & 0x3FF
    imm11 = (off >> 1) & 0x7FF
    hi = 0xF000 | (s << 10) | imm10
    lo = 0xD000 | (j1 << 13) | (j2 << 11) | imm11
    return struct.pack("<HH", hi, lo)


def build_text():
    text = bytearray(TEXT_END - TEXT_VMA)

    def put(vma, blob):
        text[vma - TEXT_VMA:vma - TEXT_VMA + len(blob)] = blob

    put(0x10160, struct.pack("<I", ldr_pc_r0(0x10160, POOL_VMA)))
    put(0x10164, struct.pack("<I", b(0x10164, PLT_VMA)))
    put(0x10168, struct.pack("<I", 0xE12FFF1E))  # bx lr
    put(POOL_VMA, struct.pack("<I", MAIN_VMA | 1))
    put(CALLEE_VMA, struct.pack("<HHH", 0xB510, 0x202A, 0xBD10))
    put(0x1017C, struct.pack("<H", 0x4770))  # bx lr: the pair's prepattern
    put(MAIN_VMA, struct.pack("<HH", 0xB510, 0xB082))
    put(MAIN_VMA + 4, thumb_bl(MAIN_VMA + 4, CALLEE_VMA))
    put(MAIN_VMA + 8, struct.pack("<HHH", 0xB002, 0x2000, 0xBD10))
    put(HELPER_VMA, struct.pack("<HH", 0x2007, 0x4770))
    put(FINI_VMA, struct.pack("<I", 0xE12FFF1E))  # bx lr
    return bytes(text)


def build_plt():
    # `add ip,pc,#0 ; add ip,ip,#0 ; ldr pc,[ip,#0xa8]!` -> GOT slot 0x10200
    # (the ARM pipeline puts pc at entry+8, so 0x10158 + 0xa8 == 0x10200).
    assert PLT_VMA + 8 + 0xA8 == GOTPLT_VMA
    return struct.pack("<III", 0xE28FC000, 0xE28CC000, 0xE5BCF0A8)


def main():
    image = bytearray(0x400)

    def put(vma, blob):
        off = vma - BASE
        image[off:off + len(blob)] = blob

    dynstr = b"\0__uClibc_main\0helper\0"
    put(DYNSTR_VMA, dynstr)
    # .dynsym: the null entry, the UND import at index 1, the Thumb export at 2.
    put(DYNSYM_VMA, struct.pack("<IIIBBH", 0, 0, 0, 0, 0, 0))
    put(DYNSYM_VMA + 16, struct.pack("<IIIBBH", 1, 0, 0, (1 << 4) | 2, 0, 0))
    put(DYNSYM_VMA + 32, struct.pack("<IIIBBH", 15, HELPER_VMA | 1, 4, (1 << 4) | 2, 0, TEXT_SHNDX))
    put(RELPLT_VMA, struct.pack("<II", GOTPLT_VMA, (1 << 8) | R_ARM_JUMP_SLOT))
    put(PLT_VMA, build_plt())
    put(TEXT_VMA, build_text())
    put(GOTPLT_VMA, struct.pack("<I", PLT_VMA))

    dyn = [
        (5, DYNSTR_VMA),          # DT_STRTAB
        (6, DYNSYM_VMA),          # DT_SYMTAB
        (10, len(dynstr)),        # DT_STRSZ
        (11, 16),                 # DT_SYMENT
        (3, GOTPLT_VMA),          # DT_PLTGOT
        (2, 8),                   # DT_PLTRELSZ
        (20, 17),                 # DT_PLTREL = DT_REL
        (23, RELPLT_VMA),         # DT_JMPREL
        (13, FINI_VMA),           # DT_FINI
        (0, 0),                   # DT_NULL
    ]
    dyn_blob = b"".join(struct.pack("<Ii", t, v) for t, v in dyn)
    put(DYNAMIC_VMA, dyn_blob)
    alloc_end = DYNAMIC_VMA - BASE + len(dyn_blob)
    image = image[:alloc_end]

    names = [b"", b".dynsym", b".dynstr", b".rel.plt", b".plt", b".text",
             b".got.plt", b".dynamic", b".shstrtab"]
    shstr = bytearray()
    name_off = {}
    for n in names:
        name_off[n] = len(shstr)
        shstr.extend(n + b"\0")

    shstr_off = len(image)
    blob = bytearray(image) + shstr
    while len(blob) % 4:
        blob.append(0)
    shoff = len(blob)

    # (name, type, flags, vma, size, link, entsize)
    sections = [
        (b"", 0, 0, 0, 0, 0, 0),
        (b".dynsym", SHT_DYNSYM, SHF_ALLOC, DYNSYM_VMA, 48, 2, 16),
        (b".dynstr", SHT_STRTAB, SHF_ALLOC, DYNSTR_VMA, len(dynstr), 0, 0),
        (b".rel.plt", SHT_REL, SHF_ALLOC, RELPLT_VMA, 8, 1, 8),
        (b".plt", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, PLT_VMA, 12, 0, 0),
        (b".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, TEXT_VMA,
         TEXT_END - TEXT_VMA, 0, 0),
        (b".got.plt", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, GOTPLT_VMA, 4, 0, 0),
        (b".dynamic", SHT_DYNAMIC, SHF_ALLOC | SHF_WRITE, DYNAMIC_VMA,
         len(dyn_blob), 2, 8),
        (b".shstrtab", SHT_STRTAB, 0, 0, len(shstr), 0, 0),
    ]
    assert names[TEXT_SHNDX] == b".text"
    shdrs = bytearray()
    for i, (name, typ, flags, vma, size, link, entsize) in enumerate(sections):
        off = 0 if i == 0 else (shstr_off if name == b".shstrtab" else vma - BASE)
        shdrs.extend(struct.pack(
            "<10I", name_off[name], typ, flags, vma, off, size, link, 0,
            4 if vma else 1, entsize))
    blob.extend(shdrs)

    phdrs = b"".join([
        # PT_LOAD, the whole allocated image, R|W|X
        struct.pack("<8I", 1, 0, BASE, BASE, alloc_end, alloc_end, 0x7, 0x1000),
        # PT_DYNAMIC
        struct.pack("<8I", 2, DYNAMIC_VMA - BASE, DYNAMIC_VMA, DYNAMIC_VMA,
                    len(dyn_blob), len(dyn_blob), 0x6, 4),
    ])
    ehdr = struct.pack(
        "<4s5B7x2H5I6H",
        b"\x7fELF", 1, 1, 1, 0, 0,          # 32-bit, LE, v1, SYSV
        2, 40,                                # ET_EXEC, EM_ARM
        1, START_VMA, 52, shoff, 0x5000200,   # v1, entry, phoff, shoff, flags
        52, 32, len(phdrs) // 32, 40, len(sections), len(sections) - 1)
    blob[0:52] = ehdr
    blob[52:52 + len(phdrs)] = phdrs

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "armuclibcmain_le32")
    with open(out, "wb") as f:
        f.write(bytes(blob))
    print("wrote %s (%d bytes)" % (out, len(blob)))


if __name__ == "__main__":
    main()
