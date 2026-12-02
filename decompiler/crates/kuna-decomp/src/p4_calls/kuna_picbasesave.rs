//! (kuna `picbasesave`) The slot a function keeps its PIC base register in is
//! not a trailing stack argument.
//!
//! MIPS o32 PIC code saves `gp` in the frame right above the outgoing-argument
//! area (`sw gp, N(sp)`, the assembler's `.cprestore N`) and reloads it after
//! every call (`lw gp, N(sp)`). A variadic call that fills the argument area
//! ends exactly at `N`, so the slot is the next trial after the last argument.
//! On the first pass it scores inactive — the write reaches the call, and the
//! reload reads it too. The prologue computes `gp` from literals, so the slot
//! holds a constant, and once the decompiler has folded the reload into that
//! constant the save is a constant store with the call as its only reader:
//! on the next pass upstream's exclusive-reader rule makes it an active
//! argument, and the call prints with one argument more than the format
//! names, the `gp` value — `sprintf(buf, fmt, n, a, b, c, d, n, 0x40a010)`.
//! Ghidra shows the same. A call that leaves a hole before the slot does not:
//! the hole is a no-use trial that ends the parameters.
//!
//! [`saves_pic_base`] names the slot two ways. On MIPS, the slot holds the
//! constant the function's prologue computes into `gp` (`lui gp, %hi; addiu
//! gp, %lo[; addu gp, gp, t9]`, read from the entry's words as `kuna_bejoin`
//! reads them) — the save, whether or not the reload survived. Or the call's
//! stack-slot input, or the `INDIRECT` of it the call leaves, is copied into
//! the processor's PIC base register — `gp` on MIPS; `r2` on 64-bit PowerPC,
//! whose TOC is saved at `40(r1)` / `24(r1)` around a call through a pointer
//! and restored after it. The processor is told by its register set: the
//! function's context has no language id. `checkInputTrialUse` asks before
//! the exclusive-reader verdict and marks the trial no-use; a register trial,
//! a slot neither holding the base's value nor read back into the base
//! register, and every other architecture are upstream's.

use std::rc::Rc;

use kuna_base::address::Address;
use kuna_base::space::{spacetype, RegisterLookup, VarnodeStorage};
use kuna_num::opcodes::OpCode;

use crate::context::{OpId, VarnodeId};
use crate::funcdata::Funcdata;

/// How many words of the prologue the `gp` computation is looked for in.
const PROLOGUE_WORDS: usize = 16;

/// The register PIC code of this processor keeps its base in and restores
/// after a call, told by the register set: MIPS names `gp` beside `t9`,
/// 64-bit PowerPC an 8-byte `r2` beside `ctr`. With it, whether the
/// processor is MIPS.
fn pic_base_register(lookup: &dyn RegisterLookup) -> Option<(VarnodeStorage, bool)> {
    if lookup.probe_register("t9").is_some() {
        return lookup.probe_register("gp").map(|r| (r, true));
    }
    if lookup.probe_register("ctr").is_some() {
        return lookup.probe_register("r2").filter(|r| r.size == 8).map(|r| (r, false));
    }
    None
}

/// The value the MIPS function's prologue computes into `gp`, from the
/// first words at its entry.
fn prologue_gp(data: &Funcdata) -> Option<u64> {
    let entry = data.get_address();
    let space = entry.get_space()?;
    let loader = data.get_arch().loader.as_ref()?;
    let mut buf = vec![0u8; 4 * PROLOGUE_WORDS];
    loader.borrow_mut().load_fill(&mut buf, &Address::new(Rc::clone(space), entry.get_offset())).ok()?;
    let big = space.is_big_endian();
    let words: Vec<u32> = buf
        .chunks_exact(4)
        .map(|b| {
            let b = [b[0], b[1], b[2], b[3]];
            if big {
                u32::from_be_bytes(b)
            } else {
                u32::from_le_bytes(b)
            }
        })
        .collect();
    crate::p4_calls::kuna_bejoin::mips_prologue_gp(entry.get_offset(), &words).map(|(gp, _)| u64::from(gp))
}

/// The constant `vn` is, or is a copy of.
fn constant_of(data: &Funcdata, vn: VarnodeId) -> Option<u64> {
    let v = data.vbank().get(vn)?;
    if v.is_constant() {
        return Some(v.get_offset());
    }
    let op = data.obank().get(v.get_def()?)?;
    if op.code() != OpCode::CPUI_COPY {
        return None;
    }
    let src = data.vbank().get(op.get_in(0)?)?;
    src.is_constant().then(|| src.get_offset())
}

/// Is the stack slot `vn`, an input trial of `call`, the one the function
/// keeps its PIC base register in?
pub fn saves_pic_base(data: &Funcdata, call: OpId, vn: VarnodeId) -> bool {
    let Some(lookup) = data.get_arch().manage().register_lookup() else { return false };
    let Some((base, mips)) = pic_base_register(lookup.as_ref()) else { return false };
    let Some(base_space) = base.space.as_ref().map(|s| s.get_index()) else { return false };
    let Some(v) = data.vbank().get(vn) else { return false };
    if v.get_space().get_type() != spacetype::IPTR_SPACEBASE {
        return false;
    }
    let (addr, size) = (v.get_addr().clone(), v.get_size());
    // The slot holds the prologue's `gp`: the save, whether or not the reload survived.
    if mips && size == 4 {
        if let Some(c) = constant_of(data, vn) {
            if prologue_gp(data) == Some(c) {
                return true;
            }
        }
    }
    // The slot as the call reads it, and as the call leaves it: the INDIRECTs
    // of a call stand right before it.
    let mut slots = vec![vn];
    let mut cur = data.op_previous_op(call);
    while let Some(o) = cur {
        let Some(op) = data.obank().get(o) else { break };
        if op.code() != OpCode::CPUI_INDIRECT {
            break;
        }
        if let Some(out) = op.get_out() {
            if data.vbank().get(out).is_some_and(|w| *w.get_addr() == addr && w.get_size() == size) {
                slots.push(out);
            }
        }
        cur = data.op_previous_op(o);
    }
    let into_base = |reader: OpId| -> bool {
        let Some(op) = data.obank().get(reader) else { return false };
        if op.code() != OpCode::CPUI_COPY {
            return false;
        }
        op.get_out().and_then(|o| data.vbank().get(o)).is_some_and(|o| {
            o.get_space().get_index() == base_space && o.get_offset() == base.offset && o.get_size() == base.size as i32
        })
    };
    trace_slots(data, &slots);
    slots.iter().any(|&s| data.vbank().get(s).is_some_and(|w| w.descend_iter().any(into_base)))
}

/// (kuna) `KUNA_STACKTRIAL_TRACE=1`: a stack slot's definition and readers.
pub fn trace_slots(data: &Funcdata, slots: &[VarnodeId]) {
    if !std::env::var("KUNA_STACKTRIAL_TRACE").is_ok_and(|v| v != "0" && !v.is_empty()) {
        return;
    }
    for &s in slots {
        let Some(w) = data.vbank().get(s) else { continue };
        let def = w.get_def().and_then(|d| data.obank().get(d)).map(|o| {
            let ins: Vec<String> = (0..o.num_input())
                .filter_map(|i| o.get_in(i))
                .filter_map(|v| data.vbank().get(v))
                .map(|v| format!("{}:{:#x}:{}{}", v.get_space().get_name(), v.get_offset(), v.get_size(), if v.is_constant() { "c" } else { "" }))
                .collect();
            format!("{:?}({})", o.code(), ins.join(","))
        });
        let readers: Vec<String> = w
            .descend_iter()
            .filter_map(|r| data.obank().get(r))
            .map(|o| {
                let out = o.get_out().and_then(|v| data.vbank().get(v)).map(|v| format!("{}:{:#x}:{}", v.get_space().get_name(), v.get_offset(), v.get_size()));
                format!("{:?}->{}", o.code(), out.unwrap_or_default())
            })
            .collect();
        eprintln!("[stacktrial]   slot {:#x}: def {:?}, readers {:?}", w.get_offset(), def, readers);
    }
}
