//! (kuna `dynstackargs`) The stack arguments of a call the runtime-sized stack
//! reaches.
//!
//! A stack argument is found by position: `Heritage::guardCalls` places a
//! trial at each stack slot the caller wrote above the call's stack pointer,
//! which needs that pointer as a constant offset from the function's frame
//! (`FuncCallSpecs::spacebase_offset`). A VLA or an `alloca` (`sub esp, eax`),
//! and the `and esp, -16` of a realigned `main`, move the stack pointer by a
//! run-time amount: from there on the pointer is a value, not an offset, the
//! placeholder never resolves, and every call it reaches gets no stack trial
//! at all. The pushes stay as stores through an `esp`-typed local and the
//! call renders without arguments:
//!
//! ```text
//!   *(int4 *)&v3[v2 + -0xc] = a0;
//!   *(int4 *)&v3[v2 + -0x10] = (int4)v3 + v2;
//!   h();                                  // was h(buf, n)
//! ```
//!
//! Upstream Ghidra shares the limitation; IDA reads the pushes relative to the
//! call. So does this: the stack pointer live at the call is a value `V`, and
//! the store at `V + c` (c ≥ 0, a whole slot, in the call's own block, after
//! the previous call) is the argument at slot `c` — the same relation
//! `guardCalls` reads off the frame when the offset is known, anchored at the
//! call instead. The slots taken are the contiguous run from slot 0 (the
//! first argument of every stack convention sits at the call's stack
//! pointer), below what the callee's own code reads when that is measured
//! ([`crate::p4_calls::kuna_calleestackargs`]).
//!
//! Two shapes of call take them, after `ActionActiveParam` has settled every
//! trial list:
//!
//! - an unlocked callee (the active-input recovery found no stack trial): the
//!   stored values are appended to the call's inputs in slot order, exactly
//!   as `buildInputFromTrials` appends used stack trials, and the stores go;
//! - a declared callee with stack parameters (`strcpy(dst, src)` from a libc
//!   header): `ActionFuncLink` gave each stack parameter a `LOAD` of
//!   `V + c` the heritage could not resolve; the load is replaced by the value
//!   stored at that slot, and load and store go.
//!
//! A call whose stack offset is known never reaches either arm, and neither
//! does one whose stack pointer is a single root -- the frame's spacebase or
//! a value of the stack-pointer register the function entered with or carried
//! (an input, an `INDIRECT` across a call, a merge, a copy) -- plus a
//! constant: that is the frame's own case, resolved or not yet (the stage
//! tests decompile with the offset still unknown at this point, and reading
//! the pushes there would double the frame's own reading). The runtime-sized
//! stack has a second term (the `sub esp, eax` amount) or a root the
//! register's own arithmetic defined (`and esp, -16`) in its sum.
//! A function without a runtime-sized stack is untouched, and so is every
//! function under a register convention (x86-64, ARM, MIPS): the relation is
//! a stack convention's, where slot 0 is at the call's stack pointer; a
//! register convention reaches the stack only past a full register file, and
//! reading its tail off the call hands a variadic call the frame saves above
//! it ([`stack_convention`]).

use std::collections::BTreeMap;

use kuna_base::address::Address;
use kuna_base::space::spacetype;
use kuna_base::types::int4;
use kuna_num::opcodes::OpCode;

use crate::context::{OpId, VarnodeId};
use crate::fspec::OFFSET_UNKNOWN;
use crate::funcdata::Funcdata;

/// At most this many slots are read off one call.
const MAX_SLOTS: i64 = 16;

/// A pointer as a sum: the non-constant terms it is built from, sorted, and
/// the constant. `INT_ADD` / `PTRADD` / `PTRSUB` trees are flattened through
/// copies and casts, so `esp0 - N + 8` spelled as `(esp0 + 8) + (-N)` at one
/// access and as `(esp0 + (-N)) + 8` at another is the same sum — the shape a
/// compiler leaves after a VLA, where every access rebuilds `base + size`.
fn affine(data: &Funcdata, vn: VarnodeId) -> (Vec<VarnodeId>, i64) {
    let mut roots = Vec::new();
    let mut off = 0i64;
    let mut budget = 64usize;
    flatten(data, vn, &mut roots, &mut off, &mut budget);
    roots.sort_unstable();
    (roots, off)
}

fn flatten(data: &Funcdata, vn: VarnodeId, roots: &mut Vec<VarnodeId>, off: &mut i64, budget: &mut usize) {
    if *budget == 0 {
        roots.push(vn);
        return;
    }
    *budget -= 1;
    if let Some(c) = constant(data, Some(vn)) {
        *off = off.wrapping_add(c);
        return;
    }
    let Some(op) = data.vbank().get(vn).and_then(|v| v.get_def()).and_then(|d| data.obank().get(d)) else {
        roots.push(vn);
        return;
    };
    match op.code() {
        OpCode::CPUI_COPY | OpCode::CPUI_CAST => match op.get_in(0) {
            Some(a) => flatten(data, a, roots, off, budget),
            None => roots.push(vn),
        },
        OpCode::CPUI_INT_ADD => match (op.get_in(0), op.get_in(1)) {
            (Some(a), Some(b)) => {
                flatten(data, a, roots, off, budget);
                flatten(data, b, roots, off, budget);
            }
            _ => roots.push(vn),
        },
        OpCode::CPUI_INT_SUB => match (op.get_in(0), constant(data, op.get_in(1))) {
            (Some(a), Some(c)) => {
                *off = off.wrapping_sub(c);
                flatten(data, a, roots, off, budget);
            }
            _ => roots.push(vn),
        },
        OpCode::CPUI_PTRSUB => match (op.get_in(0), constant(data, op.get_in(1))) {
            (Some(a), Some(c)) => {
                *off = off.wrapping_add(c);
                flatten(data, a, roots, off, budget);
            }
            _ => roots.push(vn),
        },
        OpCode::CPUI_PTRADD => match (op.get_in(0), op.get_in(1), constant(data, op.get_in(2))) {
            (Some(a), Some(i), Some(sz)) => match constant(data, Some(i)) {
                Some(c) => {
                    *off = off.wrapping_add(c.wrapping_mul(sz));
                    flatten(data, a, roots, off, budget);
                }
                None if sz == 1 => {
                    flatten(data, a, roots, off, budget);
                    flatten(data, i, roots, off, budget);
                }
                None => roots.push(vn),
            },
            _ => roots.push(vn),
        },
        _ => roots.push(vn),
    }
}

/// Does the stack-pointer value `vn` trace back, through the copies, merges
/// and `INDIRECT`s that carry a value, to the one the function entered with,
/// at one constant distance? A value an arithmetic op defined on the way
/// (`sub esp, eax`, `and esp, -16`) is the runtime-sized stack; a merge whose
/// arms arrive at different depths is one the frame cannot place either, and
/// the pushes are read off the call as for any other.
fn frame_relative(data: &Funcdata, vn: VarnodeId) -> bool {
    entry_offset(data, vn, &mut Vec::new()).is_some()
}

/// The constant distance from the stack pointer the function entered with to
/// `vn`, or `None` when something other than a carried value and a constant
/// lies between.
fn entry_offset(data: &Funcdata, vn: VarnodeId, seen: &mut Vec<VarnodeId>) -> Option<i64> {
    if seen.contains(&vn) || seen.len() > 64 {
        return None;
    }
    seen.push(vn);
    let v = data.vbank().get(vn)?;
    if v.is_input() {
        return Some(0);
    }
    let op = data.obank().get(v.get_def()?)?;
    match op.code() {
        OpCode::CPUI_INDIRECT | OpCode::CPUI_COPY | OpCode::CPUI_CAST => entry_offset(data, op.get_in(0)?, seen),
        OpCode::CPUI_MULTIEQUAL => {
            let mut common = None;
            for i in 0..op.num_input() {
                let got = entry_offset(data, op.get_in(i)?, seen)?;
                match common {
                    None => common = Some(got),
                    Some(c) if c == got => {}
                    Some(_) => return None,
                }
            }
            common
        }
        OpCode::CPUI_INT_ADD | OpCode::CPUI_PTRSUB => {
            let c = constant(data, op.get_in(1))?;
            Some(entry_offset(data, op.get_in(0)?, seen)?.wrapping_add(c))
        }
        OpCode::CPUI_INT_SUB => {
            let c = constant(data, op.get_in(1))?;
            Some(entry_offset(data, op.get_in(0)?, seen)?.wrapping_sub(c))
        }
        _ => None,
    }
}

/// A constant varnode's value, sign-extended from its size.
fn constant(data: &Funcdata, vn: Option<VarnodeId>) -> Option<i64> {
    let v = data.vbank().get(vn?)?;
    if !v.is_constant() {
        return None;
    }
    let bits = 8 * v.get_size().min(8) as u32;
    let raw = v.get_offset();
    Some(if bits >= 64 { raw as i64 } else { ((raw << (64 - bits)) as i64) >> (64 - bits) })
}

/// The stack pointer's value live at `call`: the last write to it in the
/// call's block, else the input of the call's own `INDIRECT` on it.
/// The stack pointer's value live at the call instruction: the last write
/// to it before that instruction in the call's block (the instruction's own
/// push of the return address is not it), else the input of the call's own
/// `INDIRECT` on it.
fn stack_pointer_at(data: &Funcdata, call: OpId, sp: &Address, sp_size: int4) -> Option<VarnodeId> {
    let is_sp = |vn: VarnodeId| {
        data.vbank().get(vn).is_some_and(|v| v.get_addr() == sp && v.get_size() == sp_size)
    };
    let call_addr = data.obank().get(call)?.get_addr().clone();
    let mut cur = data.op_previous_op(call);
    while let Some(o) = cur {
        let op = data.obank().get(o)?;
        if *op.get_addr() != call_addr {
            if let Some(out) = op.get_out() {
                if is_sp(out) {
                    return Some(out);
                }
            }
        }
        cur = data.op_previous_op(o);
    }
    // No write in the block: the value the call's own `INDIRECT` (or the
    // solver's rewrite of it) reads, stepped back over the instruction's own
    // push of the return address when that op is still there.
    let before_instruction = |mut vn: VarnodeId| {
        for _ in 0..4 {
            let Some(op) = data.vbank().get(vn).and_then(|v| v.get_def()).and_then(|d| data.obank().get(d)) else { break };
            if *op.get_addr() != call_addr || !matches!(op.code(), OpCode::CPUI_INT_ADD | OpCode::CPUI_INT_SUB | OpCode::CPUI_COPY) {
                break;
            }
            match op.get_in(0).filter(|&v| is_sp(v)) {
                Some(prev) => vn = prev,
                None => break,
            }
        }
        vn
    };
    data.vbank()
        .iter_loc_size_addr(sp_size, sp)
        .find_map(|vn| {
            let def = data.vbank().get(vn)?.get_def()?;
            let op = data.obank().get(def)?;
            if *op.get_addr() != call_addr {
                return None;
            }
            match op.code() {
                OpCode::CPUI_INDIRECT | OpCode::CPUI_INT_ADD | OpCode::CPUI_COPY => op.get_in(0).filter(|&v| is_sp(v)),
                _ => None,
            }
        })
        .map(before_instruction)
}

/// How many blocks back a store is looked for: the call's own, then its sole
/// predecessors (an argument stored ahead of a condition the call sits under).
const MAX_BLOCKS: usize = 4;

/// The stores at `V + c` before the call — in its block and, through sole
/// predecessors, the blocks that dominate it — after the previous call:
/// slot → `(store op, value)`, the last store of a slot winning.
fn slot_stores(data: &Funcdata, call: OpId, root: &[VarnodeId], base: i64, slot: i64) -> BTreeMap<i64, (OpId, VarnodeId)> {
    let mut out: BTreeMap<i64, (OpId, VarnodeId)> = BTreeMap::new();
    let Some(mut block) = data.obank().get(call).and_then(|o| o.get_parent()) else { return out };
    let mut cur = data.op_previous_op(call);
    let mut blocks = 1;
    loop {
        let Some(o) = cur else {
            // The block is exhausted: on to its sole predecessor.
            if blocks >= MAX_BLOCKS || data.bblocks_ref().block(block).size_in() != 1 {
                break;
            }
            block = data.bblocks_ref().block(block).get_in(0);
            blocks += 1;
            cur = data.bb_op_tail(block);
            continue;
        };
        let Some(op) = data.obank().get(o) else { break };
        match op.code() {
            OpCode::CPUI_CALL | OpCode::CPUI_CALLIND => break,
            OpCode::CPUI_STORE => {
                if let (Some(ptr), Some(val)) = (op.get_in(1), op.get_in(2)) {
                    let (r, k) = affine(data, ptr);
                    let c = k - base;
                    let size = data.vbank().get(val).map_or(0, |v| i64::from(v.get_size()));
                    if r == root && c >= 0 && c % slot == 0 && c < MAX_SLOTS * slot && (size == slot || size == 2 * slot) {
                        out.entry(c).or_insert((o, val));
                    }
                }
            }
            _ => {}
        }
        cur = data.op_previous_op(o);
    }
    out
}

/// Is the per-call trace on (`KUNA_DYNSTACK_TRACE=1`)?
fn trace() -> bool {
    std::env::var("KUNA_DYNSTACK_TRACE").is_ok_and(|v| v != "0" && !v.is_empty())
}

/// Does the default convention put a function's first pointer-wide argument
/// on the stack (`__cdecl`, `__stdcall`), so that every argument of a call
/// sits at the call's stack pointer? A register convention (x86-64, ARM,
/// MIPS) reaches the stack only past a full register file.
pub(crate) fn stack_convention(data: &Funcdata) -> bool {
    use crate::dtype::TypeFactory as _;
    let glb = data.get_arch();
    let (Some(model), Some(types)) = (glb.default_fp(), glb.types_rc()) else { return false };
    let Ok(word) = types.get_base(types.get_size_of_pointer(), crate::dtype::type_metatype::TYPE_UINT) else {
        return false;
    };
    let mut pieces = crate::fspec::PrototypePieces::default();
    pieces.outtype = types.get_type_void().ok();
    pieces.intypes.push(word);
    pieces.innames.push("a0".to_string());
    pieces.first_var_arg_slot = -1;
    let mut res = Vec::new();
    if model.assign_parameter_storage(&pieces, &mut res, true, types.as_ref(), glb.manage()).is_err() {
        return false;
    }
    res.get(1).and_then(|p| p.addr.get_space()).is_some_and(|s| s.get_type() == spacetype::IPTR_SPACEBASE)
}

/// Recover the stack arguments of every call whose stack offset the frame
/// could not give. Returns how many calls changed.
pub fn apply(data: &mut Funcdata) -> int4 {
    // The relation read off the call -- slot 0 at its stack pointer -- is a
    // stack convention's. A register convention's stack tail (x86-64 varargs
    // past six registers) is not anchored there, and reading one would hand
    // a call the frame saves above it.
    if !stack_convention(data) {
        return 0;
    }
    let mut changed = 0;
    for idx in 0..data.num_calls() {
        let (call, spacebase) = {
            let fc = data.get_call_specs(idx);
            if trace() {
                eprintln!(
                    "[dynstackargs] call {} offset={:#x} active={} locked={}",
                    data.obank().get(fc.get_op()).map(|o| o.get_addr().get_offset()).unwrap_or(0),
                    fc.get_spacebase_offset(),
                    fc.is_input_active(),
                    fc.proto().is_input_locked()
                );
            }
            if fc.get_spacebase_offset() != OFFSET_UNKNOWN || fc.is_input_active() {
                continue;
            }
            let Some(spacebase) = fc.proto().get_spacebase().cloned() else { continue };
            (fc.get_op(), spacebase)
        };
        if data.obank().get(call).is_none_or(|o| o.is_dead() || o.code() != OpCode::CPUI_CALL) {
            continue;
        }
        let Ok(sp) = spacebase.get_spacebase(0) else { continue };
        let Some(sp_space) = sp.space.clone() else { continue };
        let sp_addr = Address::new(sp_space, sp.offset);
        let sp_size = sp.size as int4;
        let Some(v) = stack_pointer_at(data, call, &sp_addr, sp_size) else {
            if trace() {
                eprintln!("[dynstackargs]   no stack pointer value at the call");
            }
            continue;
        };
        let (root, base) = affine(data, v);
        // A stack pointer the frame did resolve -- or could: one root that is
        // the frame's spacebase or a stack-pointer value that traces back to
        // the one the function entered with ([`frame_relative`]) -- is not this
        // module's case. The runtime-sized stack has a second term (the `sub
        // esp, eax` amount) or a root the register's own arithmetic defined
        // (`and esp, -16`, a `sub esp, eax` the flattening could not open) in
        // its sum.
        if root.len() == 1
            && data.vbank().get(root[0]).is_some_and(|r| {
                r.get_space().get_type() == spacetype::IPTR_SPACEBASE
                    || (*r.get_addr() == sp_addr && r.get_size() == sp_size && frame_relative(data, root[0]))
            })
        {
            if trace() {
                eprintln!("[dynstackargs]   stack pointer is frame-relative ({base})");
            }
            continue;
        }
        let slot = i64::from(sp_size);
        let stores = slot_stores(data, call, &root, base, slot);
        if trace() {
            let roots: Vec<String> = root
                .iter()
                .filter_map(|&r| data.vbank().get(r))
                .map(|r| format!("{}:{:#x}:{}", r.get_space().get_name(), r.get_offset(), r.get_size()))
                .collect();
            eprintln!("[dynstackargs]   roots {roots:?} base {base} stores at slots {:?}", stores.keys().collect::<Vec<_>>());
        }
        if stores.is_empty() {
            continue;
        }
        let bound = data.get_call_specs(idx).callee_stack_arg_bytes().map(|a| i64::from(a.bound));
        let locked = data.get_call_specs(idx).proto().is_input_locked();
        let variadic = data.get_call_specs(idx).is_dotdotdot();
        // A declared list: its stack parameters first; a `...` goes on to the
        // slots past them, an unlocked list starts at slot 0.
        let mut next = 0;
        if locked {
            let (declared, end) = replace_declared_loads(data, call, &root, base, &stores);
            changed += declared;
            if !variadic {
                continue;
            }
            next = end;
        }
        // The contiguous run from `next`, below what the callee reads.
        let mut taken: Vec<(i64, OpId, VarnodeId)> = Vec::new();
        while let Some(&(store, val)) = stores.get(&next) {
            if bound.is_some_and(|b| next >= b) {
                break;
            }
            let size = data.vbank().get(val).map_or(slot, |v| i64::from(v.get_size()));
            taken.push((next, store, val));
            next += size;
        }
        if taken.is_empty() {
            continue;
        }
        let Some(op) = data.obank().get(call) else { continue };
        let mut inputs: Vec<VarnodeId> = (0..op.num_input()).filter_map(|i| op.get_in(i)).collect();
        let mut storage: Vec<(Address, int4)> = data.get_call_specs(idx).final_input_storage().to_vec();
        for &(c, _, val) in &taken {
            inputs.push(val);
            let size = data.vbank().get(val).map_or(sp_size, |v| v.get_size());
            storage.push((Address::new(std::rc::Rc::clone(&spacebase), c as u64), size));
        }
        if data.op_set_all_input(call, &inputs).is_err() {
            continue;
        }
        for &(_, store, _) in &taken {
            data.op_destroy(store);
        }
        data.get_call_specs_mut(idx).set_final_input_storage(storage);
        changed += 1;
    }
    changed
}

/// A declared callee's stack parameters arrive as `LOAD`s of `V + c`
/// (`ActionFuncLink`'s `opStackLoad`); each one whose slot the caller stored
/// takes the stored value instead. Returns `(1 if any changed, the slot past
/// the highest declared stack parameter)` — where a `...` tail begins.
fn replace_declared_loads(
    data: &mut Funcdata,
    call: OpId,
    root: &[VarnodeId],
    base: i64,
    stores: &BTreeMap<i64, (OpId, VarnodeId)>,
) -> (int4, i64) {
    let mut swaps: Vec<(int4, OpId, VarnodeId, OpId)> = Vec::new();
    let mut end: i64 = 0;
    {
        let Some(op) = data.obank().get(call) else { return (0, 0) };
        for i in 1..op.num_input() {
            let Some(vn) = op.get_in(i) else { continue };
            let Some(load) = data.vbank().get(vn).and_then(|v| v.get_def()) else { continue };
            let Some(lop) = data.obank().get(load) else { continue };
            if lop.code() != OpCode::CPUI_LOAD {
                continue;
            }
            let Some(ptr) = lop.get_in(1) else { continue };
            let (r, k) = affine(data, ptr);
            if r != root {
                continue;
            }
            let c = k - base;
            let lsize = data.vbank().get(vn).map_or(0, |v| i64::from(v.get_size()));
            if c >= 0 {
                end = end.max(c + lsize);
            }
            let Some(&(store, val)) = stores.get(&c) else { continue };
            if data.vbank().get(val).map_or(-1, |v| i64::from(v.get_size())) != lsize {
                continue;
            }
            swaps.push((i, load, val, store));
        }
    }
    if swaps.is_empty() {
        return (0, end);
    }
    for &(slot, load, val, store) in &swaps {
        if data.op_set_input(call, val, slot).is_err() {
            return (0, end);
        }
        let lone = data.obank().get(load).and_then(|o| o.get_out()).is_some_and(|out| {
            data.vbank().get(out).is_some_and(|v| v.has_no_descend())
        });
        if lone {
            data.op_destroy(load);
        }
        data.op_destroy(store);
    }
    (1, end)
}
