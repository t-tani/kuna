//! (kuna `freshstackarg`) A stack slot an earlier call consumed is not this
//! call's argument.
//!
//! The outgoing-argument area at the bottom of a frame belongs to whichever
//! callee is running: a `__cdecl` callee owns its incoming arguments and may
//! write them, and a compiler never leaves a later call's argument in a slot
//! an earlier call takes — it stores each call's stack arguments after the
//! previous call returns (GCC expands them with the call itself). A slot that
//! was last written before an earlier call *whose argument area holds it*
//! therefore carries a stale push, never an argument the later call reads.
//! The active-input trial for such a slot still scores as a write that
//! reaches the call unread, so an undeclared callee gained them: uhttpd's
//! `blobmsg_add_field(buf, 3, name, data, len + 1, v21, v9, v22)` — five
//! real arguments and three stale slots, the last two a return-value web the
//! extra positions alone kept alive, printed as twin variables assigned in
//! tandem on every path.
//!
//! A slot the earlier call did NOT take is a push for this call made ahead of
//! it: `FormatMessageA(0x1300, 0, GetLastError(), 0, &buf, 0, 0)` pushes its
//! last four arguments, calls `GetLastError` (no stack arguments), then pushes
//! the first three. So an intervening call makes a slot stale only when the
//! slot lies in that call's own argument area ([`consumes`]): a declared
//! callee's stack parameters, a measured callee's stack-argument extent
//! (`calleeargs`), and an unknown one — a variadic callee, one whose extent
//! nothing states — takes everything above its stack pointer.
//!
//! The verdict is given where upstream's scoring would have made the trial
//! active (`checkInputTrialUse`'s ancestor walk said the write reaches the
//! call unread and nothing else uses it): a value the function also uses --
//! an object's field, read through the pointer the function passes -- stays
//! the inactive trial it was, and keeps its local.
//!
//! The rule is a stack convention's (`kuna_dynstackargs::stack_convention`):
//! under a register convention the outgoing area is small and upstream's
//! trial scoring stands (cvs's x86-64 `main` merged its locals differently
//! with the rule on).
//!
//! [`fresh_for`] walks back from the call through the blocks that dominate
//! it to the slot's definition; a `CALL` / `CALLIND` on the way that consumes
//! the slot makes it stale. A definition that is a merge is fresh when every
//! arm's value is: written in the arm with no consuming call after it (or,
//! through one more merge, the same). A write the walk cannot see — in a
//! block that does not dominate the call, or past the budget — keeps the
//! upstream verdict.

use kuna_base::space::spacetype;
use kuna_num::opcodes::OpCode;

use crate::context::{BlockId, OpId, VarnodeId};
use crate::fspec::OFFSET_UNKNOWN;
use crate::funcdata::Funcdata;

/// How many dominating blocks the walk crosses.
const MAX_BLOCKS: usize = 8;
/// How many merges a definition may be behind.
const MAX_MERGE_DEPTH: usize = 2;

/// Is the stack slot `vn` (a call input trial of `call`) written for that
/// call — after every call on the way that takes the slot as its own argument?
pub fn fresh_for(data: &Funcdata, call: OpId, vn: VarnodeId) -> bool {
    let Some(def) = data.vbank().get(vn).and_then(|v| v.get_def()) else { return true };
    let Some(mut block) = data.obank().get(call).and_then(|o| o.get_parent()) else { return true };
    let mut cur = data.op_previous_op(call);
    let mut blocks = 1;
    loop {
        let Some(o) = cur else {
            if blocks >= MAX_BLOCKS {
                return true;
            }
            let Some(idom) = data.bblocks_ref().block(block).get_immed_dom() else { return true };
            if idom == block {
                return true;
            }
            block = idom;
            blocks += 1;
            cur = data.bb_op_tail(block);
            continue;
        };
        if o == def {
            return merge_is_fresh(data, def, vn, 0);
        }
        let Some(op) = data.obank().get(o) else { return true };
        if matches!(op.code(), OpCode::CPUI_CALL | OpCode::CPUI_CALLIND) && consumes(data, o, vn) {
            return false;
        }
        cur = data.op_previous_op(o);
    }
}

/// Does the call `call` take the stack slot `vn` as one of its own arguments,
/// or give it back? A declared callee's stack parameters say exactly what it
/// takes; a callee whose stack-argument extent was measured (`calleeargs`)
/// takes the bytes up to it; a variadic callee, one with no stated extent, or
/// a call at an unknown stack offset takes everything above its stack pointer.
/// And whatever the callee took, a slot below the level the stack pointer
/// returns to once the call is cleaned up -- the callee's pop, the caller's
/// `add esp, N` right after -- was released: GCC's alignment pushes (`push
/// eax; push eax; push 0xa; push edi; call strchr; add esp, 0x10`) are nobody's
/// argument, and a later call at the same depth finds them above its stack
/// pointer.
fn consumes(data: &Funcdata, call: OpId, vn: VarnodeId) -> bool {
    let Some(idx) = data.get_call_specs_index(call) else { return true };
    let fc = data.get_call_specs(idx);
    let sp = fc.get_spacebase_offset();
    if sp == OFFSET_UNKNOWN {
        return true;
    }
    let Some(v) = data.vbank().get(vn) else { return true };
    let spc = v.get_space();
    let bits = u32::from(spc.get_addr_size()) * 8;
    // The slot in the callee's frame (`FuncCallSpecs::hasEffectTranslate`).
    let mut r = spc.wrap_offset(v.get_offset().wrapping_sub(sp)) as i64;
    if bits < 64 && r >= 1i64 << (bits - 1) {
        r -= 1i64 << bits;
    }
    let size = i64::from(v.get_size());
    if r >= 0 && r < released_after(data, call, idx) {
        return true;
    }
    if fc.proto().is_input_locked() && !fc.proto().is_dotdotdot() {
        let proto = fc.proto();
        return (0..proto.num_params()).filter_map(|i| proto.get_param(i)).any(|p| {
            let a = p.get_address();
            a.get_space().is_some_and(|s| s.get_type() == spacetype::IPTR_SPACEBASE)
                && r < a.get_offset() as i64 + i64::from(p.get_size())
                && a.get_offset() as i64 >= 0
                && (a.get_offset() as i64) < r + size
        });
    }
    match fc.callee_stack_arg_bytes() {
        // The measured extent counts from the first stack argument, past the
        // return address (the `4 +` of the trial bound).
        Some(args) => r < 4 + i64::from(args.bound) && r + size > 4,
        None => r >= 0,
    }
}

/// The bytes above the call's stack pointer the stack gives back once the call
/// at index `idx` returns: what its callee pops past the return address
/// (`extrapop`), plus what the caller adds to the stack pointer in the straight
/// line after the call, before the next call or branch.
fn released_after(data: &Funcdata, call: OpId, idx: i32) -> i64 {
    let fc = data.get_call_specs(idx);
    let Some(stack) = data.get_arch().manage().get_stack_space() else { return 0 };
    let Ok(sp) = stack.get_spacebase(0) else { return 0 };
    let mut released = 0i64;
    let extrapop = fc.get_extra_pop();
    if extrapop != crate::fspec::EXTRAPOP_UNKNOWN {
        released = released.max(i64::from(extrapop) - i64::from(sp.size));
    }
    let mut cur = next_in_block(data, call);
    while let Some(o) = cur {
        let Some(op) = data.obank().get(o) else { break };
        match op.code() {
            OpCode::CPUI_CALL
            | OpCode::CPUI_CALLIND
            | OpCode::CPUI_BRANCH
            | OpCode::CPUI_CBRANCH
            | OpCode::CPUI_BRANCHIND
            | OpCode::CPUI_RETURN => break,
            OpCode::CPUI_INT_ADD => {
                let base = op.get_in(0).and_then(|i| data.vbank().get(i));
                let step = op.get_in(1).and_then(|i| data.vbank().get(i));
                if let (Some(base), Some(step)) = (base, step) {
                    let on_sp = base.get_space().get_index() == sp.space.as_ref().map_or(-1, |s| s.get_index())
                        && base.get_offset() == sp.offset
                        && u32::try_from(base.get_size()).ok() == Some(sp.size);
                    if on_sp && step.is_constant() {
                        let bits = 8 * step.get_size();
                        let mut c = step.get_offset() as i64;
                        if bits < 64 && c >= 1i64 << (bits - 1) {
                            c -= 1i64 << bits;
                        }
                        if c > 0 {
                            released += c;
                        }
                    }
                }
            }
            _ => {}
        }
        cur = next_in_block(data, o);
    }
    released
}

/// A `MULTIEQUAL` definition is fresh when each input is written in its own
/// block with no consuming call after it; any other definition is fresh here
/// (the walk to it saw no such call).
fn merge_is_fresh(data: &Funcdata, def: OpId, vn: VarnodeId, depth: usize) -> bool {
    let Some(op) = data.obank().get(def) else { return true };
    if op.code() != OpCode::CPUI_MULTIEQUAL {
        return true;
    }
    if depth >= MAX_MERGE_DEPTH {
        return true;
    }
    let Some(join) = op.get_parent() else { return true };
    let inputs: Vec<VarnodeId> = (0..op.num_input()).filter_map(|i| op.get_in(i)).collect();
    inputs.iter().enumerate().all(|(i, &input)| {
        let arm = data.bblocks_ref().block(join).get_in(i as i32);
        let Some(idef) = data.vbank().get(input).and_then(|v| v.get_def()) else { return true };
        let Some(iop) = data.obank().get(idef) else { return true };
        if iop.get_parent() != Some(arm) {
            // Written further up: fresh if nothing in the arm consumes it.
            return !block_consumes(data, arm, vn);
        }
        if iop.code() == OpCode::CPUI_MULTIEQUAL {
            return merge_is_fresh(data, idef, vn, depth + 1);
        }
        // From the definition to the end of its block, no consuming call.
        let mut cur = next_in_block(data, idef);
        while let Some(o) = cur {
            if is_call(data, o) && consumes(data, o, vn) {
                return false;
            }
            cur = next_in_block(data, o);
        }
        true
    })
}

/// The op after `o` in its block.
fn next_in_block(data: &Funcdata, o: OpId) -> Option<OpId> {
    data.obank().get(o)?.basic_neighbours().1
}

fn is_call(data: &Funcdata, o: OpId) -> bool {
    data.obank().get(o).is_some_and(|x| matches!(x.code(), OpCode::CPUI_CALL | OpCode::CPUI_CALLIND))
}

/// Does block `b` contain a call that takes the slot `vn`?
fn block_consumes(data: &Funcdata, b: BlockId, vn: VarnodeId) -> bool {
    let mut cur = data.bb_op_head(b);
    while let Some(o) = cur {
        if is_call(data, o) && consumes(data, o, vn) {
            return true;
        }
        cur = next_in_block(data, o);
    }
    false
}
