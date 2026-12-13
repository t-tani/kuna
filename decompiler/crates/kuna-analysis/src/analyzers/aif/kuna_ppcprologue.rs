//! Keep the leading instructions of an accepted PowerPC frame-opener candidate.
//!
//! gcc schedules a function's first instructions ahead of its frame opener —
//! `rlwinm r5,r5,0x0,0x18,0x16 ; cmpwi cr7,r5,0x3 ; mfspr r0,LR ; stwu r1,-0x10(r1)`
//! — and the gap walk accepts a start only where a trained fingerprint matches,
//! so it lands on the `mfspr` two words into the function and leaves the two
//! words before it to the function in front. A frame opener runs only on entry,
//! so plain fall-through instructions that run into one are that function's
//! own: the entry moves back over them to the first, when the run is bounded by
//! something that is not fall-through code — the start of the executable range,
//! an instruction that does not fall through, an undecodable word (zero fill),
//! or filler. A run longer than [`MAX_LEADING`] words, or one that reaches a
//! call or decoded code that falls into it (a no-return call the walk stopped
//! at), leaves the entry where the fingerprint put it.
use super::{ClaimedCode, FlowKind, GapDecoder, Listing, ProbedInsn};

/// The longest leading run followed; gcc hoists one to three instructions.
const MAX_LEADING: usize = 4;

pub(super) fn prefix(
    decoder: &mut GapDecoder,
    listing: &Listing,
    claimed: &ClaimedCode,
    entry: u64,
) -> Option<u64> {
    let opener = decoder.probe(entry)?;
    if entry & 3 != 0 || !is_frame_opener(&*opener) {
        return None;
    }
    let mut start = entry;
    loop {
        let Some(at) = start.checked_sub(4) else { break };
        if !decoder.in_exec(at) {
            break;
        }
        let Some(insn) = decoder.probe(at) else { break };
        if insn.fall_through != Some(start) || is_filler(&*insn) {
            break;
        }
        let decoded = !listing.is_undefined(at)
            || claimed.overlaps(at, at + 3)
            || listing.function_at(at).is_some();
        if decoded
            || insn.is_call
            || insn.kind != FlowKind::Fallthrough
            || !insn.flows.is_empty()
            || entry - at > 4 * MAX_LEADING as u64
        {
            return None;
        }
        start = at;
    }
    (start != entry).then_some(start)
}

/// `mfspr rX,LR` or `stwu r1,-N(r1)`: a PowerPC frame opener, as SLEIGH prints it.
fn is_frame_opener(insn: &ProbedInsn) -> bool {
    match insn.mnemonic.as_ref() {
        "mfspr" => insn.operands.ends_with(",LR"),
        "stwu" => insn.operands.starts_with("r1,-") && insn.operands.ends_with("(r1)"),
        _ => false,
    }
}

/// Alignment filler between functions (`ori r0,r0,0`, printed `nop`).
fn is_filler(insn: &ProbedInsn) -> bool {
    insn.mnemonic.as_ref() == "nop"
}

#[cfg(test)]
mod tests {
    use super::{is_filler, is_frame_opener, FlowKind, ProbedInsn};

    fn insn(mnemonic: &str, operands: &str) -> ProbedInsn {
        ProbedInsn {
            len: 4,
            encoded_len: 4,
            kind: FlowKind::Fallthrough,
            is_call: false,
            is_terminal: false,
            fall_through: Some(4),
            post_call_branches: false,
            call_count: 0,
            flows: Vec::new(),
            mnemonic: mnemonic.into(),
            operands: operands.to_string(),
            reusable: None,
        }
    }

    #[test]
    fn frame_openers_are_the_link_register_read_and_the_frame_push() {
        assert!(is_frame_opener(&insn("mfspr", "r0,LR")));
        assert!(is_frame_opener(&insn("mfspr", "r12,LR")));
        assert!(is_frame_opener(&insn("stwu", "r1,-0x10(r1)")));
        assert!(is_frame_opener(&insn("stwu", "r1,-0x1000(r1)")));
        for (m, o) in [
            ("mfspr", "r0,CTR"),
            ("mtspr", "LR,r0"),
            ("stwu", "r31,-0x10(r1)"),
            ("stwu", "r1,0x10(r1)"),
            ("stw", "r1,-0x10(r1)"),
            ("rlwinm", "r5,r5,0x0,0x18,0x16"),
            ("cmpwi", "cr7,r5,0x3"),
        ] {
            assert!(!is_frame_opener(&insn(m, o)), "{m} {o}");
        }
    }

    #[test]
    fn only_nop_is_filler() {
        assert!(is_filler(&insn("nop", "")));
        assert!(!is_filler(&insn("ori", "r0,r0,0x1")));
        assert!(!is_filler(&insn("cmpwi", "cr7,r5,0x3")));
    }
}
