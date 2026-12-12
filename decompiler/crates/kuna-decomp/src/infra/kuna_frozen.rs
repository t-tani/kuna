//! (kuna `frozen`) A render against a frozen hint state, and what it read.
//!
//! A whole-program batch decompiles functions in address order, and each one
//! reads what the functions before it parked for their callers (the recovered
//! prototypes, return types, element pointers, the synthesized structures), so
//! a function's text depends on where it stands in the run. A driver that wants
//! every function decided against the SAME statements runs two passes: the
//! first parks, the second renders with the stores frozen. This module is the
//! second pass's switch and its read log.
//!
//! Frozen ([`Architecture::kuna_frozen`](crate::architecture::Architecture)), a
//! decompile writes nothing another function's decompile reads:
//!
//! * the driver parks nothing and files nothing in a ledger;
//! * `structsynth` answers a measured layout from the structures already held
//!   and mints none -- a layout nothing held answers leaves its base untyped,
//!   exactly as a mint the factory refuses does;
//! * the decoder's context commits are journalled and rolled back when the
//!   function is done ([`begin_drive`] / [`end_drive`]), so a function decodes
//!   under the context the load left plus its own flow, whichever functions
//!   were decoded before it -- what the engine paints once per image at its
//!   first decode is painted before the first journal opens ([`prepare`]);
//! * a return-type refusal lasts for the function's own drives only.
//!
//! Between the two passes a driver may run a **settling sweep**
//! ([`Architecture::kuna_settle`](crate::architecture::Architecture)): frozen in
//! every respect but one, `structsynth` mints. A function measures its records
//! against the statements it can read, and the first pass decompiled it when
//! only the functions before it had parked theirs; against the finished
//! statements it can measure a layout no structure of the first pass answers,
//! and the frozen pass would leave that base untyped. The sweep decompiles
//! against the finished statements and mints what is missing, so the frozen
//! pass finds a structure for every layout the sweep measured.
//!
//! What the render read from the frozen state is its dependency set: a later
//! run whose state agrees on those keys renders the same function the same way.
//! The driver can list a function's direct callees and the globals it names
//! from the finished `Funcdata`; the log here holds what it cannot: whether a
//! structure lookup ran, and the callees of callees a probe walked.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use crate::architecture::Architecture;

/// What one render read beyond its own callees and globals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReadLog {
    /// Entry offsets of functions a probe asked about that the function does
    /// not call itself (a callee's callee).
    pub entities: BTreeSet<u64>,
    /// A synthesized-structure lookup ran: the answer depends on the whole
    /// `struct_N` set.
    pub structs: bool,
}

/// The log a drive and its per-function context share.
pub type ReadLogHandle = Rc<RefCell<ReadLog>>;

/// Note that the function being decompiled asked about the function at `entry`.
pub fn read_entity(log: &ReadLogHandle, entry: u64) {
    log.borrow_mut().entities.insert(entry);
}

/// Note that a synthesized-structure lookup ran.
pub fn read_structs(log: &ReadLogHandle) {
    log.borrow_mut().structs = true;
}

/// Take what was read since the last call, leaving the log empty.
pub fn take_reads(arch: &Architecture) -> ReadLog {
    std::mem::take(&mut *arch.kuna_reads.borrow_mut())
}

/// Forget the warnings an earlier decompile of the function at `entry`
/// published, before it is decompiled again.
///
/// A drive publishes its warnings into the program-wide comment database and
/// the printer prints every one filed under the function, so without this a
/// second decompile of a function in one process (a convergence redo, a
/// symbol-scoped second pass, a console re-decompile) prints the first one's
/// warnings beside its own, and the text depends on how often the function
/// was decompiled. Ghidra's `IfcDecompile` clears them the same way
/// (`Architecture::clearAnalysis` on a function already processed).
pub fn clear_analysis_warnings(arch: &mut Architecture, entry: &kuna_base::address::Address) {
    use crate::architecture::comment_type::{warning, warningheader};
    arch.commentdb.retain_comments(|c| c.func_addr != *entry || c.tp & (warning | warningheader) == 0);
}

/// Before the first frozen drive: do now what the engine otherwise leaves to
/// the first function it decodes and never repeats -- the image-wide context
/// paints ([`crate::kuna_mipsunaligned::paint`]). Written inside a drive's
/// journal, such a paint is undone with the function's own commits while its
/// once-flag stays set: the first function a process renders would decode
/// under it and every later one without it.
pub fn prepare(arch: &mut Architecture) {
    crate::kuna_mipsunaligned::paint(arch);
}

/// Start one function's frozen decompile: journal the decoder's context writes.
pub fn begin_drive(arch: &Architecture) {
    arch.translate().begin_context_journal();
}

/// End it: undo every context write the function's decode committed.
pub fn end_drive(arch: &Architecture) {
    arch.translate().rollback_context_journal();
}
