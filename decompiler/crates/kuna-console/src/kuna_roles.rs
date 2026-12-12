//! (kuna) The console half of the role table (`kuna_decomp::kuna_roles`): the
//! whole role of a name, the build point, and the rename questions.
//!
//! **Build point.** [`build`] runs once, at the end of the load, after every
//! load-time naming step: the analysis commit (loader / DWARF symbols, FID,
//! FLIRT, thunk names), the caller's and the firmware passes' function
//! declarations, a store's recall, and the program-scoped directives
//! (`assertions::apply_program_scoped`, which applies the overrides' `function`
//! lines). A driver that never calls it keeps every predicate reading names, as
//! before the table existed.
//!
//! **After the build.** A `function <addr>=<name>` declaration of an entry that
//! already exists (`ConsoleProgram::declare_function`, the path every rename
//! directive takes) pins the entry's role first ([`pin`]) and then changes only
//! its name: no call fixup and no libc declaration is installed for the new name,
//! function-scoped directives keep binding through the name the entry had
//! (`RoleTable::name_before_rename`, read by `assertions::function_seed`), and
//! every lazy predicate keeps answering from the row. A
//! function created after the build (discovered during a decompile, or declared
//! at an address no function held) has no row: its role is computed from the
//! name it was created with, whichever site asks first.

use kuna_base::address::Address;
use kuna_decomp::architecture::Architecture;
use kuna_decomp::fspec::FuncCallSpecs;
use kuna_decomp::kuna_roles::{Role, RoleTable};

use crate::engine::ConsoleProgram;

/// The role a symbol named `name` would get: the decompile-path families
/// ([`Role::of_name`]) and the console ones (format-string family, gettext slot,
/// built-in libc declaration, call fixup).
pub fn role_of_name(arch: &Architecture, name: &str) -> Role {
    let fixups = kuna_analysis::callfixup::target_fixup_map(arch);
    role_with_fixups(arch, &fixups, name)
}

/// [`role_of_name`] under an already-built call-fixup target map.
fn role_with_fixups(arch: &Architecture, fixups: &[(String, String)], name: &str) -> Role {
    let call_fixup = kuna_analysis::callfixup::call_fixup_name_for_function(name, fixups)
        .map(|fixup| {
            arch.pcodeinjectlib
                .base
                .get_payload_id(kuna_decomp::pcodeinject::CALLFIXUP_TYPE, fixup.as_bytes())
        })
        .filter(|&id| id >= 0);
    Role {
        libc_decl: kuna_analysis::protos::libc_declaration_key(name),
        call_fixup,
        ..decompile_role(name)
    }
}

/// The families a decompile reads (the console's format-string ones included),
/// without the declaration-time ones (`libc_decl`, `call_fixup`), which only a
/// `function` declaration reads.
fn decompile_role(name: &str) -> Role {
    use kuna_analysis::formatstring::{apply, kuna_fmtstatic};
    Role {
        variadic_format: apply::classify_variadic_call(name),
        gettext_msgid_slot: kuna_fmtstatic::gettext_msgid_slot(name).and_then(|slot| u8::try_from(slot).ok()),
        ..Role::of_name(name)
    }
}

/// Build the role table: one row per function entry the symbol table maps, from
/// the name the symbol table gives it across scopes. Runs once; a later call
/// leaves the table as it is (a rebuild would read the renamed names).
pub fn build(prog: &mut ConsoleProgram) {
    let arch = prog.arch();
    if arch.kuna_roles.is_built() {
        return;
    }
    let fixups = kuna_analysis::callfixup::target_fixup_map(arch);
    let rows: Vec<(Address, String, Role)> = arch
        .symboltab
        .kuna_function_entries()
        .into_iter()
        .filter_map(|(space, offset)| {
            let space = arch.manage().get_space(i32::try_from(space).ok()?)?;
            let entry = Address::new(std::rc::Rc::clone(space), offset);
            let name = arch.symboltab.function_display_name_across_scopes(&entry)?;
            let role = role_with_fixups(arch, &fixups, &name);
            Some((entry, name, role))
        })
        .collect();
    prog.arch_mut().kuna_roles = std::rc::Rc::new(RoleTable::built(rows));
}

/// The name the entry at `addr` has now: its symbol's, else the placeholder a
/// name-only (`lazyfuncs`) entry is known by.
fn current_name(arch: &Architecture, addr: &Address) -> String {
    arch.symboltab
        .function_display_name_across_scopes(addr)
        .unwrap_or_else(|| arch.name_function(addr))
}

/// The role of the function at `addr`: its row's (whatever it is called now),
/// else the role of the name it has.
pub fn role_at(arch: &Architecture, addr: &Address) -> Role {
    arch.kuna_roles.row_role(addr).unwrap_or_else(|| role_of_name(arch, &current_name(arch, addr)))
}

/// The role of the callee of `fc`, as the console's decompile-path sites read
/// it: the table's answer, else the decompile families of the name it carries.
pub fn of_call(arch: &Architecture, fc: &FuncCallSpecs) -> Role {
    arch.kuna_roles
        .answer(fc.get_entry_address(), fc.get_name())
        .unwrap_or_else(|| decompile_role(fc.get_name()))
}

/// Before renaming the function at `addr` (it exists: a symbol starts there, or a
/// name-only entry does) to `new`: keep its role. Returns whether the table is
/// built, in which case the rename changes the name only. Naming it what it is
/// already called pins nothing.
pub(crate) fn pin(arch: &mut Architecture, addr: &Address, new: &str) -> bool {
    if !arch.kuna_roles.is_built() {
        return false;
    }
    let name = current_name(arch, addr);
    if name == new {
        return true;
    }
    let role = role_at(arch, addr);
    std::rc::Rc::make_mut(&mut arch.kuna_roles).pin(addr, &name, || role)
}

/// Does renaming the function at `addr` from `old` to `new` keep its role, so the
/// rename changes text only? Compares the role at `addr` (its row; `old`'s role
/// when the table has none) with `new`'s, and refuses when a `prototype` line is
/// parked under either name: a pending prototype attaches by name when the
/// function is next loaded under it.
pub fn rename_keeps_role(prog: &ConsoleProgram, addr: &Address, old: &str, new: &str) -> bool {
    if old == new {
        return true;
    }
    let arch = prog.arch();
    let held = arch.kuna_roles.row_role(addr).unwrap_or_else(|| role_of_name(arch, old));
    held == role_of_name(arch, new) && prog.pending_prototype(old).is_none() && prog.pending_prototype(new).is_none()
}
