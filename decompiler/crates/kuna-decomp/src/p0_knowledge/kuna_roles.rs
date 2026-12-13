//! (kuna) Roles — what the analysis's name tests answer for a function, resolved
//! once into an address-keyed table so analysis reads roles, never names.
//!
//! Every lazy name predicate the decompile path used to evaluate on a callee's
//! *current* name (`is_known_noreturn_name`, the `arraysize` call table, the
//! callback slot table, `contains("scanf")`, ...) is one field of [`Role`]. The
//! console builds a [`RoleTable`] at a defined point of the load
//! (`kuna_console::kuna_roles::build`: after every load-time naming step — loader
//! symbols, FID / FLIRT, thunk names, the program-scoped directives), one row per
//! function entry the symbol table maps, holding the role computed from the name
//! the entry had then.
//!
//! A row answers for an entry while the name a site sees is the name the row was
//! built from, or after the entry was renamed through a role-pinning rename API
//! ([`RoleTable::pin`], called by `ConsoleProgram::declare_function` once the table
//! is built): such a rename changes the printed name only, and every predicate
//! keeps answering from the row. Any other name — a function created after the
//! build (it has no row; its role is computed from the name it was created with),
//! a call site whose name comes from somewhere other than the entry's symbol (a
//! PowerPC PIC import binding, a syscall, an outlined head), an indirect call —
//! is answered by [`Role::of_name`] on the name the site carries, exactly as the
//! predicates did before. That makes the table byte-neutral by construction for a
//! run with no rename after the build.
//!
//! Prefix and substring predicates (`runtime.morestack*`, `contains("scanf")`,
//! `objc_msgSend$*`) are evaluated when the row is built, on the name the symbol
//! has then.
//!
//! The fields marked *console* are filled only by
//! `kuna_console::kuna_roles::role_of_name` (their predicates live in
//! `kuna-analysis`, which this crate cannot reach); [`Role::of_name`] leaves them
//! at their defaults, and no code in this crate reads them.

use std::collections::BTreeMap;

use kuna_base::address::Address;

use crate::architecture::Architecture;
use crate::context::ArchContext;
use crate::fspec::FuncCallSpecs;
use crate::funcdata::Funcdata;

/// What the name tests answer for one function. One field per predicate family,
/// documented with the predicate it replaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Role {
    /// `kuna_noreturn_externmatch::is_known_noreturn_name` (`kuna_calleenoreturn`
    /// under `noreturn_known`).
    pub noreturn_known: bool,
    /// `kuna_noreturn_externmatch::is_proxy_noreturn_name`: a `<prefix>__<entry>`
    /// proxy spelling (`kuna_calleenoreturn::is_proxy_no_return_at`).
    pub noreturn_proxy: bool,
    /// `kuna_noreturnextern::matches_noreturn_extern_name` (`kuna_calleenoreturn`).
    pub noreturn_extern: bool,
    /// `kuna_gobounds::is_go_check_name`: a Go compiler-generated check helper
    /// (`kuna_calleenoreturn`, `gobounds`).
    pub go_check: bool,
    /// `kuna_securitycheck::is_security_check_name`: a rustc panic helper
    /// (`kuna_calleenoreturn`, `securitycheck`).
    pub security_check: bool,
    /// `kuna_armfloatreturn::base_pcs_helper`: an AEABI / libgcc soft-float
    /// helper kept on the base standard (the function's own model in
    /// `Architecture::build_arch_handle`, its callers' in `ActionDefaultParams`
    /// and flow).
    pub arm_base_pcs_helper: bool,
    /// `kuna_chkstkdarwin::is_probe`: the Darwin stack probe.
    pub chkstk_darwin: bool,
    /// `kuna_cleanupcode::is_cleanup_call_name`: a Rust drop / dealloc routine
    /// (callee, and the function itself).
    pub rust_cleanup: bool,
    /// `kuna_gomorestack::is_morestack_name`.
    pub go_morestack: bool,
    /// `kuna_gowritebarrier::is_write_barrier_name` (`gowritebarrier`,
    /// `gojumpchain`, `gowbphi`).
    pub go_write_barrier: bool,
    /// `kuna_gochanrecv`: the name is `runtime.chanrecv2`.
    pub go_chanrecv2: bool,
    /// `kuna_gonewtype::descriptor_slot`: the CALL input slot of a Go
    /// allocator's `*_type` descriptor.
    pub go_alloc_descriptor_slot: Option<u8>,
    /// `kuna_swiftcall::counts_as_swift`: a name a Swift function may have.
    pub swift_named: bool,
    /// `kuna_swiftmetaresult::returns_metadata`: a metadata accessor.
    pub swift_metadata_result: bool,
    /// `kuna_switchextent`: `swift_getEnumCaseMultiPayload` (any leading `_`).
    pub swift_enum_case: bool,
    /// `kuna_calleefilledarg::is_selector_stub`: `objc_msgSend$<sel>`.
    pub objc_selector_stub: bool,
    /// `kuna_varargformat`, `kuna_varargstale`, `kuna_vfpstackvararg`: the name
    /// contains `scanf`.
    pub scanf_like: bool,
    /// `kuna_varargstale`: the name contains `printf`.
    pub printf_like: bool,
    /// `kuna_looptest::is_locator_name`: a C library thread-local locator
    /// (`__errno_location`, `__ctype_b_loc`, ...).
    pub libc_locator: bool,
    /// `kuna_stdiomacro::slow_path`: glibc's stdio slow path a `putc_unlocked`
    /// (`__overflow`) or `getc_unlocked` (`__uflow`) fast path calls.
    pub stdio_slow_path: Option<crate::kuna_stdiomacro::Kind>,
    /// `kuna_varargsave::is_stdarg_name`: a name `<stdarg.h>` defines
    /// (`va_start`, `va_list`, ...); read for the function itself, its callees
    /// and, through the table's rows, the whole program (`kuna_stdarg_clash`).
    pub stdarg_name: bool,
    /// `kuna_callbacktype::entry_for`: the index of the callback slot table row
    /// (`qsort`, `signal`, `pthread_create`, ...); read by `callbacktype` and
    /// `calltargettype`.
    pub callback_entry: Option<u8>,
    /// `kuna_arraysize::length_call`: the `LENGTH_CALLS` key (`memcpy`, `read`,
    /// `__memcpy_chk`, ...).
    pub length_call: Option<&'static str>,
    /// `kuna_stackstruct::sized_call`: the `SIZED_CALLS` key.
    pub sized_call: Option<&'static str>,
    /// `kuna_libcnames::fills`: a filler (`memset`, `bzero`, their `_` and
    /// FORTIFY spellings).
    pub filler: bool,
    /// *console* `formatstring::apply::classify_variadic_call`: a printf
    /// (`Some(true)`) / scanf (`Some(false)`) family member, for the `full`
    /// format-string loop.
    pub variadic_format: Option<bool>,
    /// *console* `kuna_fmtstatic::gettext_msgid_slot`: the msgid slot of a gettext
    /// family member (the `Static` resolver's audit).
    pub gettext_msgid_slot: Option<u8>,
    /// *console* `protos::libc_declaration_key`: the built-in libc declaration
    /// a `function` declaration of this name parks (`declaredlibcproto`).
    pub libc_decl: Option<&'static str>,
    /// *console* `callfixup::call_fixup_name_for_function`: the inject payload id
    /// of the call fixup a `function` declaration of this name installs.
    pub call_fixup: Option<i32>,
}

impl Role {
    /// The decompile-path families of the role a symbol named `name` gets (the
    /// *console* fields stay at their defaults).
    pub fn of_name(name: &str) -> Self {
        let callee_go = crate::kuna_gonewtype::descriptor_slot(name);
        Self {
            noreturn_known: crate::kuna_noreturn_externmatch::is_known_noreturn_name(name),
            noreturn_proxy: crate::kuna_noreturn_externmatch::is_proxy_noreturn_name(name),
            noreturn_extern: crate::kuna_noreturnextern::matches_noreturn_extern_name(name),
            go_check: crate::kuna_gobounds::is_go_check_name(name),
            security_check: crate::kuna_securitycheck::is_security_check_name(name),
            arm_base_pcs_helper: crate::kuna_armfloatreturn::base_pcs_helper(name),
            chkstk_darwin: crate::kuna_chkstkdarwin::is_probe(name),
            rust_cleanup: crate::kuna_cleanupcode::is_cleanup_call_name(name),
            go_morestack: crate::kuna_gomorestack::is_morestack_name(name),
            go_write_barrier: crate::kuna_gowritebarrier::is_write_barrier_name(name),
            go_chanrecv2: name == crate::kuna_gochanrecv::HELPER,
            go_alloc_descriptor_slot: callee_go.and_then(|slot| u8::try_from(slot).ok()),
            swift_named: crate::kuna_swiftcall::counts_as_swift(name),
            swift_metadata_result: crate::kuna_swiftmetaresult::returns_metadata(name),
            swift_enum_case: crate::kuna_switchextent::is_enum_case_name(name),
            objc_selector_stub: crate::kuna_calleefilledarg::is_selector_stub(name),
            scanf_like: name.contains("scanf"),
            printf_like: name.contains("printf"),
            libc_locator: crate::kuna_looptest::is_locator_name(name),
            stdio_slow_path: crate::kuna_stdiomacro::slow_path(name),
            stdarg_name: crate::kuna_varargsave::is_stdarg_name(name),
            callback_entry: crate::kuna_callbacktype::entry_index(name),
            length_call: crate::kuna_arraysize::length_call(name),
            sized_call: crate::kuna_stackstruct::sized_call(name),
            filler: crate::kuna_libcnames::fills(name),
            variadic_format: None,
            gettext_msgid_slot: None,
            libc_decl: None,
            call_fixup: None,
        }
    }
}

/// One row: the role of an entry, the name it was computed from, and whether
/// the entry was renamed through a pinning API since.
#[derive(Clone, Debug)]
struct Row {
    name: Box<str>,
    role: Role,
    renamed: bool,
}

/// The address-keyed role table (see the module docs). Keys are
/// `(space index, offset)` of a function entry.
#[derive(Clone, Debug, Default)]
pub struct RoleTable {
    built: bool,
    rows: BTreeMap<(usize, u64), Row>,
}

/// The table key of `entry`, `None` for an address without a space.
fn key_of(entry: &Address) -> Option<(usize, u64)> {
    Some((entry.get_space()?.get_index() as usize, entry.get_offset()))
}

impl RoleTable {
    /// The table built from `rows` (`(entry, name, role)`), one per function entry.
    pub fn built(rows: impl IntoIterator<Item = (Address, String, Role)>) -> Self {
        let rows = rows
            .into_iter()
            .filter_map(|(entry, name, role)| {
                Some((key_of(&entry)?, Row { name: name.into_boxed_str(), role, renamed: false }))
            })
            .collect();
        Self { built: true, rows }
    }

    /// Has the load built the table? Before it, every predicate reads names.
    pub fn is_built(&self) -> bool {
        self.built
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// No rows.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The role the row at `entry` holds, whatever the entry is called now.
    pub fn row_role(&self, entry: &Address) -> Option<Role> {
        self.rows.get(&key_of(entry)?).map(|row| row.role)
    }

    /// The role the table answers for a site that sees `entry` named `name`:
    /// the row's when `name` is the one it was built from or the entry was renamed
    /// through [`Self::pin`] since; `None` otherwise (see the module docs).
    pub fn answer(&self, entry: &Address, name: &str) -> Option<Role> {
        let row = self.rows.get(&key_of(entry)?)?;
        (row.renamed || *row.name == *name).then_some(row.role)
    }

    /// Before the entry at `entry` is renamed: keep the role it has now. A row
    /// built for it is marked renamed; an entry without one (created after the
    /// build, or a name-only `lazyfuncs` entry) gets a row from `name`, the
    /// name it has before the rename, with `role` (computed by the caller from
    /// that name). Returns `false`, changing nothing, before the table is built.
    pub fn pin(&mut self, entry: &Address, name: &str, role: impl FnOnce() -> Role) -> bool {
        if !self.built {
            return false;
        }
        let Some(key) = key_of(entry) else { return true };
        self.rows
            .entry(key)
            .and_modify(|row| row.renamed = true)
            .or_insert_with(|| Row { name: name.into(), role: role(), renamed: true });
        true
    }

    /// The name a renamed entry had when its row was made (`None` when the entry
    /// was never renamed through [`Self::pin`]). Directives that bind to a
    /// function by name keep binding through it.
    pub fn name_before_rename(&self, entry: &Address) -> Option<&str> {
        self.rows.get(&key_of(entry)?).filter(|row| row.renamed).map(|row| &*row.name)
    }
}

/// The role a site that sees `entry` named `name` reads: the table's answer, else
/// the name's own role.
pub fn role_for(table: &RoleTable, entry: &Address, name: &str) -> Role {
    table.answer(entry, name).unwrap_or_else(|| Role::of_name(name))
}

/// The role of the callee of `fc` (its entry address and the name flow gave it).
pub fn of_call(arch: &ArchContext, fc: &FuncCallSpecs) -> Role {
    role_for(&arch.kuna_roles, fc.get_entry_address(), fc.get_name())
}

/// The role of the function `data` decompiles.
pub fn own(data: &Funcdata) -> Role {
    role_for(&data.get_arch().kuna_roles, data.get_address(), data.get_name())
}

/// The role of the function symbol starting at `entry`, named as the symbol table
/// names it across scopes (`function_display_name_across_scopes`); `None` when no
/// function symbol starts there.
pub fn at_symbol(arch: &Architecture, entry: &Address) -> Option<Role> {
    let name = arch.symboltab.function_display_name_across_scopes(entry)?;
    Some(role_for(&arch.kuna_roles, entry, &name))
}

/// [`at_symbol`] over the per-function global-scope snapshot
/// (`ArchContext::function_name_at`).
pub fn at_snapshot(arch: &ArchContext, entry: &Address) -> Option<Role> {
    let name = arch.function_name_at(entry)?;
    Some(role_for(&arch.kuna_roles, entry, &name))
}

#[cfg(test)]
mod tests;
