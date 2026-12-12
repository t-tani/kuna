//! The no-return contract shared by flow construction and callee write probes.
//!
//! The name tests read the callee's role (`p0_knowledge/kuna_roles.rs`), so a
//! rename after the load's role table was built does not change them.

use crate::architecture::Architecture;
use kuna_base::address::Address;

pub(crate) fn is_no_return(arch: &Architecture, entry: &Address) -> bool {
    if arch
        .remote_scope
        .as_ref()
        .and_then(|remote| remote.function_at(entry))
        .is_some_and(|facts| facts.no_return)
        || arch.symboltab.function_is_no_return_across_scopes(entry)
    {
        return true;
    }
    let role = crate::kuna_roles::at_symbol(arch, entry);
    if let Some(role) = role {
        if arch.analysis_noreturn_known && role.noreturn_known {
            return true;
        }
        if arch.go_bounds && arch.source_lang().is_go() && role.go_check {
            return true;
        }
        if arch.strip_security_check && role.security_check {
            return true;
        }
    }
    if arch.analysis_noreturn_known {
        // ghidra-mode: the host's display name, which no local rename reaches.
        if let Some(facts) = arch.remote_scope.as_ref().and_then(|remote| remote.function_at(entry)) {
            return crate::kuna_noreturnextern::matches_noreturn_extern_name(&facts.display_name);
        }
        return role.is_some_and(|role| role.noreturn_extern);
    }
    false
}

/// Under `noreturn_known`, a direct call at `call` (falling through to
/// `fallthrough`) to a `<prefix>__<entry>` proxy stub is no-return when it is the
/// last instruction of its sized function (`kuna_noreturn_externmatch.rs`).
pub(crate) fn is_proxy_no_return_at(arch: &Architecture, entry: &Address, call: &Address, fallthrough: &Address) -> bool {
    use crate::kuna_noreturn_externmatch::{call_ends_function, is_stub_body};
    arch.analysis_noreturn_known
        && call_ends_function(arch, call, fallthrough)
        && crate::kuna_roles::at_symbol(arch, entry).is_some_and(|role| role.noreturn_proxy)
        && is_stub_body(arch, entry)
}
