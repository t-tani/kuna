//! (kuna) The global identifiers one function references, for local-name
//! allocation.
//!
//! A generated local spelling must not capture a global the function prints: a
//! local `value_1` would shadow the global `value_1` the body reads. The three
//! allocators that pick a spelling (`kuna_libcnames::apply`, the declaration
//! de-duplication and the indirect-input aliases in `printc`) used to reject
//! every name the global scope holds, so renaming any global changed the locals
//! of functions that never mention it. A local now collides only with the
//! global names this function references ([`referenced_names`]): its own name,
//! its callees, every global symbol one of its varnodes lives in, and every
//! global symbol a constant of its starts at in the code or data space (the
//! printer names such a constant by the symbol). Renaming a global therefore
//! changes the text of the functions that reference it and of no other.

use std::collections::BTreeSet;

use crate::funcdata::Funcdata;

/// The global names `fd` references (see the module docs).
pub fn referenced_names(fd: &Funcdata) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    names.insert(fd.get_display_name().to_string());
    for i in 0..fd.num_calls() {
        let callee = fd.get_call_specs(i).get_name();
        if !callee.is_empty() {
            names.insert(callee.to_string());
        }
    }
    let arch = fd.get_arch();
    let Some(globals) = arch.global_name_scope() else { return names };
    let manage = arch.manage();
    let mut spaces: Vec<i32> = [manage.get_default_code_space(), manage.get_default_data_space()]
        .into_iter()
        .flatten()
        .map(|space| space.get_index())
        .collect();
    spaces.dedup();
    let usepoint = fd.get_address();
    for id in fd.vbank().iter_loc() {
        let Some(vn) = fd.vbank().get(id) else { continue };
        if vn.is_constant() {
            for &space in &spaces {
                names.extend(globals.names_starting_at(space, vn.get_offset()).map(str::to_string));
            }
        } else if let Some((name, ..)) = globals.name_for_varnode(vn.get_addr(), vn.get_size(), usepoint) {
            names.insert(name);
        }
    }
    names
}

#[cfg(test)]
mod tests;
