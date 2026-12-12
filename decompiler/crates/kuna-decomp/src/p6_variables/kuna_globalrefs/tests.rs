// Tests for `kuna_globalrefs::referenced_names`: a function references the
// globals its varnodes live in and the ones a constant of its starts at, and
// no other global of the scope (a rename of an unreferenced global must not
// reach its local spellings).

use super::*;

use std::rc::Rc;

use kuna_base::address::{Address, RangeList};
use kuna_base::partmap::PartMap;
use kuna_base::space::{addrspace_flags, spacetype, AddrSpace, AddrSpaceManager, ConstantSpace, UniqueSpace};

use crate::context::{ArchContext, GlobalEntry, GlobalQuery};

fn global(space: i32, first: u64, size: i32, name: &str) -> GlobalEntry {
    GlobalEntry {
        space_index: space,
        first,
        last: first + size as u64 - 1,
        size,
        all_flags: 0,
        addrtied: true,
        uselimit: RangeList::new(),
        symbol_name: name.to_string(),
        symbol_offset: 0,
        symbol_type: None,
        scope_path: Vec::new(),
        is_function: false,
        func_inject_id: -1,
        func_no_return: false,
        func_extra_pop: None,
        symbol_id: 0,
    }
}

#[test]
fn a_function_references_the_globals_it_touches_and_names() {
    let mut m = AddrSpaceManager::new();
    m.insert_space(Rc::new(ConstantSpace::new())).unwrap();
    m.insert_space(Rc::new(UniqueSpace::new(1, 0, false))).unwrap();
    m.insert_space(Rc::new(AddrSpace::new(
        spacetype::IPTR_PROCESSOR,
        "ram",
        false,
        4,
        1,
        2,
        addrspace_flags::hasphysical,
        1,
        1,
    )))
    .unwrap();
    m.set_default_code_space(2).unwrap();
    m.set_default_data_space(2).unwrap();
    let ram = Rc::clone(m.get_space_by_name("ram").unwrap());
    let mut ctx = ArchContext::new(m);
    ctx.global_query = Some(Rc::new(GlobalQuery::new(
        vec![
            global(2, 0x2000, 4, "counter"),
            global(2, 0x3000, 16, "table"),
            global(2, 0x4000, 4, "unrelated"),
        ],
        RangeList::new(),
        PartMap::new(0),
    )));
    let mut fd = Funcdata::new("tally", "tally", Rc::new(ctx), Address::new(Rc::clone(&ram), 0x1000), 0x1000_0000, 0x40)
        .unwrap();
    fd.new_varnode(4, &Address::new(Rc::clone(&ram), 0x2000), None);
    fd.new_constant(4, 0x3000);
    fd.new_constant(4, 0x4002);
    let names = referenced_names(&fd);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), ["counter", "table", "tally"]);
}
