// Tests for `kuna_roles`:
//   - a row answers for the name it was built from and, after a pin, for any
//     name: the rename the pin precedes keeps the entry's role;
//   - before the build a pin changes nothing and every site reads its name;
//   - an entry without a row is pinned under the name it had;
//   - the per-function `ArchContext` carries the table to a `Funcdata`'s own role;
//   - each family reads its own predicate.

use super::*;

use std::rc::Rc;

use kuna_base::space::{addrspace_flags, spacetype, AddrSpace, AddrSpaceManager, ConstantSpace, UniqueSpace};

fn manager() -> AddrSpaceManager {
    let mut m = AddrSpaceManager::new();
    m.insert_space(Rc::new(ConstantSpace::new())).unwrap();
    m.insert_space(Rc::new(UniqueSpace::new(1, 0, false))).unwrap();
    m.insert_space(Rc::new(AddrSpace::new(
        spacetype::IPTR_PROCESSOR,
        "ram",
        false,
        8,
        1,
        2,
        addrspace_flags::hasphysical,
        1,
        1,
    )))
    .unwrap();
    m
}

fn ram(m: &AddrSpaceManager, offset: u64) -> Address {
    Address::new(Rc::clone(m.get_space_by_name("ram").unwrap()), offset)
}

#[test]
fn a_row_answers_for_its_name_and_after_a_pin_for_any() {
    let m = manager();
    let helper = ram(&m, 0x1000);
    let mut table = RoleTable::built([(helper.clone(), "helper".to_string(), Role::of_name("helper"))]);
    // A site that sees another name at the entry (a binding the symbol does not
    // give) reads that name's role, as before the table.
    assert!(role_for(&table, &helper, "exit").noreturn_known);
    assert!(table.answer(&helper, "exit").is_none());
    assert_eq!(table.name_before_rename(&helper), None);
    // Renamed to `exit` after the build: the row answers.
    assert!(table.pin(&helper, "helper", || unreachable!("the row exists")));
    assert!(!role_for(&table, &helper, "exit").noreturn_known);
    assert_eq!(table.name_before_rename(&helper), Some("helper"));
    // Another entry is untouched.
    assert!(role_for(&table, &ram(&m, 0x2000), "exit").noreturn_known);
}

#[test]
fn before_the_build_a_pin_changes_nothing() {
    let m = manager();
    let entry = ram(&m, 0x1000);
    let mut table = RoleTable::default();
    assert!(!table.pin(&entry, "helper", || Role::of_name("helper")));
    assert!(table.is_empty());
    assert!(role_for(&table, &entry, "exit").noreturn_known);
}

#[test]
fn an_entry_without_a_row_is_pinned_under_its_name() {
    let m = manager();
    let entry = ram(&m, 0x3000);
    let mut table = RoleTable::built(std::iter::empty());
    assert!(role_for(&table, &entry, "memcpy").length_call.is_some());
    assert!(table.pin(&entry, "sub_3000", || Role::of_name("sub_3000")));
    assert_eq!(table.name_before_rename(&entry), Some("sub_3000"));
    assert_eq!(role_for(&table, &entry, "memcpy").length_call, None);
}

#[test]
fn a_function_reads_its_own_row_through_the_context() {
    let m = manager();
    let entry = ram(&m, 0x1000);
    let mut ctx = ArchContext::new(m);
    let mut table = RoleTable::built([(entry.clone(), "core::ptr::drop_in_place".to_string(), Role::of_name("core::ptr::drop_in_place"))]);
    table.pin(&entry, "core::ptr::drop_in_place", || unreachable!("the row exists"));
    ctx.kuna_roles = Rc::new(table);
    let fd = Funcdata::new("tidy", "tidy", Rc::new(ctx), entry, 0x1000_0000, 0x40).unwrap();
    assert!(own(&fd).rust_cleanup, "the role the function had when the table was built");
}

#[test]
fn each_family_reads_its_predicate() {
    assert_eq!(Role::of_name("classify_char"), Role::default());
    assert!(Role::of_name("exit").noreturn_known && Role::of_name("exit").noreturn_extern);
    assert_eq!(Role::of_name("memcpy").length_call, Some("memcpy"));
    assert_eq!(Role::of_name("memcpy").sized_call, Some("memcpy"));
    assert_eq!(Role::of_name("pread").sized_call, None);
    assert!(Role::of_name("__memset_chk").filler);
    assert!(Role::of_name("qsort").callback_entry.is_some());
    assert!(Role::of_name("my_scanf_wrapper").scanf_like);
    assert!(Role::of_name("runtime.morestack_noctxt").go_morestack);
    assert_eq!(Role::of_name("runtime.newobject").go_alloc_descriptor_slot, Some(1));
    assert!(Role::of_name("__aeabi_dadd").arm_base_pcs_helper);
    assert!(Role::of_name("_objc_msgSend$count").objc_selector_stub);
    // The placeholder of an unnamed function counts as a Swift name.
    assert!(Role::of_name("sub_1000").swift_named);
    assert!(Role::of_name("my_printf_wrapper").printf_like && !Role::of_name("my_printf_wrapper").scanf_like);
    assert!(Role::of_name("__errno_location").libc_locator);
    assert_eq!(Role::of_name("__overflow").stdio_slow_path, Some(crate::kuna_stdiomacro::Kind::Put));
    assert_eq!(Role::of_name("__uflow").stdio_slow_path, Some(crate::kuna_stdiomacro::Kind::Get));
    assert!(Role::of_name("va_start").stdarg_name && !Role::of_name("va_start_x").stdarg_name);
}
