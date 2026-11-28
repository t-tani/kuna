//! `RulePtrArith` builds only the PTRSUB that `RulePtrsubUndo` keeps.

use std::rc::Rc;

use kuna_base::address::Address;
use kuna_base::space::{
    addrspace_flags, spacetype, AddrSpace, AddrSpaceManager, ConstantSpace, FspecSpace, IopSpace,
    UniqueSpace,
};
use kuna_base::types::int4;
use kuna_num::opcodes::OpCode;

use crate::action::Rule;
use crate::context::{ArchContext, BlockId, OpId, VarnodeId};
use crate::dtype::{type_metatype, Datatype, TypeFactory, TypeFactoryImpl, TypeField};
use crate::funcdata::Funcdata;
use crate::ruleaction_5::RulePtrArith;
use crate::ruleaction_6::RulePtrsubUndo;

struct Fx {
    fd: Funcdata,
    tf: Rc<TypeFactoryImpl>,
    ram: Rc<AddrSpace>,
    next: u64,
    bl: BlockId,
}

impl Fx {
    fn new() -> Fx {
        let mut m = AddrSpaceManager::new();
        m.insert_space(Rc::new(ConstantSpace::new())).unwrap();
        m.insert_space(Rc::new(UniqueSpace::new(1, 0, false))).unwrap();
        m.insert_space(Rc::new(IopSpace::new(2))).unwrap();
        m.insert_space(Rc::new(FspecSpace::new(3))).unwrap();
        m.insert_space(Rc::new(AddrSpace::new(
            spacetype::IPTR_PROCESSOR,
            "ram",
            false,
            8,
            1,
            4,
            addrspace_flags::hasphysical,
            1,
            1,
        )))
        .unwrap();
        let tf = TypeFactoryImpl::new();
        tf.setup_sizes(Some(4), 8, 8);
        tf.set_default_alignment_map();
        tf.set_max_basetype_size(8);
        let tf = Rc::new(tf);
        let mut arch = ArchContext::new(m);
        arch.types = Some(Rc::clone(&tf));
        let glb = Rc::new(arch);
        let ram = Rc::clone(glb.manage().get_space_by_name("ram").unwrap());
        let mut fd =
            Funcdata::new("f", "f", glb, Address::new(Rc::clone(&ram), 0x1000), 0x1000_0000, 0x40)
                .unwrap();
        fd.get_func_proto_mut().attach_internal_store(tf.get_type_void().unwrap());
        fd.set_type_recovery(true);
        assert!(fd.start_type_recovery());
        let root = fd.bblocks_ref().root.expect("bblocks root");
        let bl = fd.bblocks_mut().new_block_basic(root);
        Fx { fd, tf, ram, next: 0x5000, bl }
    }

    /// `struct S { int a; int b; }` and a pointer to it.
    fn struct_ptr(&self) -> Rc<Datatype> {
        let int4 = self.tf.get_base(4, type_metatype::TYPE_INT).unwrap();
        let shell = self.tf.get_type_struct("S").unwrap();
        let fields = vec![
            TypeField::new(0, 0, "a", Rc::clone(&int4)),
            TypeField::new(1, 4, "b", int4),
        ];
        let st = self.tf.set_fields_struct_raw(&shell, fields, Vec::new(), 8, 8, 0).unwrap();
        self.tf.get_type_pointer(8, st, 1).unwrap()
    }

    fn pc(&mut self) -> Address {
        self.next += 4;
        Address::new(Rc::clone(&self.ram), self.next)
    }

    fn op(&mut self, n: int4, opc: OpCode) -> OpId {
        let pc = self.pc();
        let op = self.fd.new_op(n, pc);
        self.fd.op_set_opcode_code(op, opc);
        self.fd.op_insert_end(op, self.bl);
        op
    }

    fn var(&mut self, ty: Rc<Datatype>) -> VarnodeId {
        self.next += 0x10;
        let at = Address::new(Rc::clone(&self.ram), 0x10_0000 + self.next);
        let vn = self.fd.new_varnode(8, &at, Some(ty));
        self.fd.set_input_varnode(vn).unwrap()
    }

    fn binary(&mut self, opc: OpCode, a: VarnodeId, b: VarnodeId, ty: Rc<Datatype>) -> (OpId, VarnodeId) {
        let op = self.op(2, opc);
        self.fd.op_set_input(op, a, 0).unwrap();
        self.fd.op_set_input(op, b, 1).unwrap();
        let out = self.fd.new_unique_out(8, op).unwrap();
        self.fd.vn_update_type(out, ty);
        (op, out)
    }

    /// `p + q` with both typed `struct S *`, read by `x + n * stride`.
    fn two_pointers_then_stride(&mut self, stride: u64) -> OpId {
        let sp = self.struct_ptr();
        let long = self.tf.get_base(8, type_metatype::TYPE_INT).unwrap();
        let p = self.var(Rc::clone(&sp));
        let q = self.var(Rc::clone(&sp));
        let n = self.var(Rc::clone(&long));
        let (add, x) = self.binary(OpCode::CPUI_INT_ADD, p, q, Rc::clone(&sp));
        let c = self.fd.new_constant(8, stride);
        let (_, scaled) = self.binary(OpCode::CPUI_INT_MULT, n, c, long);
        self.binary(OpCode::CPUI_INT_ADD, x, scaled, sp);
        add
    }

    fn ops_with(&self, opc: OpCode) -> Vec<OpId> {
        self.fd.obank().iter_alive().filter(|&op| self.fd.obank().get(op).unwrap().code() == opc).collect()
    }
}

/// A stride below the structure's size downstream: the tree builds `PTRSUB(p, 0)`
/// and the undo rule keeps it.
#[test]
fn a_ptrsub_the_undo_rule_keeps_is_built() {
    let mut fx = Fx::new();
    let add = fx.two_pointers_then_stride(4);
    assert_eq!(RulePtrArith::new("typerecovery").apply_op(add, &mut fx.fd), 1);
    let ptrsubs = fx.ops_with(OpCode::CPUI_PTRSUB);
    assert_eq!(ptrsubs.len(), 1);
    assert_eq!(RulePtrsubUndo::new("typerecovery").apply_op(ptrsubs[0], &mut fx.fd), 0);
}

/// A stride at the structure's size downstream: `RulePtrsubUndo` would take the
/// PTRSUB out again (`multiplier >= align`), so the tree does not build it.
/// Before the guard the two rules rewrote `(p + q) + n * 8` on every pass of the
/// main loop and the function never settled.
#[test]
fn a_ptrsub_the_undo_rule_would_remove_is_not_built() {
    let mut fx = Fx::new();
    let add = fx.two_pointers_then_stride(8);
    assert_eq!(RulePtrArith::new("typerecovery").apply_op(add, &mut fx.fd), 0);
    assert!(fx.ops_with(OpCode::CPUI_PTRSUB).is_empty());
    assert_eq!(fx.fd.obank().get(add).unwrap().code(), OpCode::CPUI_INT_ADD);
    assert_eq!(RulePtrArith::new("typerecovery").apply_op(add, &mut fx.fd), 0, "stays declined");
}
