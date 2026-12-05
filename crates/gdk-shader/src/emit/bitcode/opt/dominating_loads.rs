//! Reuse a dominating SRV read only in the same memory region.

use super::super::{Attr, Const, Module, Op, V};
use super::{Effect, Tree};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Region {
    Entry(usize),
    AfterWrite(u32),
}

pub(super) struct Regions(Vec<Region>);

impl Regions {
    /// Propagate a region only when every incoming edge has a known and
    /// equal region. An unvisited predecessor (including a backedge)
    /// starts a fresh region. No value from before that boundary can
    /// survive it through the dominator walk.
    pub(super) fn new(m: &Module, tree: &Tree, effects: &[Effect]) -> Self {
        let mut entry = vec![Region::Entry(0); m.blocks.len()];
        let mut exit = vec![None; m.blocks.len()];
        for &b in &tree.order {
            let mut region = Region::Entry(b);
            if b != 0
                && let Some((&first, rest)) = tree.preds[b].split_first()
                && let Some(incoming) = exit[first]
                && rest.iter().all(|&pred| exit[pred] == Some(incoming))
            {
                region = incoming;
            }
            entry[b] = region;
            // Even a write through another descriptor or a barrier can
            // change what this SRV sees. Make no alias assumptions.
            exit[b] = Some(
                m.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| m.class(effects, i) == Effect::Writes)
                    .map_or(region, |&i| Region::AfterWrite(i)),
            );
        }
        Self(entry)
    }

    pub(super) fn entry(&self, b: usize) -> Region {
        self.0[b]
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct LoadKey {
    region: Region,
    function: u32,
    args: Vec<V>,
}

impl Module {
    /// Read-only buffer loads with a directly proven resource kind. Keep
    /// the overload, handle, coordinates, mask and alignment in the key.
    pub(super) fn dominating_load_key(&self, i: u32, region: Region) -> Option<LoadKey> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let func = &self.funcs[*f as usize];
        if func.attr != Some(Attr::ReadOnly) {
            return None;
        }
        let (raw, opcode, op, handle, index, offset) = match (func.name.as_str(), args.as_slice()) {
            (
                "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32",
                [op, handle, index, offset, mask, alignment],
            ) if matches!(self.int_k(*mask), Some((8, 1..=15)))
                && matches!(self.int_k(*alignment), Some((32, a)) if a.is_power_of_two()) =>
            {
                (true, 139, *op, *handle, *index, *offset)
            }
            ("dx.op.bufferLoad.f32" | "dx.op.bufferLoad.i32", [op, handle, index, offset]) => {
                (false, 68, *op, *handle, *index, *offset)
            }
            _ => return None,
        };
        let undef =
            |v| matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef));
        if self.int_k(op) != Some((32, opcode)) || undef(index) {
            return None;
        }

        let V::Inst(handle) = handle else {
            return None;
        };
        let Op::Call(annotation, props) = &self.insts[handle as usize].op else {
            return None;
        };
        let annotate = &self.funcs[*annotation as usize];
        let &[annotation_op, unannotated, V::Const(props)] = props.as_slice() else {
            return None;
        };
        if annotate.name != "dx.op.annotateHandle"
            || annotate.attr != Some(Attr::ReadNone)
            || self.int_k(annotation_op) != Some((32, 216))
            || undef(unannotated)
        {
            return None;
        }

        let Const::Aggregate(props) = &self.consts[props as usize].1 else {
            return None;
        };
        let &[kind, format] = props.as_slice() else {
            return None;
        };
        let (32, kind) = self.int_k(V::Const(kind))? else {
            return None;
        };
        let (32, format) = self.int_k(V::Const(format))? else {
            return None;
        };
        // Exact kinds exclude all flags, including UAV and coherency.
        // Raw and typed loads do not use the element offset. Structured
        // loads use it, and need a defined offset and nonzero stride.
        let srv = match (raw, kind) {
            (true, 11) => format == 0 && (undef(offset) || self.int_k(offset) == Some((32, 0))),
            (true, 12) => format != 0 && !undef(offset),
            (false, 10) => undef(offset),
            _ => false,
        };
        srv.then(|| LoadKey {
            region,
            function: *f,
            args: args.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Module, Term, TypeDef, V, pred};

    const DOM_LOADS: u32 = 128;

    struct Fixture {
        m: Module,
        args: Vec<V>,
        load: V,
        observe: V,
        condition: V,
        name: &'static str,
    }

    impl Fixture {
        fn new(kind: u32, typed: bool) -> Self {
            let mut m = Module::default();
            let entry = m.new_block();
            let int = m.int(32);
            let byte = m.int(8);
            let byte_ptr = m.ptr(byte);
            let void = m.void();
            let handle_ty = m.ty(TypeDef::Struct(
                Some("dx.types.Handle".into()),
                vec![byte_ptr],
            ));
            let props_ty = m.ty(TypeDef::Struct(
                Some("dx.types.ResourceProperties".into()),
                vec![int, int],
            ));
            let ret_ty = m.ty(TypeDef::Struct(
                Some("dx.types.ResRet.i32".into()),
                vec![int; 5],
            ));
            let declare = |m: &mut Module, name, attr, ret, params| {
                let sig = m.func_ty(ret, params);
                m.ptr(sig);
                m.function(name, sig, Some(attr), false)
            };
            let binding = declare(
                &mut m,
                "synthetic_binding",
                Attr::ReadNone,
                handle_ty,
                vec![],
            );
            let index = declare(&mut m, "synthetic_index", Attr::ReadNone, int, vec![]);
            let observe = declare(&mut m, "synthetic_observe", Attr::NoUnwind, void, vec![int]);
            let annotate = declare(
                &mut m,
                "dx.op.annotateHandle",
                Attr::ReadNone,
                handle_ty,
                vec![int, handle_ty, props_ty],
            );
            let raw_handle = m.call(entry, binding, vec![]);
            let index = m.call(entry, index, vec![]);
            let zero = m.i32(0);
            let condition = m.cmp(entry, pred::EQ, index, zero);
            let props0 = m.i32(kind);
            let props1 = m.i32(match kind {
                10 => 4 | 1 << 8,
                12 => 16,
                _ => 0,
            });
            let props = m.aggregate(props_ty, &[props0, props1]);
            let opcode = m.i32(216);
            let handle = m.call(entry, annotate, vec![opcode, raw_handle, props]);
            let (name, args) = if typed {
                (
                    "dx.op.bufferLoad.i32",
                    vec![m.i32(68), handle, index, m.undef(int)],
                )
            } else {
                (
                    "dx.op.rawBufferLoad.i32",
                    vec![m.i32(139), handle, index, zero, m.i8(1), m.i32(4)],
                )
            };
            let params = args.iter().map(|&arg| m.type_of(arg)).collect();
            let load = declare(&mut m, name, Attr::ReadOnly, ret_ty, params);
            let sig = m.func_ty(void, vec![]);
            m.ptr(sig);
            m.function("main", sig, None, true);
            Self {
                m,
                args,
                load,
                observe,
                condition,
                name,
            }
        }

        fn read(&mut self, block: usize) -> V {
            let result = self.m.call(block, self.load, self.args.clone());
            self.m.extract(block, result, 0)
        }

        fn clobber(&mut self, block: usize, name: &str) {
            let void = self.m.void();
            let sig = self.m.func_ty(void, vec![]);
            self.m.ptr(sig);
            let call = self.m.function(name, sig, None, false);
            self.m.call(block, call, vec![]);
        }

        fn finish(mut self, block: usize, earlier: V, later: V) -> usize {
            self.m.call(block, self.observe, vec![earlier]);
            self.m.call(block, self.observe, vec![later]);
            self.m.terminate(block, Term::Ret);
            self.m.optimise(DOM_LOADS);
            self.m.written_calls(self.name)
        }
    }

    #[test]
    fn only_proven_srv_loads_are_reused() {
        for (kind, typed, wanted) in [
            (11, false, 1),
            (12, false, 1),
            (10, true, 1),
            (11 | 0x1000, false, 2),
            (10 | 0x2000, true, 2),
            (10, false, 2),
            (11, true, 2),
            (2, true, 2),
        ] {
            let mut f = Fixture::new(kind, typed);
            let b = f.m.new_block();
            let first = f.read(0);
            f.m.terminate(0, Term::Br(b));
            let second = f.read(b);
            assert_eq!(
                f.finish(b, first, second),
                wanted,
                "kind={kind} typed={typed}"
            );
        }
    }

    #[test]
    fn a_join_reuses_a_read_only_if_every_path_preserves_it() {
        for (call, wanted) in [
            (None, 1),
            (Some("dx.op.textureStore.f32"), 2),
            (Some("dx.op.barrier"), 2),
            (Some("dx.op.atomicBinOp.i32"), 2),
            (Some("unknown_call"), 2),
        ] {
            let mut f = Fixture::new(11, false);
            let left = f.m.new_block();
            let right = f.m.new_block();
            let join = f.m.new_block();
            let first = f.read(0);
            f.m.terminate(0, Term::CondBr(f.condition, left, right));
            if let Some(name) = call {
                f.clobber(right, name);
            }
            f.m.terminate(left, Term::Br(join));
            f.m.terminate(right, Term::Br(join));
            let second = f.read(join);
            assert_eq!(f.finish(join, first, second), wanted, "clobber={call:?}");
        }
    }

    #[test]
    fn a_loop_header_cannot_reuse_its_preheader_read() {
        let mut f = Fixture::new(11, false);
        let header = f.m.new_block();
        let back = f.m.new_block();
        let exit = f.m.new_block();
        let first = f.read(0);
        f.m.terminate(0, Term::Br(header));
        let second = f.read(header);
        let bit = f.m.int(1);
        let repeat = f.m.phi(header, bit);
        let stop = f.m.bool(false);
        f.m.set_phi(repeat, vec![(f.condition, 0), (stop, back)]);
        f.m.terminate(header, Term::CondBr(repeat, back, exit));
        f.clobber(back, "dx.op.textureStore.f32");
        f.m.terminate(back, Term::Br(header));
        assert_eq!(f.finish(exit, first, second), 2);
    }
}
