//! Group-lockstep lowering for multi-wave compute shaders whose console
//! wave64 cross-lane operations sit inside single-wave loops
//! (`Options::halves_whole_wave`, with `Options::halves_walk` and
//! `Options::halves_exchange`).
//!
//! Some console compute shaders partition a multi-wave thread group by wave
//! (for example `[128, 1, 1]` with `if (tid < 64) { while (...) { ... } }`
//! followed by `if (tid >= 64) { while (...) { ... } }`) and perform
//! 64-lane ballots, `v_readlane_b32(..., 63)` or intra-wave LDS accesses
//! inside the loop. On a 32-lane host (`host_wave32`) each console wave64
//! runs as two 32-lane host waves:
//!
//! * `emit::walk` alone cannot make such a loop exact because the loop's
//!   exit (`s_cbranch_vccnz`, `s_cbranch_scc0`) depends on wave-local data,
//!   so `together::blocks` does not treat the loop body as group-uniform;
//! * falling back to half-local reads splits the 64-lane ballot, lane-63
//!   read and intra-wave LDS counter across the two 32-lane halves,
//!   corrupting the live output (e.g. a GPU heap defragmenter's block list).
//!
//! When [`walk::exact`] declines a program, [`exact`] retries with each
//! opened `s_cbranch_execz` skip that selects **at most one console wave**
//! ([`one_console_wave`]) and is reached once by every thread of the group
//! ([`outer_every`]):
//!
//! 1. Every block on the skip's spine (around inner per-lane `s_cbranch_execz`
//!    diamonds) is run in lockstep by all threads of the group, so
//!    `lower::exchange` can place exact cross-half hand-overs there.
//! 2. Each wave-local branch on the spine that either stays on the spine or
//!    exits to the skip's join (`s_cbranch_vccz`, `s_cbranch_vccnz`,
//!    `s_cbranch_scc0`, `s_cbranch_scc1`) is lowered by reducing the single
//!    active console wave's decision across the whole thread group through a
//!    small shared-memory reduction (`Lower::lockstep_stay`), so every
//!    thread takes the same branch and increments loop counters together.
//! 3. Intra-wave LDS accesses inside a single-wave region that writes LDS
//!    are ordered across the two 32-lane halves by inserting group barriers
//!    at the spine joins after inner diamonds that touch LDS (and around
//!    spine LDS writes).
//! 4. `structure::structure_lockstep` treats the lockstep branches' edges as
//!    carrying no per-lane condition, and [`walk::idle`] verifies that lanes
//!    outside the skip's EXEC perform no memory, LDS or live-VGPR writes.
//!
//! If any check or strict lowering (half-local reads and shared-LDS races
//! off) fails, [`exact`] returns `None` and the shader translates as before.

use super::*;
use crate::gfx10::{Fields, Operand};
use crate::ir::walk::Skip;
use crate::ir::{Exit, Reg, VCC, Value};
use crate::native::StageIo;
use crate::structure::{Atom, Bool, LaneExit, Map, Set, Structured};

/// How a group-lockstep branch decides whether the group takes `stay` or
/// `exit`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum GroupCond {
    /// Stay iff some active lane has `bit` set (`s_cbranch_vccnz -> stay`
    /// or `s_cbranch_vccz -> exit`, masked by `exec`).
    AnyTrue(Bool),
    /// Stay iff some lane is active AND no active lane has `bit` set
    /// (`s_cbranch_vccnz -> exit` or `s_cbranch_vccz -> stay`, masked by `exec`).
    ActiveAndNoneTrue(Bool),
    /// Uniform scalar `s_cbranch_scc0` / `s_cbranch_scc1` whose `when`
    /// depends only on `Atom::Uniform(_)`: all active lanes of the single
    /// active console wave agree on `when`. Stay iff some active lane holds
    /// `when` (or `!when` when `invert`).
    ScalarStay { when: Bool, invert: bool },
    /// Stay iff ANY lane in the single-wave group has `bit` set (`ballot(bit) != 0`).
    AnyTrueUnmasked(Bool),
    /// Stay iff NO lane in the single-wave group has `bit` set (`ballot(bit) == 0`).
    NoneTrue(Bool),
    /// Stay iff ALL lanes in the single-wave group have `bit` set (`ballot(!bit) == 0`).
    AllTrue(Bool),
    /// Stay iff console lane 0 holds `bit` (broadcasts lane 0's uniform scalar
    /// SCC decision across both 32-lane host waves so concurrent UAV writes
    /// cannot make the two halves diverge).
    LaneZero(Bool),
    /// Constant direction (no barrier needed).
    Const(bool),
}

/// A branch lowered so every thread of the group takes `stay` or `exit`
/// together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GroupBranch {
    /// Active-lane mask (`EXEC`) at the end of this block (used by
    /// `AnyTrue`, `ActiveAndNoneTrue`, `ScalarStay`).
    pub exec: Bool,
    /// Condition to take `stay` instead of `exit`.
    pub cond: GroupCond,
    /// Target taken when `cond` holds.
    pub stay: usize,
    /// Target taken otherwise.
    pub exit: usize,
}

/// Lockstep plan handed to [`lower::lower_with`].
#[derive(Default)]
pub(crate) struct Plan {
    /// Blocks every thread of the group reaches together.
    pub blocks: Vec<bool>,
    /// On retry, lower whole-wave sections in those blocks instruction by instruction.
    pub expand_sections: bool,
    /// Subset of `blocks` on a cycle (need a post-load barrier in
    /// `exchanged_halves`).
    pub looped: Vec<bool>,
    /// Branches lowered via `Lower::lockstep_stay`.
    pub branches: Map<usize, GroupBranch>,
    /// Intra-wave LDS ordering barriers `(block, inst_index)` merged into
    /// `split_barriers`.
    pub barriers: Set<(usize, usize)>,
    /// Whether `barriers` already order all intra-wave LDS accesses of a
    /// one-wave group (so `Lower::new` marks LDS as synced).
    pub syncs_lds: bool,
}

/// `input`'s program translated with single-console-wave regions lowered in
/// group lockstep, if that makes every cross-half read and intra-wave LDS
/// access exact; `None` otherwise.
pub(super) fn exact(input: &EmitInput<'_>, options: Options) -> Option<HostShader> {
    let native = input.native;
    if !(options.halves_whole_wave
        && options.halves_walk
        && options.halves_exchange
        && options.host_wave32
        && native.stage == HwStage::Cs)
    {
        return None;
    }
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    let threads: u32 = cs.threads.iter().product();
    if (!native.wave64 && threads != 32) || (native.wave64 && threads <= 32) || threads > 1024 {
        return None;
    }

    let strict_opts = |local: bool| Options {
        halves_local: local,
        halves_shared_lds: if !options.halves_whole_wave_no_lds {
            local
        } else {
            options.halves_shared_lds
        },
        ..options
    };

    // A one-host-wave program only comes here after its normal lowering
    // refuses a mask flag. Wave64 also tries to replace approximate reads.
    if native.wave64 && emit_form_with(input, strict_opts(false), None, None).is_ok() {
        return None;
    }

    if threads <= 64 {
        return one_wave_exact(input, options, cs, threads);
    }

    // Find which blocks still need cross-half hand-overs.
    let (made, wanted) =
        lower::exchanges_wanted(|| emit_form_with(input, strict_opts(true), None, None));
    made.ok()?;
    if wanted.is_empty() {
        return None;
    }

    let mut around = vec![false; input.p.blocks.len()];
    for &b in &wanted {
        around[b] = true;
    }
    let (q, skips) = ir::walk::walked(input.p, &around)?;
    let n = q.blocks.len();

    // Identify outermost opened skips: each must have a join and must not
    // overlap another outermost skip.
    let outer: Vec<&Skip> = skips
        .iter()
        .filter(|s| !skips.iter().any(|o| !std::ptr::eq(*s, o) && o.inside[s.at]))
        .collect();
    if outer.is_empty() || outer.iter().any(|s| s.join.is_none()) {
        return None;
    }
    for (i, a) in outer.iter().enumerate() {
        for b in &outer[i + 1..] {
            if a.inside.iter().zip(&b.inside).any(|(x, y)| *x && *y) {
                return None;
            }
        }
    }

    // Prove every thread of the group reaches each outermost skip's entry
    // block `s.at` once before we introduce any group barrier inside it.
    if !outer_every(&q, &outer) {
        return None;
    }

    // Trace each outermost skip's spine, inner diamonds, lockstep branches,
    // cycle membership, and intra-wave LDS join points.
    let rpo = rpo_index(&q);
    let mut plan = Plan {
        blocks: vec![false; n],
        expand_sections: false,
        looped: vec![false; n],
        branches: Map::default(),
        barriers: Set::default(),
        syncs_lds: false,
    };
    let mut branch_specs: Vec<(usize, usize, usize)> = Vec::new();
    let mut lockstep_branch_flags = vec![false; n];
    for &s in &outer {
        let traced = trace_spine(&q, s, &around, &rpo)?;
        for b in 0..n {
            plan.blocks[b] |= traced.spine[b];
            plan.looped[b] |= traced.looped[b];
        }
        for &(b, stay, exit) in &traced.branches {
            lockstep_branch_flags[b] = true;
            branch_specs.push((b, stay, exit));
        }
        if traced.has_lds_write {
            for j in traced.diamond_lds_joins {
                plan.barriers.insert((j, 0));
            }
            for (b, block) in q.blocks.iter().enumerate().filter(|(b, _)| traced.spine[*b]) {
                for (i, inst) in block.insts.iter().enumerate() {
                    if inst_writes_lds(inst) {
                        plan.barriers.insert((b, i));
                        plan.barriers.insert((b, i + 1));
                    }
                }
            }
        }
    }
    if branch_specs.is_empty() {
        return None;
    }

    // Structure the walked program treating every lockstep branch's edges as
    // carrying no per-lane narrowing, then verify `idle` and `one_console_wave`.
    let st = structure::structure_lockstep(&q, &lockstep_branch_flags).ok()?;
    if !walk::idle(&q, &st, &skips, true) {
        return None;
    }
    for &s in &outer {
        if !one_console_wave(&q, &st, cs.threads, s.exec) {
            return None;
        }
    }

    // Resolve each lockstep branch's exact active mask and group condition.
    for (b, stay, exit) in branch_specs {
        let exec_val = ir::walk::exec_at_end(&q, b)?;
        let &exec = st.masks.get(&exec_val)?;
        let last = q.blocks[b].insts.last()?;
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[b]
        else {
            return None;
        };
        if (stay != taken && stay != not_taken) || (exit != taken && exit != not_taken) {
            return None;
        }
        let cond = match last.name() {
            name @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc_val = last.read(Reg::S(VCC))?;
                let &vcc = st.masks.get(&vcc_val)?;
                if (name == "s_cbranch_vccnz") == (stay == taken) {
                    GroupCond::AnyTrue(vcc)
                } else {
                    GroupCond::ActiveAndNoneTrue(vcc)
                }
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let support = st.bools.support(when);
                if support.is_empty() || !support.iter().all(|a| matches!(a, Atom::Uniform(_))) {
                    return None;
                }
                GroupCond::ScalarStay {
                    when,
                    invert: stay != taken,
                }
            }
            _ => return None,
        };
        plan.branches.insert(
            b,
            GroupBranch {
                exec,
                cond,
                stay,
                exit,
            },
        );
    }

    let res = resource::track(&q, &native.layout, native.stage, Some(&st)).ok()?;
    let io = io::raise(&q, native).ok()?;
    let form = EmitInput {
        c: input.c,
        native,
        p: &q,
        st: &st,
        io: &io,
        res: &res,
    };
    emit_form_with(&form, strict_opts(false), None, Some(&plan)).ok()
}

/// Whole-program lockstep lowering for a compute shader whose thread group
/// is one console wave. Its host uses one wave for wave32 or two for wave64.
///
/// On the console all threads of a one-wave group share a single PC: every
/// branch takes all lanes to the same block, and every vector/memory/LDS
/// instruction is masked by `EXEC`. Keeping the original CFG and synchronizing
/// every lane-dependent branch across the two host waves makes every block
/// run in group lockstep — enabling exact cross-half ballots, lane reads,
/// wave reductions, and barrier-ordered intra-wave LDS while preserving
/// early-outs and leaving uniform scalar branches barrier-free.
fn one_wave_exact(
    input: &EmitInput<'_>,
    options: Options,
    cs: &crate::native::ComputeIo,
    threads: u32,
) -> Option<HostShader> {
    let p = input.p;
    let n = p.blocks.len();
    if n == 0 {
        return None;
    }

    // Reachable blocks from entry `0`; refuse indirect exits.
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut reachable[b], true) {
            continue;
        }
        if matches!(p.blocks[b].exit, Exit::Indirect) {
            return None;
        }
        stack.extend(p.blocks[b].exit.successors());
    }

    let mut lockstep_branch_flags = vec![false; n];
    for b in 0..n {
        if reachable[b] && matches!(p.blocks[b].exit, Exit::Branch { .. }) {
            lockstep_branch_flags[b] = true;
        }
    }

    let st = structure::structure_lockstep(p, &lockstep_branch_flags).ok()?;
    let res = resource::track(p, &input.native.layout, input.native.stage, Some(&st)).ok()?;

    // Map SSA values to their defining instruction (for branch classification
    // and uniform-scalar verification).
    let mut defs: Map<Value, (usize, usize)> = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, i));
            }
        }
    }

    // Propagate any scalar/SCC value that could differ across lanes:
    // waterfall descriptor reads (each lane reads its own descriptor),
    // mask-op SCC outputs (not safe if merged into a scalar SCC phi), and
    // memory/LDS load or atomic results (two host waves execute loads at
    // different times and could observe concurrent writes differently).
    let mut per_lane_scalar: Set<Value> = res.waterfall.reads.iter().copied().collect();
    let mut mask_scc: Set<Value> = Set::default();
    let mut mem_scalar: Set<Value> = Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        for inst in &block.insts {
            if matches!(
                inst.fields,
                Fields::Smem { .. }
                    | Fields::Buffer { .. }
                    | Fields::Flat { .. }
                    | Fields::Image { .. }
                    | Fields::Ds { .. }
            ) {
                for &(_, w) in &inst.writes {
                    mem_scalar.insert(w);
                }
            }
            if let Some(scc) = inst.write(Reg::Scc)
                && matches!(inst.fields, Fields::Sop { .. })
                && !matches!(
                    inst.name(),
                    "s_bcnt1_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64"
                )
                && inst.reads.iter().any(|&(r, v)| {
                    matches!(r, Reg::S(_)) && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
                })
            {
                mask_scc.insert(scc);
            }
        }
    }
    let mut phi_unsafe: Set<Value> = per_lane_scalar.iter().chain(&mask_scc).copied().collect();
    loop {
        let mut changed = false;
        for (b, block) in p.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for phi in &block.phis {
                if phi.args.iter().any(|a| per_lane_scalar.contains(a))
                    && per_lane_scalar.insert(phi.value)
                {
                    changed = true;
                }
                if phi.args.iter().any(|a| phi_unsafe.contains(a))
                    && phi_unsafe.insert(phi.value)
                {
                    changed = true;
                }
                if phi.args.iter().any(|a| mem_scalar.contains(a))
                    && mem_scalar.insert(phi.value)
                {
                    changed = true;
                }
            }
            for inst in &block.insts {
                if inst.reads.iter().any(|&(_, v)| per_lane_scalar.contains(&v)) {
                    for &(_, w) in &inst.writes {
                        if per_lane_scalar.insert(w) {
                            changed = true;
                        }
                    }
                }
                if inst.reads.iter().any(|&(_, v)| phi_unsafe.contains(&v)) {
                    for &(_, w) in &inst.writes {
                        if phi_unsafe.insert(w) {
                            changed = true;
                        }
                    }
                }
                if inst.reads.iter().any(|&(_, v)| mem_scalar.contains(&v)) {
                    for &(_, w) in &inst.writes {
                        if mem_scalar.insert(w) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Compute which reachable blocks lie on a cycle (for `exchanged_halves`
    // post-load barriers).
    let mut looped = vec![false; n];
    for b in 0..n {
        if !reachable[b] {
            continue;
        }
        let mut vis = vec![false; n];
        let mut s = p.blocks[b].exit.successors();
        while let Some(x) = s.pop() {
            if x == b {
                looped[b] = true;
                break;
            }
            if reachable[x] && !std::mem::replace(&mut vis[x], true) {
                s.extend(p.blocks[x].exit.successors());
            }
        }
    }

    let mut plan = Plan {
        blocks: reachable.clone(),
        expand_sections: false,
        looped,
        branches: Map::default(),
        barriers: Set::default(),
        syncs_lds: p.wave64 && cs.lds_bytes() > 0,
    };

    // Classify every reachable branch block.
    for (b, &reaches) in reachable.iter().enumerate() {
        if !reaches {
            continue;
        }
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
            continue;
        };
        let last = p.blocks[b].insts.last()?;
        let LaneExit::Branch { when, .. } = st.exits[b] else {
            return None;
        };
        let cond = match last.name() {
            "s_cbranch_execz" => {
                let exec_val = last.read(Reg::S(crate::ir::EXEC))?;
                let &exec = st.masks.get(&exec_val)?;
                if exec == Bool::FALSE {
                    GroupCond::Const(true)
                } else if exec == Bool::TRUE {
                    GroupCond::Const(false)
                } else {
                    GroupCond::NoneTrue(exec)
                }
            }
            "s_cbranch_execnz" => {
                let exec_val = last.read(Reg::S(crate::ir::EXEC))?;
                let &exec = st.masks.get(&exec_val)?;
                if exec == Bool::TRUE {
                    GroupCond::Const(true)
                } else if exec == Bool::FALSE {
                    GroupCond::Const(false)
                } else {
                    GroupCond::AnyTrueUnmasked(exec)
                }
            }
            name @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc_val = last.read(Reg::S(VCC))?;
                let &vcc = st.masks.get(&vcc_val).or_else(|| st.other.get(&vcc_val))?;
                let nz = name == "s_cbranch_vccnz";
                if vcc == Bool::FALSE {
                    GroupCond::Const(!nz)
                } else if vcc == Bool::TRUE {
                    GroupCond::Const(nz)
                } else if nz {
                    GroupCond::AnyTrueUnmasked(vcc)
                } else {
                    GroupCond::NoneTrue(vcc)
                }
            }
            name @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                if when == Bool::TRUE || when == Bool::FALSE {
                    continue;
                }
                let scc = last.read(Reg::Scc)?;
                let support = st.bools.support(when);
                if support.as_slice() == [Atom::Uniform(scc)] {
                    // Uniform scalar SCC: synchronize via lane 0 whenever the
                    // value depends on a memory/LDS load or atomic so the two
                    // host waves cannot observe concurrent writes differently.
                    let unsafe_scc = if defs.contains_key(&scc) {
                        per_lane_scalar.contains(&scc)
                    } else {
                        phi_unsafe.contains(&scc)
                    };
                    if unsafe_scc {
                        return None;
                    }
                    if mem_scalar.contains(&scc) {
                        GroupCond::LaneZero(when)
                    } else {
                        continue;
                    }
                } else {
                    // Mask-op SCC tracked in `structure`'s `scc_lane`.
                    let &(db, di) = defs.get(&scc)?;
                    let def_name = p.blocks[db].insts[di].name();
                    // Ops that can set bits in non-dispatched lanes (`threads..64`)
                    // only match the console when all 64 lanes are dispatched.
                    if p.wave64 && threads < 64
                        && matches!(
                            def_name,
                            "s_cmp_eq_u64"
                                | "s_not_b64"
                                | "s_nor_b64"
                                | "s_nand_b64"
                                | "s_xnor_b64"
                                | "s_orn2_b64"
                        )
                    {
                        return None;
                    }
                    let is_eq64 = def_name == "s_cmp_eq_u64";
                    let is_scc1 = name == "s_cbranch_scc1";
                    // For `s_cmp_eq_u64`, `scc_lane = !(a ^ c)` and SCC=1 iff ALL
                    // lanes hold `scc_lane`. For all other mask ops, SCC=1 iff ANY
                    // lane holds `scc_lane`. `structure` negates `scc_lane` for
                    // `s_cbranch_scc0`.
                    if is_eq64 == is_scc1 {
                        GroupCond::AllTrue(when)
                    } else {
                        GroupCond::AnyTrueUnmasked(when)
                    }
                }
            }
            _ => return None,
        };
        plan.branches.insert(
            b,
            GroupBranch {
                exec: Bool::TRUE,
                cond,
                stay: taken,
                exit: not_taken,
            },
        );
    }

    // Order intra-wave LDS across the two 32-lane host waves: placing a group
    // barrier before and after every LDS write/atomic orders every RAW, WAR
    // and WAW pair across all paths and loop iterations.
    if p.wave64 && cs.lds_bytes() > 0 {
        for (b, block) in p.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if inst_writes_lds(inst) {
                    if i == 0 || block.insts[i - 1].name() != "s_barrier" {
                        plan.barriers.insert((b, i));
                    }
                    if block.insts.get(i + 1).is_none_or(|n| n.name() != "s_barrier") {
                        plan.barriers.insert((b, i + 1));
                    }
                }
            }
        }
    }

    let strict = Options {
        halves_local: false,
        halves_shared_lds: if !options.halves_whole_wave_no_lds {
            false
        } else {
            options.halves_shared_lds
        },
        ..options
    };
    let form = EmitInput {
        c: input.c,
        native: input.native,
        p,
        st: &st,
        io: input.io,
        res: &res,
    };
    let made = emit_form_with(&form, strict, None, Some(&plan));
    let wave = if p.wave64 { 64 } else { 32 };
    if threads == wave
        && matches!(made, Err(ShaderError::Unsupported { what: lower::SECTION_STEP, .. }))
    {
        // A full wave in lockstep has a host thread for every lane a
        // section enables. Let those threads execute the section directly.
        plan.expand_sections = true;
        return emit_form_with(&form, strict, None, Some(&plan)).ok();
    }
    made.ok()
}

/// Reverse-postorder index per block (`usize::MAX` if unreachable).
fn rpo_index(p: &ir::Program) -> Vec<usize> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    index
}

/// Whether every thread of the group reaches every outermost skip's entry
/// block `s.at` once, treating each outermost skip `s` as an atomic edge
/// `s.at -> s.join`.
///
/// Checked by collapsing each `s.at`'s successors to `[s.join]` and verifying
/// that for each `target = s.at`:
/// * `target` is reachable from entry `0`;
/// * every path from `0` that avoids `target` is finite, acyclic, contains
///   no `Exit::End` or `Exit::Indirect`, and has no unconditional back-edge
///   (so no lane can leave via `abort_block` before reaching `target`).
fn outer_every(p: &ir::Program, outer: &[&Skip]) -> bool {
    let n = p.blocks.len();
    let mut skip_join = vec![None; n];
    for s in outer {
        let Some(j) = s.join else {
            return false;
        };
        skip_join[s.at] = Some(j);
    }
    let succs = |b: usize| -> Vec<usize> {
        if let Some(j) = skip_join[b] {
            vec![j]
        } else {
            p.blocks[b].exit.successors()
        }
    };

    // Reachability from entry in the collapsed graph.
    let mut reached = vec![false; n];
    let mut stack = vec![0];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut reached[b], true) {
            stack.extend(succs(b));
        }
    }

    for s in outer {
        let target = s.at;
        if !reached[target] {
            return false;
        }
        // DFS from 0 stopping at `target`: must see no End/Indirect and no cycle.
        // State: 0 = unvisited, 1 = on stack, 2 = done.
        let mut state = vec![0u8; n];
        let mut dfs: Vec<(usize, usize)> = Vec::new();
        if target != 0 {
            state[0] = 1;
            dfs.push((0, 0));
        }
        while let Some(&(b, idx)) = dfs.last() {
            if skip_join[b].is_none()
                && matches!(p.blocks[b].exit, Exit::End | Exit::Indirect)
            {
                return false;
            }
            let nexts = succs(b);
            if idx < nexts.len() {
                dfs.last_mut().unwrap().1 = idx + 1;
                let nxt = nexts[idx];
                if nxt == target {
                    continue;
                }
                match state[nxt] {
                    1 => return false, // cycle bypassing target
                    0 => {
                        state[nxt] = 1;
                        dfs.push((nxt, 0));
                    }
                    _ => {}
                }
            } else {
                state[b] = 2;
                dfs.pop();
            }
        }
    }
    true
}

struct TracedSkip {
    spine: Vec<bool>,
    looped: Vec<bool>,
    branches: Vec<(usize, usize, usize)>,
    diamond_lds_joins: Vec<usize>,
    has_lds_write: bool,
}

fn inst_uses_lds(inst: &ir::Inst) -> bool {
    let name = inst.name();
    matches!(inst.fields, Fields::Ds { .. })
        && !name.starts_with("ds_swizzle")
        && !name.contains("permute")
}

fn inst_writes_lds(inst: &ir::Inst) -> bool {
    inst_uses_lds(inst) && !inst.name().starts_with("ds_read")
}

/// Traces an outermost opened skip `s`'s spine from `s.at`'s jump target to
/// `s.join`, classifying inner `s_cbranch_execz` regions as per-lane diamonds
/// and spine branches to `join` as group-lockstep branches.
fn trace_spine(p: &ir::Program, s: &Skip, wanted: &[bool], rpo: &[usize]) -> Option<TracedSkip> {
    let n = p.blocks.len();
    let join = s.join?;
    let Exit::Jump(start) = p.blocks[s.at].exit else {
        return None;
    };

    let mut spine = vec![false; n];
    let mut in_diamond = vec![false; n];
    let mut spine_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut branches = Vec::new();
    let mut diamond_lds_joins = Vec::new();
    let mut work = vec![start];

    while let Some(b) = work.pop() {
        if b == join || spine[b] {
            continue;
        }
        if !s.inside[b] {
            return None;
        }
        spine[b] = true;
        match p.blocks[b].exit {
            Exit::Jump(t) => {
                if t != join {
                    spine_succs[b].push(t);
                    work.push(t);
                }
            }
            Exit::Branch { taken, not_taken } => {
                let name = p.blocks[b].insts.last()?.name();
                if name == "s_cbranch_execz" {
                    let (d_join, d_body) = (taken, not_taken);
                    if d_join != join && !s.inside[d_join] {
                        return None;
                    }
                    // Walk the inner diamond from `d_body`, stopping at `d_join`.
                    let mut seen = vec![false; n];
                    let mut d_stack = vec![d_body];
                    let mut has_lds = false;
                    while let Some(x) = d_stack.pop() {
                        if x == d_join || seen[x] {
                            continue;
                        }
                        if x == join || x == b || !s.inside[x] {
                            return None;
                        }
                        if p.blocks[x].insts.iter().any(|i| i.name() == "s_barrier") {
                            return None;
                        }
                        seen[x] = true;
                        in_diamond[x] = true;
                        if p.blocks[x].insts.iter().any(inst_uses_lds) {
                            has_lds = true;
                        }
                        match p.blocks[x].exit {
                            Exit::End | Exit::Indirect => return None,
                            // An unconditional back-edge lowers with `abort_block`,
                            // which would let a lane miss later spine barriers.
                            Exit::Jump(t) if rpo[t] <= rpo[x] => return None,
                            exit => d_stack.extend(exit.successors()),
                        }
                    }
                    if has_lds {
                        diamond_lds_joins.push(d_join);
                    }
                    if d_join != join {
                        spine_succs[b].push(d_join);
                        work.push(d_join);
                    }
                } else if matches!(
                    name,
                    "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_scc0" | "s_cbranch_scc1"
                ) {
                    let stay = if taken == join && s.inside[not_taken] {
                        not_taken
                    } else if not_taken == join && s.inside[taken] {
                        taken
                    } else {
                        return None;
                    };
                    branches.push((b, stay, join));
                    spine_succs[b].push(stay);
                    work.push(stay);
                } else {
                    return None;
                }
            }
            Exit::End | Exit::Indirect => return None,
        }
    }

    // Spine and inner diamonds must be disjoint, and every `wanted` block in
    // this skip must sit on the spine.
    for x in 0..n {
        if spine[x] && in_diamond[x] {
            return None;
        }
        if s.inside[x] && wanted[x] && !spine[x] {
            return None;
        }
    }

    // Compute which spine blocks lie on a spine cycle.
    let mut looped = vec![false; n];
    for b in 0..n {
        if !spine[b] {
            continue;
        }
        let mut vis = vec![false; n];
        let mut st = spine_succs[b].clone();
        while let Some(x) = st.pop() {
            if x == b {
                looped[b] = true;
                break;
            }
            if !std::mem::replace(&mut vis[x], true) {
                st.extend(&spine_succs[x]);
            }
        }
    }

    let has_lds_write = (0..n)
        .filter(|&x| s.inside[x])
        .any(|x| p.blocks[x].insts.iter().any(inst_writes_lds));

    Some(TracedSkip {
        spine,
        looped,
        branches,
        diamond_lds_joins,
        has_lds_write,
    })
}

/// Whether the lane mask `exec` can be true in at most one console wave64 of
/// the thread group (so any wave-local scalar/VCC branch inside its skip has
/// at most one active console wave deciding the direction).
fn one_console_wave(p: &ir::Program, st: &Structured, threads: [u32; 3], exec: Value) -> bool {
    let total: u32 = threads.iter().product();
    if total <= 64 {
        return true;
    }
    // `v0` uniquely identifies the console wave only in a 1D group.
    if threads[1] != 1 || threads[2] != 1 {
        return false;
    }
    let total_waves = total.div_ceil(64);
    if total_waves > 64 {
        return false;
    }
    let all_waves = if total_waves == 64 {
        u64::MAX
    } else {
        (1u64 << total_waves) - 1
    };
    let lookup_mask = |v: Value| -> Option<Bool> {
        st.masks
            .get(&v)
            .or_else(|| st.other.get(&v))
            .or_else(|| st.joined.get(&v))
            .copied()
    };
    let Some(mask) = lookup_mask(exec) else {
        return false;
    };
    let Some(tid_v0) = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)).map(|(_, v)| *v) else {
        return false;
    };

    // Map each SSA value to its defining instruction, index phis by value,
    // and find `v0 >> 6` (console wave index) values if any.
    let mut defs: Map<Value, (usize, usize)> = Map::default();
    let mut phis: Map<Value, (usize, usize)> = Map::default();
    let mut wave_ids: Set<Value> = Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() {
            phis.insert(phi.value, (b, i));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, i));
            }
            if let Fields::Valu(val) = &inst.fields
                && inst.name() == "v_lshrrev_b32"
                && let [Operand::Const(k @ 128..=192), Operand::Vector { reg, .. }] = val.src[..]
                && ((k - 128) & 31) == 6
                && inst.read(Reg::V(reg)) == Some(tid_v0)
            {
                for &(r, v) in &inst.writes {
                    if matches!(r, Reg::V(_)) {
                        wave_ids.insert(v);
                    }
                }
            }
        }
    }

    let lane_masks = |v: Value| -> (u64, u64) {
        let Some(&(b, i)) = defs.get(&v) else {
            return (all_waves, all_waves);
        };
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(val) = &inst.fields else {
            return (all_waves, all_waves);
        };
        let Some(cmp) = cmp_kind(inst.name()) else {
            return (all_waves, all_waves);
        };
        let [lhs, rhs] = &val.src[..] else {
            return (all_waves, all_waves);
        };
        // Recognize comparisons of `v0` (or `v0 >> 6`) against an immediate.
        let (is_wave, flipped, k) = match (lhs, rhs) {
            (Operand::Vector { reg, .. }, op) if inst.read(Reg::V(*reg)) == Some(tid_v0) => {
                let Some(k) = const_u32(*op) else {
                    return (all_waves, all_waves);
                };
                (false, false, k)
            }
            (op, Operand::Vector { reg, .. }) if inst.read(Reg::V(*reg)) == Some(tid_v0) => {
                let Some(k) = const_u32(*op) else {
                    return (all_waves, all_waves);
                };
                (false, true, k)
            }
            (Operand::Vector { reg, .. }, op)
                if inst.read(Reg::V(*reg)).is_some_and(|x| wave_ids.contains(&x)) =>
            {
                let Some(k) = const_u32(*op) else {
                    return (all_waves, all_waves);
                };
                (true, false, k)
            }
            (op, Operand::Vector { reg, .. })
                if inst.read(Reg::V(*reg)).is_some_and(|x| wave_ids.contains(&x)) =>
            {
                let Some(k) = const_u32(*op) else {
                    return (all_waves, all_waves);
                };
                (true, true, k)
            }
            _ => return (all_waves, all_waves),
        };
        let (mut may_t, mut may_f) = (0u64, 0u64);
        for w in 0..total_waves {
            let bit = 1u64 << w;
            if is_wave {
                let hit = if flipped {
                    eval_cmp(cmp, k, w)
                } else {
                    eval_cmp(cmp, w, k)
                };
                if hit {
                    may_t |= bit;
                } else {
                    may_f |= bit;
                }
            } else {
                let lo = w * 64;
                let hi = (lo + 64).min(total);
                for t in lo..hi {
                    let hit = if flipped {
                        eval_cmp(cmp, k, t)
                    } else {
                        eval_cmp(cmp, t, k)
                    };
                    if hit {
                        may_t |= bit;
                    } else {
                        may_f |= bit;
                    }
                }
            }
        }
        (may_t, may_f)
    };

    fn eval(
        st: &Structured,
        b: Bool,
        all_waves: u64,
        lane_masks: &dyn Fn(Value) -> (u64, u64),
        phi_masks: &Map<Value, (u64, u64)>,
        memo: &mut Map<Bool, (u64, u64)>,
    ) -> (u64, u64) {
        if b == Bool::TRUE {
            return (all_waves, 0);
        }
        if b == Bool::FALSE {
            return (0, all_waves);
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let (atom, lo, hi) = st.bools.node(b).expect("non-constant");
        let (at, af) = match atom {
            Atom::Lane(v) => lane_masks(v),
            Atom::Phi(v) => phi_masks.get(&v).copied().unwrap_or((all_waves, all_waves)),
            _ => (all_waves, all_waves),
        };
        let (lt, lf) = eval(st, lo, all_waves, lane_masks, phi_masks, memo);
        let (ht, hf) = eval(st, hi, all_waves, lane_masks, phi_masks, memo);
        let r = ((af & lt) | (at & ht), (af & lf) | (at & hf));
        memo.insert(b, r);
        r
    }

    // Collect all `Atom::Phi(v)` values reachable from `mask` (transitively
    // through their incoming args), then solve their `(may_t, may_f)` masks
    // as a monotone least fixed point.
    let mut phi_masks: Map<Value, (u64, u64)> = Map::default();
    let mut phi_order: Vec<Value> = Vec::new();
    let mut todo: Vec<Bool> = vec![mask];
    let mut seen_bools: Set<Bool> = Set::default();
    while let Some(b) = todo.pop() {
        if !seen_bools.insert(b) {
            continue;
        }
        for atom in st.bools.support(b) {
            if let Atom::Phi(v) = atom
                && !phi_masks.contains_key(&v)
            {
                phi_masks.insert(v, (0, 0));
                phi_order.push(v);
                if let Some(&(pb, pi)) = phis.get(&v) {
                    for &arg in &p.blocks[pb].phis[pi].args {
                        if let Some(m) = lookup_mask(arg) {
                            todo.push(m);
                        }
                    }
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for &v in &phi_order {
            let next = match phis.get(&v) {
                Some(&(pb, pi)) => {
                    let mut acc = (0u64, 0u64);
                    let mut memo = Map::default();
                    for &arg in &p.blocks[pb].phis[pi].args {
                        let (t, f) = match lookup_mask(arg) {
                            Some(m) => eval(st, m, all_waves, &lane_masks, &phi_masks, &mut memo),
                            None => (all_waves, all_waves),
                        };
                        acc.0 |= t;
                        acc.1 |= f;
                    }
                    acc
                }
                None => (all_waves, all_waves),
            };
            if phi_masks[&v] != next {
                phi_masks.insert(v, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let (may_true, _) = eval(
        st,
        mask,
        all_waves,
        &lane_masks,
        &phi_masks,
        &mut Map::default(),
    );
    may_true.count_ones() <= 1
}

#[derive(Clone, Copy)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

fn cmp_kind(name: &str) -> Option<Cmp> {
    let rest = name
        .strip_prefix("v_cmpx_")
        .or_else(|| name.strip_prefix("v_cmp_"))?;
    let kind = rest.strip_suffix("_u32")?;
    Some(match kind {
        "lt" => Cmp::Lt,
        "le" => Cmp::Le,
        "gt" => Cmp::Gt,
        "ge" => Cmp::Ge,
        "eq" => Cmp::Eq,
        "ne" | "lg" => Cmp::Ne,
        _ => return None,
    })
}

fn eval_cmp(cmp: Cmp, a: u32, b: u32) -> bool {
    match cmp {
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Gt => a > b,
        Cmp::Ge => a >= b,
        Cmp::Eq => a == b,
        Cmp::Ne => a != b,
    }
}

fn const_u32(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Literal(k) => Some(k),
        _ => None,
    }
}
