//! A wave64 polls at most two rows of a typed input, one element per lane.
//! It carries the mask operation's SCC both as scalar data and as the
//! condition of a branch. An upper-half hit must reach both host waves.

use super::halves_local_tests::{
    PROLOGUE, S_ENDPGM, V16_IS_32_TIMES_V0, k, native, sop1, store, v, vop1, vop2,
};
use super::lower;
use super::mask_join_tests::{branch, listing, sop2};
use super::{HostShader, Options, emit_with};
use crate::dxbc::Container;
use crate::{ShaderError, io, ir, resource, structure};

const LANES: u32 = 64;
#[cfg(windows)]
const ROUNDS: u32 = 2;
const READY: u16 = 1;
const TIMED_OUT: u16 = 2;
const S_BRANCH: u8 = 2;
const S_CBRANCH_SCC1: u8 = 5;
const V_MOV_B32: u8 = 1;

fn poll() -> Vec<u32> {
    let mut words = PROLOGUE.to_vec();
    words.extend([
        0xF408_0202,
        0xFA00_0020, // s_load_dwordx4 s[8:11], s[4:5], 0x20
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        V16_IS_32_TIMES_V0,
        sop1(6, 3, 128),           // s_mov_b32 s6, 0
        vop1(17, V_MOV_B32, v(0)), // v_mov_b32 v17, v0
    ]);
    let read_row = words.len();
    words.extend([
        0xE000_2000,
        0x8002_0311,              // buffer_load_format_x v3, v17, s[8:11], 0 idxen
        0xBF8C_3F70,              // s_waitcnt vmcnt(0)
        sop2(0x00, 6, 6, 129),    // s_add_u32 s6, s6, 1
        0x7D84_0681,              // v_cmp_eq_u32 vcc, 1, v3
        sop2(0x0f, 12, 106, 126), // s_and_b64 s[12:13], vcc, exec
        sop2(0x0b, 14, 193, 128), // s_cselect_b64 s[14:15], -1, 0
    ]);
    let ready_branch = words.len();
    words.push(0); // s_cbranch_scc1 ready
    words.extend([
        vop2(17, 0x25, k(LANES as u16), 17), // v_add_nc_u32 v17, 64, v17
        0xBF0A_8206,                         // s_cmp_lt_u32 s6, 2
    ]);
    let retry_branch = words.len();
    words.push(branch(
        S_CBRANCH_SCC1,
        read_row as i16 - retry_branch as i16 - 1,
    ));
    words.push(vop1(4, V_MOV_B32, k(TIMED_OUT)));
    words.push(branch(S_BRANCH, 1));
    let ready = words.len();
    words.push(vop1(4, V_MOV_B32, k(READY)));
    words[ready_branch] = branch(S_CBRANCH_SCC1, (ready - ready_branch - 1) as i16);
    words.extend([
        vop1(1, V_MOV_B32, 14), // v_mov_b32 v1, s14
        vop1(2, V_MOV_B32, 15), // v_mov_b32 v2, s15
        vop1(3, V_MOV_B32, 6),  // v_mov_b32 v3, s6
    ]);
    for (reg, offset) in [(1, 0), (2, 4), (3, 8), (4, 12)] {
        words.extend(store(reg, offset));
    }
    words.push(S_ENDPGM);
    words
}

fn unmodeled_section() -> Vec<u32> {
    let mut words = PROLOGUE.to_vec();
    words.extend([
        V16_IS_32_TIMES_V0,
        sop1(22, 0x04, 126),    // s_mov_b64 s[22:23], exec
        0x7DA2_009F,            // v_cmpx_lt_u32 exec, 31, v0
        sop1(20, 0x25, 193),    // s_or_saveexec_b64 s[20:21], -1
        vop2(1, 0x1a, k(1), 0), // v_lshlrev_b32 v1, 1, v0
        sop1(126, 0x04, 20),    // s_mov_b64 exec, s[20:21]
        sop1(126, 0x04, 22),    // s_mov_b64 exec, s[22:23]
    ]);
    words.extend(store(1, 0));
    words.push(S_ENDPGM);
    words
}

fn translated(words: &[u32], lockstep: bool) -> Result<HostShader, ShaderError> {
    let native = native(words, LANES, 0);
    let program = ir::build(&native.code, native.wave64, native.vgprs)?;
    let structured = structure::structure(&program)?;
    let resources = resource::track(&program, &native.layout, native.stage, Some(&structured))?;
    let io = io::raise(&program, &native)?;
    let container = Container { parts: Vec::new() };
    let options = Options {
        host_wave32: true,
        halves_exchange: lockstep,
        halves_walk: lockstep,
        halves_whole_wave: lockstep,
        ..Default::default()
    };
    emit_with(
        &container,
        &native,
        &program,
        &structured,
        &io,
        &resources,
        options,
    )
}

#[test]
fn the_poll_reads_typed_rows_and_branches_on_the_mask_and_round_cap() {
    let text = listing(&poll(), true);
    for want in [
        "0x2c: buffer_load_format_x v3, v17, s[8:11], 0 idxen",
        "v_cmp_eq_u32 vcc, 1, v3",
        "s_and_b64 s[12:13], vcc, exec",
        "s_cselect_b64 s[14:15], -1, 0",
        "0x48: s_cbranch_scc1 label_0060",
        "v_add_nc_u32 v17, 64, v17",
        "s_cmp_lt_u32 s6, 2",
        "0x54: s_cbranch_scc1 label_002C",
    ] {
        assert!(text.contains(want), "{want:?} not in:\n{text}");
    }
}

#[test]
fn the_bounded_mask_poll_translates_with_exact_handover() {
    let words = poll();
    let error = translated(&words, false)
        .err()
        .expect("requires a whole-wave handover");
    assert!(
        error
            .to_string()
            .contains("the flag of a lane-mask operation read as data"),
        "{error}"
    );
    translated(&words, true).expect("exact split-wave poll");
}

#[test]
fn lockstep_emits_an_unmodeled_section_step_instruction_by_instruction() {
    let words = unmodeled_section();
    assert!(matches!(
        translated(&words, false),
        Err(ShaderError::Unsupported {
            what: lower::SECTION_STEP,
            ..
        })
    ));
    translated(&words, true).expect("exact split-wave section");
}

#[cfg(windows)]
#[test]
fn expanded_section_writes_each_lane_even_under_narrowed_exec() {
    use super::halves_local_tests::gpu::differences_in_shader;

    let shader = translated(&unmodeled_section(), true).expect("exact split-wave section");
    let want: Vec<u32> = (0..LANES).map(|lane| lane << 1).collect();
    let differences = differences_in_shader("expanded whole-wave section", &shader, 1, &want);
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[cfg(windows)]
#[test]
fn upper_half_ready_ends_the_same_round_in_every_lane() {
    use super::host::{Dispatch, Host, Root, Stride, View, view_strides};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;

    let shader = translated(&poll(), true).expect("exact split-wave poll");
    assert_eq!(shader.root_srvs, [super::VIEW_STRIDES]);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hosts = Host::each_hardware();
    if hosts.is_empty() {
        eprintln!("no SM 6.6 hardware device; skipped");
    }
    for (adapter, host) in &hosts {
        let (root, pso) = host
            .compute_pipeline(&shader)
            .unwrap_or_else(|e| panic!("{adapter}: {e}"));
        for (name, ready_index, want) in [
            (
                "late",
                Some(LANES * ROUNDS - 1),
                [u32::MAX, u32::MAX, ROUNDS, u32::from(READY)],
            ),
            ("never", None, [0, 0, ROUNDS, u32::from(TIMED_OUT)]),
            (
                "early",
                Some(LANES - 1),
                [u32::MAX, u32::MAX, 1, u32::from(READY)],
            ),
        ] {
            let mut rows = [0u32; (LANES * ROUNDS) as usize];
            if let Some(index) = ready_index {
                rows[index as usize] = 1;
            }
            let views = [
                View::Texture(1, 1, &[[0.0; 4]]),
                View::Buffer {
                    data: &rows,
                    stride: Stride::Format(DXGI_FORMAT_R32_UINT, 4),
                },
                View::RawUav(LANES * 8),
            ];
            let words = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (
                                0,
                                Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize]),
                            ),
                            (
                                1,
                                Root::View {
                                    srv: true,
                                    data: view_strides(&views),
                                },
                            ),
                        ],
                        views: &views,
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{adapter} ({name}): {e}"));
            assert_eq!(words[0].len(), (LANES * 8) as usize, "{adapter} ({name})");
            for (lane, got) in words[0].chunks_exact(8).enumerate() {
                assert_eq!(got[..4], want, "{adapter} ({name}), lane {lane}");
            }
        }
    }
}
