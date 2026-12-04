//! DXIL emission: a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it; a wave64 one on a
//! host of 32-lane waves declares 32 and runs in halves
//! ([`Options::host_wave32`]).
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host. One
//!   of two immediate samplers chosen by uniform control flow takes two
//!   entries; the sampling runs with both and the result is chosen.
//! * **Root CBVs** as root descriptors `b<i>` in [`ROOT_CBV_SPACE`], `i`
//!   the title's root parameter index ([`HostShader::root_cbvs`]); the
//!   address the title sets is the buffer's.
//! * **Root SRVs and root UAVs** (raw buffers; changed) are
//!   resource-heap views the host makes: a raw SRV (UAV) of the whole host
//!   copy holding the root address, at the heap index the host writes into
//!   the [`HostShader::user_data`] entry marked [`ROOT_SRV_VIEW`]
//!   ([`ROOT_UAV_VIEW`]) (dword `index` = the root descriptor's own first
//!   user-data dword, which such a program never reads as data), and the
//!   root address's byte offset in that copy into the entry marked
//!   [`ROOT_VIEW_OFFSET`] (its second); the shader adds that offset to
//!   every offset it reads at. Host root descriptors have no bounds, so a
//!   shader reading past the copy read other memory or faulted; through
//!   the view it reads 0 and its writes there are dropped. One view per
//!   host copy (and kind) serves every draw of a list. In programs that
//!   use title memory (below) root SRVs and UAVs are title memory instead;
//!   elsewhere [`HostShader::root_srvs`] and [`HostShader::root_uavs`] now
//!   hold only the host's own tables (`VIEW_STRIDES`).
//! * **Vertex fetch** (added). a console title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the shader reads it as the root SRV view above. The
//!   vertex index, the stride and the attribute offset are the shader's
//!   own arithmetic on data in that buffer (per-stream headers), not
//!   descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. A dynamic integer
//!   view gets a second, integer-annotated handle and guarded `.i32` loads
//!   and stores; float views keep the `.f32` path. The host's view at that
//!   index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way. Buffers read by element through
//!   the resource heap (no used-resource entry, so no stride) are raw too,
//!   addressed at element × the view's stride + offset, the stride from
//!   the view-stride table: root SRV `t`[`VIEW_STRIDES`] in
//!   [`ROOT_CBV_SPACE`], listed in [`HostShader::root_srvs`], whose dword
//!   `i` the host keeps at the byte stride of the buffer view at heap
//!   index `i`.
//! * **Constant buffers in the heap** (added): scalar buffer
//!   loads through a descriptor taken from the resource heap itself (root
//!   type 5, so no used-resource entry) read a raw buffer view, not a
//!   constant buffer view: the title's constant buffers are 16-byte
//!   aligned, the host's views 256. The host makes a raw view at the
//!   constant buffer's address for each constant buffer view in the heap.
//!   Constant buffers in descriptor tables are read the same way (scalar
//!   loads and per-lane rows), so tables are never copied per draw.
//! * **Rectangle lists** ([`rectangle_gs`]): a geometry shader made from a
//!   vertex shader's outputs completes each rectangle with its fourth
//!   corner opposite the right angle ([`right_angle`]), as the console's
//!   hardware does.
//! * **Non-provoking vertex values** : a pixel program's reads of
//!   P10 and P20 (`v_interp_mov_f32`) are flat inputs of their own
//!   ([`VERTEX_DELTAS`]), which a geometry shader made from the vertex
//!   shader computes per triangle ([`vertex_delta_gs`]). The host's
//!   `GetAttributeAtVertex` makes a pipeline D3DMetal runs as a no-op.
//! * **Heap indices** (added) are clamped to [`HEAP_VIEWS`] − 1
//!   (samplers [`HEAP_SAMPLERS`] − 1): the host's heaps have at least that
//!   many slots, those past its own null, so an index past the heap (data
//!   still wrong; the console would read whatever memory follows its heap)
//!   reads nothing instead of faulting the device.
//! * **Buffer views at computed heap indices** (added): a
//!   buffer read through a descriptor the shader takes from the resource
//!   heap itself first looks up the view-stride table (root SRV
//!   `t`[`VIEW_STRIDES`], which then covers every index below
//!   [`HEAP_VIEWS`], dynamic slots too); where it holds 0 (no buffer view
//!   there) the shader reads heap index [`NULL_BUFFER_VIEW`] instead (for
//!   unordered access the index below), which the host keeps a null raw
//!   buffer SRV (UAV). The index comes from data, and a texture descriptor
//!   read as a buffer one is a wild address (the texture's shifted 8 bits
//!   down: GPU faults at low addresses).
//! * **Heap access** ([`HostShader::heap`], [`HostShader::heap_writes`],
//!   added): whether the shader takes descriptors from the
//!   resource heap itself, and unordered access views among them; the
//!   host then keeps everything the heap's views reach current, and
//!   copies back what such views may have written.
//!
//! * **Texture atomics** (added): a texture UAV the shader uses
//!   atomically is declared a 32-bit unsigned single-channel view; the
//!   host's view at that index must be an R32 integer view. Global loads
//!   from a root SRV read it raw. 64-bit texture atomics (two dwords per
//!   value; added) are SM 6.6's on typed heap resources: the
//!   host's view must be `R32G32_UINT` (low dword in R) and the device must
//!   report 64-bit atomics on typed resources (options 9) and on descriptor
//!   heap resources (options 11), else the pipeline is refused.
//!
//! * **Root parameters past the user SGPRs** (added): a
//!   compute program whose root signature does not fit its 16 user SGPRs
//!   loads the rest from memory whose 40-bit address is in user data 0-1;
//!   the table starts with user-data dword 16. They are user data as any
//!   other: the host fills dword `index` as above.
//! * What shaders write through a root UAV is the title's to see.
//! * **Title memory** (added's unified-memory
//!   item): accesses at addresses the program computes (pointers in root
//!   constants or loaded from memory, BVH nodes) go through a page table,
//!   the root SRV `t0` in [`MEMORY_SPACE`] ([`HostShader::memory`]), dwords:
//!   4096 level-1 entries for address bits 28-39 (a level-2 block number,
//!   0 for none), then blocks of 4096 entries for bits 16-27 (64 KiB pages),
//!   two dwords each: the resource-heap index of a raw SRV of the host
//!   memory holding the page, whose raw UAV is the next index, and the low
//!   dword of the title address that memory starts at (byte offset =
//!   address low dword - it). Block 0 names null views (its entry 0 is
//!   how the shader tells a miss); addresses at or above 2^40 use it. The
//!   root UAV `u0` in [`MEMORY_SPACE`] ([`HostShader::memory_writes`]) takes
//!   bit `block × 4096 + page` for each page a shader writes (pages of an
//!   access's first and last byte: what the host copies back) and for each
//!   page with no copy an access reached, or for an address whose 256 MiB
//!   region has no block, bit `level-1 index` (block 0's bits). Reads there
//!   give 0, writes are dropped. With [`Options::cross_page_reads`] (Mac,
//!   macOS port) a read of more than a dword whose bytes
//!   reach the next 64 KiB page looks that page up too and reads its
//!   dwords there through that page's memory, which need not be the first
//!   page's (without it they lie past the first page's copy and read 0
//!   where another copy follows). In such a program (and one with root
//!   parameters past its user SGPRs) root SRVs and UAVs are title memory
//!   too: no root views; the shader reads their addresses as user data
//!   (root type [`RootType::Descriptor`] in [`HostShader::user_data`],
//!   dword 0 the address's low dword, 1 the high), and the host must have
//!   a copy holding each such address.
//! * **View addresses** ([`HostShader::view_addresses`]): a buffer
//!   descriptor's dwords 0-1 read as numbers (the BVH SRV's base address)
//!   and an image descriptor's dwords 1-3 read only for sizes come from the
//!   root SRV `t1` in [`MEMORY_SPACE`]: per resource-heap index, four
//!   dwords, a console descriptor's first four as far as the host knows
//!   them: a buffer view's title address (high dword bits 0-15; stride bits
//!   0), a texture view's width and height - 1 (dword 1 bits 30-31, dword 2
//!   bits 0-13 and 14-29), first and last level (dword 3 bits 12-15, 16-19)
//!   and type (bits 28-31) with an identity swizzle; zeros for anything
//!   else.
//! * **Descriptors read as data** (with [`Options::descriptor_as_data`],
//!   added in the macOS port:: a program that reads a
//!   descriptor's dwords as numbers and never as a resource is refused
//!   where a dword has no value (the console compiler reads a buffer's size
//!   out of its V#). With the option the host's table above also holds a
//!   buffer's dword 2, the view's record count (bytes for a raw view,
//!   records for a structured one), filled from the view the slot holds,
//!   and a scalar load through a root descriptor's address reads the
//!   resource's own memory through the title memory page table ("Title
//!   memory"), as the console's load does. A buffer's dword 3 and an image's
//!   dwords 4-7 have no host value: a program that reads one is still
//!   refused, rather than given a made-up one.
//! * **Write marks** ([`HostShader::view_marks`], with
//!   [`Options::view_marks`]; added): every store or atomic
//!   through an unordered buffer view from the heap (tables, the heap
//!   itself, root UAVs as their heap views) also sets bits in the root UAV
//!   `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`], a bitmap of
//!   [`VIEW_WRITE_BITS`] bits, so the host copies back only what shaders
//!   wrote. The root SRV `t`[`VIEW_MARKS`] there holds two dwords per heap
//!   index: a base bit and a phase (0-65535); a write of byte `x` of the
//!   view (its offset in the view, an element times the stride plus the
//!   offset) sets bit `base + ((phase + x) >> 16)`, for the access's first
//!   and last byte, at most [`VIEW_WRITE_BITS`] − 1. Base
//!   [`VIEW_MARK_NONE`]: nothing is marked. The host gives each copy of
//!   title memory a run of bits, one per 64 KiB title page it touches, and
//!   a view the bit of its first byte's page as base with that byte's
//!   offset in its page as phase. Writes at computed addresses mark the
//!   page-table bitmap instead ("Title memory").
//! * **Atomic locks** ([`Options::atomic_locks`]; added): a
//!   64-bit image atomic (an R32G32_UINT view) takes a lock word, reads
//!   the texel, writes the result and frees the lock, in a loop each lane
//!   leaves once it has had the lock. The [`ATOMIC_LOCKS`] lock words are
//!   dwords of the root UAV `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] from
//!   byte [`ATOMIC_LOCKS_AT`], past the written pages and the read marks,
//!   chosen by a hash of the coordinates (texels that share one only wait
//!   for each other), so such a shader sets [`HostShader::view_marks`] and
//!   the host makes that buffer [`VIEW_WRITES_BYTES`] long, zeroed. Locks
//!   are free again when the shader ends. The lanes of a wave take turns,
//!   one lane a turn. With [`Options::atomic_lock_rounds`] every lane first
//!   tries its lock once in each of
//!   [`ATOMIC_LOCK_ROUNDS`] rounds, the lanes that take it finishing in
//!   that round together, and only the lanes still not done take turns,
//!   in a branch a wave whose lanes all finished skips. On D3DMetal (M5 Pro)
//!   a wave's 64-bit `umax` on distinct texels took 29 µs in turns and
//!   6 µs in rounds. With [`Options::atomic_umax`] (also) a
//!   glc-clear `umax` first reduces each texel's lanes of the wave to
//!   their maximum key, one representative a group, in registers, so
//!   only the representatives run the rounds and the turns. In a pixel
//!   program helper lanes skip the lock in rounds: their atomics are
//!   discarded, so they could never take it. A
//!   lane waiting for a lock another wave holds gives up after
//!   [`ATOMIC_LOCK_SPINS`] tries in compute and mesh programs
//!   ([`ATOMIC_LOCK_SPINS_DRAWN`] in the others, whose draws macOS ends
//!   when they run long) and goes on without it, so a lock nobody frees
//!   cannot hang the GPU, but that lane's update can be lost . A
//!   lock is left taken when the host GPU ends a shader that held it, so
//!   the host frees all of them after a submission it ended. A lane that
//!   gives up adds one to the dword at [`ATOMIC_LOCKS_GAVE_UP_AT`], which
//!   the host reads, clears and logs after every submission.
//! * **Read marks** (with [`Options::view_marks`]; added):
//!   every image instruction that reads a texture shader view the program
//!   takes from the resource heap itself (not through a table, whose slots
//!   the host makes for the draw) also sets bit
//!   [`VIEW_READS`] + the view's heap index in the same bitmap, after the
//!   written pages, where still clear: the host makes views it left null
//!   until a shader reads them (textures the title placed itself). Mac
//!   (prep115): [`Options::no_read_marks`] leaves them out, and
//!   [`Options::no_write_marks`] the write marks, each on its own. With
//!   [`Options::host_read_marks`] a read whose heap index is made of the
//!   program's user data, constants and title memory the draw names is
//!   not marked by the shader: [`HostShader::host_reads`] holds a
//!   [`host_slot`] program for each value the index may take, which the
//!   host runs over the user data it binds at each draw and the memory at
//!   the submission, and marks for that submission; with
//!   [`Options::read_marks_verify`] the shader marks it too, at bit
//!   [`VIEW_READS_VERIFY`] + the index, for the host to check.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).

mod bitcode;
#[cfg(test)]
mod census_tests;
#[cfg(all(test, windows))]
mod bvh_tests;
mod container;
#[cfg(test)]
mod code_table_tests;
/// A translated pipeline's root signature as data, and its `RTS0` form.
pub mod root;
#[cfg(all(test, windows))]
mod crosslane_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(test)]
mod descriptor_as_data_tests;
#[cfg(test)]
mod exchange_tests;
#[cfg(all(test, windows))]
mod flow_tests;
#[cfg(test)]
mod f64_tests;
#[cfg(test)]
mod fast_math_tests;
#[cfg(test)]
mod f16_host_tests;
#[cfg(test)]
mod quad_swap_tests;
#[cfg(test)]
mod halves_local_tests;
#[cfg(test)]
mod halves_order_tests;
#[cfg(test)]
mod thread_counts_tests;
#[cfg(all(test, windows))]
mod halves_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
#[cfg(all(test, windows))]
mod image_store_tests;
#[cfg(test)]
mod lds_order_tests;
#[cfg(test)]
mod lds_rounds_tests;
mod lockstep;
mod lower;
#[cfg(test)]
mod clean_tests;
#[cfg(test)]
mod mac_tests;
#[cfg(test)]
mod mark_tests;
#[cfg(test)]
mod mask_flag_tests;
#[cfg(test)]
mod mask_join_tests;
mod deltas;
mod rect;
pub use container::sign as sign_container;
pub use deltas::{VERTEX_DELTA_TOP, VERTEX_DELTAS, needs_vertex_deltas, vertex_delta_gs};
pub use rect::{rectangle_gs, right_angle};
#[cfg(all(test, windows))]
mod memory_tests;
#[cfg(test)]
mod mesh_probe_tests;
mod mesh_size;
mod sampler;
#[cfg(all(test, windows))]
mod semantics_tests;
mod shader;
#[cfg(all(test, windows))]
mod stride_tests;
#[cfg(all(test, windows))]
mod synthetic_tests;
#[cfg(test)]
mod typed_buffer_tests;
#[cfg(test)]
mod uav_size_tests;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod walk;
#[cfg(test)]
mod walk_tests;
#[cfg(test)]
mod whole_wave_tests;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use sampler::StaticSampler;
pub use shader::{
    ATOMIC_LOCK_ROUNDS, ATOMIC_LOCK_SPINS, ATOMIC_LOCK_SPINS_DRAWN, ATOMIC_LOCKS, ATOMIC_LOCKS_AT,
    ATOMIC_LOCKS_GAVE_UP_AT, HEAP_SAMPLERS, HEAP_VIEWS, MEMORY_SPACE, NULL_BUFFER_VIEW,
    ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE, VIEW_INTEGER, VIEW_MARK_NONE, VIEW_MARKS,
    VIEW_READS, VIEW_READS_VERIFY, VIEW_SIGNED, VIEW_STRIDE_BITS, VIEW_STRIDES, VIEW_WRITE_BITS,
    VIEW_WRITES, VIEW_WRITES_BYTES,
};

/// Mac (prep115, [`Options::host_read_marks`]): most programs a read mark's
/// heap index gives ([`HostShader::host_reads`]: one for each value a
/// select or phi on the way may give); past it the mark stays in the
/// shader.
pub const HOST_SLOT_CHOICES: u32 = 8;
/// Mac (prep115): most words of one such program; past it the mark stays in
/// the shader.
pub const HOST_SLOT_WORDS: u32 = 512;

/// Mac (prep115, [`Options::host_read_marks`]): the programs that give the
/// heap index of a read mark the host sets for a draw
/// ([`HostShader::host_reads`]), in postfix words: [`CONST`] or [`USER`]
/// and an operand push a value; [`SEL`] pops three (condition, then, else);
/// [`LOAD_ROOT`] and its operand pop one, [`STRIDE`] one, [`LOAD_HEAP`] two;
/// [`CMP`] and an
/// LLVM integer predicate (32 to 41) pop two and push 0 or 1; the others
/// pop two (`a` then `b` on top) and push `a op b` in 32-bit wrapping
/// arithmetic, shifts by the translation's constants below 32. [`run`]
/// runs one over a draw's user data as the shader computes it, and
/// [`run_with`] with the title memory the draw's views name.
pub mod host_slot {
    /// Pushes the next word.
    pub const CONST: u32 = 0;
    /// Pushes the user-data dword the next word names (missing: 0, as the
    /// host binds them).
    pub const USER: u32 = 1;
    pub const ADD: u32 = 2;
    pub const SUB: u32 = 3;
    pub const MUL: u32 = 4;
    pub const AND: u32 = 5;
    pub const OR: u32 = 6;
    pub const XOR: u32 = 7;
    pub const SHL: u32 = 8;
    pub const LSHR: u32 = 9;
    pub const ASHR: u32 = 10;
    /// Pops the else value, the then value and the condition: then where
    /// the condition is not 0.
    pub const SEL: u32 = 11;
    /// With the next word an LLVM integer predicate (`pred::EQ` 32 to
    /// `pred::SLE` 41): 1 where it holds of `a` and `b`, else 0.
    pub const CMP: u32 = 12;
    /// Pops a byte offset: the dword there in the title memory of the root
    /// constant buffer of the root parameter the next word names (the
    /// draw's root view address).
    pub const LOAD_ROOT: u32 = 13;
    /// Pops a byte offset and below it a resource-heap index: the dword at
    /// that offset of the buffer view in that heap slot, in title memory
    /// (0 past the view's end, as the shader reads it).
    pub const LOAD_HEAP: u32 = 14;
    /// Pops a byte offset: the dword there of the host's view-stride table
    /// (`t`[`super::VIEW_STRIDES`]: per heap slot, the stride and format
    /// kind of the buffer view it holds, 0 for none).
    pub const STRIDE: u32 = 15;
    /// The smaller of `a` and `b`, unsigned (a select on their compare).
    pub const UMIN: u32 = 16;
    /// The larger of `a` and `b`, unsigned.
    pub const UMAX: u32 = 17;

    /// A dword a program reads from title memory.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Load {
        /// Of root parameter `param`'s root view, at byte `offset`.
        Root { param: u32, offset: u32 },
        /// Of the buffer view in heap slot `index`, at byte `offset`.
        Heap { index: u32, offset: u32 },
        /// Of the view-stride table, at byte `offset`.
        Stride { offset: u32 },
    }

    /// The value of `program` over the user-data dwords `user`; None for a
    /// program that is not well formed or reads title memory.
    pub fn run(program: &[u32], user: &[u32]) -> Option<u32> {
        run_with(program, user, &mut |_| None)
    }

    /// Whether `program` reads title memory ([`LOAD_ROOT`], [`LOAD_HEAP`]).
    pub fn loads(program: &[u32]) -> bool {
        let mut words = program.iter().copied();
        while let Some(word) = words.next() {
            match word {
                LOAD_ROOT | LOAD_HEAP | STRIDE => return true,
                CONST | USER | CMP => {
                    words.next();
                }
                _ => {}
            }
        }
        false
    }

    /// [`run`] with `memory` answering the program's title-memory dwords
    /// (None: unknown, and so is the value).
    pub fn run_with(program: &[u32], user: &[u32], memory: &mut dyn FnMut(Load) -> Option<u32>) -> Option<u32> {
        let mut stack: Vec<u32> = Vec::with_capacity(8);
        let mut words = program.iter().copied();
        while let Some(word) = words.next() {
            let x = match word {
                CONST => words.next()?,
                USER => user.get(words.next()? as usize).copied().unwrap_or(0),
                SEL => {
                    let (f, t, c) = (stack.pop()?, stack.pop()?, stack.pop()?);
                    if c != 0 { t } else { f }
                }
                LOAD_ROOT => {
                    let param = words.next()?;
                    let offset = stack.pop()?;
                    memory(Load::Root { param, offset })?
                }
                LOAD_HEAP => {
                    let (offset, index) = (stack.pop()?, stack.pop()?);
                    memory(Load::Heap { index, offset })?
                }
                STRIDE => {
                    let offset = stack.pop()?;
                    memory(Load::Stride { offset })?
                }
                CMP => {
                    let pred = words.next()?;
                    let (b, a) = (stack.pop()?, stack.pop()?);
                    let (sa, sb) = (a as i32, b as i32);
                    u32::from(match pred {
                        32 => a == b,
                        33 => a != b,
                        34 => a > b,
                        35 => a >= b,
                        36 => a < b,
                        37 => a <= b,
                        38 => sa > sb,
                        39 => sa >= sb,
                        40 => sa < sb,
                        41 => sa <= sb,
                        _ => return None,
                    })
                }
                _ => {
                    let (b, a) = (stack.pop()?, stack.pop()?);
                    match word {
                        ADD => a.wrapping_add(b),
                        SUB => a.wrapping_sub(b),
                        MUL => a.wrapping_mul(b),
                        AND => a & b,
                        OR => a | b,
                        XOR => a ^ b,
                        SHL if b < 32 => a << b,
                        LSHR if b < 32 => a >> b,
                        ASHR if b < 32 => ((a as i32) >> b) as u32,
                        UMIN => a.min(b),
                        UMAX => a.max(b),
                        _ => return None,
                    }
                }
            };
            stack.push(x);
        }
        (stack.len() == 1).then(|| stack[0])
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The words are postfix, in 32-bit wrapping arithmetic, and a
        /// program that is not well formed gives nothing.
        #[test]
        fn programs_run_postfix_in_wrapping_arithmetic() {
            let user = [7, 0xFFFF_FFE0, 3];
            assert_eq!(run(&[CONST, 5], &user), Some(5));
            assert_eq!(run(&[USER, 0, CONST, 2, MUL, USER, 2, ADD], &user), Some(17));
            assert_eq!(run(&[USER, 1, CONST, 64, ADD, CONST, 5, LSHR], &user), Some(1), "wraps");
            assert_eq!(run(&[USER, 1, CONST, 4, ASHR], &user), Some(0xFFFF_FFFE));
            assert_eq!(run(&[CONST, 1, CONST, 31, SHL, CONST, 1, SUB], &user), Some(0x7FFF_FFFF));
            assert_eq!(run(&[CONST, 6, CONST, 3, XOR, CONST, 12, OR, CONST, 13, AND], &user), Some(13));
            assert_eq!(run(&[USER, 9], &user), Some(0), "a dword past the user data reads 0");
            assert_eq!(run(&[CONST, 1, CONST, 32, SHL], &user), None, "a shift past 31");
            assert_eq!(run(&[CONST, 1, ADD], &user), None, "an operand short");
            assert_eq!(run(&[CONST, 1, CONST, 2], &user), None, "two values left");
            assert_eq!(run(&[CONST], &user), None, "a constant short");
            assert_eq!(run(&[99, 0], &user), None, "an unknown word");
        }

        /// Compares and selects as LLVM's `icmp` and `select`; loads ask
        /// the memory, and without one the value is unknown.
        #[test]
        fn programs_compare_select_and_load() {
            let user = [0x20_0005u32, 3];
            // umin(user[0], 2097151) as the heap index clamp is written.
            let clamp = [USER, 0, CONST, 2_097_151, CMP, 34, CONST, 2_097_151, USER, 0, SEL];
            assert_eq!(run(&clamp, &user), Some(2_097_151));
            assert_eq!(run(&clamp, &[5]), Some(5));
            assert_eq!(run(&[USER, 0, CONST, 2_097_151, UMIN], &user), Some(2_097_151));
            assert_eq!(run(&[CONST, 3, CONST, 9, UMAX], &user), Some(9));
            assert_eq!(run(&[CONST, u32::MAX, CONST, 1, CMP, 40], &user), Some(1), "signed less");
            assert_eq!(run(&[CONST, u32::MAX, CONST, 1, CMP, 36], &user), Some(0), "unsigned less");
            // The dword at user[1] * 4 + 8 of heap slot 7, then of root view 2 at 16.
            let heap = [CONST, 7, USER, 1, CONST, 4, MUL, CONST, 8, ADD, LOAD_HEAP];
            let root = [CONST, 16, LOAD_ROOT, 2, CONST, 5, LSHR];
            assert!(loads(&heap) && loads(&root) && !loads(&clamp) && !loads(&[CONST, LOAD_HEAP]));
            assert_eq!(run(&heap, &user), None, "no memory");
            let mut asked = Vec::new();
            let mut memory = |l: Load| {
                asked.push(l);
                Some(0x40)
            };
            assert_eq!(run_with(&heap, &user, &mut memory), Some(0x40));
            assert_eq!(run_with(&root, &user, &mut memory), Some(2));
            assert_eq!(asked, [Load::Heap { index: 7, offset: 20 }, Load::Root { param: 2, offset: 16 }]);
            assert_eq!(run_with(&heap, &user, &mut |_| None), None, "unknown memory");
            let stride = [CONST, 9, CONST, 4, MUL, STRIDE];
            assert!(loads(&stride));
            assert_eq!(run_with(&stride, &user, &mut |l| (l == Load::Stride { offset: 36 }).then_some(16)), Some(16));
        }
    }
}

/// The loop limit without an override: 2^14.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `MACBOX_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass is still slow (2^14 times a 4K screen
/// is about 10^11 iterations); a lower limit shows whether such loops are
/// what makes a frame slow, a higher one whether the limit cuts a genuine
/// loop short. The value is part of the translation, so the shader cache
/// must key on it (`gdk-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("MACBOX_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// `MACBOX_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the host binds as root descriptors: `t<index>`
    /// in [`ROOT_CBV_SPACE`] (the host's own tables, and title root SRVs in
    /// programs using title memory; others are views, module notes).
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the host binds as root descriptors:
    /// `u<index>` in [`ROOT_CBV_SPACE`] (likewise).
    pub root_uavs: Vec<u8>,
    /// The exclusive byte end of reads from each raw root SRV whose offsets
    /// are all known. An omitted slot may read anywhere in its buffer.
    pub root_srv_bytes: Vec<(u8, u32)>,
    /// Whether the shader reads title memory at addresses it computes: the
    /// host binds the page table `t0` in [`MEMORY_SPACE`] (module notes,
    /// "Title memory").
    pub memory: bool,
    /// Whether the host binds the page bitmap `u0` in [`MEMORY_SPACE`]
    /// (pages written and pages missed): whenever [`HostShader::memory`].
    pub memory_writes: bool,
    /// Whether it reads buffer views' title addresses or texture views'
    /// sizes from their descriptors: the host binds the view addresses `t1`
    /// in [`MEMORY_SPACE`] (module notes, "View addresses").
    pub view_addresses: bool,
    /// Whether it takes descriptors from the resource heap at indices it
    /// computes (root type 5, not through a table): the host cannot tell
    /// which views it reads, so every view in the heap must be current.
    pub heap: bool,
    /// Whether some of those are unordered access views: it may write
    /// through any of the heap's.
    pub heap_writes: bool,
    /// Whether it marks the pages it writes through buffer views: the host
    /// binds the view-mark table `t`[`VIEW_MARKS`] and the bitmap
    /// `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] (module notes, "Write
    /// marks"). Also for read marks and the locks of 64-bit atomics, which
    /// are in that bitmap.
    pub view_marks: bool,
    /// Mac (prep115, [`Options::host_read_marks`]): the read marks the host
    /// sets for each draw instead of the shader: [`host_slot`] programs
    /// that give, from the draw's user data and the title memory its views
    /// name, the heap index of every texture view the program may read
    /// through the heap at an index made of these (module notes, "Read
    /// marks").
    pub host_reads: std::sync::Arc<Vec<Vec<u32>>>,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// [`UserData::dword`] of a root descriptor's entry that takes the heap
/// index of the host's raw SRV of it (module notes, "Root SRVs and root
/// UAVs"); dwords 0 and 1 are its address (programs using title memory).
pub const ROOT_SRV_VIEW: u32 = 2;
/// As [`ROOT_SRV_VIEW`], for the raw UAV of a root UAV.
pub const ROOT_UAV_VIEW: u32 = 3;
/// [`UserData::dword`] of a root descriptor's entry that takes its
/// address's byte offset in the view [`ROOT_SRV_VIEW`] or [`ROOT_UAV_VIEW`]
/// names.
pub const ROOT_VIEW_OFFSET: u32 = 4;
/// `RootType::Other` code of a user-data dword the host fills at a dispatch
/// whose counts are threads, not groups (the console's `DispatchX` with its
/// thread-dimensions flag, 0x20): the dispatch's thread count in dimension
/// [`UserData::dword`] (0 to 2). Read only by translations made with
/// [`Options::thread_counts`]; there a lane is on at entry when its thread
/// lies below the count in each dimension wider than one thread, and a
/// count of 0 puts every lane on. The code is the one upstream/upstream port
/// and macOS port use.
pub const USER_DISPATCH_THREADS: u32 = 0x106;
/// `RootType::Other` code of a user-data dword the host fills with the
/// time between its last two presents, in seconds as an `f32` (mac): read
/// only by translations made with [`Options::frame_seconds_at`], in place
/// of the title's dword there.
pub const USER_FRAME_SECONDS: u32 = 0x107;

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants`, `Table` or `Descriptor` (see the module notes for the
    /// value).
    pub root: RootType,
    /// Dword within the parameter; for a root descriptor
    /// [`ROOT_SRV_VIEW`], [`ROOT_UAV_VIEW`] or [`ROOT_VIEW_OFFSET`] name
    /// its view's heap index or its offset in that view instead.
    pub dword: u32,
}

/// How a translation is made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// Writes through buffer views mark the pages they write (module notes,
    /// "Write marks"); the host must then bind the view-mark table and the
    /// bitmap ([`HostShader::view_marks`]).
    pub view_marks: bool,
    /// 64-bit image atomics run as 32-bit locks around plain loads and
    /// stores (module notes, "Atomic locks"), for hosts that claim the
    /// 64-bit atomics and leave the texels untouched (D3DMetal).
    pub atomic_locks: bool,
    /// With [`Options::atomic_locks`]: every lane of a wave first tries its
    /// lock in [`ATOMIC_LOCK_ROUNDS`] rounds, and only lanes still not done
    /// take turns (module notes, "Atomic locks"). The translation differs,
    /// so the shader cache keys on it.
    pub atomic_lock_rounds: bool,
    /// With [`Options::atomic_lock_rounds`]: a glc-clear 64-bit `umax`
    /// first reduces each texel's lanes of a wave to their maximum key, one
    /// representative a group locking (module notes, "Atomic locks"). The
    /// translation differs, so the shader cache keys on it.
    pub atomic_umax: bool,
    /// Compute-stage biased samples run as gradient samples with the quad
    /// gradients scaled by `2^bias`, for hosts that ignore the bias of a
    /// compute shader's sample (D3DMetal).
    pub bias_as_gradients: bool,
    /// The host's waves have at most 32 lanes (`WaveLaneCountMax` 32:
    /// NVIDIA, Intel), so it refuses `WaveSize(64)`: a console wave64
    /// compute program that needs the console's lanes runs as two waves of
    /// 32, and is refused where it reads across them (`lower::halves`).
    /// The translation differs, so the shader cache keys on it.
    pub host_wave32: bool,
    /// The host runs wave64 programs in 32-lane waves whatever `WaveSize`
    /// says (D3DMetal): a compute group that is one console wave of more
    /// than 32 lanes gets group barriers where its lanes read LDS other
    /// lanes may have written, which the console's lockstep made safe.
    pub narrow_waves: bool,
    /// With [`Options::host_wave32`]: a program that reads across the two
    /// 32-lane halves is translated with each half answering from its own
    /// lanes, as if it were the whole wave, instead of being refused
    /// (`lower::halves`, "Half-local reads"; after macOS port).
    /// Approximate where the console's wave exchanged across its halves.
    /// The translation differs, so the shader cache keys on it.
    pub halves_local: bool,
    /// With [`Options::host_wave32`]: a group of one console wave64 that
    /// shares LDS no barrier syncs is translated all the same, its two
    /// 32-lane host waves racing on that memory, instead of being refused
    /// (`lower::halves`). A test, not a fix. The shader cache keys on it.
    pub halves_shared_lds: bool,
    /// A pixel program whose `DB_SHADER_CONTROL` asks for the depth test
    /// before the shader gets DXIL's early depth-stencil flag, so fragments
    /// that fail the test never run it (`lower::mac`). The translation
    /// differs, so the shader cache keys on it.
    pub early_depth: bool,
    /// With [`Options::atomic_locks`]: helper lanes of a pixel program,
    /// whose writes the host drops, stay out of a 64-bit image atomic's
    /// lock loop (`lower::mac`, "Lock writers"). The shader cache keys on
    /// it.
    pub atomic_lock_helpers: bool,
    /// With [`Options::atomic_locks`]: a lane whose 64-bit `umax` value has
    /// a high dword below the texel's stays out of the lock loop (the
    /// same notes). The shader cache keys on it.
    pub atomic_lock_keys: bool,
    /// A compute group of one console wave that shares LDS in a way
    /// [`Options::narrow_waves`]' barriers cannot order (and that a host of
    /// 32-lane waves therefore refuses) gets the finer order of
    /// `lower::lds_order`: barriers where every lane runs, and between them
    /// only accesses whose order changes nothing. Exact, or the program
    /// stays as it was. The shader cache keys on it.
    pub lds_order: bool,
    /// With [`Options::host_wave32`]: a lane read across the two 32-lane
    /// halves, in a block every lane runs exactly once, is handed over
    /// through thread-group shared memory at a group barrier
    /// (`lower::exchange`): the console's value, where
    /// [`Options::halves_local`] gives the reader's own half's and the
    /// default refuses. The shader cache keys on it.
    pub halves_exchange: bool,
    /// A size query on a writable image asks for level 0, where DXC (and
    /// the default here) leaves the level undefined (`lower::Mac`). A
    /// writable view has one level, so it is the same query. The shader
    /// cache keys on it.
    pub uav_size_level0: bool,
    /// With [`Options::halves_exchange`]: a program whose hand-overs sit
    /// in code only some lanes run (behind an early-out, inside `if`
    /// bodies) is translated with those skips left out, every lane walking
    /// the skipped code with its EXEC bit clear, if all its reads across
    /// the halves are then handed over (`walk`). Exact, or the program
    /// stays as it was. The shader cache keys on it.
    pub halves_walk: bool,
    /// With [`Options::halves_local`]: a read across the halves that
    /// [`Options::halves_exchange`] does not hand over is handed over the
    /// way macOS port does it (: two group-shared dwords
    /// per console wave between two group barriers, in a block every lane
    /// of the group runs together, loops on a count every host wave
    /// computes alike among them), and only elsewhere answered from the
    /// reader's own half. Without half-local reads that hand-over is always
    /// made, as in macOS port. The shader cache keys on it.
    pub halves_across: bool,
    /// The dwords of one console load (`s_buffer_load_dwordx2` to `x16`
    /// from a raw view, `global_load_dwordx2` to `x4`) are read by one
    /// `rawBufferLoad` for every four of them, not one each, where the
    /// four's offset is a constant they all lie below 2^32 from
    /// (`lower::Mac::wide_loads`; after 64bitMango 759c4d6b and
    /// upstream/upstream port c36971b2). The shader cache keys on it. Mac.
    pub wide_loads: bool,
    /// 16-bit float results are the host's conversion
    /// (`dx.op.legacyF32ToF16`, toward zero by a step back where the
    /// program's MODE asks for that) instead of rounded in integer code,
    /// and the fused `v_fma_f16` an f32 multiply-add before it
    /// (`lower::host16`; from staged-copy, credit upstream). The same
    /// results where the host's conversion rounds to nearest even and keeps
    /// f16 denormals, apart from a fused multiply-add whose f32 sum lands
    /// on the midpoint of two f16s (one f16 ulp; `lower::host16` says when).
    /// The shader cache keys on it. Mac.
    pub f16_host: bool,
    /// Quad permutations of pixel and mesh programs (DPP `quad_perm`,
    /// `ds_swizzle_b32` within the quad) as one `QuadOp` where the pattern
    /// swaps lanes across X, Y or the diagonal, one `QuadReadLaneAt` where
    /// every lane reads the same one, and no read for the identity, instead
    /// of four reads and a select (`lower::quad_swap`; from staged-copy,
    /// credit upstream). Exact. The shader cache keys on it. Mac.
    pub quad_swap: bool,
    /// Every BVH node test (`image_bvh_intersect_ray`, `_bvh64_`) misses
    /// without reading the node: a box node gives no child, a triangle
    /// node the triangle miss (`lower::bvh`; after upstream
    /// 24a479d3, `MACBOX_BVH_MISS`). For hosts where the title's
    /// structures are never built. The shader cache keys on it. Mac.
    pub bvh_miss: bool,
    /// A descriptor's dwords the program only reads as numbers come from
    /// the descriptor's source instead of stopping it at the first dword
    /// the source cannot answer (`lower::mac`, "Descriptor dwords read as
    /// data"; in the macOS port:: a buffer's record count from the
    /// host's view of the slot, and the resource itself for a scalar load
    /// through a root descriptor. Off, a program that reads a buffer's
    /// dword 2 is refused. The shader cache keys on it. Mac.
    pub descriptor_as_data: bool,
    /// A compute group of one console wave that shares LDS across the
    /// rounds of a loop, with lanes that leave the program before it (the
    /// title's shadow-mask compute shaders), gets group barriers in the blocks every
    /// thread that has not ended runs as often as every other, where that
    /// orders the LDS as the console's lockstep does (`lower::lds_rounds`).
    /// It rests on a thread that has ended not holding up a group barrier
    /// (measured on D3DMetal). Exact for the LDS, or the program stays as
    /// it was. The shader cache keys on it.
    pub lds_rounds: bool,
    /// A compute program for dispatches whose counts are threads, not groups
    /// (the console's `DispatchX` with its thread-dimensions flag): the last
    /// group in a dimension is partial. The host runs whole groups, rounded
    /// up, and passes the counts ([`USER_DISPATCH_THREADS`]). Every host
    /// thread still runs, as the console's lanes exist, but a thread past a
    /// count starts with EXEC off: it stores nothing, is no bit of a ballot
    /// or a count of EXEC, and still meets the group's barriers and the
    /// halves' hand-overs. Other stages ignore it. After
    /// upstream/macOS Metal port . Mac; the shader cache
    /// keys on it.
    pub thread_counts: bool,
    /// With [`Options::halves_walk`]: the walk also opens a region whose
    /// whole-wave code (EXEC set to every lane, as the console's compiler
    /// does for a wave's sums and prefix sums) runs in lanes outside the
    /// EXEC the skip tested, where nothing after the region reads what that
    /// code leaves in their VGPRs (`walk`, "Whole-wave code"); and a
    /// first-lane read under a narrowed EXEC is handed over across the
    /// halves: the console's EXEC as a ballot, then its first lane's value
    /// (`lower::exchange`); and a group of one console wave whose LDS no
    /// barrier orders asks the walk to open the code round its accesses,
    /// which barriers then order (the walked form must not race). The
    /// title's ray bin offsets (`a whole-wave binning compute shader`) then
    /// count their packets over the whole console wave, and its ray
    /// budgeting (`a wave-compaction shader`) counts every lane's
    /// rays. Mac; the shader cache keys on it.
    pub halves_whole_wave: bool,
    /// With [`Options::halves_whole_wave`]: leave out its LDS part (the
    /// walk opening the code round unsynced one-wave LDS for barriers), as
    /// before it came (`MACBOX_HALVES_WHOLE_WAVE_LDS` lists the programs
    /// that keep it; mac, `internal notes`). The shader cache keys on it.
    pub halves_whole_wave_no_lds: bool,
    /// A vector buffer load (`buffer_load_dword*`) through a descriptor the
    /// program builds around its own constant table (`s_getpc_b64`) reads
    /// the table's dwords, 0 past its byte count (`lower::code_table`; from
    /// upstream/macOS Metal port). Off, such a load is
    /// a missing value, which can leave a program running without the
    /// table (their display LUT of one value). The shader cache keys on
    /// it. Mac.
    pub code_table_loads: bool,
    /// A read of title memory of more than a dword (scalar and global
    /// loads, root views read as title memory) whose bytes reach the next
    /// 64 KiB page looks that page up as well, in the lanes whose read
    /// crosses, and takes each dword that lies there through that page's
    /// copy (`lower::pages`; macOS port,). Off,
    /// those dwords are read through the first page's copy, past its end
    /// where the next page is another copy's: 0. The shader cache keys on
    /// it. Mac.
    pub cross_page_reads: bool,
    /// The dword at this byte of a constant buffer in a descriptor table,
    /// read by a scalar buffer load at a constant offset, is the host's
    /// frame time instead: user data [`USER_FRAME_SECONDS`]
    /// (`lower::Mac::frame_seconds_at`). The shader cache includes the offset.
    pub frame_seconds_at: Option<u32>,
    /// In halves, the analysis of which values are the same in every lane
    /// of a console wave (`lower::halves::lane_uniform`, what a first-lane
    /// read is kept for) no longer takes three lane-dependent inputs as
    /// such: `v_div_fmas`'s VCC (no operand names it), the inline sources
    /// 251-254 (VCCZ, EXECZ, SCC, the LDS direct read) and attribute
    /// operands, and the implicit vector reads of a MAC's accumulator and
    /// `v_swap_b32`'s other side. More conservative only: a first-lane read
    /// of such a value is handed over across the halves or refused instead
    /// of kept. macOS port (FIocker,
    /// 8dd30fc6). The shader cache keys on it. Mac.
    pub halves_uniform_strict: bool,
    /// A wave64 compute program of more than 32 threads, on a host of
    /// 32-lane waves, that loads a UAV (or runs an atomic on one) after a
    /// UAV store with no group barrier between, which the console wave's
    /// lockstep orders, gets group barriers with the UAV fence where every
    /// lane of the group runs together: before such a load, or at the end
    /// of a block before divergent code that reaches one
    /// (`lower::uav_order`). A load in divergent code that only divergent
    /// stores reach stays as it was. Exact where it applies; it costs a
    /// group barrier per site, and since addresses are not looked at, also
    /// in programs whose lanes only load back their own stores. Hand port
    /// of macOS port .
    /// The shader cache keys on it. Mac.
    pub halves_order: bool,
    /// The clean-up passes run over each translated module before it is
    /// written ([`clean`]: a set of its bits; 0, the default: none, the
    /// module as lowering made it). Every pass is exact: the program
    /// computes the same values and has the same effects for every input,
    /// with fewer instructions (unread values and duplicates left out,
    /// integer constants folded, guards a branch already decided taken as
    /// decided). From staged-copy (upstream), `emit/bitcode/opt.rs`. The
    /// shader cache keys on it. Mac.
    pub shader_clean: u32,
    /// Exact shortcuts in the float lowering (`lower::fast_math`): a
    /// minimum or maximum of one value twice, or with a constant that is no
    /// zero after the flush, leaves out the fix-up for zeros of opposite
    /// signs, and the other operand's flush where the constant beats every
    /// denormal; a legacy multiply with a constant whose exponent bits are
    /// 0 is +0, and a legacy square, or a positive normal constant times a
    /// value converted from an integer, is the plain product. Results are
    /// what they are without it, bit for bit. After staged-copy's
    /// `FAST_MATH` (upstream, `fork/gdk-shader-speed.patch`). The
    /// shader cache keys on it. Mac.
    pub fast_math: bool,
    /// With [`Options::halves_whole_wave`]: a first-lane read under a
    /// narrowed EXEC is handed over across the halves at one group barrier
    /// (each half's ballot of EXEC and the value of its own first lane in
    /// it, `lower::exchange`) instead of two (the ballot, then the chosen
    /// lane's value), and with one dword a host wave instead of one a
    /// thread. The same value. After staged-copy's `FAST_EXCHANGE`
    /// (upstream, `fork/gdk-shader-speed.patch`: the fused pair
    /// exchange). The shader cache keys on it. Mac.
    pub halves_fast_first: bool,
    /// The console's flush of 32-bit denormals (`Lower::ftz`, five
    /// instructions) is left out where the value cannot be one
    /// (`lower::fast_math`, "Values known flushed"): the result of a
    /// minimum, maximum or median (so `v_max3_f32`'s second step, and a
    /// minimum of a maximum), a result after an output modifier, a flushed
    /// value clamped, a value converted from an integer; a constant's flush
    /// is a constant. The same results, bit for bit. Mac (in the spirit of
    /// staged-copy's `FAST_MATH`). The shader cache keys on it.
    pub fast_flush: bool,
    /// With [`Options::view_marks`]: no read marks (module notes, "Read
    /// marks"); write marks as before. The host then never learns which
    /// texture views a program takes from the heap reads, so views left
    /// null until read stay null: for measurements. The shader cache keys
    /// on it. Mac.
    pub no_read_marks: bool,
    /// With [`Options::view_marks`]: no write marks (module notes, "Write
    /// marks"); read marks as before. Shaders' writes through heap buffer
    /// views then go back into title memory only where a list declared
    /// them: for measurements. The shader cache keys on it. Mac.
    pub no_write_marks: bool,
    /// With [`Options::view_marks`] (mac, prep115): a read mark whose heap
    /// index is made of the program's user data, constants, and dwords of
    /// title memory the draw names (root constant buffers at constant rows,
    /// heap buffer views at indices and offsets made of these) is left to
    /// the host ([`HostShader::host_reads`]), which works the index out for
    /// each draw from the user data it binds and that memory at the draw's
    /// submission, and marks it before the submission runs. Every slot the
    /// shader would mark, or more, where title memory then holds what the
    /// shader reads (not where the GPU writes it first: the verify mode
    /// counts those). A mark repeated in the same block with no branch
    /// since is left out (exact). The others stay in the shader. The
    /// shader cache keys on it.
    pub host_read_marks: bool,
    /// With [`Options::host_read_marks`] (mac, prep115): the marks left to
    /// the host are set by the shader as well, in their own bits from
    /// [`VIEW_READS_VERIFY`], so the host can count reads it did not work
    /// out. The shader cache keys on it.
    pub read_marks_verify: bool,
}

/// The clean-up passes [`Options::shader_clean`] can ask for, by bit (mac;
/// from staged-copy's `emit/bitcode/opt.rs`).
pub mod clean {
    /// Instructions without an effect that nothing reads are left out.
    pub const DEAD: u32 = super::bitcode::opt::DEAD;
    /// Integer arithmetic on constants is done, identities give their
    /// operand, a branch on a constant goes one way.
    pub const FOLD: u32 = super::bitcode::opt::FOLD;
    /// An instruction without an effect that repeats one every path to it
    /// ran gives that one's result.
    pub const REUSE: u32 = super::bitcode::opt::REUSE;
    /// Behind a branch, its condition (and what it was made of) is known.
    pub const FACTS: u32 = super::bitcode::opt::FACTS;
    /// Within a block, a read of a place read before gives that read's
    /// value while nothing is stored between.
    pub const LOADS: u32 = super::bitcode::opt::LOADS;
    /// Every pass.
    pub const ALL: u32 = super::bitcode::opt::ALL;
}

/// Metal's limit on a mesh shader's outputs per thread group, in bytes
/// : D3DMetal makes such a pipeline, then marks it a no-op, so its
/// draws are dropped without an error.
pub const METAL_MESH_OUTPUT_BYTES: u32 = 32768;

/// A translated mesh shader's declared outputs per thread group: the counts
/// it declares (the console program's maxima), the signature components
/// of a vertex and of a primitive, and their bytes as D3DMetal lays them
/// out (`mesh_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshOutputs {
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_components: u32,
    pub primitive_components: u32,
    /// The bytes of one vertex and of one primitive by the measured rule.
    pub vertex_bytes: u32,
    pub primitive_bytes: u32,
}

impl MeshOutputs {
    /// The outputs' size as MacBox and the DXIL validator count it: 4
    /// bytes per declared component of each declared vertex and primitive
    /// (indices are not counted). This is not what Metal tests against its
    /// limit, though it was taken for that until:
    /// [`MeshOutputs::metal_bytes`] is. It never exceeds Metal's count, so
    /// outputs over the limit by this count are over it for Metal too; it
    /// still decides which programs get their counts capped and which pairs
    /// are linked, as before.
    pub fn bytes(&self) -> u32 {
        4 * (self.vertex_components * self.vertices + self.primitive_components * self.primitives)
    }

    /// The outputs' size as Metal counts it behind D3DMetal, the number
    /// compared with [`METAL_MESH_OUTPUT_BYTES`]: measured with the probe
    /// (`mesh_probe_tests`), the rule in `mesh_size`. Elements cost 4 bytes
    /// a component plus what their alignment wastes, clip distances 16
    /// bytes more, and vertices count in fours.
    pub fn metal_bytes(&self) -> u32 {
        mesh_size::total_bytes(self.vertex_bytes, self.primitive_bytes, self.vertices, self.primitives)
    }

    /// The outputs of a mesh shader being lowered: its declared counts and
    /// the signature elements that have a register, in the signature's
    /// order.
    pub(crate) fn of(
        outputs: &[container::SigElement],
        prims: &[container::SigElement],
        vertices: u32,
        primitives: u32,
    ) -> Self {
        let components = |els: &[container::SigElement]| {
            els.iter()
                .filter(|e| e.row.is_some())
                .map(|e| u32::from(e.cols))
                .sum()
        };
        MeshOutputs {
            vertices,
            primitives,
            vertex_components: components(outputs),
            primitive_components: components(prims),
            vertex_bytes: mesh_size::struct_bytes(outputs),
            primitive_bytes: mesh_size::struct_bytes(prims),
        }
    }
}

/// The declared outputs of a translated mesh shader: the counts from its
/// `PSV0` part, the elements from its `OSG1` and `PSG1`. None for other
/// stages or a container without them. The parts list the elements by
/// register, and D3DMetal lays them out in the order of the DXIL metadata:
/// the two agree for the translator's own shaders, whose signatures are in
/// register order (the console's are, and a linked pair's are made so).
pub fn mesh_outputs(dxil: &[u8]) -> Option<MeshOutputs> {
    use crate::dxbc::u32_at;
    let c = Container::parse(dxil).ok()?;
    let psv = c.part(FourCC::PSV0)?.data;
    // The runtime info follows its size; mesh fields up to byte 33.
    let size = u32_at(psv, 0).ok()? as usize;
    let info = psv.get(4..4 + size).filter(|i| i.len() >= 33)?;
    // Shader kind 13: mesh.
    if info[24] != 13 {
        return None;
    }
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    let elements = |fourcc| -> Option<Vec<container::SigElement>> {
        match c.part(fourcc) {
            Some(part) => signature(part.data).ok(),
            None => Some(Vec::new()),
        }
    };
    Some(MeshOutputs::of(&elements(FourCC::OSG1)?, &elements(FourCC::PSG1)?, half(12), half(14)))
}

/// Channels written by the pixel program, in RGBA bit order at each `SV_Target` index.
/// A missing or malformed `OSG1` yields `None`. A valid signature with no
/// color writes yields all zeros. These indices precede any pipeline blend mapping.
pub fn pixel_color_exports(dxil: &[u8]) -> Option<[u8; 8]> {
    use crate::dxbc::u32_at;
    let container = Container::parse(dxil).ok()?;
    let signature = container.part(FourCC::OSG1)?.data;
    let count = u32_at(signature, 0).ok()? as usize;
    let base = u32_at(signature, 4).ok()? as usize;
    if base < 8 {
        return None;
    }
    let end = base.checked_add(count.checked_mul(32)?)?;
    let mut exports = [None; 8];
    for row in signature.get(base..end)?.chunks_exact(32) {
        let name = u32_at(row, 4).ok()? as usize;
        if u32_at(row, 0).ok()? != 0 || name < end || !signature.get(name..)?.contains(&0) {
            return None;
        }
        match u32_at(row, 12).ok()? {
            64 => {} // D3D_NAME_TARGET
            65..=69 => continue, // Depth, coverage, or stencil reference.
            _ => return None,
        }
        let target = u32_at(row, 8).ok()?;
        let channels = exports.get_mut(target as usize)?;
        if u32_at(row, 20).ok()? != target || channels.is_some() {
            return None;
        }
        *channels = Some(row[24] & !row[25] & 0xf); // Declared and not NeverWrites.
    }
    Some(exports.map(|channels| channels.unwrap_or(0)))
}

struct Prepared<'a> {
    c: Container<'a>,
    native: NativeProgram,
    p: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

fn prepare(container: &[u8]) -> Result<Prepared<'_>, ShaderError> {
    prepare_for(container, false)
}

/// [`prepare`]; `thread_counts`: a compute program is structured with EXEC
/// on entry the lanes a dispatch counted in threads launches
/// ([`Options::thread_counts`]).
fn prepare_for(container: &[u8], thread_counts: bool) -> Result<Prepared<'_>, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let (mut p, mut st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs)?;
    if thread_counts && native.stage == HwStage::Cs {
        p.thread_counts = true;
        st = structure::structure(&p);
    }
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    Ok(Prepared {
        c,
        native,
        p,
        st,
        io,
        res,
    })
}

/// Arbitrary (`kind == 0`) input channels read by an emitted pixel shader,
/// keyed by `(UPPERCASE_NAME, semantic_index)` -> 4-bit absolute channel mask.
fn pixel_input_reads(dxil: &[u8]) -> Result<lower::KeptOutputs, ShaderError> {
    let c = Container::parse(dxil)?;
    let Some(part) = c.part(FourCC::ISG1) else {
        return Ok(lower::KeptOutputs::new());
    };
    let mut reads = lower::KeptOutputs::new();
    let count = crate::dxbc::u32_at(part.data, 0)? as usize;
    let base = crate::dxbc::u32_at(part.data, 4)? as usize;
    for i in 0..count {
        let at = base + 32 * i;
        // System value at +12: 0 is arbitrary (non-SV).
        if crate::dxbc::u32_at(part.data, at + 12)? != 0 {
            continue;
        }
        let name_at = crate::dxbc::u32_at(part.data, at + 4)? as usize;
        let name = part
            .data
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let index = crate::dxbc::u32_at(part.data, at + 8)?;
        let rw = *part
            .data
            .get(at + 25)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if rw != 0 {
            let key = (String::from_utf8_lossy(name).to_ascii_uppercase(), index);
            *reads.entry(key).or_insert(0) |= rw;
        }
    }
    Ok(reads)
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container, without write marks.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate_with(container, Options::default())
}

/// [`translate`] made as `options` say.
pub fn translate_with(container: &[u8], options: Options) -> Result<HostShader, ShaderError> {
    let prep = prepare_for(container, options.thread_counts)?;
    emit_pruned(
        &EmitInput {
            c: &prep.c,
            native: &prep.native,
            p: &prep.p,
            st: &prep.st,
            io: &prep.io,
            res: &prep.res,
        },
        options,
        None,
    )
}

/// Re-translates a mesh shader together with its paired pixel shader (or
/// `None` for depth-only draws), pruning arbitrary mesh outputs the pixel
/// shader never reads so the mesh shader fits within [`METAL_MESH_OUTPUT_BYTES`]
/// (32 KiB) while keeping both stages' signatures linked for D3D12.
///
/// `merge` (macOS port): 1 also makes each output row that holds several
/// elements one element in both stages, 2 makes every row a whole `float4`,
/// 3 is 1 with the rows in the order that wastes least (`lower::plan_merge`),
/// 4 is 3 with the rows of clip and cull distances last, 5 is 4 with the
/// three-component rows first and the `float4` rows last, 6 is the order
/// that is smallest by the measured rule (`mesh_size`), with elements the
/// pixel shader reads with a gap declared as their read parts, 8 is 6 with
/// clip distances that never clip left out (`lower::idle_clip`, exact), 7 is
/// 8 with the clip distances of a pair still over Metal's limit passed as an
/// ordinary element that the pixel shader discards by (not exact:
/// `lower::mesh`, `Lower::soft_clip`); then the size is not checked here
/// (the caller logs what was made, with Metal's count).
pub fn translate_linked(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    options: Options,
    merge: u8,
) -> Result<(HostShader, Option<HostShader>), ShaderError> {
    let mp = prepare(mesh)?;
    let ms_in = EmitInput {
        c: &mp.c,
        native: &mp.native,
        p: &mp.p,
        st: &mp.st,
        io: &mp.io,
        res: &mp.res,
    };
    let emit_mesh = |reads: &lower::KeptOutputs| {
        let linked = emit_pruned(&ms_in, options, Some(reads))?;
        let bytes = mesh_outputs(&linked.dxil)
            .ok_or(ShaderError::Malformed(
                "linked shader has no mesh output declaration",
            ))?
            .bytes();
        if merge == 0 && bytes > METAL_MESH_OUTPUT_BYTES {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "mesh outputs required by the next stage exceed 32 KiB",
            });
        }
        Ok(linked)
    };
    let Some(ps_bytes) = pixel else {
        return Ok((emit_mesh(&lower::KeptOutputs::new())?, None));
    };
    let pp = prepare(ps_bytes)?;
    if pp.native.stage != HwStage::Ps {
        return Err(ShaderError::Malformed(
            "mesh output consumer is not a pixel shader",
        ));
    }
    let ps_in = EmitInput {
        c: &pp.c,
        native: &pp.native,
        p: &pp.p,
        st: &pp.st,
        io: &pp.io,
        res: &pp.res,
    };
    let full_ps = emit_pruned(&ps_in, options, None)?;
    let mut reads = pixel_input_reads(&full_ps.dxil)?;
    if merge != 0 {
        let outputs = match mp.c.part(FourCC::OSG1) {
            Some(part) => signature(part.data)?,
            None => Vec::new(),
        };
        // Level 7: the bytes a vertex may take, by Metal's count.
        let soft_clip = match (&mp.native.io, merge) {
            (crate::native::StageIo::Ms(ms), 7) => {
                let prims = match mp.c.part(FourCC::PSG1) {
                    Some(part) => mesh_size::struct_bytes(&signature(part.data)?),
                    None => 0,
                };
                let left = METAL_MESH_OUTPUT_BYTES.saturating_sub(prims * ms.max_primitives);
                Some(left / ms.max_vertices.next_multiple_of(4).max(4))
            }
            _ => None,
        };
        // Levels 7 and 8: clip distances that never clip are left out,
        // unless the pixel shader reads a clip distance.
        let reads_clip = match Container::parse(&full_ps.dxil)?.part(FourCC::ISG1) {
            Some(part) => {
                // As `pixel_input_reads`: the system value at +12 (2: clip
                // distance), the components read at +25.
                let count = crate::dxbc::u32_at(part.data, 0)? as usize;
                let base = crate::dxbc::u32_at(part.data, 4)? as usize;
                (0..count).any(|i| {
                    let at = base + 32 * i;
                    crate::dxbc::u32_at(part.data, at + 12).is_ok_and(|sv| sv == 2)
                        && part.data.get(at + 25).is_none_or(|&rw| rw != 0)
                })
            }
            None => false,
        };
        let live_clip = if merge >= 7 && !reads_clip { lower::idle_clip(&mp.p, &mp.io, &outputs) } else { Vec::new() };
        lower::plan_merge(&mut reads, &outputs, merge == 2, merge >= 3, merge >= 4, merge == 5, merge >= 6, soft_clip, &live_clip);
    }
    let linked_ms = emit_mesh(&reads)?;
    let linked_ps = emit_pruned(&ps_in, options, Some(&reads))?;
    Ok((linked_ms, Some(linked_ps)))
}

struct EmitInput<'a> {
    c: &'a Container<'a>,
    native: &'a NativeProgram,
    p: &'a ir::Program,
    st: &'a structure::Structured,
    io: &'a io::Io,
    res: &'a resource::Resources,
}

/// Emits a program whose earlier stages already ran, without write marks.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_with(c, native, p, st, io, res, Options::default())
}

/// Size queries on writable images in the translations this thread made
/// since the last call: from a descriptor's dwords, by `image_get_resinfo`
/// (`Options::uav_size_level0` changes what they ask; mac).
pub fn uav_size_queries() -> [u32; 2] {
    lower::take_uav_size_queries()
}

/// Buffer loads through a descriptor built around the code's constant
/// table in the translations this thread made since the last call
/// (`Options::code_table_loads` reads them; mac). A program lowered twice
/// counts twice: only none or some is meant.
pub fn code_table_loads() -> u32 {
    lower::take_code_table_loads()
}

/// Wave64 compute programs of more than 32 threads that load a UAV (or run
/// an atomic on one) after a UAV store with no group barrier between, which
/// the console's lockstep orders and 32-lane host waves do not
/// (`lower::uav_order`; macOS port, mac): in
/// the translation this thread made last, since the last call, the group
/// barriers that would order it and the sites in divergent code no barrier
/// can. `None`: no such program.
pub fn halves_order_sites() -> Option<[u32; 2]> {
    lower::take_halves_order()
}

/// [`emit`] made as `options` say.
pub fn emit_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    options: Options,
) -> Result<HostShader, ShaderError> {
    emit_pruned(
        &EmitInput {
            c,
            native,
            p,
            st,
            io,
            res,
        },
        options,
        None,
    )
}

fn emit_pruned(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
) -> Result<HostShader, ShaderError> {
    // Mac (`Options::shader_clean`): the modules made from here on get the
    // clean-up passes.
    let _clean = shader::CleanScope::new(options.shader_clean);
    // Mac (`Options::halves_walk`): the program with its hand-overs opened
    // to every lane, where that makes it exact.
    if keep.is_none() {
        if let Some(exact) = walk::exact(input, options) {
            return Ok(exact);
        }
        if let Some(exact) = lockstep::exact(input, options) {
            return Ok(exact);
        }
    }
    emit_form(input, options, keep)
}

/// [`emit_pruned`] of the program as `input` has it.
fn emit_form(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
) -> Result<HostShader, ShaderError> {
    emit_form_with(input, options, keep, None)
}

fn emit_form_with(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
    lockstep: Option<&lockstep::Plan>,
) -> Result<HostShader, ShaderError> {
    let EmitInput {
        c,
        native,
        p,
        st,
        io,
        res,
    } = *input;
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Direct console reads below select the exact sample/centroid
            // mode. DXIL defaults index 0 to perspective and index 1 to affine.
            (28, 9) if e.index == 1 => 4,
            (28, 9) => 2,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (a console title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = |st, res| lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs: inputs.clone(),
        outputs: outputs.clone(),
        prims: prims.clone(),
        mesh_stride,
        view_marks: options.view_marks,
        atomic_locks: options.atomic_locks,
        atomic_lock_rounds: options.atomic_lock_rounds,
        atomic_umax: options.atomic_umax,
        bias_as_gradients: options.bias_as_gradients,
        host_wave32: options.host_wave32,
        narrow_waves: options.narrow_waves,
        halves_local: lower::HalvesLocal {
            reads: options.halves_local,
            lds: options.halves_shared_lds,
        },
        mac: lower::Mac {
            early_depth: options.early_depth,
            lock_helpers: options.atomic_lock_helpers,
            lock_keys: options.atomic_lock_keys,
            lds_order: options.lds_order,
            exchange: options.halves_exchange,
            uav_level0: options.uav_size_level0,
            walk: options.halves_walk,
            across: options.halves_across,
            wide_loads: options.wide_loads,
            f16_host: options.f16_host,
            quad_swap: options.quad_swap,
            bvh_miss: options.bvh_miss,
            descriptor_as_data: options.descriptor_as_data,
            code_table_loads: options.code_table_loads,
            cross_page_reads: options.cross_page_reads,
            frame_seconds_at: options.frame_seconds_at,
            lds_rounds: options.lds_rounds,
            whole_wave: options.halves_whole_wave,
            whole_wave_no_lds: options.halves_whole_wave_no_lds,
            uniform_strict: options.halves_uniform_strict,
            halves_order: options.halves_order,
            fast_math: options.fast_math,
            fast_first: options.halves_fast_first,
            fast_flush: options.fast_flush,
            no_read_marks: options.no_read_marks,
            no_write_marks: options.no_write_marks,
            host_read_marks: options.host_read_marks,
            read_marks_verify: options.host_read_marks && options.read_marks_verify,
        },
    };
    let l = match lower::lower_with(&parts(st, res), keep, lockstep) {
        // Discarded lanes kept on as helpers can read what no surviving
        // lane does (a register only killed lanes skipped writing); such a
        // program kills them as the console does (`structure::killing`).
        Err(_) if !st.discards.is_empty() => {
            let st = structure::killing(p)?;
            let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
            lower::lower_with(&parts(&st, &res), keep, lockstep)?
        }
        l => l?,
    };
    Ok(HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_srv_bytes: l.root_srv_bytes,
        memory: l.memory,
        memory_writes: l.memory_writes,
        view_addresses: l.view_addresses,
        heap: l.heap,
        heap_writes: l.heap_writes,
        view_marks: l.view_marks,
        host_reads: std::sync::Arc::new(l.host_reads),
    })
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // D3D_NAME_BARYCENTRICS -> DXIL semantic kind
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }
    use super::container::SigElement;
    #[cfg(windows)]
    use super::shader::Shader;
    use super::*;

    /// A translated mesh shader's output bytes, as the runtime counts them.
    fn mesh_bytes(dxil: &[u8]) -> Option<u32> {
        mesh_outputs(dxil).map(|o| o.bytes())
    }
    use crate::native::{ComputeIo, StageIo};

    fn pixel_output(target: u32, usage: u8) -> SigElement {
        SigElement {
            name: "SV_Target".into(),
            index: target,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(target),
            col: 0,
            cols: 4,
            usage,
            half: false,
        }
    }

    #[test]
    fn pixel_exports_report_written_channels_by_semantic() {
        let mut depth = pixel_output(0, 1);
        depth.name = "SV_Depth".into();
        depth.kind = 17;
        depth.row = None;
        depth.cols = 1;
        let mut target7 = pixel_output(7, 0b0010);
        target7.cols = 2;
        let outputs = [pixel_output(1, 0b1000), depth, pixel_output(0, 0b0101), target7];
        let mut signature = container::signature(&outputs, false);
        // OSG1 rows are ordered by register, with the depth output last.
        // Leave the undeclared Target7 channels unset in NeverWrites.
        signature[8 + 2 * 32 + 25] = 0b0001;
        let program = crate::dxbc::build(&[(FourCC::OSG1, &signature)]);
        assert_eq!(pixel_color_exports(&program), Some([5, 8, 0, 0, 0, 0, 0, 2]));
    }

    #[test]
    fn pixel_exports_distinguish_no_writes_from_unknown() {
        let signature = container::signature(&[pixel_output(0, 0)], false);
        let empty = container::signature(&[], false);
        for signature in [&signature, &empty] {
            let program = crate::dxbc::build(&[(FourCC::OSG1, signature)]);
            assert_eq!(pixel_color_exports(&program), Some([0; 8]));
        }
        assert_eq!(pixel_color_exports(&crate::dxbc::build(&[])), None);
    }

    #[test]
    fn pixel_exports_reject_malformed_signatures() {
        let signature = container::signature(&[pixel_output(0, 1)], false);
        let truncated = crate::dxbc::build(&[(FourCC::OSG1, &signature[..8])]);
        assert_eq!(pixel_color_exports(&truncated), None);
        let mut inconsistent = pixel_output(1, 1);
        inconsistent.row = Some(0);
        let signature = container::signature(&[inconsistent], false);
        let program = crate::dxbc::build(&[(FourCC::OSG1, &signature)]);
        assert_eq!(pixel_color_exports(&program), None);
    }

    #[test]
    fn indexed_move_initializes_an_input_before_its_first_use() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Case {
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        }
        use Case::*;

        // A two-block do-while loop writes v[M0] from v2, then exports v1.
        // On the first two passes M0 selects v0 and v1 respectively. Both
        // registers initially contain raw perspective pull-model values, which
        // have no direct translation (the direct modes now do), so a loop
        // wrongly accepted shows as a successful lowering and a loop whose
        // output still reads the input stays unsupported.
        let words = |case| {
            let init = match case {
                WrongStart => 0xbe80_0382,   // s_mov_b32 s0, 2
                Wrap => 0xbe80_03c1,         // s_mov_b32 s0, -1
                UnknownStart => 0x8000_8080, // s_add_u32 s0, 0, 0
                _ => 0xbe80_0380,            // s_mov_b32 s0, 0
            };
            let mut w = vec![init, 0x7e04_0281, 0xbf82_0000]; // v_mov_b32 v2, 1; s_branch header
            let latch = w.len();
            if case == EarlyExit {
                w.extend([0xbf06_8000, 0xbf85_0000]); // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 exit
            }
            w.push(0xbe80_0302); // s_mov_b32 s0, s2
            let header = w.len();
            w[2] |= (header - 3) as u32;
            w.push(0xbefc_0300); // s_mov_b32 m0, s0
            w.push(match case {
                SkippedSlot => 0x8102_8200, // s_add_i32 s2, s0, 2
                Decrement => 0x8102_c100,   // s_add_i32 s2, s0, -1
                _ => 0x8102_8100,           // s_add_i32 s2, s0, 1
            });
            if case == ReadBeforeWrite {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            if case == MaskedWrite {
                w.extend([0x7d84_0480, 0xbe84_3c6a]); // v_cmp_eq_u32 vcc, 0, v2; s_and_saveexec_b32 s4, vcc_lo
            }
            w.push(match case {
                SourceIsOld => 0x7e00_8501, // v_movreld_b32 v0, v1
                NonzeroBase => 0x7e02_8502, // v_movreld_b32 v1, v2
                _ => 0x7e00_8502,           // v_movreld_b32 v0, v2
            });
            if case == MaskedWrite {
                w.push(0x887e_047e);
            } // s_or_b32 exec_lo, exec_lo, s4
            if case == ReadOnBackedge {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            let branch = if case == DivergentExit {
                w.push(0x7d84_0480); // v_cmp_eq_u32 vcc, 0, v2
                0xbf87_0000 // s_cbranch_vccnz latch
            } else {
                w.push(if matches!(case, ShortLoop | NonzeroBase) {
                    0xbf06_8102
                } else {
                    0xbf06_8402
                }); // s_cmp_eq_u32 s2, 1/4
                if case == ClobberedScc {
                    w.push(0xbf06_8000); // s_cmp_eq_u32 s0, 0 exits on the first pass
                }
                0xbf84_0000 // s_cbranch_scc0 latch
            };
            let rel = latch as i32 - (w.len() as i32 + 1);
            w.push(branch | u32::from(rel as u16));
            let exit = w.len();
            if case == EarlyExit {
                w[latch + 1] |= (exit - latch - 2) as u32;
            }
            let output = if matches!(case, ReadBeforeWrite | ReadOnBackedge) {
                3
            } else {
                1
            };
            w.extend([0xf800_1801, output, 0xbf81_0000]); // exp mrt0.x done vm; s_endpgm
            w
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let sig = super::container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &sig)]);
        let c = Container::parse(&bytes).unwrap();
        for case in [
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        ] {
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: 1 << 3,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words(case).iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let shader = emit(&c, &native, &p, &st, &io, &res);
            if matches!(case, Complete | NonzeroBase) {
                let shader = shader.unwrap();
                assert!(
                    Container::parse(&shader.dxil)
                        .unwrap()
                        .part(FourCC::DXIL)
                        .is_some()
                );
                #[cfg(windows)]
                if let Ok(mut validator) =
                    validator::Validator::load(validator::Validator::default_path().as_deref())
                {
                    let mut dxil = shader.dxil;
                    validator.validate(&mut dxil).unwrap();
                    eprintln!("synthetic {case:?} SDK valid bytes={}", dxil.len());
                }
            } else {
                eprintln!("synthetic {case:?} {:?}", shader.as_ref().err());
                assert!(
                    matches!(
                        shader,
                        Err(ShaderError::Unsupported {
                            what: "barycentrics read directly",
                            ..
                        })
                    ),
                    "{case:?}"
                );
            }
        }
    }

    #[test]
    fn direct_barycentrics_emit_supported_dxil_inputs() {
        // One GFX10 I or J VGPR moved to MRT0.x. `input_addr` has exactly
        // one enabled barycentric pair, so v0/v1 are its I/J values.
        let isg1 = rows(&[], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let cases = [
            (0, 0), // perspective sample
            (1, 0), // perspective center
            (2, 0), // perspective centroid
            (4, 1), // affine sample
            (5, 1), // affine center
            (6, 1), // affine centroid
        ];
        for (bit, semantic_index) in cases {
            for (reg, col) in [(0, 1), (1, 2)] {
                let words = [
                    0x7E06_0300 | reg, // v_mov_b32 v3, v0/v1
                    0xF800_1801,
                    3, // exp mrt0.x done vm
                    0xBF81_0000,
                ];
                let out = emit_pixel(&words, vec![], 1 << bit, &isg1, &osg1).unwrap();
                let host = Container::parse(&out.dxil).unwrap();
                let signature = host.part(FourCC::ISG1).unwrap().data;
                let read_u32 = |at| u32::from_le_bytes(signature[at..at + 4].try_into().unwrap());
                assert_eq!(read_u32(0), 1, "bit {bit}, VGPR {reg}");
                assert_eq!(read_u32(8 + 8), semantic_index, "semantic index");
                assert_eq!(read_u32(8 + 12), 23, "D3D_NAME_BARYCENTRICS");
                assert_eq!(read_u32(8 + 16), 3, "float32 component type");
                assert_eq!(read_u32(8 + 20), u32::MAX, "unallocated signature row");
                assert_eq!(signature[8 + 24], 0b111, "three barycentric weights");
                assert_eq!(signature[8 + 25], 1 << col, "I/J component selection");
                let name_at = read_u32(8 + 4) as usize;
                assert_eq!(
                    signature[name_at..]
                        .split(|&byte| byte == 0)
                        .next()
                        .unwrap(),
                    b"SV_Barycentrics"
                );
                let features =
                    u64::from_le_bytes(host.part(FourCC::SFI0).unwrap().data.try_into().unwrap());
                assert_ne!(features & (1 << 17), 0, "Barycentrics feature bit");
                assert_eq!(features & (1 << 22), 0, "do not claim typed 64-bit atomics");
                let psv = host.part(FourCC::PSV0).unwrap().data;
                let sample_mode = bit == 0 || bit == 4;
                assert_eq!(psv[5], u8::from(sample_mode), "sample frequency");
            }
        }
    }

    #[test]
    fn barycentric_system_value_round_trips_without_a_register_row() {
        let input = SigElement {
            name: "SV_Barycentrics".into(),
            index: 1,
            kind: 28,
            comp: 9,
            interp: 4,
            row: None,
            col: 0,
            cols: 3,
            usage: 0b110,
            half: false,
        };
        let bytes = container::signature(&[input], true);
        let parsed = super::signature(&bytes).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "SV_Barycentrics");
        assert_eq!(parsed[0].index, 1);
        assert_eq!(parsed[0].kind, 28);
        assert_eq!(parsed[0].comp, 9);
        assert_eq!(parsed[0].row, None);
        assert_eq!(parsed[0].cols, 3);
        assert_eq!(parsed[0].usage, 0);
    }

    #[test]
    fn direct_barycentric_reads_keep_unrepresentable_modes_unsupported() {
        let isg1 = rows(&[], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0x7E06_0300u32, // v_mov_b32 v3, v0
            0xF800_1801,
            3, // exp mrt0.x done vm
            0xBF81_0000,
        ];
        let pull_model = emit_pixel(&words, vec![], 1 << 3, &isg1, &osg1).unwrap_err();
        assert!(
            pull_model
                .to_string()
                .contains("barycentrics read directly")
        );

        // Two perspective locations cannot share DXIL's single semantic 0.
        let two_locations = [
            0x7E08_0300u32, // v_mov_b32 v4, v0 (sample I)
            0x7E0A_0302,    // v_mov_b32 v5, v2 (center I)
            0xF800_1801,
            5, // exp mrt0.x done vm
            0xBF81_0000,
        ];
        let conflict =
            emit_pixel(&two_locations, vec![], (1 << 0) | (1 << 1), &isg1, &osg1).unwrap_err();
        assert!(conflict.to_string().contains("barycentrics read directly"));
    }

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    #[test]
    fn immediate_sampler_slots_distinguish_comparison_uses() {
        let words = [
            0xBE81_0380u32, // s_mov_b32 s1, 0
            0xF40C_0000,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[0:1], null
            0xBE88_0380, // s_mov_b32 s8, 0
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xBE8B_0380, // s_mov_b32 s11, 0
            0x7E00_02F0, // v_mov_b32 v0, 0.5 (comparison reference)
            0x7E02_02F0, // v_mov_b32 v1, 0.5 (u)
            0x7E04_02F0, // v_mov_b32 v2, 0.5 (v)
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xF080_0108,
            0x0040_0301, // image_sample v3, v[1:2], s[0:7], s[8:11]
            0xF0A0_0108,
            0x0040_0400, // image_sample_c v4, v[0:2], s[0:7], s[8:11]
            0xF0BC_0108,
            0x0040_0500, // image_sample_c_lz v5, v[0:2], s[0:7], s[8:11]
            0xF080_0108,
            0x0040_0601, // image_sample v6, v[1:2], s[0:7], s[8:11]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_180F,
            0x0605_0403, // exp mrt0, v3, v4, v5, v6 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 7,
            layout: vec![crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let output = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[output], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();

        let sampler = StaticSampler::from_words([0; 4]);
        let comparison = StaticSampler {
            filter: sampler.filter | 0x80,
            ..sampler
        };
        assert_eq!(out.samplers, [[0; 4]; 2]);
        assert_eq!(out.static_samplers, [sampler, comparison]);
        #[cfg(windows)]
        if let Some(path) = super::validator::Validator::default_path() {
            let mut v = super::validator::Validator::load(Some(&path)).unwrap();
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask is
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let host = match super::host::Host::new(false) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 device ({e}); skipped");
                return;
            }
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_srv_bytes: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
                host_reads: Default::default(),
            })
        };
        let ps = file("MACBOX_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("MACBOX_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        // D3DMetal under Wine does not check the hash, so it accepts both.
        // SAFETY: ntdll is always loaded; both names end with a NUL.
        let wine = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            GetProcAddress(
                GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                c"wine_get_version".as_ptr().cast(),
            )
        }
        .is_some();
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        let digests: &[&[u8]] = if wine { &[] } else { &[&[0u8; 16], &wrong] };
        for &digest in digests {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// Triangle (0, 1, 2), each corner's 9-bit index in its 10-bit field.
    const TRIANGLE: u32 = 1 << 10 | 2 << 20;
    /// The edge flags of the three corners (bits 9, 19 and 29).
    const EDGE_FLAGS: u32 = 1 << 9 | 1 << 19 | 1 << 29;
    /// The culling bit.
    const CULL: u32 = 1 << 31;

    /// A one-wave (32-lane) triangle mesh program whose lanes all export
    /// primitive `prim` and, as vertex `lane`, the position
    /// (lane & 1 ? 3 : -1, lane & 2 ? 3 : -1, 0.5, 1): triangle (0, 1, 2)
    /// covers the whole target.
    fn triangle_mesh(prim: u32) -> Result<HostShader, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, prim
            prim,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let osg1 = container::signature(&[position], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// [`triangle_mesh`] exporting one 16-bit `TEXCOORD` of four channels,
    /// one per dword's low half: the corner's x and y bits (0 or 1, 0 or 2)
    /// converted to f16 there, then f16 0.5 and 4.0.
    #[cfg(windows)]
    fn half_output_mesh() -> Result<HostShader, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E14_1502, // v_cvt_f16_f32 v10, v2
            0x7E16_1503, // v_cvt_f16_f32 v11, v3
            0x7E18_02FF, // v_mov_b32 v12, f16 0.5
            0x3800,
            0x7E1A_02FF, // v_mov_b32 v13, f16 4.0
            0x4400,
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
            0xF800_020F, // exp param0 v10, v11, v12, v13
            0x0D0C_0B0A,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![crate::native::VsOutput {
                    usage: crate::native::Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: true,
                    pack2: false,
                }],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let element = |name: &str, kind: u8, row: u32, half: bool| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xF,
            half,
        };
        let osg = [
            element("SV_Position", 3, 0, false),
            element("TEXCOORD", 0, 1, true),
        ];
        let osg1 = container::signature(&osg, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// A mesh program's 16-bit output reaches the pixel shader, converted,
    /// on the host GPU and on WARP (where they have mesh shaders), with its
    /// channels converted before any of their stores.
    #[test]
    #[cfg(windows)]
    fn half_mesh_outputs_reach_the_pixel_shader() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The pixel shader: TEXCOORD0 as the color.
        let mut s = Shader::new(true);
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        let b = s.entry;
        for c in 0..4u8 {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), s.m.undef(s.t.i32)];
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), v];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        let ps = s.finish();
        let ms = half_output_mesh().unwrap();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                eprintln!("no mesh shaders on the {label} device; skipped");
                continue;
            }
            let root = host
                .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])
                .unwrap();
            let pso = host
                .mesh_pipeline_with(&root, &ms.dxil, &ps)
                .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![(0, Root::Constants(vec![0]))],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
            // x and y interpolate between the corners; z and w are constant.
            let right = |t: &[f32; 4]| {
                (0.0..=1.0).contains(&t[0]) && (0.0..=2.0).contains(&t[1]) && t[2..] == [0.5, 4.0]
            };
            let wrong = texels.iter().filter(|t| !right(t)).count();
            assert_eq!(
                wrong, 0,
                "{label}: {wrong} of 256 texels wrong, first {:?}",
                texels[0]
            );
            ran += 1;
        }
        eprintln!("16-bit mesh outputs drew on {ran} device(s)");
    }

    /// A primitive export's corners are 9-bit indices: the edge flag above
    /// each (bits 9, 19, 29) is no part of it. Masking ten bits made a
    /// flagged corner index 512 or more, past any mesh program's vertices
    /// (the draw test below shows the triangle). Flagged, unflagged and
    /// culled exports translate, and dxil.dll, where there is one, takes
    /// each module.
    #[test]
    fn primitive_export_indices_drop_the_edge_flags() {
        #[cfg(windows)]
        let mut validator = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        )
        .ok();
        for prim in [
            TRIANGLE,
            TRIANGLE | EDGE_FLAGS,
            TRIANGLE | EDGE_FLAGS | CULL,
        ] {
            let _ms = triangle_mesh(prim).unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            #[cfg(windows)]
            if let Some(v) = validator.as_mut() {
                v.validate(&mut _ms.dxil.clone())
                    .unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            }
        }
    }

    /// A triangle mesh program on the host GPU and on WARP (where they have
    /// mesh shaders): triangle (0, 1, 2) covers the target with its corners'
    /// edge flags set as without them; with the culling bit, nothing is lit.
    #[test]
    #[cfg(windows)]
    fn edge_flagged_triangles_draw_as_unflagged_ones() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ps = constant_color();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                eprintln!("no mesh shaders on the {label} device; skipped");
                continue;
            }
            for (prim, culled) in [
                (TRIANGLE, false),
                (TRIANGLE | EDGE_FLAGS, false),
                (TRIANGLE | EDGE_FLAGS | CULL, true),
            ] {
                let ms = triangle_mesh(prim).unwrap();
                let root = host
                    .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &ms.dxil, &ps)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![(0, Root::Constants(vec![0]))],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                let lit = texels.iter().filter(|t| t[3] != 0.0).count();
                if culled {
                    assert_eq!(lit, 0, "{label}, {prim:#x}: a culled triangle lit texels");
                    continue;
                }
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]),
                    "{label}, {prim:#x}: {lit} of 256 texels lit"
                );
            }
            eprintln!("{label}: edge-flagged triangles drew");
            ran += 1;
        }
        if ran == 0 {
            eprintln!("no device with mesh shaders; skipped");
        }
    }

    /// The triangle mesh program of [`triangle_mesh`] declaring `vertices`
    /// and `primitives`, with `vertex_rows` rows per vertex (the position,
    /// then full `TEXCOORD` rows) and `primitive_rows` full rows per
    /// primitive.
    fn sized_mesh(
        vertices: u32,
        primitives: u32,
        vertex_rows: u32,
        primitive_rows: u32,
    ) -> Result<HostShader, ShaderError> {
        let rows = vec![&[4u8][..]; vertex_rows.saturating_sub(1) as usize];
        shaped_mesh(vertices, primitives, &rows, primitive_rows)
    }

    /// [`sized_mesh`] with the vertex rows after the position given: each
    /// the widths of its `TEXCOORD` elements, side by side.
    fn shaped_mesh(
        vertices: u32,
        primitives: u32,
        vertex_rows: &[&[u8]],
        primitive_rows: u32,
    ) -> Result<HostShader, ShaderError> {
        let mut words: Vec<u32> = vec![
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
        ];
        let element = |name: &str, kind: u8, index: u32, row: u32, col: u8, cols: u8| SigElement {
            name: name.into(),
            index,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        };
        let mut osg = vec![element("SV_Position", 3, 0, 0, 0, 4)];
        let mut psg = Vec::new();
        let mut outputs = Vec::new();
        let mut param = 0u32;
        let mut export = |words: &mut Vec<u32>, row: u32, mask: u32, primitive: bool| {
            // exp param<n> v4, v5, v6, v7 (the channels of `mask`)
            words.extend([0xF800_0000 | mask | (32 + param) << 4, 0x0706_0504]);
            outputs.push(crate::native::VsOutput {
                usage: crate::native::Usage::Generic,
                row: row as u8,
                param: param as u8 | if primitive { 0x80 } else { 0 },
                fp16: false,
                pack2: false,
            });
            param += 1;
        };
        let mut index = 0;
        for (row, widths) in (1..).zip(vertex_rows) {
            let mut col = 0;
            for &cols in *widths {
                osg.push(element("TEXCOORD", 0, index, row, col, cols));
                (index, col) = (index + 1, col + cols);
            }
            export(&mut words, row, (1 << col) - 1, false);
        }
        for n in 0..primitive_rows {
            export(&mut words, n, 0xF, true);
            psg.push(element("PRIMDATA", 0, n, n, 0, 4));
        }
        words.extend([
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ]);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs,
                clip_cntl: 0,
                threads: 32,
                max_vertices: vertices,
                max_primitives: primitives,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let osg1 = container::signature(&osg, false);
        let psg1 = container::signature(&psg, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1), (FourCC::PSG1, &psg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// Rows of 4 + 4 + 4 + 4 + 4, 3 and 1, 2, 3 and 1, then 3 seven times
    /// and a last 4: 17 rows of 59 components (the position's with them),
    /// a shape Metal draws at 128 vertices though its rows are 34816 bytes.
    const HALF_FILLED: [&[u8]; 16] = [
        &[4],
        &[4],
        &[4],
        &[4],
        &[4],
        &[3, 1],
        &[2],
        &[3, 1],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[4],
    ];

    /// A translated mesh shader's declared outputs come back from its
    /// `PSV0` and signatures, with MacBox's count (4 bytes per component
    /// of each declared vertex and primitive) and Metal's (`mesh_size`;
    /// for whole rows the two are one). 17 full rows of 128 vertices are
    /// 34816 bytes; 17 rows of 59 components are under the limit by
    /// MacBox's count and exactly at it by Metal's, whose alignment wastes
    /// 20 bytes a vertex there. A shader over the limit has its counts
    /// capped at its 32 lanes, which export one vertex and one primitive
    /// each (the last two columns). Other stages have none.
    #[test]
    fn mesh_outputs_are_counted_as_metal_counts_them() {
        for (v, p, vr, pr, ev, ep) in [
            (32, 32, 1, 0, 32, 32),
            (128, 128, 16, 0, 128, 128),
            (128, 128, 17, 0, 32, 32),
            (128, 64, 16, 1, 32, 32),
            (64, 128, 24, 4, 64, 128),
        ] {
            let ms = sized_mesh(v, p, vr, pr).unwrap_or_else(|e| panic!("{v} {p} {vr} {pr}: {e}"));
            let o = mesh_outputs(&ms.dxil).expect("a mesh shader's outputs");
            assert_eq!(
                o,
                MeshOutputs {
                    vertices: ev,
                    primitives: ep,
                    vertex_components: 4 * vr,
                    primitive_components: 4 * pr,
                    vertex_bytes: 16 * vr,
                    primitive_bytes: 16 * pr,
                }
            );
            assert_eq!(o.bytes(), 4 * (4 * vr * ev + 4 * pr * ep), "{o:?}");
            assert_eq!(o.metal_bytes(), o.bytes(), "{o:?}");
            if (ev, ep) == (v, p) {
                assert!(o.bytes() <= METAL_MESH_OUTPUT_BYTES, "{o:?}");
            }
        }
        let ms = shaped_mesh(128, 128, &HALF_FILLED, 0).unwrap();
        let o = mesh_outputs(&ms.dxil).unwrap();
        assert_eq!((o.vertex_components, o.bytes()), (59, 30208), "{o:?}");
        assert_eq!((o.vertex_bytes, o.metal_bytes()), (256, METAL_MESH_OUTPUT_BYTES), "{o:?}");
        // One component more in a row of its own: 260 bytes a vertex, and
        // over the limit by either count (so the counts are capped).
        let one_more: Vec<&[u8]> = [&[&[4u8][..]; 15][..], &[&[1]]].concat();
        let o = mesh_outputs(&shaped_mesh(128, 128, &one_more, 0).unwrap().dxil).unwrap();
        assert_eq!((o.vertex_components, o.vertex_bytes, o.vertices), (65, 260, 32), "{o:?}");
        assert_eq!(mesh_outputs(&[]), None);
        #[cfg(windows)]
        assert_eq!(mesh_outputs(&constant_color()), None);
    }

    /// Mesh shaders whose outputs fill Metal's limit exactly still draw on
    /// the hardware device, as do rows only partly filled whose components
    /// fit (one row or component more, D3DMetal marks the pipeline a no-op
    /// and nothing is drawn: reported, not asserted, as other hosts may
    /// allow it).
    #[test]
    #[cfg(windows)]
    fn mesh_shaders_at_metals_output_limit_draw() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: the query writes the structure of the given size.
        let queried = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            eprintln!("no mesh shaders on the hardware device; skipped");
            return;
        }
        let ps = constant_color();
        let shaped = |v, p, rows: &[&[u8]], pr| -> Result<bool, String> {
            let ms = shaped_mesh(v, p, rows, pr).map_err(|e| e.to_string())?;
            let root = host.root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])?;
            let pso = host.mesh_pipeline_with(&root, &ms.dxil, &ps)?;
            let texels = host.draw(
                &root,
                &pso,
                &Draw {
                    roots: vec![(0, Root::Constants(vec![0]))],
                    textures: &[],
                    samplers: &[],
                    vertices: &[],
                    stride: 0,
                    size: (16, 16),
                    mesh_groups: 1,
                },
            )?;
            Ok(texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]))
        };
        let draws = |v, p, vr: u32, pr| shaped(v, p, &vec![&[4u8][..]; vr as usize - 1], pr);
        // 17 rows of 59 components: whole rows would be over the limit.
        assert_eq!(
            shaped(128, 128, &HALF_FILLED, 0),
            Ok(true),
            "17 rows of 59 components"
        );
        let one_more: Vec<&[u8]> = [&[&[4u8][..]; 15][..], &[&[1]]].concat();
        eprintln!(
            "128 vertices, 17 rows of 65 components: drawn {:?}",
            shaped(128, 128, &one_more, 0)
        );
        for (v, p, vr, pr) in [
            (128, 128, 16, 0),
            (128, 128, 15, 1),
            (256, 128, 8, 0),
            (64, 128, 24, 4),
        ] {
            assert_eq!(
                draws(v, p, vr, pr),
                Ok(true),
                "{v} vertices, {p} primitives, rows {vr} + {pr}"
            );
            eprintln!(
                "{v} vertices, {p} primitives, rows {} + {pr}: drawn {:?}",
                vr + 1,
                draws(v, p, vr + 1, pr)
            );
        }
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// Emits a pixel program of `words` with these inputs and signatures.
    fn emit_pixel(
        words: &[u32],
        inputs: Vec<crate::native::PsInput>,
        input_addr: u32,
        isg1: &[u8],
        osg1: &[u8],
    ) -> Result<HostShader, ShaderError> {
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, isg1), (FourCC::OSG1, osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native)?;
        let out = emit(&c, &native, &p, &st, &io, &res)?;
        // dxil.dll, where there is one, checks the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        Ok(out)
    }

    /// A float4 element per row (16-bit ones declared so in the part).
    fn rows(elements: &[(&str, u8, bool)], input: bool) -> Vec<u8> {
        let els: Vec<SigElement> = elements
            .iter()
            .enumerate()
            .map(|(row, &(name, kind, _))| SigElement {
                name: name.into(),
                index: if kind == 3 { 0 } else { row as u32 },
                kind,
                comp: 9,
                interp: 0,
                row: Some(row as u32),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            })
            .collect();
        let mut part = container::signature(&els, input);
        for (row, &(.., half)) in elements.iter().enumerate() {
            if half {
                part[8 + 32 * row + 16] = 6;
            }
        }
        part
    }

    /// Attribute 0 in row 0, 16-bit (one value per dword) or not.
    fn texcoord(fp16: bool) -> crate::native::PsInput {
        crate::native::PsInput {
            usage: crate::native::Usage::Generic,
            row: 0,
            mask: 1,
            attr: 0,
            flat: false,
            fp16,
            pack2: false,
            row2: 0,
        }
    }

    /// A 16-bit result written over a first interpolation half keeps that
    /// half's high 16 bits, which have no host form: what reads only the low
    /// half translates, a read of the whole dword does not.
    #[test]
    fn a_half_over_a_first_interpolation_half_reads_as_a_half() {
        let program = |read: u32| {
            let words = [
                0xD742_0002u32,
                0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
                0xD75A_0003,
                0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
                0xCC21_0002,
                0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
                read,        // v4 from v2
                0xF800_180F,
                0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
                0xBF81_0000,
            ];
            let isg1 = rows(&[("TEXCOORD", 0, true)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(true)], 1 << 1, &isg1, &osg1)
        };
        program(0x7E08_1702).unwrap(); // v_cvt_f32_f16 v4, v2
        program(0x3408_0490).unwrap(); // v_lshlrev_b32 v4, 16, v2
        let whole = program(0x7E08_0302).unwrap_err(); // v_mov_b32 v4, v2
        assert!(whole.to_string().contains("first half"), "{whole}");
        let part = program(0x3408_0488).unwrap_err(); // v_lshlrev_b32 v4, 8, v2
        assert!(part.to_string().contains("first half"), "{part}");
    }

    /// A pixel export before the `done` one, both under a lane guard (EXEC
    /// narrowed without a branch): the lanes outside it are discarded at the
    /// `done` export, so the first one stores in every lane. With EXEC
    /// restored before the `done` export those lanes would write only the
    /// second target, which stays refused.
    #[test]
    fn an_export_before_a_discarding_done_export_stores_unguarded() {
        let program = |restore: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0080,    // v_cmpx_lt_f32 exec, 0, v0
                0xF800_000F,
                0x0000_0000, // exp mrt0, v0, v0, v0, v0
            ];
            words.extend(restore);
            words.extend([
                0xF800_181F,
                0x0000_0000, // exp mrt1, v0, v0, v0, v0 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false), ("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![], 1 << 8, &isg1, &osg1)
        };
        program(&[]).unwrap();
        let e = program(&[0xBEFE_0300]).unwrap_err(); // s_mov_b32 exec_lo, s0
        assert!(e.to_string().contains("a conditional export"), "{e}");
    }

    /// The compiler reuses the j register (`v_mov` under a kill's EXEC) and
    /// interpolates in the other lanes: those still hold j, which
    /// structurisation's lane conditions prove. Interpolating in the lanes
    /// the copy ran in stays refused.
    #[test]
    fn an_interpolation_after_j_is_reused_in_other_lanes_translates() {
        let program = |other_lanes: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0480,    // v_cmpx_lt_f32 exec, 0, v2
                0x7E02_0280,    // v_mov_b32 v1, 0
            ];
            words.extend(other_lanes);
            words.extend([
                0xC80C_0000, // v_interp_p1_f32 v3, v0, attr0.x
                0xC80D_0001, // v_interp_p2_f32 v3, v1, attr0.x
                0xBEFE_0300, // s_mov_b32 exec_lo, s0
                0xF800_180F,
                0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("TEXCOORD", 0, false), ("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(false)], 1 << 1 | 1 << 8, &isg1, &osg1)
        };
        program(&[0x8A7E_7E00]).unwrap(); // s_andn2_b32 exec_lo, s0, exec_lo
        let e = program(&[]).unwrap_err();
        assert!(e.to_string().contains("computed barycentrics"), "{e}");
    }

    /// Two elements sharing a row, the one at the higher channels listed
    /// first (as console signatures have them): the signature part keeps
    /// them in element order within the row, as the validator does.
    #[test]
    fn elements_sharing_a_row_keep_their_order() {
        let el = |index, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col,
            cols,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(&[el(1, 1, 2), el(0, 0, 1)], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        emit_pixel(&words, vec![texcoord(false)], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// An unread float input packed beside the front face (as console
    /// signatures have it when the float was `nointerpolation`) takes the
    /// row's constant mode: DXIL wants one mode per row.
    #[test]
    fn a_row_keeps_one_interpolation_mode() {
        let el = |name: &str, kind, comp, row, col| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(
            &[
                el("TEXCOORD", 0, 9, 0, 0),
                el("SV_IsFrontFace", 13, 5, 0, 1),
                el("COLOR", 0, 9, 1, 0),
            ],
            true,
        );
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let color = crate::native::PsInput {
            row: 1,
            ..texcoord(false)
        };
        emit_pixel(&words, vec![color], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// The LLVM text `dxc -dumpbin` prints for a DXIL container, when dxc
    /// is installed.
    #[cfg(windows)]
    fn dump_dxil(container: &[u8]) -> Option<String> {
        let dxc = match std::env::var_os("MACBOX_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!("macbox-interp-{}.dxil", std::process::id()));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[cfg(windows)]
    #[test]
    fn interpolated_f16_writes_the_op_sel_half_with_modifiers() {
        // p1_f32 v2, v0, attr0.x; then a p2_f16 completing it into v2.
        let p2 = |dst_high: bool, omod: u32, clamp: bool| {
            let vgpr = |n: u32| 256 + n;
            let mut w0 = 0x35u32 << 26 | 0x35au32 << 16 | 2;
            if dst_high {
                w0 |= 1 << 14; // op_sel[3]: the high destination half.
            }
            if clamp {
                w0 |= 1 << 15;
            }
            let w1 = vgpr(1) << 9 | vgpr(2) << 18;
            [w0, w1 | omod << 27]
        };
        let dump = |dst_high: bool, omod: u32, clamp: bool| {
            let [w0, w1] = p2(dst_high, omod, clamp);
            let words = [
                0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
                w0,
                w1, // v_interp_p2_f16 v2, attr0, v1, v0
                0xF800_180F,
                0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
                0xBF81_0000,
            ];
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: true,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage, half| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0, true)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15, false)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            super::emit(&c, &native, &p, &st, &io, &res).unwrap().dxil
        };
        let (Some(low), Some(high)) = (
            dump_dxil(&dump(false, 0, false)),
            dump_dxil(&dump(true, 1, true)),
        ) else {
            eprintln!("no dxc.exe; DXIL check skipped");
            return;
        };
        // The low-half write keeps the destination's high half.
        assert!(low.contains("-65536"), "low write keeps the high half");
        // The high-half write shifts the result up by 16.
        assert!(high.contains("shl i32"), "op_sel[3] writes the high half");
        // omod mul:2 and clamp (dx.op.unary.f32, opcode 7) are applied.
        assert!(high.contains("2.000000e+00"), "omod multiplies by two");
        assert!(
            high.contains("dx.op.unary.f32(i32 7"),
            "clamp saturates the result"
        );
        assert!(!low.contains("dx.op.unary.f32(i32 7"));
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    /// Builds a synthetic mesh shader declaring `SV_Position` plus 16 `float4`
    /// `TEXCOORD` outputs (68 components total). At 128 vertices that is
    /// 34,816 bytes (> 32 KiB DXIL budget).
    fn wide_mesh_parts(
        threads: u32,
        max_vertices: u32,
        max_primitives: u32,
    ) -> (Vec<u8>, NativeProgram) {
        let mut words = vec![
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E10_02FF, // v_mov_b32 v8, 0.25
            0.25f32.to_bits(),
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
            0x7E14_0280, // v_mov_b32 v10, 0.0
        ];
        // param0 = (1.0, 0.5, 0.0, 0.0)
        words.extend([0xF800_000F | (32 << 4), 0x0A0A_0607]);
        // param1..14 = (0.0, 0.0, 0.0, 0.0)
        for k in 1..15u32 {
            words.extend([0xF800_000F | ((32 + k) << 4), 0x0A0A_0A0A]);
        }
        // param15 = (0.0, 0.0, 0.25, 1.0)
        words.extend([0xF800_000F | ((32 + 15) << 4), 0x0708_0A0A]);
        words.extend([
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ]);
        let outputs: Vec<crate::native::VsOutput> = (0..16u8)
            .map(|k| crate::native::VsOutput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                param: k,
                fp16: false,
                pack2: false,
            })
            .collect();
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 12,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs,
                clip_cntl: 0,
                threads,
                max_vertices,
                max_primitives,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        for k in 0..16u32 {
            sig.push(SigElement {
                name: "TEXCOORD".into(),
                index: k,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(k + 1),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            });
        }
        let osg1 = container::signature(&sig, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        (bytes, native)
    }

    /// A 64-lane mesh shader whose declared `max_vertices`/`max_primitives`
    /// (128) would push its 68 output components past 32 KiB tightens those
    /// maxima down to its thread count (64), fitting in 17,408 bytes and
    /// passing DXIL validation standalone.
    #[test]
    fn mesh_exceeding_32k_tightens_counts_to_group_threads() {
        let (bytes, native) = wide_mesh_parts(64, 128, 128);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms = emit(&c, &native, &p, &st, &io, &res).unwrap();
        assert_eq!(mesh_bytes(&ms.dxil), Some(68 * 4 * 64));
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut ms.dxil.clone()).unwrap();
        }
    }

    /// A 128-lane mesh shader with 68 output components (34,816 B > 32 KiB
    /// even at one vertex per lane) linked with its pixel shader: pruning
    /// unread attributes (`TEXCOORD1..14`) and unread leading/trailing channels
    /// (`TEXCOORD0.zw`, `TEXCOORD15.xy`) brings both stages into matching
    /// signatures under 32 KiB, passes DXIL validation, and draws the exact
    /// pixel output on hardware and WARP.
    #[test]
    fn linked_mesh_and_pixel_prune_unused_outputs_under_32k_and_draw() {
        let (ms_bytes, ms_native) = wide_mesh_parts(128, 128, 128);
        let mc = Container::parse(&ms_bytes).unwrap();
        let mp = ir::build(&ms_native.patched_code(), ms_native.wave64, ms_native.vgprs).unwrap();
        let mst = structure::structure(&mp).unwrap();
        let mres = resource::track(&mp, &ms_native.layout, ms_native.stage, Some(&mst)).unwrap();
        let mio = io::raise(&mp, &ms_native).unwrap();
        let ms_in = EmitInput {
            c: &mc,
            native: &ms_native,
            p: &mp,
            st: &mst,
            io: &mio,
            res: &mres,
        };
        // Standalone emission stays over 32 KiB (68 * 4 * 128 = 34,816 B).
        let standalone = emit_pruned(&ms_in, Options::default(), None).unwrap();
        assert_eq!(mesh_bytes(&standalone.dxil), Some(34_816));
        assert!(mesh_bytes(&standalone.dxil).unwrap() > METAL_MESH_OUTPUT_BYTES);

        // Depth-only linking (no pixel shader) drops all arbitrary outputs.
        let empty = lower::KeptOutputs::new();
        let depth_ms = emit_pruned(&ms_in, Options::default(), Some(&empty)).unwrap();
        assert_eq!(mesh_bytes(&depth_ms.dxil), Some(4 * 4 * 128));

        // Paired pixel shader declaring the same 17 rows, reading only
        // TEXCOORD0.xy and TEXCOORD15.zw.
        let p1 = |vdst: u32, attr: u32, ch: u32| {
            0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let p2 = |vdst: u32, attr: u32, ch: u32| {
            0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let ps_words = [
            p1(2, 0, 0),
            p2(2, 0, 0), // v2 = TEXCOORD0.x (1.0)
            p1(3, 0, 1),
            p2(3, 0, 1), // v3 = TEXCOORD0.y (0.5)
            p1(4, 15, 2),
            p2(4, 15, 2), // v4 = TEXCOORD15.z (0.25)
            p1(5, 15, 3),
            p2(5, 15, 3), // v5 = TEXCOORD15.w (1.0)
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ];
        let ps_inputs: Vec<crate::native::PsInput> = (0..16u8)
            .map(|k| crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                mask: 0xF,
                attr: k,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: ps_inputs,
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut ps_sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }];
        for k in 0..16u32 {
            ps_sig.push(SigElement {
                name: "TEXCOORD".into(),
                index: k,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(k + 1),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
        }
        let isg1 = container::signature(&ps_sig, true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let ps_bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput {
            c: &pc,
            native: &ps_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
        };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        let reads = pixel_input_reads(&full_ps.dxil).unwrap();
        assert_eq!(reads.len(), 2);
        assert_eq!(reads.get(&("TEXCOORD".into(), 0)), Some(&0b0011));
        assert_eq!(reads.get(&("TEXCOORD".into(), 15)), Some(&0b1100));

        let linked_ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
        let linked_ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
        // SV_Position (4) + TEXCOORD0.xy (2) + TEXCOORD15.zw (2) = 8 components.
        assert_eq!(mesh_bytes(&linked_ms.dxil), Some(8 * 4 * 128));
        assert!(!linked_ps.dxil.is_empty());

        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut depth_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = Host::new(warp) else {
                    eprintln!("no SM 6.6 {label} device; skipped");
                    continue;
                };
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
                // SAFETY: the query writes the structure of the given size.
                let queried = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                };
                if queried.is_err()
                    || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                {
                    eprintln!("no mesh shaders on the {label} device; skipped");
                    continue;
                }
                let root = host
                    .root_signature_for(&[
                        (&linked_ms, D3D12_SHADER_VISIBILITY_MESH),
                        (&linked_ps, D3D12_SHADER_VISIBILITY_PIXEL),
                    ])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &linked_ms.dxil, &linked_ps.dxil)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![
                                (0, Root::Constants(vec![0])),
                                (1, Root::Constants(vec![0])),
                            ],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]),
                    "{label}: unexpected pixel {:?}",
                    texels.first()
                );
            }
        }
    }

    /// macOS port, level 6 of a linked pair end to end: the pixel shader
    /// reads `TEXCOORD15` at x, z and w, so both stages declare it as two
    /// parts in its register, x and zw, and `TEXCOORD0` (read at x) as one
    /// component; the vertex is 32 bytes by Metal's count where the whole
    /// elements were 48. Exports and reads reach their parts: the pair
    /// draws the mesh shader's values on hardware and WARP.
    #[test]
    fn linked_pair_declares_an_element_read_with_a_gap_as_its_parts() {
        let (ms_bytes, ms_native) = wide_mesh_parts(128, 128, 128);
        let mc = Container::parse(&ms_bytes).unwrap();
        let mp = ir::build(&ms_native.patched_code(), ms_native.wave64, ms_native.vgprs).unwrap();
        let mst = structure::structure(&mp).unwrap();
        let mres = resource::track(&mp, &ms_native.layout, ms_native.stage, Some(&mst)).unwrap();
        let mio = io::raise(&mp, &ms_native).unwrap();
        let ms_in = EmitInput { c: &mc, native: &ms_native, p: &mp, st: &mst, io: &mio, res: &mres };
        let p1 = |vdst: u32, attr: u32, ch: u32| 0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8);
        let p2 = |vdst: u32, attr: u32, ch: u32| 0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8);
        let ps_words = [
            p1(2, 0, 0),
            p2(2, 0, 0), // v2 = TEXCOORD0.x (1.0)
            p1(3, 15, 0),
            p2(3, 15, 0), // v3 = TEXCOORD15.x (0.0)
            p1(4, 15, 2),
            p2(4, 15, 2), // v4 = TEXCOORD15.z (0.25)
            p1(5, 15, 3),
            p2(5, 15, 3), // v5 = TEXCOORD15.w (1.0)
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ];
        let ps_inputs: Vec<crate::native::PsInput> = (0..16u8)
            .map(|k| crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                mask: 0xF,
                attr: k,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps { inputs: ps_inputs, input_addr: 1 << 1, db_shader_control: 0, patches: vec![] },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let element = |name: &str, kind: u8, index: u32, row: u32| SigElement {
            name: name.into(),
            index,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let mut ps_sig = vec![element("SV_Position", 3, 0, 0)];
        ps_sig.extend((0..16).map(|k| element("TEXCOORD", 0, k, k + 1)));
        let isg1 = container::signature(&ps_sig, true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let ps_bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput { c: &pc, native: &ps_native, p: &pp, st: &pst, io: &pio, res: &pres };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        // As `translate_linked` plans level 6.
        let mut reads = pixel_input_reads(&full_ps.dxil).unwrap();
        assert_eq!(reads.get(&("TEXCOORD".into(), 15)), Some(&0b1101));
        let outputs = signature(mc.part(FourCC::OSG1).unwrap().data).unwrap();
        lower::plan_merge(&mut reads, &outputs, false, true, true, false, true, None, &[]);
        let linked_ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
        let linked_ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
        let declared = |dxil: &[u8], part| -> Vec<(String, u32, Option<u32>, u8, u8)> {
            let c = Container::parse(dxil).unwrap();
            let els = signature(c.part(part).unwrap().data).unwrap();
            els.iter().filter(|e| e.kind == 0).map(|e| (e.name.clone(), e.index, e.row, e.col, e.cols)).collect()
        };
        let mesh = declared(&linked_ms.dxil, FourCC::OSG1);
        assert_eq!(
            mesh,
            vec![
                ("TEXCOORD".to_string(), 0, Some(1), 0, 1),
                ("VPART".to_string(), 64, Some(16), 0, 1),
                ("VPART".to_string(), 66, Some(16), 2, 2),
            ]
        );
        assert_eq!(declared(&linked_ps.dxil, FourCC::ISG1), mesh);
        let o = mesh_outputs(&linked_ms.dxil).unwrap();
        assert_eq!((o.vertex_components, o.vertex_bytes), (8, 32));
        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
                v.validate(&mut linked_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = Host::new(warp) else {
                    eprintln!("no SM 6.6 {label} device; skipped");
                    continue;
                };
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
                // SAFETY: the query writes the structure of the given size.
                let queried = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                };
                if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                    eprintln!("no mesh shaders on the {label} device; skipped");
                    continue;
                }
                let root = host
                    .root_signature_for(&[
                        (&linked_ms, D3D12_SHADER_VISIBILITY_MESH),
                        (&linked_ps, D3D12_SHADER_VISIBILITY_PIXEL),
                    ])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &linked_ms.dxil, &linked_ps.dxil)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![0]))],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.0, 0.25, 1.0]),
                    "{label}: unexpected pixel {:?}",
                    texels.first()
                );
            }
        }
    }

    /// macOS port, level 8. A clip distance the program writes as 0 only
    /// under a narrowed EXEC keeps its old value in the other lanes (an
    /// old-value read, `ir`): where those lanes export a computed value, it
    /// can clip and is not left out; where the exports run under that EXEC
    /// or one narrowed from it, or the other lanes keep a register nothing
    /// set, it is. The two written as 1.0 for every lane are left out each
    /// time.
    #[test]
    fn idle_clip_keeps_a_distance_zeroed_under_a_narrowed_exec() {
        const CVT_V6: u32 = 0x7E0C_0D01; // v_cvt_f32_u32 v6, v1
        const ONE_LANE: u32 = 0xBEFE_0381; // s_mov_b32 exec_lo, 1
        const ZERO_V6: u32 = 0x7E0C_0280; // v_mov_b32 v6, 0
        const ALL_LANES: u32 = 0xBEFE_03C1; // s_mov_b32 exec_lo, -1
        const SAVE: u32 = 0xBE82_037E; // s_mov_b32 s2, exec_lo
        const NARROW: u32 = 0x7C22_0880; // v_cmpx_lt_f32 0, v4
        const RESTORE: u32 = 0xBEFE_0302; // s_mov_b32 exec_lo, s2
        let idle_clip = |body: &[u32]| {
            let mut words: Vec<u32> = vec![
                0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
                0x0001_00C1,
                0x7E08_0D01, // v_cvt_f32_u32 v4, v1
                0x7E0E_02F2, // v_mov_b32 v7, 1.0
            ];
            words.extend(body);
            words.extend([
                0xF800_00DF, // exp pos1 v4, v6, v7, v7
                0x0707_0604,
                0xF800_08CF, // exp pos0 v4, v4, v7, v7 done
                0x0707_0404,
                0xBF81_0000, // s_endpgm
            ]);
            let ms_native = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 8,
                layout: vec![],
                used: vec![],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: vec![],
                    clip_cntl: 0x0040_000F,
                    threads: 32,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 0,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let element = |name: &str, kind: u8, row: u32| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            };
            let outputs = vec![element("SV_Position", 3, 0), element("SV_ClipDistance", 6, 1)];
            let mp = ir::build(&ms_native.patched_code(), ms_native.wave64, ms_native.vgprs).unwrap();
            let mio = io::raise(&mp, &ms_native).unwrap();
            lower::idle_clip(&mp, &mio, &outputs)
        };
        let (live, trimmed) = (vec![(1, 0b0011)], vec![(1, 0b0001)]);
        // Every lane exports, all but one the computed value.
        assert_eq!(idle_clip(&[CVT_V6, ONE_LANE, ZERO_V6, ALL_LANES]), live);
        // The same with EXEC saved and set back.
        assert_eq!(idle_clip(&[CVT_V6, SAVE, NARROW, ZERO_V6, RESTORE]), live);
        // The exports run under the zeroing write's EXEC, or fewer lanes.
        assert_eq!(idle_clip(&[CVT_V6, ONE_LANE, ZERO_V6]), trimmed);
        assert_eq!(idle_clip(&[CVT_V6, ONE_LANE, ZERO_V6, NARROW]), trimmed);
        // Computed and zeroed under one EXEC: the other lanes keep v6 as
        // nothing set it.
        assert_eq!(idle_clip(&[SAVE, NARROW, CVT_V6, ZERO_V6, RESTORE]), trimmed);
    }

    /// macOS port, level 7 of a linked pair end to end. A mesh shader whose
    /// first clip distance is its vertex's x, so the clipper cuts the
    /// triangle at the middle of the target: made with the clipper (level
    /// 6) and with the distances as an ordinary element that the pixel
    /// shader discards by (level 7, forced here by allowing a vertex no
    /// bytes), the pair draws the same pixels, the right half.
    #[test]
    fn soft_clip_draws_what_the_clipper_draws() {
        const TRIANGLE: u32 = 1 << 10 | 2 << 20;
        let words: Vec<u32> = vec![
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
            0xF800_000F | (32 << 4), // exp param0 v7, v6, v6, v7
            0x0706_0607,
            0xF800_00DF, // exp pos1 v4, v7, v7, v7
            0x0707_0704,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let ms_native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![crate::native::VsOutput {
                    usage: crate::native::Usage::Generic,
                    row: 2,
                    param: 0,
                    fp16: false,
                    pack2: false,
                }],
                clip_cntl: 0x0040_000F,
                threads: 32,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let element = |name: &str, kind: u8, row: u32, usage: u8| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage,
            half: false,
        };
        let sig = |usage: u8| {
            vec![
                element("SV_Position", 3, 0, usage),
                element("SV_ClipDistance", 6, 1, usage),
                element("TEXCOORD", 0, 2, usage),
            ]
        };
        let ms_bytes = crate::dxbc::build(&[
            (FourCC::OSG1, &container::signature(&sig(0xF), false)),
            (FourCC::PSG1, &container::signature(&[], false)),
        ]);
        let mc = Container::parse(&ms_bytes).unwrap();
        let mp = ir::build(&ms_native.patched_code(), ms_native.wave64, ms_native.vgprs).unwrap();
        let mst = structure::structure(&mp).unwrap();
        let mres = resource::track(&mp, &ms_native.layout, ms_native.stage, Some(&mst)).unwrap();
        let mio = io::raise(&mp, &ms_native).unwrap();
        let ms_in = EmitInput { c: &mc, native: &ms_native, p: &mp, st: &mst, io: &mio, res: &mres };
        let p1 = |vdst: u32, ch: u32| 0xC800_0000u32 | (vdst << 18) | (ch << 8);
        let p2 = |vdst: u32, ch: u32| 0xC801_0001u32 | (vdst << 18) | (ch << 8);
        let mut ps_words: Vec<u32> = (0..4).flat_map(|ch| [p1(2 + ch, ch), p2(2 + ch, ch)]).collect();
        ps_words.extend([
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ]);
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 2,
                    mask: 0xF,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let isg1 = container::signature(&sig(0), true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let ps_bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput { c: &pc, native: &ps_native, p: &pp, st: &pst, io: &pio, res: &pres };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        let outputs = signature(mc.part(FourCC::OSG1).unwrap().data).unwrap();
        let linked = |soft: bool| {
            let mut reads = pixel_input_reads(&full_ps.dxil).unwrap();
            lower::plan_merge(&mut reads, &outputs, false, true, true, false, true, soft.then_some(0), &[]);
            let ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
            let ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
            (ms, ps)
        };
        let declared = |dxil: &[u8], part| -> Vec<(String, u8, Option<u32>, u8)> {
            let c = Container::parse(dxil).unwrap();
            let els = signature(c.part(part).unwrap().data).unwrap();
            // (The pixel shader also has inputs without a register.)
            els.iter().filter(|e| e.kind != 3 && e.row.is_some()).map(|e| (e.name.clone(), e.kind, e.row, e.cols)).collect()
        };
        let (hard_ms, _hard_ps) = linked(false);
        let (soft_ms, soft_ps) = linked(true);
        // Levels 7 and 8: the three distances the program writes as the
        // constant 1.0 never clip, and only the first is declared.
        let live = lower::idle_clip(&mp, &mio, &outputs);
        assert_eq!(live, vec![(1, 0b0001)]);
        let (trim_ms, trim_ps) = {
            let mut reads = pixel_input_reads(&full_ps.dxil).unwrap();
            lower::plan_merge(&mut reads, &outputs, false, true, true, false, true, None, &live);
            let ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
            let ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
            (ms, ps)
        };
        let trimmed = declared(&trim_ms.dxil, FourCC::OSG1);
        assert_eq!(
            trimmed,
            vec![("TEXCOORD".to_string(), 0, Some(1), 4), ("SV_ClipDistance".to_string(), 6, Some(2), 1)]
        );
        assert_eq!(declared(&trim_ps.dxil, FourCC::ISG1), trimmed);
        assert_eq!(mesh_outputs(&trim_ms.dxil).unwrap().vertex_bytes, 52);
        // With the clipper: 16 bytes more than the elements' own.
        assert!(declared(&hard_ms.dxil, FourCC::OSG1).contains(&("SV_ClipDistance".to_string(), 6, Some(2), 4)));
        assert_eq!(mesh_outputs(&hard_ms.dxil).unwrap().vertex_bytes, 64);
        let soft = declared(&soft_ms.dxil, FourCC::OSG1);
        assert_eq!(
            soft,
            vec![("TEXCOORD".to_string(), 0, Some(1), 4), ("VCLIP".to_string(), 0, Some(2), 4)]
        );
        assert_eq!(declared(&soft_ps.dxil, FourCC::ISG1), soft);
        assert_eq!(mesh_outputs(&soft_ms.dxil).unwrap().vertex_bytes, 48);
        // The pixel shader reads the distances it discards by.
        assert_eq!(pixel_input_reads(&soft_ps.dxil).unwrap().get(&("VCLIP".into(), 4)), Some(&0xF));
        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
                v.validate(&mut soft_ms.dxil.clone()).unwrap();
                v.validate(&mut soft_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = Host::new(warp) else {
                    eprintln!("no SM 6.6 {label} device; skipped");
                    continue;
                };
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
                // SAFETY: the query writes the structure of the given size.
                let queried = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                };
                if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                    eprintln!("no mesh shaders on the {label} device; skipped");
                    continue;
                }
                let picture = |ms: &HostShader, ps: &HostShader| {
                    let root = host
                        .root_signature_for(&[(ms, D3D12_SHADER_VISIBILITY_MESH), (ps, D3D12_SHADER_VISIBILITY_PIXEL)])
                        .unwrap();
                    let pso = host
                        .mesh_pipeline_with(&root, &ms.dxil, &ps.dxil)
                        .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                    host.draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![(0, Root::Constants(vec![0])), (1, Root::Constants(vec![0]))],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"))
                };
                let hard = picture(&hard_ms, &_hard_ps);
                let soft = picture(&soft_ms, &soft_ps);
                assert_eq!(picture(&trim_ms, &trim_ps), hard, "{label}: one distance declared");
                let drawn = |t: &[[f32; 4]]| -> Vec<bool> { t.iter().map(|p| *p == [1.0, 0.5, 0.5, 1.0]).collect() };
                // The right half of each of the 16 rows, nothing else.
                let half: Vec<bool> = (0..256).map(|i| i % 16 >= 8).collect();
                assert_eq!(drawn(&hard), half, "{label}: the clipper");
                assert_eq!(drawn(&soft), half, "{label}: the discard");
                assert_eq!(soft, hard, "{label}");
            }
        }
    }
}
