#!/bin/sh
# Builds the bridge to Metal for MACBOX_GPU=metal (crates/gdk-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/macbox_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/macbox_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. MacBox loads the stub by its
# full path (MACBOX_METAL_DLL) or from beside gdk-run.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdk-run.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/macbox_metal.so"
dll="$out/x86_64-windows/macbox_metal.dll"
so_tmp="$so.tmp.$$"
dll_tmp="$dll.tmp.$$"
trap 'rm -f "$so_tmp" "$dll_tmp"' EXIT

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/macbox_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework ImageIO -framework CoreGraphics <<'OBJC'
// The unix side of MacBox's Metal backend. Wine calls these entries from
// gdk-run.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdk-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define MACBOX_HAVE_MFX_FG 1
#else
#define MACBOX_HAVE_MFX_FG 0
#endif
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#import <ImageIO/ImageIO.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 19

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: `fence`
// orders compute/blit/present transitions, while `rfence` tracks render-pass
// fragment completion so consecutive barrier-free render passes can overlap
// vertex/mesh tiling with the prior pass's fragment stage on Apple Silicon TBDR.
static id<MTLFence> fence;
static id<MTLFence> rfence;
static int rfence_armed;
static int render_barrier_pending;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
static NSString *const WRAP_LABEL = @"wrap";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives` is loaded once at init and never mutated, so all pipeline worker
// threads look up cached binaries lock-free in parallel. Cache misses compile and
// return immediately, then record asynchronously into a small <=32 MiB delta shard
// on a background serial queue (never blocking lookups or stalling on huge saves).
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static NSArray<id<MTLBinaryArchive>> *read_archives;
// Separate binary archive write streams for vertex render (0), compute (1),
// mesh+fragment (2), and object+mesh+fragment geometry emulation (3) so Apple's
// gpuarchiver never mixes mismatched pipeline stage layouts in one shard.
enum { ARCHIVE_KIND_RENDER = 0, ARCHIVE_KIND_COMPUTE = 1, ARCHIVE_KIND_MESH = 2, ARCHIVE_KIND_GEOM = 3, ARCHIVE_KINDS = 4 };
static NSString *write_archive_path[ARCHIVE_KINDS];
static id<MTLBinaryArchive> write_archive[ARCHIVE_KINDS];
static int write_archive_loaded[ARCHIVE_KINDS];
static int write_shard_idx[ARCHIVE_KINDS];
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count[ARCHIVE_KINDS], archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
// Shards read at init, shards written to disk, and failures registering a
// pipeline, serializing a shard or moving it into place (`archive_stats`).
static _Atomic u64 archive_shards_loaded, archive_shards_written;
static _Atomic u64 archive_add_failures, archive_save_failures, archive_rename_failures;
static int gpu_family;

static const u64 ARCHIVE_SHARD_MAX_BYTES = 32ull << 20;
static const int ARCHIVE_MAX_SHARDS = 31;

static NSString *archive_shard_path(int kind, int idx)
{
    if (!archive_root) return nil;
    if (kind == ARCHIVE_KIND_COMPUTE) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-c-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_MESH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-m-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_GEOM) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-g-%02d.metallib", idx]];
    }
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

// Rate-limited: the first few archive write failures of each kind.
static void archive_warn(_Atomic u64 *count, const char *what, NSString *path, const char *why)
{
    if (atomic_fetch_add(count, 1) < 8)
        fprintf(stderr, "macbox_metal: binary archive %s failed for %s (%s)\n",
                what, path.lastPathComponent.UTF8String ?: "?", why ?: "?");
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

// Find the existing prefix before creating a cache path. Inspect its real
// ancestors so a symlink cannot redirect a cache write into a source tree.
static BOOL external_cache_path(NSString *path)
{
    if (!path.isAbsolutePath || [path.pathComponents containsObject:@".."]) return NO;
    NSString *existing = path;
    struct stat st;
    while (lstat(existing.fileSystemRepresentation, &st) != 0) {
        if (errno != ENOENT) return NO;
        existing = existing.stringByDeletingLastPathComponent;
        if (!existing.length) return NO;
    }
    char *resolved = realpath(existing.fileSystemRepresentation, NULL);
    if (!resolved) return NO;
    NSString *ancestor = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:resolved length:strlen(resolved)];
    free(resolved);
    while (ancestor.length) {
        NSString *marker = [ancestor stringByAppendingPathComponent:@".macbox-root"];
        if (lstat(marker.fileSystemRepresentation, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) return NO;
        if ([ancestor isEqualToString:@"/"]) break;
        ancestor = ancestor.stringByDeletingLastPathComponent;
    }
    return YES;
}

static uint64_t ir_compat_flags(void);

// `raw`: the cache folder the caller found in its environment (empty: none).
static int is_transient_compiler_error(NSError *error);

static void init_cache(const char *raw)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (!raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (raw[i] || buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx", gpu_family, (unsigned long long)ir_compat_flags()];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (!external_cache_path(ir_cache_dir) || ![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "macbox_metal: cache %s unusable (%s); pipelines are not cached\n",
                root.UTF8String ?: "?", err ? err.localizedDescription.UTF8String ?: "?" : "inside the source tree");
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("macbox.metal.archive_save", qa);
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        int last_existing = -1;
        u64 last_size = 0;
        for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
            NSString *p = archive_shard_path(kind, idx);
            u64 sz = file_size_bytes(p);
            if (!sz) continue;
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = [NSURL fileURLWithPath:p];
            err = nil;
            id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
            if (a) {
                [loaded addObject:a];
                atomic_fetch_add(&archive_shards_loaded, 1);
                last_existing = idx;
                last_size = sz;
            } else {
                fprintf(stderr, "macbox_metal: binary archive %s reload failed (%s), skipping\n",
                        p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
            }
        }
        if (last_existing < 0) {
            write_shard_idx[kind] = 0;
        } else if (last_size < ARCHIVE_SHARD_MAX_BYTES) {
            write_shard_idx[kind] = last_existing;
        } else if (last_existing < ARCHIVE_MAX_SHARDS) {
            write_shard_idx[kind] = last_existing + 1;
        } else {
            write_shard_idx[kind] = ARCHIVE_MAX_SHARDS;
        }
        write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
    }
    read_archives = [loaded copy];
}

static void ensure_write_archive_on_queue(int kind)
{
    if (write_archive_loaded[kind]) return;
    write_archive_loaded[kind] = 1;
    if (!write_archive_path[kind]) return;
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    u64 sz = file_size_bytes(write_archive_path[kind]);
    if (sz > 0 && sz < ARCHIVE_SHARD_MAX_BYTES) {
        bd.url = [NSURL fileURLWithPath:write_archive_path[kind]];
        write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
    if (!write_archive[kind]) {
        bd.url = nil;
        err = nil;
        write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (!write_archive[kind]) archive_warn(&archive_save_failures, "creation", write_archive_path[kind], err.localizedDescription.UTF8String);
    }
}

static void save_archive_kind_on_queue(int kind)
{
    if (!write_archive[kind] || !write_archive_path[kind]) return;
    u64 dirty = atomic_exchange(&archive_dirty_count[kind], 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", write_archive_path[kind], (int)getpid()];
    if (!external_cache_path(tmp) || !external_cache_path(write_archive_path[kind])) {
        archive_warn(&archive_save_failures, "save", write_archive_path[kind], "path inside the source tree");
        return;
    }
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    if (![write_archive[kind] serializeToURL:tmp_url error:&err]) {
        archive_warn(&archive_save_failures, "serialization", tmp, err.localizedDescription.UTF8String);
        unlink(tmp.UTF8String);
        if (is_transient_compiler_error(err)) {
            atomic_fetch_add(&archive_dirty_count[kind], dirty);
        } else {
            // Reset a poisoned write archive so future pipelines still serialize cleanly.
            write_archive[kind] = nil;
            write_archive_loaded[kind] = 0;
            if (write_shard_idx[kind] < ARCHIVE_MAX_SHARDS) {
                write_shard_idx[kind]++;
                write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
            }
        }
        return;
    }
    if (rename(tmp.UTF8String, write_archive_path[kind].UTF8String) != 0) {
        archive_warn(&archive_rename_failures, "rename", write_archive_path[kind], strerror(errno));
        unlink(tmp.UTF8String);
        return;
    }
    atomic_fetch_add(&archive_shards_written, 1);
    if (file_size_bytes(write_archive_path[kind]) >= ARCHIVE_SHARD_MAX_BYTES && write_shard_idx[kind] < ARCHIVE_MAX_SHARDS) {
        write_shard_idx[kind]++;
        write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
        MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
        write_archive[kind] = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (!write_archive[kind]) archive_warn(&archive_save_failures, "creation", write_archive_path[kind], err.localizedDescription.UTF8String);
    }
}

static void save_archive_on_queue(void)
{
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        save_archive_kind_on_queue(kind);
    }
}

static void mark_archive_dirty_on_queue(int kind)
{
    u64 n = atomic_fetch_add(&archive_dirty_count[kind], 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 128) {
        save_archive_kind_on_queue(kind);
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

static void enqueue_archive_add(int kind, void (^add_fn)(id<MTLBinaryArchive>, NSString *))
{
    if (!archive_write_enabled()) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 4096) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            ensure_write_archive_on_queue(kind);
            if (write_archive[kind]) {
                add_fn(write_archive[kind], write_archive_path[kind]);
                mark_archive_dirty_on_queue(kind);
            }
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// BEGIN FWAIT CENSUS
enum fwait_kind { FWAIT_NONE, FWAIT_COMPUTE, FWAIT_RENDER, FWAIT_BLIT };
enum fwait_reason { FWAIT_STREAM = 1, FWAIT_HELPER = 2, FWAIT_CROSS = 4 };
enum fwait_role { FWAIT_TITLE = 1, FWAIT_AUX = 2, FWAIT_INDIRECT = 4 };
enum fwait_bucket {
    FW_PROTECTED, FW_CLEAR, FW_STREAM, FW_HELPER, FW_CROSS, FW_INDIRECT, FW_MIXED,
    FW_CLEAR_RFENCE, FW_AUX, FW_ATTACH, FW_EMPTY, FW_NIL, FW_DECL, FW_INSIDE, FW_COUNT
};

struct fwait_scope {
    unsigned pending, incoming, roles;
    enum fwait_kind kind;
    int rfence;
    u64 count[FW_COUNT];
};

static void fwait_begin(struct fwait_scope *s, enum fwait_kind kind, int has_encoder, int rfence)
{
    if (!has_encoder) {
        s->count[FW_NIL]++;
        return;
    }
    s->incoming = s->pending;
    s->pending = 0;
    s->kind = kind;
    s->roles = 0;
    s->rfence = rfence;
}

static void fwait_mark(struct fwait_scope *s, unsigned role)
{
    if (s->kind != FWAIT_NONE) s->roles |= role;
}

static void fwait_declare(struct fwait_scope *s)
{
    s->pending |= FWAIT_STREAM;
    s->count[FW_DECL]++;
    s->count[FW_INSIDE] += s->kind == FWAIT_COMPUTE || s->kind == FWAIT_RENDER;
}

static void fwait_end(struct fwait_scope *s)
{
    unsigned roles = s->roles;
    if (roles & FWAIT_TITLE) {
        unsigned reasons = s->incoming | ((roles & FWAIT_AUX) ? FWAIT_HELPER : 0);
        if (reasons || (roles & FWAIT_INDIRECT)) {
            s->count[FW_PROTECTED]++;
            s->count[FW_STREAM] += (reasons & FWAIT_STREAM) != 0;
            s->count[FW_HELPER] += (reasons & FWAIT_HELPER) != 0;
            s->count[FW_CROSS] += (reasons & FWAIT_CROSS) != 0;
            s->count[FW_INDIRECT] += (roles & FWAIT_INDIRECT) != 0;
            s->count[FW_MIXED] += (roles & FWAIT_AUX) != 0;
        } else {
            s->count[FW_CLEAR]++;
            s->count[FW_CLEAR_RFENCE] += s->rfence != 0;
        }
    } else if (roles & FWAIT_AUX) {
        s->count[FW_AUX]++;
    } else if (s->kind == FWAIT_RENDER) {
        // A drawless pass can still clear/store attachments.
        s->count[FW_ATTACH]++;
        s->pending |= FWAIT_HELPER;
    } else {
        s->count[FW_EMPTY]++;
        s->pending |= s->incoming;
    }
    if (roles & FWAIT_AUX) s->pending |= FWAIT_HELPER;
    s->kind = FWAIT_NONE;
    s->roles = 0;
}
// END FWAIT CENSUS

// Opt-in GPU stream profiler (`MACBOX_METAL_STATS=1`: counts/frame;
// `MACBOX_METAL_STATS=2`: counts/frame + Apple Silicon hardware GPU pass timestamps).
static int metal_stats = -1;
static int metal_hitch_trace;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc, render_pipelined;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_u1, ind_r_batches, ind_r_calls;
    u64 barriers_c, barriers_c_imp, barriers_r, sync_depth, clear_uav, res_commits;
    u64 res_commit_ns;
    u64 enc_cpu_ns;
    u64 last_report_ns;
    u64 fwait[FW_COUNT];
};
static struct stream_stats gstats;
static _Atomic u64 gstats_gpu_gap_ns;
static _Atomic u64 gstats_gpu_gap_n02;
static _Atomic u64 gstats_gpu_gap_n2;
static _Atomic u64 gstats_gpu_gap_max_ns;
static double gstats_last_gpu_end;
static os_unfair_lock gstats_gap_lock = OS_UNFAIR_LOCK_INIT;

static void stats_note_gpu_span(double gpu_start, double gpu_end)
{
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gstats_last_gpu_end > 0.0 && gpu_start > gstats_last_gpu_end) {
        double gap = gpu_start - gstats_last_gpu_end;
        if (gap < 1.0) {
            u64 gn = (u64)(gap * 1e9);
            atomic_fetch_add(&gstats_gpu_gap_ns, gn);
            if (gn > 200000ull) atomic_fetch_add(&gstats_gpu_gap_n02, 1);
            if (gn > 2000000ull) atomic_fetch_add(&gstats_gpu_gap_n2, 1);
            u64 prev_max = atomic_load(&gstats_gpu_gap_max_ns);
            while (gn > prev_max && !atomic_compare_exchange_weak(&gstats_gpu_gap_max_ns, &prev_max, gn)) {}
        }
    }
    if (gpu_end > gstats_last_gpu_end) gstats_last_gpu_end = gpu_end;
    os_unfair_lock_unlock(&gstats_gap_lock);
}

enum {
    GPROF_COMP_TITLE = 0,
    GPROF_COMP_CLAMP = 1,
    GPROF_COMP_MIX   = 2,
    GPROF_COMP_AUX   = 3,
    GPROF_REND_VTX   = 4,
    GPROF_REND_FRAG  = 5,
    GPROF_REND_DEPTH = 6,
    GPROF_REND_COLOR = 7,
    GPROF_BLIT_SDEPTH = 8,
    GPROF_BLIT_OTHER  = 9,
    GPROF_CB_WALL_NS  = 10,
    GPROF_MFX_WALL_NS = 11,
    GPROF_BUCKETS     = 12,
    GPROF_MAX_SAMPLES = 4096,
    GPROF_MAX_RECS    = 1024,
    GPROF_SLOTS       = 32,
};

struct gprof_rec {
    uint16_t kind;   // 0=compute, 1=render, 2=blit
    uint16_t flags;  // compute: 1=title 2=clamp 4=aux; render: 1=depth_only; blit: 1=sdepth 2=other
    uint16_t s0, s1, s2, s3;
    uint16_t rw, rh;
    u64 cpipe;       // 0=none, ~0ull=multi-pipeline, else single pipeline handle
};

struct gprof_cmeta { u64 handle, hash; uint32_t dxil_len; uint16_t tx, ty, tz; };
struct gprof_chot  { u64 cpipe, ticks, encs; };
struct gprof_rhot  { uint16_t w, h, depth_only; u64 ticks, encs; };
static os_unfair_lock gprof_hot_lock = OS_UNFAIR_LOCK_INIT;
static struct gprof_cmeta gprof_cmeta_tab[4096];
static u64 gprof_cmeta_n;
static struct gprof_chot gprof_chot_tab[512];
static u64 gprof_chot_n;
static struct gprof_rhot gprof_rhot_tab[64];
static u64 gprof_rhot_n;

static void gprof_note_cpipe(u64 handle, const uint8_t *dxil, u64 len, u64 tx, u64 ty, u64 tz)
{
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= dxil[i]; h *= 1099511628211ull; }
    h ^= len * 1099511628211ull;
    os_unfair_lock_lock(&gprof_hot_lock);
    if (gprof_cmeta_n < 4096) {
        gprof_cmeta_tab[gprof_cmeta_n++] = (struct gprof_cmeta){
            .handle = handle, .hash = h, .dxil_len = (uint32_t)len,
            .tx = (uint16_t)tx, .ty = (uint16_t)ty, .tz = (uint16_t)tz,
        };
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
}

// Under MACBOX_METAL_STATS>=3 every compute encoder holds one pipeline; its
// label names that pipeline's DXIL hash so Instruments' per-encoder tables
// (spill events, GPU intervals) can be joined to translated shaders.
static NSString *gprof_cpipe_label(u64 handle)
{
    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
    os_unfair_lock_lock(&gprof_hot_lock);
    for (u64 m = 0; m < gprof_cmeta_n; m++) {
        if (gprof_cmeta_tab[m].handle == handle) {
            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
            break;
        }
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
    return [NSString stringWithFormat:@"c:%08llx(%ux%ux%u,%uB)", h & 0xffffffffull, tx, ty, tz, dl];
}

static _Atomic u64 gprof_accum[GPROF_BUCKETS];
static id<MTLCounterSet> gprof_ts_set;
static int gprof_ts_checked;
static __strong id<MTLCounterSampleBuffer> gprof_ring_sb[GPROF_SLOTS];
static _Atomic int gprof_ring_busy[GPROF_SLOTS];
static u64 gprof_cal_wall_ns;
static MTLTimestamp gprof_cal_gpu;

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("MACBOX_METAL_STATS");
        metal_stats = (v && v[0]) ? atoi(v) : 0;
    }
    return metal_stats;
}

// Both callers hold submit_lock. Mode 1 preserves ordinary encoder boundaries.
static int fwait_enabled(int stats_mode)
{
    static int enabled = -1;
    if (stats_mode != 1) return 0;
    if (enabled < 0) {
        const char *value = getenv("MACBOX_METAL_FWAIT");
        enabled = value && !strcmp(value, "1");
        if (enabled)
            fprintf(stderr, "macbox_metal: fwait census enabled (counts only, title global fence waits, protected/clear)\n");
    }
    return enabled;
}

static void fwait_publish(struct fwait_scope *s)
{
    for (unsigned i = 0; i < FW_COUNT; i++) gstats.fwait[i] += s->count[i];
    memset(s->count, 0, sizeof(s->count));
}

static id<MTLCounterSampleBuffer> gprof_acquire_sb(int *out_slot)
{
    *out_slot = -1;
    if (!device) return nil;
    if (!gprof_ts_checked) {
        gprof_ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gprof_ts_set = cs;
                    break;
                }
            }
        }
        if (gprof_ts_set) {
            MTLTimestamp c0 = 0, g0 = 0;
            [device sampleTimestamps:&c0 gpuTimestamp:&g0];
            gprof_cal_wall_ns = now_ns();
            gprof_cal_gpu = g0;
        }
    }
    if (!gprof_ts_set) return nil;
    for (int i = 0; i < GPROF_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&gprof_ring_busy[i], &expected, 1)) {
            if (!gprof_ring_sb[i]) {
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = gprof_ts_set;
                d.sampleCount = GPROF_MAX_SAMPLES;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!gprof_ring_sb[i]) {
                    atomic_store(&gprof_ring_busy[i], 0);
                    return nil;
                }
            }
            *out_slot = i;
            return gprof_ring_sb[i];
        }
    }
    return nil;
}

static void stats_maybe_report_locked(void)
{
    int st = stats_enabled();
    if (!st) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = residency ? residency.allocationCount : 0;
    u64 res_bytes = residency ? residency.allocatedSize : 0;
    os_unfair_lock_unlock(&residency_lock);
    u64 gap_ns = atomic_exchange(&gstats_gpu_gap_ns, 0);
    u64 gap_n02 = atomic_exchange(&gstats_gpu_gap_n02, 0);
    u64 gap_n2 = atomic_exchange(&gstats_gpu_gap_n2, 0);
    u64 gap_max = atomic_exchange(&gstats_gpu_gap_max_ns, 0);
    fprintf(stderr,
            "macbox_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f/u1=%.1f r=%.1f/%.1f) "
            "bar(c=%.1f+%.1f r=%.1f) sdepth=%.1f clruav=%.1f rpipe=%.1f res_commit=%.2f(%.2fms) "
            "enc_cpu=%.2fms gpu_gap=%.2fms(>.2:%.1f >2:%.1f max:%.2fms) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG rh=%llu/%.2fG bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu shards(l=%llu w=%llu) arch_fail(add=%llu save=%llu mv=%llu)\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f, gstats.ind_c_u1 / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f,
            gstats.barriers_c / f, gstats.barriers_c_imp / f, gstats.barriers_r / f,
            gstats.sync_depth / f, gstats.clear_uav / f, gstats.render_pipelined / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            (gstats.enc_cpu_ns * 1e-6) / f, (gap_ns * 1e-6) / f,
            gap_n02 / f, gap_n2 / f, gap_max * 1e-6,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses),
            atomic_load(&archive_shards_loaded), atomic_load(&archive_shards_written),
            atomic_load(&archive_add_failures), atomic_load(&archive_save_failures), atomic_load(&archive_rename_failures));
    if (fwait_enabled(st)) {
        const u64 *n = gstats.fwait;
        fprintf(stderr, "macbox_metal: fwait=%llu/%llu frames=%llu title=%llu stream=%llu helper=%llu "
                        "cross=%llu indirect=%llu mixed=%llu clear_rfence=%llu aux=%llu attachment=%llu "
                        "empty=%llu nil=%llu declarations=%llu in_encoder=%llu\n",
                n[FW_PROTECTED], n[FW_CLEAR], gstats.frames, n[FW_PROTECTED] + n[FW_CLEAR],
                n[FW_STREAM], n[FW_HELPER], n[FW_CROSS], n[FW_INDIRECT], n[FW_MIXED],
                n[FW_CLEAR_RFENCE], n[FW_AUX], n[FW_ATTACH], n[FW_EMPTY], n[FW_NIL],
                n[FW_DECL], n[FW_INSIDE]);
    }
    if (st >= 2 && gprof_ts_set && device) {
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        u64 w1 = now_ns();
        u64 raw[GPROF_BUCKETS];
        for (int b = 0; b < GPROF_BUCKETS; b++) raw[b] = atomic_exchange(&gprof_accum[b], 0);
        if (w1 > gprof_cal_wall_ns && g1 > gprof_cal_gpu) {
            double to_ms = ((double)(w1 - gprof_cal_wall_ns) / (double)(g1 - gprof_cal_gpu)) * 1e-6 / f;
            double cb_ms = (double)raw[GPROF_CB_WALL_NS] * 1e-6 / f;
            double mfx_ms = (double)raw[GPROF_MFX_WALL_NS] * 1e-6 / f;
            double ct = raw[GPROF_COMP_TITLE] * to_ms;
            double cc = raw[GPROF_COMP_CLAMP] * to_ms;
            double cm = raw[GPROF_COMP_MIX] * to_ms;
            double ca = raw[GPROF_COMP_AUX] * to_ms;
            double rv = raw[GPROF_REND_VTX] * to_ms;
            double rf = raw[GPROF_REND_FRAG] * to_ms;
            double rd = raw[GPROF_REND_DEPTH] * to_ms;
            double rc = raw[GPROF_REND_COLOR] * to_ms;
            double bs = raw[GPROF_BLIT_SDEPTH] * to_ms;
            double bo = raw[GPROF_BLIT_OTHER] * to_ms;
            double enc_sum = ct + cc + cm + ca + rd + rc + bs + bo;
            fprintf(stderr,
                    "macbox_metal: gpu_ms/frame (n=%llu): cb=%.2f mfx=%.2f | comp(title=%.2f clamp=%.2f mix=%.2f aux=%.2f) "
                    "| rend(vtx=%.2f frag=%.2f depth=%.2f color=%.2f) | blit(sdepth=%.2f other=%.2f) | enc_sum=%.2f\n",
                    gstats.frames, cb_ms, mfx_ms, ct, cc, cm, ca, rv, rf, rd, rc, bs, bo, enc_sum);
            struct gprof_chot csnap[512];
            struct gprof_rhot rsnap[64];
            u64 cn = 0, rn = 0;
            os_unfair_lock_lock(&gprof_hot_lock);
            cn = gprof_chot_n;
            if (cn > 512) cn = 512;
            memcpy(csnap, gprof_chot_tab, cn * sizeof(csnap[0]));
            gprof_chot_n = 0;
            rn = gprof_rhot_n;
            if (rn > 64) rn = 64;
            memcpy(rsnap, gprof_rhot_tab, rn * sizeof(rsnap[0]));
            gprof_rhot_n = 0;
            os_unfair_lock_unlock(&gprof_hot_lock);
            u64 top_c = (st >= 3) ? 12 : 6;
            // Selection-sort top compute & top 5 render buckets.
            for (u64 i = 0; i < cn && i < top_c; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < cn; j++) if (csnap[j].ticks > csnap[best].ticks) best = j;
                if (best != i) { struct gprof_chot tmp = csnap[i]; csnap[i] = csnap[best]; csnap[best] = tmp; }
            }
            for (u64 i = 0; i < rn && i < 5; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < rn; j++) if (rsnap[j].ticks > rsnap[best].ticks) best = j;
                if (best != i) { struct gprof_rhot tmp = rsnap[i]; rsnap[i] = rsnap[best]; rsnap[best] = tmp; }
            }
            fprintf(stderr, "macbox_metal: gpu_hot/frame: comp=[");
            for (u64 i = 0; i < cn && i < top_c; i++) {
                if (i) fprintf(stderr, " ");
                if (csnap[i].cpipe == ~0ull) {
                    fprintf(stderr, "multi:%.2fms(%.1f)", csnap[i].ticks * to_ms, csnap[i].encs / f);
                } else {
                    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                    os_unfair_lock_lock(&gprof_hot_lock);
                    for (u64 m = 0; m < gprof_cmeta_n; m++) {
                        if (gprof_cmeta_tab[m].handle == csnap[i].cpipe) {
                            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                            break;
                        }
                    }
                    os_unfair_lock_unlock(&gprof_hot_lock);
                    fprintf(stderr, "%08llx(%ux%ux%u,%uB):%.2fms(%.1f)",
                            h & 0xffffffffull, tx, ty, tz, dl, csnap[i].ticks * to_ms, csnap[i].encs / f);
                }
            }
            fprintf(stderr, "] rend=[");
            for (u64 i = 0; i < rn && i < 5; i++) {
                if (i) fprintf(stderr, " ");
                fprintf(stderr, "%ux%u%c:%.2fms(%.1f)",
                        rsnap[i].w, rsnap[i].h, rsnap[i].depth_only ? 'd' : 'c',
                        rsnap[i].ticks * to_ms, rsnap[i].encs / f);
            }
            fprintf(stderr, "]\n");
        }
        gprof_cal_wall_ns = w1;
        gprof_cal_gpu = g1;
    }
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

static u64 host_mem_bytes, host_wire_limit_bytes;
static _Atomic u64 wrap_refused_total;
static id<NSObject> app_nap_activity;

// Scoped per-process App Nap suppression (never touches global NSAppSleepDisabled).
// Default ON once a presentation window attaches (disable with MACBOX_NO_APPNAP=0);
// also activates in init() when MACBOX_NO_APPNAP=1 is set explicitly.
static void app_nap_suppress(int from_init)
{
    const char *e = getenv("MACBOX_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0))
        return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                          reason:@"MacBox Metal GPU rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "macbox_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)\n");
        }
    });
}

static void os_health_init(void)
{
    size_t sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &sz, NULL, 0) != 0) host_mem_bytes = 0;
    sz = sizeof(host_wire_limit_bytes);
    if (sysctlbyname("vm.global_user_wire_limit", &host_wire_limit_bytes, &sz, NULL, 0) != 0) host_wire_limit_bytes = 0;

    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    if (ws > 0 && host_wire_limit_bytes > 0 && host_wire_limit_bytes < ws) {
        fprintf(stderr,
                "macbox_metal: WARNING: vm.global_user_wire_limit is %.1f GiB "
                "(RAM %.1f GiB, Metal working set %.1f GiB) — GPU evictions "
                "may cause submission stalls\n",
                host_wire_limit_bytes / 1073741824.0,
                host_mem_bytes / 1073741824.0,
                ws / 1073741824.0);
    }
    app_nap_suppress(1);
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize, count = residency.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    u64 refused = atomic_load(&wrap_refused_total);
    fprintf(stderr,
            "macbox_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set"
            " (wire_limit %.1f GiB); residency set %.1f GiB in %llu allocations; refused_wraps=%llu\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            host_wire_limit_bytes / 1073741824.0, resident / 1073741824.0, count, refused);
}

static void make_resident(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    [residency addAllocation:allocation];
    residency_added = 1;
    os_unfair_lock_unlock(&residency_lock);
}

static void mfx_fg_init(void);
static const char *snapshot_dir(void);
static int present_probe_mode;
enum { PRODUCER_OFF, PRODUCER_PIXELS, PRODUCER_METADATA };
static int upscale_producer_mode;
static int producer_probe_indirect;

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char cache[1024]; char name[64]; char err[128]; u64 producer_metadata; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            const char *hitch_trace = getenv("MACBOX_METAL_HITCH_TRACE");
            metal_hitch_trace = hitch_trace && !strcmp(hitch_trace, "1");
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            rfence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"macbox";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency) {
                [residency requestResidency];
                [queue addResidencySet:residency];
            }
            init_cache(a->cache);
            os_health_init();
            mfx_fg_init();
            const char *probe = getenv("MACBOX_METAL_PRESENT_PROBE");
            if (probe && (!strcmp(probe, "1") || !strcmp(probe, "2")))
                present_probe_mode = probe[0] - '0';
            const char *trace = getenv("MACBOX_METAL_UPSCALE_PRODUCERS");
            if (trace && (!strcmp(trace, "1") || !strcmp(trace, "2")))
                upscale_producer_mode = trace[0] - '0';
            const char *indirect_probe = getenv("MACBOX_METAL_PRODUCER_INDIRECT");
            producer_probe_indirect = upscale_producer_mode == PRODUCER_PIXELS
                && indirect_probe && !strcmp(indirect_probe, "1");
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        a->producer_metadata = upscale_producer_mode == PRODUCER_METADATA;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static int mfx_fg_enabled;
static int fg_comp_enabled(void);

// The backing scale of the screen the layer's window is on (2 on Retina
// displays). winemac leaves the Metal layer at its default scale of 1, so on
// a 2x display the drawable had half the window's pixels in each direction
// and the system scaled the presented picture up again. On the main thread.
// MACBOX_METAL_RETINA=0 keeps the layer's own scale.
static CGFloat window_scale(void)
{
    static int keep = -1;
    if (keep < 0) {
        const char *v = getenv("MACBOX_METAL_RETINA");
        keep = v && !strcmp(v, "0");
    }
    if (keep) return layer.contentsScale;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

// The layer's size in pixels from its bounds and its window's scale, on the
// main thread; set as its drawable size when it differs (the window was
// resized or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        if (mfx_fg_enabled && layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // A framebuffer-only drawable cannot be the source or destination of a blit.
                if (present_probe_mode == 2 || snapshot_dir() || (mfx_fg_enabled && fg_comp_enabled()))
                    layer.framebufferOnly = NO;
                if (mfx_fg_enabled && fg_comp_enabled()) layer.allowsNextDrawableTimeout = YES;
            });
            app_nap_suppress(0);
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with MACBOX_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count0, fps_chars, count1, pad1;
    uint8_t chars[64];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count0, fps_chars, count1, pad1;\n"
    "    uchar chars[64];\n"
    "};\n"
    "constant uchar kHudGlyphs[26][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    uint row, ry, cnt;\n"
    "    if (gp.y < 7) {\n"
    "        row = 0u; ry = uint(gp.y); cnt = h.count0;\n"
    "    } else if (gp.y >= 10 && gp.y < 17) {\n"
    "        row = 1u; ry = uint(gp.y - 10); cnt = h.count1;\n"
    "    } else {\n"
    "        return false;\n"
    "    }\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= cnt || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 32u + ci];\n"
    "    if (g >= 26u) return false;\n"
    "    row_out = row;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0;\n"
    "    if (hud_hit(gp, h, row, ci)) {\n"
    "        float3 fg = (row == 0u) ? ((ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94)) : float3(0.76, 0.84, 0.92);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int present_stretch_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_STRETCH");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    default:  return 11;
    }
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int record_sample)
{
    static u64 ts[64];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static u64 last_update = 0, last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    if (record_sample) {
        ts[head] = now;
        head = (head + 1) & 63;
        if (count < 64) count++;

        if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
            // Walk back up to ~500 ms (at least 2 samples) for a smooth live reading.
            int n = 1;
            u64 oldest = now;
            for (int i = 1; i < count; i++) {
                u64 t = ts[(head - 1 - i) & 63];
                if (now - t > 500000000ull && n >= 2) break;
                oldest = t;
                n++;
            }
            if (n >= 2 && now > oldest) {
                double dt = (double)(now - oldest) * 1e-9;
                disp_fps = (double)(n - 1) / dt;
                disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
                last_update = now;
            }
        }
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
    }

    char row0[32], row1[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        snprintf(row0, sizeof(row0), "%4.1f FPS | %4.1f ms", f, m);
    } else {
        snprintf(row0, sizeof(row0), "--.- FPS | --.- ms");
    }
    if (disp_cpu >= 0.0 && disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU %3.0f%% | RAM %4.1fG", disp_cpu, r);
    } else if (disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM %4.1fG", r);
    } else {
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM --.-G");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len0 = (uint32_t)strlen(row0);
    uint32_t len1 = (uint32_t)strlen(row1);
    if (len0 > 32) len0 = 32;
    if (len1 > 32) len1 = 32;
    for (uint32_t i = 0; i < len0; i++) hud->chars[i] = hud_char_code(row0[i]);
    for (uint32_t i = 0; i < len1; i++) hud->chars[32u + i] = hud_char_code(row1[i]);
    hud->count0 = len0;
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = len1;

    uint32_t max_len = len0 > len1 ? len0 : len1;
    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(max_len * 6u - 1u) + 10.0f) * sc;
    float box_h = (17.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "macbox_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`MACBOX_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

// How long the real frame waits after the interpolated one, as a fraction
// of the game's frame interval (`MACBOX_FG_PACE`, default 0.35; 0.5 spaces
// the two evenly) and at most `MACBOX_FG_PACE_MAX_MS` (default 14). A game
// below 30 fps needs a higher cap, or the two frames land together and the
// rest of the interval shows nothing new.
static double fg_pace_fraction(void)
{
    static double v = -1;
    if (v < 0) {
        const char *e = getenv("MACBOX_FG_PACE");
        double x = (e && e[0]) ? atof(e) : 0.35;
        v = (x >= 0.1 && x <= 0.9) ? x : 0.35;
    }
    return v;
}

static double fg_pace_cap(void)
{
    static double v = -1;
    if (v < 0) {
        const char *e = getenv("MACBOX_FG_PACE_MAX_MS");
        double x = (e && e[0]) ? atof(e) : 14.0;
        v = ((x >= 4.0 && x <= 125.0) ? x : 14.0) * 1e-3;
    }
    return v;
}

// BEGIN PRESENT PACING
struct pacing_window { double last, start, gaps[4096]; unsigned n, generated; };
struct pacing_sample { double seconds, p50_ms, p90_ms, max_ms; unsigned n, generated; };
enum pacing_result { PACING_PENDING, PACING_READY, PACING_INTERRUPTED };

static int pacing_compare_gap(const void *left, const void *right)
{
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static enum pacing_result pacing_record(struct pacing_window *w, double t, int generated, struct pacing_sample *sample)
{
    if (!isfinite(t) || t <= w->last) return PACING_PENDING;
    if (!w->last) {
        w->last = w->start = t;
        return PACING_PENDING;
    }
    double gap = t - w->last;
    w->last = t;
    // Report interruptions separately and start a fresh rate window. Short
    // presentation hitches still count toward the window's percentiles.
    if (gap >= 2.0) {
        w->start = t;
        w->n = 0;
        w->generated = 0;
        sample->seconds = gap;
        return PACING_INTERRUPTED;
    }
    w->gaps[w->n++] = gap * 1e3;
    w->generated += generated != 0;
    double seconds = t - w->start;
    if (seconds < 10.0 && w->n < sizeof(w->gaps) / sizeof(w->gaps[0])) return PACING_PENDING;

    unsigned n = w->n;
    unsigned n_generated = w->generated;
    w->start = t;
    w->n = 0;
    w->generated = 0;
    if (n < 9) return PACING_PENDING;
    qsort(w->gaps, n, sizeof(w->gaps[0]), pacing_compare_gap);
    *sample = (struct pacing_sample){seconds, w->gaps[n / 2], w->gaps[n * 9 / 10], w->gaps[n - 1], n, n_generated};
    return PACING_READY;
}

// Fit full, midpoint, or real-only output into a 60 Hz budget. On a long
// gap there is no reliable interval or continuous motion to interpolate.
static unsigned fg_comp_frame_count(double seconds)
{
    if (!isfinite(seconds) || seconds >= 0.25 || seconds < 2.0 / 60.0) return 1;
    return seconds < 4.0 / 60.0 ? 2 : 4;
}
// END PRESENT PACING

// With MACBOX_METAL_STATS, report continuous windows of real and generated
// drawable presentations and identify longer interruptions separately.
static void pacing_watch(id<MTLDrawable> d, int generated)
{
    if (!d || !stats_enabled()) return;
    [d addPresentedHandler:^(id<MTLDrawable> shown) {
        static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
        static struct pacing_window window;
        struct pacing_sample sample;
        os_unfair_lock_lock(&lock);
        enum pacing_result result = pacing_record(&window, shown.presentedTime, generated, &sample);
        if (result == PACING_READY)
            fprintf(stderr, "macbox_metal: present pacing n=%u (%.1f/s) p50=%.1fms p90=%.1fms max=%.1fms real=%u generated=%u\n",
                    sample.n, sample.n / sample.seconds, sample.p50_ms, sample.p90_ms, sample.max_ms,
                    sample.n - sample.generated, sample.generated);
        else if (result == PACING_INTERRUPTED)
            fprintf(stderr, "macbox_metal: present pacing interruption gap=%.1fms\n", sample.seconds * 1e3);
        os_unfair_lock_unlock(&lock);
    }];
}

// Experimental live presentation. Insert after pacing_watch; forward-declare
// fg_comp_enabled for layer creation. In this mode make_layer must set
// framebufferOnly = NO and allowsNextDrawableTimeout = YES on the main thread.
// The caller holds submit_lock for acquire, cancel and submit. A RESERVED slot
// is filled in presentation order on the main Metal queue. The submit call
// goes immediately before the existing commit, after all rendering and probes.
// Once async owns the layer, DROP skips display while keeping game/history work.
#define FG_COMP_SLOTS 3
#define FG_COMP_TEXTURES 4

enum fg_comp_admission { FG_COMP_DIRECT, FG_COMP_RESERVED, FG_COMP_DROP };

struct fg_comp_slot {
    _Atomic int busy;
    __strong id<MTLTexture> textures[FG_COMP_TEXTURES];
    NSUInteger width, height;
    u64 generation;
    __strong CAMetalLayer *layer;
};

static struct fg_comp_slot fg_comp_slots[FG_COMP_SLOTS];
static _Atomic u64 fg_comp_generation;
static CAMetalLayer *fg_comp_layer;
static NSUInteger fg_comp_width, fg_comp_height;
static id<MTLCommandQueue> fg_comp_copy_queue;
static dispatch_queue_t fg_comp_worker;
static int fg_comp_queue_failed, fg_comp_owned;

// All worker-only fields are accessed on fg_comp_worker. A timed-out drawable
// may still present. Keep its acknowledgment for this layer before scheduling
// newer drawables. It does not keep a ring slot or drawable alive.
static CAMetalLayer *fg_comp_ack_layer;
static dispatch_semaphore_t fg_comp_pending_ack;
static double fg_comp_next_start;

static _Atomic u64 fg_comp_queued, fg_comp_busy, fg_comp_alloc_fail;
static _Atomic u64 fg_comp_callback_zero, fg_comp_callback_shown, fg_comp_callback_late;
static u64 fg_comp_bundles, fg_comp_scheduled, fg_comp_shown, fg_comp_lost;
static u64 fg_comp_stale, fg_comp_no_drawable, fg_comp_gpu_fail, fg_comp_unconfirmed;

static int fg_engine_warp(void)
{
    static dispatch_once_t once;
    static int enabled;
    dispatch_once(&once, ^{
        const char *value = getenv("MACBOX_FG_ENGINE");
        enabled = value && !strcmp(value, "warp");
    });
    return enabled;
}

static unsigned fg_requested_generated_frames(void)
{
    static dispatch_once_t once;
    static unsigned count = 1;
    dispatch_once(&once, ^{
        const char *value = getenv("MACBOX_METALFX_FG_FRAMES");
        if (value && value[0] >= '1' && value[0] <= '3' && !value[1])
            count = (unsigned)(value[0] - '0');
    });
    return count;
}

static int fg_comp_enabled(void)
{
    return fg_engine_warp() || fg_requested_generated_frames() == 3;
}

static void fg_comp_release(struct fg_comp_slot *slot)
{
    slot->layer = nil;
    atomic_store_explicit(&slot->busy, 0, memory_order_release);
}

// Call under submit_lock when a layer is replaced or its drawable size changes.
// Acquire also detects either change. Busy slots retain their old backing until
// their render and copy work retires; each free slot is rebuilt on demand.
static void fg_comp_reset(CAMetalLayer *next_layer, NSUInteger width, NSUInteger height)
{
    fg_comp_layer = next_layer;
    fg_comp_width = width;
    fg_comp_height = height;
    atomic_fetch_add_explicit(&fg_comp_generation, 1, memory_order_release);
    for (unsigned i = 0; i < FG_COMP_SLOTS; i++) {
        struct fg_comp_slot *slot = &fg_comp_slots[i];
        if (atomic_load_explicit(&slot->busy, memory_order_acquire)) continue;
        for (unsigned n = 0; n < FG_COMP_TEXTURES; n++) slot->textures[n] = nil;
        slot->generation = 0;
    }
}

static enum fg_comp_admission fg_comp_acquire(CAMetalLayer *captured, CGSize size,
                                              struct fg_comp_slot **out)
{
    *out = NULL;
    if (!fg_comp_enabled()) return FG_COMP_DIRECT;
    if (!captured || !isfinite(size.width) || !isfinite(size.height) ||
        size.width < 1 || size.height < 1 || size.width > 16384 || size.height > 16384) {
        if (fg_comp_owned) atomic_fetch_add_explicit(&fg_comp_busy, 1, memory_order_relaxed);
        return fg_comp_owned ? FG_COMP_DROP : FG_COMP_DIRECT;
    }
    NSUInteger width = (NSUInteger)size.width, height = (NSUInteger)size.height;
    if (captured != fg_comp_layer || width != fg_comp_width || height != fg_comp_height)
        fg_comp_reset(captured, width, height);
    if (!fg_comp_copy_queue && !fg_comp_queue_failed) {
        fg_comp_copy_queue = [device newCommandQueueWithMaxCommandBufferCount:2];
        if (fg_comp_copy_queue) {
            fg_comp_copy_queue.label = @"macbox compositor";
            fg_comp_worker = dispatch_queue_create("macbox.metal.compositor", DISPATCH_QUEUE_SERIAL);
        }
        fg_comp_queue_failed = !fg_comp_copy_queue || !fg_comp_worker;
    }
    if (fg_comp_queue_failed) return FG_COMP_DIRECT;
    u64 generation = atomic_load_explicit(&fg_comp_generation, memory_order_relaxed);
    for (unsigned i = 0; i < FG_COMP_SLOTS; i++) {
        struct fg_comp_slot *slot = &fg_comp_slots[i];
        if (atomic_load_explicit(&slot->busy, memory_order_acquire)) continue;
        if (slot->generation != generation) {
            for (unsigned n = 0; n < FG_COMP_TEXTURES; n++) slot->textures[n] = nil;
            slot->width = width;
            slot->height = height;
            slot->generation = generation;
        }
        MTLTextureDescriptor *desc = nil;
        for (unsigned n = 0; n < FG_COMP_TEXTURES; n++) {
            if (slot->textures[n]) continue;
            if (!desc) {
                desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                            width:width height:height mipmapped:NO];
                desc.storageMode = MTLStorageModePrivate;
                desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
                desc.usage = MTLTextureUsageRenderTarget;
            }
            slot->textures[n] = [device newTextureWithDescriptor:desc];
            if (!slot->textures[n]) {
                atomic_fetch_add_explicit(&fg_comp_alloc_fail, 1, memory_order_relaxed);
                return fg_comp_owned ? FG_COMP_DROP : FG_COMP_DIRECT;
            }
        }
        slot->layer = captured;
        atomic_store_explicit(&slot->busy, 1, memory_order_relaxed);
        *out = slot;
        return FG_COMP_RESERVED;
    }
    atomic_fetch_add_explicit(&fg_comp_busy, 1, memory_order_relaxed);
    return FG_COMP_DROP;
}

// Only cancel before publishing, and only if no committed commands use the slot.
static void fg_comp_cancel(struct fg_comp_slot *slot)
{
    if (slot) fg_comp_release(slot);
}

static dispatch_time_t fg_comp_deadline(double deadline)
{
    double remaining = fmax(0.0, deadline - CACurrentMediaTime());
    return dispatch_time(DISPATCH_TIME_NOW, (int64_t)(remaining * NSEC_PER_SEC));
}

static int fg_comp_is_current(const struct fg_comp_slot *slot)
{
    return slot->generation == atomic_load_explicit(&fg_comp_generation, memory_order_acquire);
}

static void fg_comp_report(void)
{
    static u64 next_report;
    u64 now = now_ns();
    if (now < next_report) return;
    next_report = now + 4ull * NSEC_PER_SEC;
    fprintf(stderr, "macbox_metal: fg compositor queued=%llu bundles=%llu scheduled=%llu shown=%llu "
                    "lost=%llu busy=%llu alloc_fail=%llu stale=%llu no_drawable=%llu gpu_fail=%llu unconfirmed=%llu "
                    "callback_zero=%llu callback_shown=%llu callback_late=%llu\n",
            atomic_load_explicit(&fg_comp_queued, memory_order_relaxed), fg_comp_bundles, fg_comp_scheduled,
            fg_comp_shown, fg_comp_lost, atomic_load_explicit(&fg_comp_busy, memory_order_relaxed),
            atomic_load_explicit(&fg_comp_alloc_fail, memory_order_relaxed), fg_comp_stale,
            fg_comp_no_drawable, fg_comp_gpu_fail, fg_comp_unconfirmed,
            atomic_load_explicit(&fg_comp_callback_zero, memory_order_relaxed),
            atomic_load_explicit(&fg_comp_callback_shown, memory_order_relaxed),
            atomic_load_explicit(&fg_comp_callback_late, memory_order_relaxed));
}

static void fg_comp_present(struct fg_comp_slot *slot, unsigned count, double interval, double ready_time)
{
    CAMetalLayer *captured = slot->layer;
    // A bundle taking much longer than its estimated real interval is stale.
    // The absolute age check is repeated after nextDrawable's own timeout.
    double deadline = ready_time + fmin(0.35, fmax(0.12, 2.0 * interval * count));
    if (!fg_comp_is_current(slot) || CACurrentMediaTime() >= deadline) {
        fg_comp_stale++;
        fg_comp_lost += count;
        return;
    }
    if (captured != fg_comp_ack_layer) {
        fg_comp_ack_layer = captured;
        fg_comp_pending_ack = nil;
        fg_comp_next_start = 0;
    }
    if (fg_comp_pending_ack) {
        if (dispatch_semaphore_wait(fg_comp_pending_ack, fg_comp_deadline(deadline))) {
            fg_comp_stale++;
            fg_comp_lost += count;
            return;
        }
        fg_comp_pending_ack = nil;
    }

    // Anchor the whole bundle. Feeding the display's rounded presentation
    // time back into each interval would accumulate an extra refresh tick.
    double bundle_start = fmax(CACurrentMediaTime(), fg_comp_next_start);
    unsigned shown = 0;
    for (unsigned i = 0; i < count; i++) {
        @autoreleasepool {
            if (!fg_comp_is_current(slot) || CACurrentMediaTime() >= deadline) {
                fg_comp_stale++;
                break;
            }
            id<CAMetalDrawable> drawable = [captured nextDrawable];
            id<MTLTexture> target = drawable.texture;
            if (!drawable || !target || target.isFramebufferOnly || target.pixelFormat != MTLPixelFormatBGRA8Unorm ||
                target.width != slot->width || target.height != slot->height) {
                fg_comp_no_drawable++;
                break;
            }
            double planned = bundle_start + i * interval;
            double when = fmax(CACurrentMediaTime(), planned);
            if (!fg_comp_is_current(slot) || when >= deadline) {
                fg_comp_stale++;
                break;
            }
            // Use retained references and tracked resources on this queue. The
            // producer's completion is the queue-to-queue handoff.
            id<MTLCommandBuffer> copy = [fg_comp_copy_queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [copy blitCommandEncoder];
            if (!blit) {
                fg_comp_gpu_fail++;
                break;
            }
            [blit copyFromTexture:slot->textures[i] sourceSlice:0 sourceLevel:0
                       sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(slot->width, slot->height, 1)
                           toTexture:target destinationSlice:0 destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
            if (!fg_comp_is_current(slot)) {
                fg_comp_stale++;
                break;
            }
            dispatch_semaphore_t presented = dispatch_semaphore_create(0);
            __block double time_shown = 0;
            [drawable addPresentedHandler:^(id<MTLDrawable> display) {
                time_shown = display.presentedTime;
                if (time_shown > 0) {
                    atomic_fetch_add_explicit(&fg_comp_callback_shown, 1, memory_order_relaxed);
                    if (CACurrentMediaTime() >= deadline)
                        atomic_fetch_add_explicit(&fg_comp_callback_late, 1, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit(&fg_comp_callback_zero, 1, memory_order_relaxed);
                }
                dispatch_semaphore_signal(presented);
            }];
            pacing_watch(drawable, i + 1 < count);
            if (count == 1) [copy presentDrawable:drawable];
            else [copy presentDrawable:drawable atTime:when];
            [copy commit];
            fg_comp_next_start = planned + interval;
            fg_comp_scheduled++;
            // This is the serial compositor worker. Release a slot only after
            // all of its submitted copies have finished reading its textures.
            [copy waitUntilCompleted];
            if (copy.status != MTLCommandBufferStatusCompleted) {
                fg_comp_gpu_fail++;
                break;
            }
            if (dispatch_semaphore_wait(presented, fg_comp_deadline(deadline))) {
                fg_comp_pending_ack = presented;
                fg_comp_unconfirmed++;
                break;
            }
            if (time_shown > 0) shown++;
        }
    }
    fg_comp_shown += shown;
    fg_comp_lost += count - shown;
}

static void fg_comp_submit(struct fg_comp_slot *slot, id<MTLCommandBuffer> commands,
                           id<MTLCommandBuffer> generated, unsigned actual_count, double interval_seconds)
{
    // The caller supplies a valid command buffer and 1..4 composited frames.
    // A cancellation must occur before this function and before any commit.
    if (!isfinite(interval_seconds) || interval_seconds < 0) interval_seconds = 0;
    if (interval_seconds > 0.125) interval_seconds = 0.125;
    fg_comp_owned = 1;
    atomic_fetch_add_explicit(&fg_comp_queued, 1, memory_order_relaxed);
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block int render_ok;
    __block double ready_time;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        render_ok = done.status == MTLCommandBufferStatusCompleted
            && (!generated || generated.status == MTLCommandBufferStatusCompleted);
        ready_time = CACurrentMediaTime();
        dispatch_semaphore_signal(ready);
    }];
    // Enqueue jobs in submit-lock order, independent of completion callbacks.
    // Only this worker can wait; no callback takes the bridge's submit lock.
    dispatch_async(fg_comp_worker, ^{
        @autoreleasepool {
            dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);
            fg_comp_bundles++;
            if (render_ok) fg_comp_present(slot, actual_count, interval_seconds, ready_time);
            else {
                fg_comp_gpu_fail++;
                fg_comp_lost += actual_count;
            }
            fg_comp_release(slot);
            fg_comp_report();
        }
    });
}

#if MACBOX_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 4
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;

// Diagnostic metadata for whichever depth/MV snapshot actually won selection.
static struct fg_snapshot_provenance {
    u64 token, serial, word;
    NSUInteger level, slice;
    __strong id<MTLTexture> output;
} fg_snap_provenance;

// Both callers hold submit_lock.
static int fg_provenance_enabled(void)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *v = getenv("MACBOX_METAL_FG_PROVENANCE");
        enabled = v && !strcmp(v, "1");
    }
    return enabled;
}
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_depth_pso;
static int fg_depth_pso_failed;

// Coverage follows submissions, even when nothing reaches a drawable callback.
// Offered frames and unreset encodes do not establish distinct output pixels.
// Reset reasons can overlap or affect the next primary encode.
struct fg_diag_window {
    u64 inputs, real_offered, generated_groups, generated_offered;
    u64 primary_encodes, primary_unreset, comp_reserved, comp_reset;
    u64 gap, seed, nosnap, snap_inputs, title, secondary_seed;
    u64 warp_admission_drops, warp_expected;
};
static int fg_diag_enabled;
static struct fg_diag_window fg_diag; // guarded by submit_lock
static _Atomic u64 fg_diag_no_drawable;

static void fg_diag_offer_generated(unsigned count)
{
    if (!fg_diag_enabled || count == 0) return;
    fg_diag.generated_groups++;
    fg_diag.generated_offered += count;
}

static void fg_diag_report_locked(void)
{
    if (!fg_diag_enabled) return;
    static u64 started;
    u64 now = now_ns();
    if (!started) started = now;
    if (now - started < 10ull * NSEC_PER_SEC) return;
    u64 no_drawable = atomic_exchange_explicit(&fg_diag_no_drawable, 0, memory_order_relaxed);
    fprintf(stderr, "macbox_metal: fg coverage seconds=%.1f inputs=%llu real_offered=%llu "
                    "generated_groups=%llu generated_offered=%llu primary_encodes=%llu primary_unreset=%llu "
                    "comp_reserved=%llu no_drawable=%llu warp_admission_drops=%llu warp_expected=%llu "
                    "resets(comp=%llu gap=%llu seed=%llu nosnap=%llu snap_inputs=%llu title=%llu secondary_seed=%llu)\n",
            (double)(now - started) / NSEC_PER_SEC, fg_diag.inputs + no_drawable,
            fg_diag.real_offered, fg_diag.generated_groups, fg_diag.generated_offered,
            fg_diag.primary_encodes, fg_diag.primary_unreset, fg_diag.comp_reserved, no_drawable,
            fg_diag.warp_admission_drops, fg_diag.warp_expected,
            fg_diag.comp_reset, fg_diag.gap, fg_diag.seed, fg_diag.nosnap, fg_diag.snap_inputs,
            fg_diag.title, fg_diag.secondary_seed);
    fg_diag = (struct fg_diag_window){0};
    started = now;
}

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init(void)
{
#if MACBOX_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("MACBOX_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *diag = getenv("MACBOX_METAL_FG_DIAG");
            fg_diag_enabled = diag && strcmp(diag, "1") == 0;
            const char *mvs = getenv("MACBOX_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "macbox_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "macbox_metal: MACBOX_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

static id<MTLComputePipelineState> mfx_depth_r32f_pipeline(void)
{
    if (fg_depth_pso || fg_depth_pso_failed || !device) return fg_depth_pso;
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"kernel void depth_to_r32f(\n"
        @"    depth2d<float, access::read> src [[texture(0)]],\n"
        @"    texture2d<float, access::write> dst [[texture(1)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
        @"    dst.write(float4(src.read(gid), 0.0f, 0.0f, 1.0f), gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"depth_to_r32f"] : nil;
    fg_depth_pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!fg_depth_pso) {
        fg_depth_pso_failed = 1;
        fprintf(stderr, "macbox_metal: depth_to_r32f pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_depth_pso;
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:*slot];
        residency_removed++;
        os_unfair_lock_unlock(&residency_lock);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

#if MACBOX_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "macbox_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

// Include after mfx_ensure_private_tex. All calls are under submit_lock.
// The caller encodes primary A/B -> M first and keeps its normal M/B presents.
// The retained command buffer must be committed in encoding order.
#if MACBOX_HAVE_MFX_FG

enum mfx_quarter_result {
    MFX_QUARTER_SKIPPED,
    MFX_QUARTER_SEEDED,
    MFX_QUARTER_READY,
};

struct mfx_quarter_texture {
    __strong id<MTLTexture> texture;
    u64 width, height, format, usage;
};

struct mfx_quarter_key {
    u64 in_w, in_h, out_w, out_h;
    u64 color, depth, motion, output;
};

static struct {
    struct mfx_quarter_key key;
    __strong id effect;
    __strong id<MTLCommandBuffer> last_commands;
    __strong id<MTLTexture> history_b;
    u64 history_frame;
    BOOL depth_reversed;
    struct mfx_quarter_texture depth_m, motion_m, q1, q3;
} mfx_quarter;

static _Atomic int mfx_quarter_gpu_error;

static void mfx_quarter_invalidate(void)
{
    mfx_quarter.history_b = nil;
    if (@available(macOS 26.0, *)) {
        id<MTLFXFrameInterpolator> effect = mfx_quarter.effect;
        effect.prevColorTexture = nil;
        effect.colorTexture = nil;
        effect.depthTexture = nil;
        effect.motionTexture = nil;
        effect.outputTexture = nil;
    }
}

struct mfx_quarter_warp_args {
    float motion_x, motion_y;
    uint32_t reversed, pad;
};

_Static_assert(sizeof(struct mfx_quarter_warp_args) == 16, "quarter warp argument layout");

static id<MTLComputePipelineState> mfx_quarter_warp_pipeline(void)
{
    static id<MTLComputePipelineState> pipeline;
    static int attempted;
    if (attempted) return pipeline;
    attempted = 1;
    // B -> A vectors are in input pixels after applying the current FG scale.
    // Gather B where B + 0.5*v(B) ~= the requested midpoint coordinate.
    // A short search tries both sides of edges that the center seed can miss.
    // Pair depth and motion at one texel to avoid blending opposing surfaces.
    // B lacks newly disoccluded geometry. Leave unresolved holes at far depth
    // with zero motion, so they cannot become false foreground occluders.
    static NSString *const source =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct Args { float2 scale; uint reversed; uint pad; };\n"
        @"constant int2 offsets[9] = { int2(0, 0), int2(-12, 0), int2(12, 0),\n"
        @"    int2(0, -12), int2(0, 12), int2(-12, -12), int2(12, -12),\n"
        @"    int2(-12, 12), int2(12, 12) };\n"
        @"kernel void quarter_warp(texture2d<float, access::read> depth [[texture(0)]],\n"
        @"    texture2d<float, access::read> motion [[texture(1)]],\n"
        @"    texture2d<float, access::write> depth_m [[texture(2)]],\n"
        @"    texture2d<float, access::write> motion_m [[texture(3)]],\n"
        @"    constant Args &a [[buffer(0)]], uint2 tid [[thread_position_in_grid]]) {\n"
        @"    int2 size = int2(depth_m.get_width(), depth_m.get_height());\n"
        @"    if (any(int2(tid) >= size)) return;\n"
        @"    int2 p = int2(tid);\n"
        @"    float best_depth = a.reversed ? 0.0f : 1.0f;\n"
        @"    float2 best_motion = 0.0f;\n"
        @"    float best_error = 2.0f;\n"
        @"    int2 best_source = int2(-1);\n"
        @"    for (uint i = 0; i < 9; ++i) {\n"
        @"        int2 seed = p + offsets[i];\n"
        @"        if (any(seed < 0) || any(seed >= size)) continue;\n"
        @"        float2 seed_half = 0.5f * motion.read(uint2(seed)).xy * a.scale;\n"
        @"        float2 source_f = floor(float2(p) - seed_half + 0.5f);\n"
        @"        if (!all(isfinite(source_f)) || any(source_f < 0) || any(source_f >= float2(size))) continue;\n"
        @"        int2 source = int2(source_f);\n"
        @"        if (all(source == best_source)) continue;\n"
        @"        float2 raw_half = 0.5f * motion.read(uint2(source)).xy;\n"
        @"        float2 back = source_f + raw_half * a.scale - float2(p);\n"
        @"        float error = dot(back, back);\n"
        @"        if (!isfinite(error) || error > 1.5625f) continue;\n"
        @"        float d = depth.read(uint2(source)).x;\n"
        @"        if (!isfinite(d) || d < 0 || d > 1) continue;\n"
        @"        float advantage = a.reversed ? d - best_depth : best_depth - d;\n"
        @"        if (best_source.x < 0 || advantage > 0.0005f\n"
        @"            || (abs(advantage) <= 0.0005f && error < best_error)) {\n"
        @"            best_source = source; best_depth = d; best_motion = raw_half; best_error = error;\n"
        @"        }\n"
        @"    }\n"
        @"    depth_m.write(float4(best_depth, 0, 0, 0), tid);\n"
        @"    motion_m.write(float4(best_motion, 0, 0), tid);\n"
        @"}\n";
    NSError *error = nil;
    // Keep isfinite meaningful when a title texture contains an invalid vector.
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"quarter_warp"];
    if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline)
        fprintf(stderr, "macbox_metal: quarter warp pipeline failed: %s\n", error.localizedDescription.UTF8String ?: "?");
    return pipeline;
}

static BOOL mfx_quarter_texture_ok(id<MTLTexture> texture, u64 width, u64 height,
                                   u64 format, MTLTextureUsage usage)
{
    return texture && texture.textureType == MTLTextureType2D && texture.sampleCount == 1
        && texture.width == width && texture.height == height && (u64)texture.pixelFormat == format
        && (texture.usage & usage) == usage;
}

static id<MTLTexture> mfx_quarter_texture_for(struct mfx_quarter_texture *slot,
    u64 width, u64 height, u64 format, MTLTextureUsage usage, NSMutableArray *retain)
{
    return mfx_ensure_private_tex(&slot->texture, &slot->width, &slot->height, &slot->format,
                                  &slot->usage, width, height, (MTLPixelFormat)format, usage, retain);
}

API_AVAILABLE(macos(26.0))
static void mfx_quarter_step(id<MTLCommandBuffer> commands, id<MTLFXFrameInterpolator> effect,
    id<MTLTexture> previous, id<MTLTexture> current, id<MTLTexture> depth, id<MTLTexture> motion,
    id<MTLTexture> output, float scale_x, float scale_y, BOOL reset)
{
    effect.prevColorTexture = previous;
    effect.colorTexture = current;
    effect.depthTexture = depth;
    effect.motionTexture = motion;
    effect.outputTexture = output;
    effect.motionVectorScaleX = scale_x;
    effect.motionVectorScaleY = scale_y;
    effect.shouldResetHistory = reset;
    [effect encodeToCommandBuffer:commands];
    // Leave the last current frame bound until the next step, as in the
    // synthetic continuity test. The command buffer also retains its inputs.
}

API_AVAILABLE(macos(26.0))
static enum mfx_quarter_result mfx_quarter_encode(id<MTLCommandBuffer> commands,
    id<MTLFXFrameInterpolator> primary, id<MTLFence> shared_fence, u64 frame, BOOL reset,
    float real_delta, float scale_x, float scale_y, id<MTLTexture> a, id<MTLTexture> m,
    id<MTLTexture> b, id<MTLTexture> depth_b, id<MTLTexture> motion_b, NSMutableArray *retain,
    id<MTLTexture> __autoreleasing *out_q1, id<MTLTexture> __autoreleasing *out_q3)
{
    *out_q1 = nil;
    *out_q3 = nil;
    if (atomic_exchange(&mfx_quarter_gpu_error, 0)) mfx_quarter_invalidate();
    if (!commands || !primary || !shared_fence || !retain || !a || !m || !b
        || a == m || a == b || m == b || !isfinite(real_delta) || real_delta <= 0.0f
        || !isfinite(scale_x) || !isfinite(scale_y) || primary.uiTextureFormat != MTLPixelFormatInvalid) {
        mfx_quarter_invalidate();
        return MFX_QUARTER_SKIPPED;
    }
    struct mfx_quarter_key key = {
        primary.inputWidth, primary.inputHeight, primary.outputWidth, primary.outputHeight,
        primary.colorTextureFormat, primary.depthTextureFormat, primary.motionTextureFormat,
        primary.outputTextureFormat
    };
    // The primary uses whole low-resolution depth and motion snapshots.
    if (!key.in_w || !key.in_h || !key.out_w || !key.out_h
        || key.color != key.output || key.depth != MTLPixelFormatR32Float
        || (key.motion != MTLPixelFormatRG16Float && key.motion != MTLPixelFormatRG32Float)
        || !mfx_quarter_texture_ok(depth_b, key.in_w, key.in_h, key.depth, MTLTextureUsageShaderRead)
        || !mfx_quarter_texture_ok(motion_b, key.in_w, key.in_h, key.motion, MTLTextureUsageShaderRead)) {
        mfx_quarter_invalidate();
        return MFX_QUARTER_SKIPPED;
    }

    // Wait for no CPU fence on resize. A later eligible pair can retry once
    // the previous texture allocations are no longer in use.
    if (memcmp(&mfx_quarter.key, &key, sizeof(key)) != 0) {
        mfx_quarter_invalidate();
        if (mfx_quarter.last_commands && mfx_quarter.last_commands.status < MTLCommandBufferStatusCompleted)
            return MFX_QUARTER_SKIPPED;
        MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
        d.inputWidth = key.in_w;
        d.inputHeight = key.in_h;
        d.outputWidth = key.out_w;
        d.outputHeight = key.out_h;
        d.colorTextureFormat = (MTLPixelFormat)key.color;
        d.depthTextureFormat = (MTLPixelFormat)key.depth;
        d.motionTextureFormat = (MTLPixelFormat)key.motion;
        d.outputTextureFormat = (MTLPixelFormat)key.output;
        mfx_quarter.effect = [d newFrameInterpolatorWithDevice:device];
        mfx_quarter.key = key;
    }
    id<MTLFXFrameInterpolator> secondary = mfx_quarter.effect;
    const MTLTextureUsage color_usage = secondary.colorTextureUsage;
    if (!secondary
        || !mfx_quarter_texture_ok(a, key.out_w, key.out_h, key.color, color_usage)
        || !mfx_quarter_texture_ok(m, key.out_w, key.out_h, key.color, color_usage)
        || !mfx_quarter_texture_ok(b, key.out_w, key.out_h, key.color, color_usage)
        || (depth_b.usage & secondary.depthTextureUsage) != secondary.depthTextureUsage
        || (motion_b.usage & secondary.motionTextureUsage) != secondary.motionTextureUsage) {
        mfx_quarter_invalidate();
        return MFX_QUARTER_SKIPPED;
    }
    const BOOL seed = reset || primary.shouldResetHistory || !frame || mfx_quarter.history_frame != frame - 1
        || mfx_quarter.history_b != a || mfx_quarter.depth_reversed != primary.depthReversed;
    const MTLTextureUsage out_usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget
        | secondary.outputTextureUsage;
    const MTLTextureUsage warp_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> q1 = mfx_quarter_texture_for(&mfx_quarter.q1,
        key.out_w, key.out_h, key.output, out_usage, retain);
    id<MTLTexture> q3 = nil, depth_m = nil, motion_m = nil;
    id<MTLComputePipelineState> warp = nil;
    if (!seed) {
        q3 = mfx_quarter_texture_for(&mfx_quarter.q3,
            key.out_w, key.out_h, key.output, out_usage, retain);
        depth_m = mfx_quarter_texture_for(&mfx_quarter.depth_m,
            key.in_w, key.in_h, key.depth, warp_usage | secondary.depthTextureUsage, retain);
        motion_m = mfx_quarter_texture_for(&mfx_quarter.motion_m,
            key.in_w, key.in_h, key.motion, warp_usage | secondary.motionTextureUsage, retain);
        warp = mfx_quarter_warp_pipeline();
    }
    if (!q1 || (!seed && (!q3 || !depth_m || !motion_m || !warp))) {
        mfx_quarter_invalidate();
        return MFX_QUARTER_SKIPPED;
    }

    os_unfair_lock_lock(&residency_lock);
    if (residency_added) {
        [residency commit];
        residency_added = 0;
        residency_removed = 0;
    }
    os_unfair_lock_unlock(&residency_lock);

    secondary.uiTexture = nil;
    secondary.uiTextureComposited = NO;
    secondary.fence = shared_fence; // MetalFX waits for and updates this on every encode.
    secondary.deltaTime = 0.5f * real_delta;
    secondary.depthReversed = primary.depthReversed;
    secondary.nearPlane = primary.nearPlane;
    secondary.farPlane = primary.farPlane;
    secondary.fieldOfView = primary.fieldOfView;
    secondary.aspectRatio = primary.aspectRatio;
    // The primary's color is already de-jittered. The midpoint has no jitter.
    secondary.jitterOffsetX = 0;
    secondary.jitterOffsetY = 0;

    if (seed) {
        mfx_quarter_step(commands, secondary, b, b, depth_b, motion_b, q1, 0, 0, YES);
    } else {
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!encoder) {
            mfx_quarter_invalidate();
            return MFX_QUARTER_SKIPPED;
        }
        const struct mfx_quarter_warp_args args = { scale_x, scale_y, primary.depthReversed ? 1u : 0u, 0 };
        [encoder waitForFence:shared_fence];
        [encoder setComputePipelineState:warp];
        [encoder setTexture:depth_b atIndex:0];
        [encoder setTexture:motion_b atIndex:1];
        [encoder setTexture:depth_m atIndex:2];
        [encoder setTexture:motion_m atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((key.in_w + 7) / 8, (key.in_h + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [encoder updateFence:shared_fence];
        [encoder endEncoding];

        // Warp already wrote half the original raw vector in midpoint space.
        mfx_quarter_step(commands, secondary, a, m, depth_m, motion_m, q1, scale_x, scale_y, NO);
        // The second half starts in B space, so no warp is needed.
        mfx_quarter_step(commands, secondary, m, b, depth_b, motion_b, q3,
                         0.5f * scale_x, 0.5f * scale_y, NO);
        *out_q1 = q1;
        *out_q3 = q3;
        [retain addObjectsFromArray:@[q3, depth_m, motion_m, warp]];
    }
    [retain addObjectsFromArray:@[secondary, a, m, b, depth_b, motion_b, q1]];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError) atomic_store(&mfx_quarter_gpu_error, 1);
    }];
    mfx_quarter.history_b = b;
    mfx_quarter.history_frame = frame;
    mfx_quarter.depth_reversed = primary.depthReversed;
    mfx_quarter.last_commands = commands;
    if (fg_diag_enabled && seed) fg_diag.secondary_seed++;
    return seed ? MFX_QUARTER_SEEDED : MFX_QUARTER_READY;
}
#endif

static void present_fit_rect(
    id<MTLTexture> src, id<MTLTexture> target,
    MTLViewport *vp, MTLScissorRect *sc, int *letterboxed)
{
    *vp = (MTLViewport){ 0.0, 0.0, (double)target.width, (double)target.height, 0.0, 1.0 };
    *sc = (MTLScissorRect){ 0, 0, target.width, target.height };
    *letterboxed = 0;
    if (src && !present_stretch_enabled()
        && src.width > 0 && src.height > 0 && target.width > 0 && target.height > 0) {
        double sw = (double)src.width, sh = (double)src.height;
        double tw = (double)target.width, th = (double)target.height;
        double scale = fmin(tw / sw, th / sh);
        double vw = floor(sw * scale + 0.5);
        double vh = floor(sh * scale + 0.5);
        if (vw < 1.0) vw = 1.0;
        if (vh < 1.0) vh = 1.0;
        if (vw > tw) vw = tw;
        if (vh > th) vh = th;
        if (fabs(vw - tw) > 1.5 || fabs(vh - th) > 1.5) {
            vp->originX = floor((tw - vw) * 0.5);
            vp->originY = floor((th - vh) * 0.5);
            vp->width = vw;
            vp->height = vh;
            sc->x = (NSUInteger)vp->originX;
            sc->y = (NSUInteger)vp->originY;
            sc->width = (NSUInteger)vp->width;
            sc->height = (NSUInteger)vp->height;
            *letterboxed = 1;
        }
    }
}

// One texel at each point of a 3 x 3 interior grid, in an aligned row.
enum { PROBE_POINTS = 9, PROBE_STRIDE = 256, PROBE_MAX_PLANES = 3 };

struct probe_input {
    // The caller holds this through encoding; the command buffer or handler
    // holds it through execution.
    __unsafe_unretained id<MTLTexture> texture;
    const char *kind;
    MTLScissorRect area;
    int packed_rgb9e5;
};

struct probe_plane {
    const char *kind;
    NSUInteger width, height;
    MTLPixelFormat format;
    int packed_rgb9e5;
};

static int probe_bgra(MTLPixelFormat format)
{
    return format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB;
}

static void probe_pixel(struct probe_plane plane, const uint8_t *pixel, float rgba[4])
{
    if (plane.packed_rgb9e5 || plane.format == MTLPixelFormatRGB9E5Float) {
        uint32_t packed;
        memcpy(&packed, pixel, sizeof(packed));
        // Matches the shader's pack_rgb9e5: R in the low bits, exponent biased by 24.
        float scale = ldexpf(1.0f, (int)(packed >> 27) - 24);
        for (unsigned c = 0; c < 3; ++c)
            rgba[c] = (float)((packed >> (9 * c)) & 511u) * scale;
        rgba[3] = 1.0f;
    } else if (plane.format == MTLPixelFormatRGBA16Float) {
        _Float16 half[4];
        memcpy(half, pixel, sizeof(half));
        for (unsigned c = 0; c < 4; ++c) rgba[c] = (float)half[c];
    } else {
        int bgra = probe_bgra(plane.format);
        rgba[0] = pixel[bgra ? 2 : 0] / 255.0f;
        rgba[1] = pixel[1] / 255.0f;
        rgba[2] = pixel[bgra ? 0 : 2] / 255.0f;
        rgba[3] = pixel[3] / 255.0f;
    }
}

static void probe_report(const char *stage, const char *key, u64 sequence,
                         struct probe_plane plane, const uint8_t *samples)
{
    unsigned low[] = {15, 15, 15}, high[] = {0, 0, 0};
    unsigned nonzero = 0, non_dark = 0, alpha_nonzero = 0, opaque = 0, invalid = 0;
    for (unsigned i = 0; i < PROBE_POINTS; ++i) {
        float rgba[4];
        probe_pixel(plane, samples + i * PROBE_STRIDE, rgba);
        int any_nonzero = 0, any_non_dark = 0, bad = !isfinite(rgba[3]);
        alpha_nonzero += isfinite(rgba[3]) && rgba[3] != 0.0f;
        opaque += isfinite(rgba[3]) && rgba[3] >= 240.0f / 255.0f;
        for (unsigned c = 0; c < 3; ++c) {
            if (!isfinite(rgba[c])) {
                bad = 1;
                rgba[c] = 0.0f;
            }
            any_nonzero |= rgba[c] != 0.0f;
            any_non_dark |= rgba[c] >= 1.0f / 16.0f;
            unsigned value = (unsigned)fminf(15.0f, fmaxf(0.0f, rgba[c] * 16.0f));
            if (value < low[c]) low[c] = value;
            if (value > high[c]) high[c] = value;
        }
        nonzero += any_nonzero;
        non_dark += any_non_dark;
        invalid += bad;
    }
    fprintf(stderr,
            "macbox_metal: %s probe %s=%llu plane=%s format=%lu size=%lux%lu samples=%u "
            "rgb_min_4bit=%u,%u,%u rgb_max_4bit=%u,%u,%u nonzero=%u non_dark=%u alpha_nonzero=%u opaque=%u invalid=%u%s\n",
            stage, key, (unsigned long long)sequence, plane.kind, (unsigned long)plane.format,
            (unsigned long)plane.width, (unsigned long)plane.height, PROBE_POINTS,
            low[0], low[1], low[2], high[0], high[1], high[2], nonzero, non_dark, alpha_nonzero, opaque, invalid,
            plane.packed_rgb9e5 ? " encoding=rgb9e5" : "");
}

static int probe_due(u64 *next_ns)
{
    u64 now = now_ns();
    if (now < *next_ns) return 0;
    *next_ns = now + 5000000000ull;
    return 1;
}

// Under submit_lock, after the producer has updated fence. Chain the copy
// on that fence so a later submission cannot overwrite a sampled texture
// before the blit completes. The CPU reads only successfully completed work.
static int probe_textures(id<MTLCommandBuffer> commands, const char *stage, const char *key, u64 sequence,
                          const struct probe_input *inputs, unsigned count, id<MTLFence> render_fence)
{
    struct { struct probe_plane planes[PROBE_MAX_PLANES]; } readback = {0};
    id<MTLBuffer> buffer = nil;
    id<MTLBlitCommandEncoder> blit = nil;
    NSMutableArray<id<MTLTexture>> *retained = commands.retainedReferences ? nil : [NSMutableArray new];
    for (unsigned i = 0; i < count; ++i) {
        id<MTLTexture> texture = inputs[i].texture;
        const char *kind = inputs[i].kind;
        MTLPixelFormat format = texture.pixelFormat;
        MTLScissorRect area = inputs[i].area;
        int packed_rgb9e5 = inputs[i].packed_rgb9e5;
        if (!texture || texture.framebufferOnly || texture.textureType != MTLTextureType2D
            || texture.sampleCount != 1 || texture.storageMode == MTLStorageModeMemoryless
            || !area.width || !area.height
            || !(probe_bgra(format) || format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatRGBA8Unorm_sRGB
                 || format == MTLPixelFormatRGBA16Float || format == MTLPixelFormatRGB9E5Float
                 || (packed_rgb9e5 && format == MTLPixelFormatR32Uint))) {
            fprintf(stderr, "macbox_metal: %s probe %s=%llu plane=%s format=%lu size=%lux%lu status=%s\n",
                    stage, key, (unsigned long long)sequence, kind, (unsigned long)format,
                    (unsigned long)texture.width, (unsigned long)texture.height, texture ? "unsupported" : "absent");
            continue;
        }
        if (!blit) {
            buffer = [device newBufferWithLength:count * PROBE_POINTS * PROBE_STRIDE
                                         options:MTLResourceStorageModeShared];
            if (buffer) blit = [commands blitCommandEncoder];
            if (!blit) {
                fprintf(stderr, "macbox_metal: %s probe %s=%llu status=readback_unavailable\n",
                        stage, key, (unsigned long long)sequence);
                return 0;
            }
            [blit waitForFence:fence];
            if (render_fence) [blit waitForFence:render_fence];
        }
        [retained addObject:texture];
        readback.planes[i] = (struct probe_plane){kind, texture.width, texture.height, format, packed_rgb9e5};
        for (unsigned point = 0; point < PROBE_POINTS; ++point) {
            NSUInteger x = area.x + (area.width - 1) * (point % 3 + 1) / 4;
            NSUInteger y = area.y + (area.height - 1) * (point / 3 + 1) / 4;
            [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0
                     sourceOrigin:MTLOriginMake(x, y, 0) sourceSize:MTLSizeMake(1, 1, 1)
                         toBuffer:buffer destinationOffset:(i * PROBE_POINTS + point) * PROBE_STRIDE
           destinationBytesPerRow:PROBE_STRIDE destinationBytesPerImage:0];
        }
    }
    if (!blit) return 0;
    [blit updateFence:fence];
    [blit endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)retained;
        if (done.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "macbox_metal: %s probe %s=%llu status=command_error\n", stage, key, (unsigned long long)sequence);
            return;
        }
        const uint8_t *bytes = buffer.contents;
        for (unsigned i = 0; i < count; ++i) {
            if (readback.planes[i].kind)
                probe_report(stage, key, sequence, readback.planes[i], bytes + i * PROBE_POINTS * PROBE_STRIDE);
        }
    }];
    return 1;
}

static void present_probe(id<MTLCommandBuffer> commands, u64 frame, id<MTLTexture> source,
                          id<MTLTexture> overlay, id<MTLTexture> target, MTLScissorRect drawable_area)
{
    static u64 next_ns;
    if (!probe_due(&next_ns)) return;
    struct probe_input inputs[] = {
        {source, "source", {0, 0, source.width, source.height}, 0},
        {overlay, "overlay", {0, 0, overlay.width, overlay.height}, 0},
        {target, "drawable", drawable_area, 0},
    };
    probe_textures(commands, "present", "frame", frame, inputs, present_probe_mode == 2 ? 3 : 2, nil);
}

enum upscale_probe_stage { PROBE_TEMPORAL, PROBE_SPATIAL, PROBE_BILINEAR, PROBE_UPSCALE_STAGES };

static int upscale_probe_due(enum upscale_probe_stage stage)
{
    static u64 next_ns[PROBE_UPSCALE_STAGES];
    return __builtin_expect(present_probe_mode != 0, 0) && probe_due(&next_ns[stage]);
}

static void upscale_probe(id<MTLCommandBuffer> commands, const char *stage, u64 serial,
                          id<MTLTexture> input, NSUInteger in_w, NSUInteger in_h,
                          id<MTLTexture> output, NSUInteger out_w, NSUInteger out_h, int packed_rgb9e5)
{
    struct probe_input inputs[] = {
        {input, "input", {0, 0, MIN(in_w, input.width), MIN(in_h, input.height)}, 0},
        {output, "output", {0, 0, MIN(out_w, output.width), MIN(out_h, output.height)}, packed_rgb9e5},
    };
    probe_textures(commands, stage, "serial", serial, inputs, 2, nil);
}

// Classify actual render pipeline spans only while a producer pass is armed.
// The associated words live with the pipeline, independent of archive hits.
#define PRODUCER_PSO_FRAGMENT (1ull << 31)
#define PRODUCER_PSO_TARGET (1ull << 32)
#define PRODUCER_PSO_KNOWN (1ull << 33)
#define PRODUCER_PSO_BLEND_MASK (PRODUCER_PSO_FRAGMENT - 1)
enum { PRODUCER_PSO_GROUPS = 8 };
struct producer_pso_state {
    u64 blend_and_flags;
    uint8_t export_mask, source1_mask;
    bool dual_source;
};
struct producer_pso_group { struct producer_pso_state state; u64 draws; };
struct producer_pso_counts {
    u64 previous_draws, omitted_draws;
    unsigned used;
    struct producer_pso_group groups[PRODUCER_PSO_GROUPS];
};

static u64 producer_pso_flags(u64 blend, int target, int fragment)
{
    return PRODUCER_PSO_KNOWN | (fragment ? PRODUCER_PSO_FRAGMENT : 0)
        | (target ? PRODUCER_PSO_TARGET | (blend & PRODUCER_PSO_BLEND_MASK) : 0);
}

static void producer_count_pso(struct producer_pso_counts *counts, struct producer_pso_state state, u64 draws)
{
    for (unsigned i = 0; i < counts->used; ++i) {
        struct producer_pso_group *group = &counts->groups[i];
        if (group->state.blend_and_flags == state.blend_and_flags && group->state.export_mask == state.export_mask
            && group->state.dual_source == state.dual_source && group->state.source1_mask == state.source1_mask) {
            group->draws += draws;
            return;
        }
    }
    if (counts->used < PRODUCER_PSO_GROUPS) {
        counts->groups[counts->used++] = (struct producer_pso_group){state, draws};
    } else {
        counts->omitted_draws += draws;
    }
}

// Only accessed while submit_lock is held and a matching pass is open.
static struct producer_pso_counts producer_pso_counts;
static char producer_pso_key;

// Producer traces cover at most two seconds between upscales, once every five
// seconds, with bounded metadata and sampling. submit_lock protects this state.
enum { PRODUCER_MAX_EVENTS = 16, PRODUCER_MAX_SAMPLES = 6 };
static struct {
    u64 window, expires_ns;
    NSUInteger width, height;
    unsigned events, samples, omitted;
} producer_trace;
static __weak id<MTLTexture> producer_trace_target;
static u64 producer_next_ns, producer_next_window, producer_next_event;

struct producer_draw_counts { u64 direct, mesh, indirect; };

enum { PRODUCER_INDIRECT_JOBS = 32, PRODUCER_INDIRECT_RECORDS_PER_JOB = 4 };
struct producer_indirect_job {
    NSUInteger offset, stats_offset;
    unsigned records, kind;
};

struct producer_pass {
    u64 window, event, serial, word;
    struct producer_draw_counts initial_draws;
    u64 indirect_by_kind[6];
    unsigned indirect_jobs;
    struct producer_indirect_job jobs[PRODUCER_INDIRECT_JOBS];
    unsigned slot;
    MTLLoadAction load;
    MTLStoreAction store;
    int clear_rgb_zero, clear_alpha_zero, sample;
};

static int producer_take_budget(unsigned *used, unsigned limit)
{
    if (*used >= limit) return 0;
    ++*used;
    return 1;
}

// Attachment and resolve operands can name texture views. Compare the root
// texture and its subresource, not a view's transient object address.
static id<MTLTexture> producer_base_texture(id<MTLTexture> texture, NSUInteger *level, NSUInteger *slice)
{
    for (id<MTLTexture> parent = texture.parentTexture; parent; parent = texture.parentTexture) {
        *level += texture.parentRelativeLevel;
        *slice += texture.parentRelativeSlice;
        texture = parent;
    }
    return texture;
}

static int producer_matches(id<MTLTexture> texture, NSUInteger level, NSUInteger slice)
{
    if (!producer_trace.window || !texture || level != 0 || slice != 0) return 0;
    id<MTLTexture> target = producer_trace_target;
    if (!target || producer_base_texture(texture, &level, &slice) != target || level != 0 || slice != 0) return 0;
    return now_ns() <= producer_trace.expires_ns;
}

static u64 producer_event(void)
{
    if (!producer_take_budget(&producer_trace.events, PRODUCER_MAX_EVENTS)) {
        producer_trace.omitted++;
        return 0;
    }
    return ++producer_next_event;
}

static void producer_note(const char *operation, id<MTLTexture> texture, NSUInteger level, NSUInteger slice,
                          u64 serial, u64 word)
{
    if (!producer_matches(texture, level, slice)) return;
    u64 event = producer_event();
    if (!event) return;
    fprintf(stderr, "macbox_metal: upscale producer window=%llu event=%llu serial=%llu word=%llu op=%s writes_base=1\n",
            (unsigned long long)producer_trace.window, (unsigned long long)event,
            (unsigned long long)serial, (unsigned long long)word, operation);
}

static struct producer_pass producer_prepare_pass(MTLRenderPassColorAttachmentDescriptor *attachment,
                                                  unsigned slot, u64 serial, u64 word, struct producer_draw_counts draws)
{
    u64 event = producer_event();
    if (!event) return (struct producer_pass){0};
    MTLClearColor clear = attachment.clearColor;
    if (upscale_producer_mode == PRODUCER_METADATA)
        producer_pso_counts = (struct producer_pso_counts){ .previous_draws = draws.direct + draws.mesh + draws.indirect };
    return (struct producer_pass){
        .window = producer_trace.window, .event = event, .serial = serial, .word = word, .initial_draws = draws,
        .slot = slot, .load = attachment.loadAction, .store = attachment.storeAction,
        .clear_rgb_zero = clear.red == 0.0 && clear.green == 0.0 && clear.blue == 0.0,
        .clear_alpha_zero = clear.alpha == 0.0,
        .sample = upscale_producer_mode == PRODUCER_PIXELS && attachment.storeAction == MTLStoreActionStore
            && producer_take_budget(&producer_trace.samples, PRODUCER_MAX_SAMPLES),
    };
}

static int producer_sample(id<MTLCommandBuffer> commands, u64 event, const char *kind, id<MTLFence> render_fence)
{
    id<MTLTexture> texture = producer_trace_target;
    struct probe_input input = {texture, kind, {0, 0, producer_trace.width, producer_trace.height},
                                texture.pixelFormat == MTLPixelFormatR32Uint};
    return probe_textures(commands, "upscale producer", "event", event, &input, 1, render_fence);
}

static void producer_count_pipeline_span(unsigned slot, u64 pipeline, u64 draws)
{
    struct producer_pso_counts *counts = &producer_pso_counts;
    u64 span = draws - counts->previous_draws;
    counts->previous_draws = draws;
    if (!span) return;
    NSData *metadata = pipeline ? objc_getAssociatedObject(OBJ(pipeline), &producer_pso_key) : nil;
    struct producer_pso_state state = { .export_mask = UINT8_MAX, .source1_mask = UINT8_MAX };
    if (metadata.length == 8 * sizeof(state))
        memcpy(&state, (const uint8_t *)metadata.bytes + slot * sizeof(state), sizeof(state));
    producer_count_pso(counts, state, span);
}

static void producer_report_pipelines(struct producer_pass pass)
{
    const struct producer_pso_counts *counts = &producer_pso_counts;
    for (unsigned i = 0; i < counts->used; ++i) {
        struct producer_pso_group group = counts->groups[i];
        u64 flags = group.state.blend_and_flags;
        uint32_t blend = (uint32_t)(flags & PRODUCER_PSO_BLEND_MASK);
        bool exports_known = group.state.export_mask != UINT8_MAX;
        bool source1_known = group.state.source1_mask != UINT8_MAX;
        // Export masks use DXIL's R=1, G=2, B=4, A=8. The PSO write mask is Metal's.
        fprintf(stderr, "macbox_metal: upscale producer pipeline event=%llu slot=%u draws=%llu known=%d "
                        "fragment=%d target=%d write_mask=0x%x blend=%u rgb=%u,%u,%u alpha=%u,%u,%u "
                        "export_known=%d export_mask=0x%x dual_source=%d source1_known=%d source1_mask=0x%x\n",
                (unsigned long long)pass.event, pass.slot, (unsigned long long)group.draws,
                (flags & PRODUCER_PSO_KNOWN) != 0, (flags & PRODUCER_PSO_FRAGMENT) != 0,
                (flags & PRODUCER_PSO_TARGET) != 0, blend >> 27 & 15, blend & 1,
                blend >> 1 & 31, blend >> 6 & 31, blend >> 11 & 7,
                blend >> 14 & 31, blend >> 19 & 31, blend >> 24 & 7,
                exports_known, exports_known ? (unsigned)group.state.export_mask : 0u, group.state.dual_source,
                source1_known, source1_known ? (unsigned)group.state.source1_mask : 0u);
    }
    if (counts->omitted_draws)
        fprintf(stderr, "macbox_metal: upscale producer pipeline event=%llu slot=%u omitted_draws=%llu\n",
                (unsigned long long)pass.event, pass.slot, (unsigned long long)counts->omitted_draws);
}

static int producer_sample_indirect(id<MTLCommandBuffer> commands, const struct producer_pass *pass, id<MTLBuffer> scratch)
{
    if (!pass->indirect_jobs || !scratch) return 0;
    // Use private readback storage. The clamp scratch can be reused as soon
    // as the GPU signals completion, before the CPU completion handler runs.
    const NSUInteger record_bytes = 32 * PRODUCER_INDIRECT_RECORDS_PER_JOB;
    const NSUInteger job_bytes = record_bytes + 16;
    id<MTLBuffer> readback = [device newBufferWithLength:pass->indirect_jobs * job_bytes options:MTLResourceStorageModeShared];
    if (!readback) return 0;
    id<MTLBlitCommandEncoder> copy = [commands blitCommandEncoder];
    if (!copy) return 0;
    [copy waitForFence:fence];
    [copy waitForFence:rfence];
    for (unsigned i = 0; i < pass->indirect_jobs; ++i) {
        struct producer_indirect_job job = pass->jobs[i];
        NSUInteger bytes = job.records * (job.kind >= 4 ? 32 : 20);
        [copy copyFromBuffer:scratch sourceOffset:job.offset toBuffer:readback destinationOffset:i * job_bytes size:bytes];
        if (job.stats_offset)
            [copy copyFromBuffer:scratch sourceOffset:job.stats_offset toBuffer:readback destinationOffset:i * job_bytes + record_bytes size:16];
    }
    [copy updateFence:fence];
    [copy endEncoding];
    struct producer_pass sampled = *pass;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        const uint8_t *bytes = readback.contents;
        unsigned examined[6] = {0}, runnable[6] = {0};
        u64 submitted[6] = {0}, active[6] = {0}, nonempty[6] = {0}, budget_zeroed[6] = {0};
        for (unsigned i = 0; i < sampled.indirect_jobs; ++i) {
            struct producer_indirect_job job = sampled.jobs[i];
            unsigned geometry = job.kind >= 4;
            const uint32_t *row = (const uint32_t *)(bytes + i * job_bytes);
            if (job.stats_offset) {
                const uint32_t *stats = (const uint32_t *)(bytes + i * job_bytes + record_bytes);
                submitted[job.kind] += stats[0];
                active[job.kind] += stats[1];
                nonempty[job.kind] += stats[2];
                budget_zeroed[job.kind] += stats[3];
            }
            for (unsigned record = 0; record < job.records; record++, row += geometry ? 8 : 5) {
                ++examined[job.kind];
                if (geometry ? (row[5] && row[6] && row[7]) : (row[0] && row[1] && (job.kind != 3 || row[2])))
                    ++runnable[job.kind];
            }
        }
        for (unsigned kind = 0; kind < 6; ++kind) {
            if (examined[kind]) fprintf(stderr,
                "macbox_metal: upscale producer indirect event=%llu kind=%u sampled_records=%u runnable_records=%u\n",
                (unsigned long long)sampled.event, kind, examined[kind], runnable[kind]);
            if (submitted[kind]) fprintf(stderr,
                "macbox_metal: upscale producer clamp event=%llu kind=%u records=%llu active=%llu nonempty=%llu budget_zeroed=%llu\n",
                (unsigned long long)sampled.event, kind, (unsigned long long)submitted[kind],
                (unsigned long long)active[kind], (unsigned long long)nonempty[kind], (unsigned long long)budget_zeroed[kind]);
        }
    }];
    return 1;
}

static int producer_end_pass(id<MTLCommandBuffer> commands, struct producer_pass pass, struct producer_draw_counts draws,
                             id<MTLBuffer> visibility, id<MTLBuffer> scratch)
{
    const char *load = pass.load == MTLLoadActionClear ? "clear" : pass.load == MTLLoadActionLoad ? "load" : "dontcare";
    const char *store = pass.store == MTLStoreActionStore ? "store" : "dontcare";
    u64 direct = draws.direct - pass.initial_draws.direct;
    u64 mesh = draws.mesh - pass.initial_draws.mesh;
    u64 indirect = draws.indirect - pass.initial_draws.indirect;
    fprintf(stderr, "macbox_metal: upscale producer window=%llu event=%llu serial=%llu word=%llu op=render slot=%u "
                    "load=%s store=%s clear_rgb_zero=%d clear_alpha_zero=%d draws=%llu sampled=%d "
                    "direct_draws=%llu mesh_draws=%llu indirect_records=%llu "
                    "indirect_vertex=%llu indirect_indexed=%llu indirect_mesh=%llu "
                    "indirect_geometry=%llu indirect_geometry_indexed=%llu\n",
            (unsigned long long)pass.window, (unsigned long long)pass.event, (unsigned long long)pass.serial,
            (unsigned long long)pass.word, pass.slot, load, store, pass.load == MTLLoadActionClear && pass.clear_rgb_zero,
            pass.load == MTLLoadActionClear && pass.clear_alpha_zero, (unsigned long long)(direct + mesh + indirect), pass.sample,
            (unsigned long long)direct, (unsigned long long)mesh, (unsigned long long)indirect,
            (unsigned long long)pass.indirect_by_kind[0], (unsigned long long)pass.indirect_by_kind[1],
            (unsigned long long)pass.indirect_by_kind[3], (unsigned long long)pass.indirect_by_kind[4],
            (unsigned long long)pass.indirect_by_kind[5]);
    if (upscale_producer_mode == PRODUCER_METADATA) producer_report_pipelines(pass);
    if (visibility) {
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status != MTLCommandBufferStatusCompleted) return;
            u64 result;
            memcpy(&result, visibility.contents, sizeof(result));
            fprintf(stderr, "macbox_metal: upscale producer event=%llu visible_samples=%d\n",
                    (unsigned long long)pass.event, result != 0);
        }];
    }
    int sampled = producer_sample_indirect(commands, &pass, scratch);
    if (pass.sample) sampled |= producer_sample(commands, pass.event, "post_render", rfence);
    return sampled;
}

static int producer_close(id<MTLCommandBuffer> commands, u64 serial, u64 word)
{
    u64 event = ++producer_next_event;
    fprintf(stderr, "macbox_metal: upscale producer window=%llu event=%llu serial=%llu word=%llu op=pre_upscale "
                    "events=%u samples=%u omitted=%u\n",
            (unsigned long long)producer_trace.window, (unsigned long long)event, (unsigned long long)serial,
            (unsigned long long)word, producer_trace.events, producer_trace.samples, producer_trace.omitted);
    int encoded = upscale_producer_mode == PRODUCER_PIXELS
        && producer_sample(commands, event, "pre_upscale", rfence_armed ? rfence : nil);
    producer_trace.window = 0;
    producer_trace_target = nil;
    return encoded;
}

static void producer_arm(id<MTLTexture> texture, NSUInteger width, NSUInteger height, u64 serial)
{
    u64 now = now_ns();
    if (producer_trace.window && now > producer_trace.expires_ns) {
        fprintf(stderr, "macbox_metal: upscale producer window=%llu status=expired events=%u omitted=%u\n",
                (unsigned long long)producer_trace.window, producer_trace.events, producer_trace.omitted);
        producer_trace.window = 0;
        producer_trace_target = nil;
    }
    if (producer_trace.window || texture.textureType != MTLTextureType2D || !width || !height) return;
    NSUInteger level = 0, slice = 0;
    id<MTLTexture> root = producer_base_texture(texture, &level, &slice);
    if (level != 0 || slice != 0 || root.textureType != MTLTextureType2D || !probe_due(&producer_next_ns)) return;
    producer_trace_target = root;
    producer_trace.window = ++producer_next_window;
    producer_trace.expires_ns = now + 2000000000ull;
    producer_trace.width = MIN(width, root.width);
    producer_trace.height = MIN(height, root.height);
    producer_trace.events = producer_trace.samples = producer_trace.omitted = 0;
    fprintf(stderr, "macbox_metal: upscale producer window=%llu serial=%llu op=arm texture=%p base=%p format=%lu size=%lux%lu\n",
            (unsigned long long)producer_trace.window, (unsigned long long)serial, (__bridge void *)texture, (__bridge void *)root,
            (unsigned long)root.pixelFormat, (unsigned long)producer_trace.width, (unsigned long)producer_trace.height);
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns; };
// Present-stage MetalFX spatial upscaling (`MACBOX_PRESENT_UPSCALE=metalfx`).
// The title's scene plane is usually smaller than the Retina drawable (a
// 1920x1080 plane on a ~3456x1944 viewport), and the present pass stretched
// it with a bilinear sample. With this switch the plane goes through
// `MTLFXSpatialScaler` to the viewport's size first, and the present pass
// draws it 1:1. The UI overlay plane is composited afterwards as before.
// Slot 0 is the real frame, slot 1 the interpolated one.
static int present_upscale_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MACBOX_PRESENT_UPSCALE");
        on = (v && (!strcasecmp(v, "metalfx") || !strcmp(v, "1"))) ? 1 : 0;
        if (on && ![MTLFXSpatialScalerDescriptor supportsDevice:device]) on = 0;
        if (on) fprintf(stderr, "macbox_metal: present-stage MetalFX spatial upscaling enabled\n");
    }
    return on;
}

static id<MTLTexture> present_upscale(id<MTLCommandBuffer> cb, id<MTLTexture> src, double vw, double vh, int slot)
{
    static id<MTLFXSpatialScaler> scalers[2];
    static NSUInteger sk[2][5];
    static id<MTLTexture> outs[2];
    if (!src || !present_upscale_enabled() || slot < 0 || slot > 1) return src;
    NSUInteger ow = (NSUInteger)(vw + 0.5), oh = (NSUInteger)(vh + 0.5);
    // Only upscale (MetalFX spatial needs output >= input) and only when it matters.
    if (ow < src.width + src.width / 16 || oh < src.height + src.height / 16) return src;
    if (ow > 16384 || oh > 16384) return src;
    NSUInteger key[5] = {src.width, src.height, ow, oh, (NSUInteger)src.pixelFormat};
    if (!scalers[slot] || memcmp(key, sk[slot], sizeof(key)) != 0) {
        MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
        d.inputWidth = src.width;
        d.inputHeight = src.height;
        d.outputWidth = ow;
        d.outputHeight = oh;
        d.colorTextureFormat = src.pixelFormat;
        d.outputTextureFormat = src.pixelFormat;
        d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        id<MTLFXSpatialScaler> sc = [d newSpatialScalerWithDevice:device];
        if (!sc) {
            static int said;
            if (!said++) fprintf(stderr, "macbox_metal: present upscale: no spatial scaler for %lux%lu fmt=%lu -> %lux%lu\n",
                                 (unsigned long)src.width, (unsigned long)src.height, (unsigned long)src.pixelFormat,
                                 (unsigned long)ow, (unsigned long)oh);
            return src;
        }
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat
                                                                                       width:ow height:oh mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = sc.outputTextureUsage | MTLTextureUsageShaderRead;
        id<MTLTexture> out = [device newTextureWithDescriptor:td];
        if (!out) return src;
        scalers[slot] = sc;
        outs[slot] = out;
        memcpy(sk[slot], key, sizeof(key));
        fprintf(stderr, "macbox_metal: present upscale slot=%d %lux%lu -> %lux%lu fmt=%lu\n", slot,
                (unsigned long)src.width, (unsigned long)src.height, (unsigned long)ow, (unsigned long)oh,
                (unsigned long)src.pixelFormat);
    }
    if ((src.usage & scalers[slot].colorTextureUsage) != scalers[slot].colorTextureUsage) {
        static int said;
        if (!said++) fprintf(stderr, "macbox_metal: present upscale: source usage %lu lacks %lu\n",
                             (unsigned long)src.usage, (unsigned long)scalers[slot].colorTextureUsage);
        return src;
    }
    // Order after everything submitted before (title work is untracked).
    id<MTLBlitCommandEncoder> gate = [cb blitCommandEncoder];
    [gate waitForFence:fence];
    if (rfence_armed) [gate waitForFence:rfence];
    [gate updateFence:fence];
    [gate endEncoding];
    id<MTLFXSpatialScaler> sc = scalers[slot];
    sc.colorTexture = src;
    sc.outputTexture = outs[slot];
    sc.inputContentWidth = src.width;
    sc.inputContentHeight = src.height;
    sc.fence = fence;
    [sc encodeToCommandBuffer:cb];
    return outs[slot];
}

// Opt-in picture snapshots for checking image quality without screen
// recording permission. `MACBOX_METAL_SNAPSHOT_DIR=/dir` samples the real
// and generated drawables every `MACBOX_METAL_SNAPSHOT_SECS` seconds.
static const char *snapshot_dir(void)
{
    static const char *dir;
    static int checked;
    if (!checked) {
        const char *v = getenv("MACBOX_METAL_SNAPSHOT_DIR");
        dir = (v && v[0]) ? v : NULL;
        checked = 1;
    }
    return dir;
}

static int snapshot_due(void)
{
    if (!snapshot_dir()) return 0;
    static u64 next_ns, period_ns;
    if (!period_ns) {
        const char *v = getenv("MACBOX_METAL_SNAPSHOT_SECS");
        double secs = (v && v[0]) ? atof(v) : 20.0;
        if (!isfinite(secs) || secs > 3600.0) secs = 20.0;
        period_ns = (u64)(fmax(secs, 0.5) * 1e9);
    }
    u64 now = now_ns();
    if (now < next_ns) return 0;
    next_ns = now + period_ns;
    return 1;
}

// Bound capture memory and leave PNG compression off Metal's completion thread.
static struct snapshot_slot {
    _Atomic int busy;
    __strong id<MTLBuffer> buffer;
} snapshot_slots[11];
static dispatch_queue_t snapshot_writer;

static void snapshot_texture(id<MTLCommandBuffer> commands, id<MTLTexture> target, u64 frame,
                             const char *suffix, id<MTLFence> producer)
{
    const char *dir = snapshot_dir();
    if (!dir || !target || target.framebufferOnly) return;
    CGBitmapInfo bitmap;
    if (target.pixelFormat == MTLPixelFormatBGRA8Unorm)
        bitmap = kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little;
    else if (target.pixelFormat == MTLPixelFormatRGBA8Unorm)
        bitmap = kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big;
    else return;
    char path[1024];
    int length = snprintf(path, sizeof(path), "%s/frame-%06llu%s.png", dir, (unsigned long long)frame, suffix);
    if (length < 0 || (size_t)length >= sizeof(path)) return;
    NSString *file = [NSString stringWithUTF8String:path];
    if (!file) return;
    NSUInteger w = target.width, h = target.height, row = w * 4;
    struct snapshot_slot *slot = NULL;
    // Calls reserve under submit_lock. A slot stays busy until the writer
    // has finished using the CPU view of its Metal readback buffer.
    for (unsigned i = 0; i < sizeof(snapshot_slots) / sizeof(snapshot_slots[0]); i++) {
        if (!atomic_load_explicit(&snapshot_slots[i].busy, memory_order_acquire)) {
            slot = &snapshot_slots[i];
            break;
        }
    }
    if (!slot) return;
    NSUInteger bytes = row * h;
    if (slot->buffer.length < bytes)
        slot->buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buffer = slot->buffer;
    if (!buffer) return;
    if (!snapshot_writer) {
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
        snapshot_writer = dispatch_queue_create("macbox.metal.snapshot", attr);
    }
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    if (!blit) return;
    atomic_store_explicit(&slot->busy, 1, memory_order_relaxed);
    if (producer) [blit waitForFence:producer];
    [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(w, h, 1) toBuffer:buffer destinationOffset:0
      destinationBytesPerRow:row destinationBytesPerImage:bytes];
    if (producer) [blit updateFence:producer];
    [blit endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) {
            atomic_store_explicit(&slot->busy, 0, memory_order_release);
            return;
        }
        dispatch_async(snapshot_writer, ^{
            @autoreleasepool {
                CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                CGContextRef ctx = cs ? CGBitmapContextCreate(buffer.contents, w, h, 8, row, cs, bitmap) : NULL;
                CGImageRef image = ctx ? CGBitmapContextCreateImage(ctx) : NULL;
                if (image) {
                    CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:file];
                    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL);
                    if (dest) {
                        CGImageDestinationAddImage(dest, image, NULL);
                        if (CGImageDestinationFinalize(dest))
                            fprintf(stderr, "macbox_metal: snapshot frame=%llu%s %lux%lu\n",
                                    (unsigned long long)frame, suffix, (unsigned long)w, (unsigned long)h);
                        CFRelease(dest);
                    }
                    CGImageRelease(image);
                }
                if (ctx) CGContextRelease(ctx);
                if (cs) CGColorSpaceRelease(cs);
            }
            atomic_store_explicit(&slot->busy, 0, memory_order_release);
        });
    }];
}

struct fg_motion_sample {
    u64 frame, snapshot_serial;
    NSUInteger in_w, in_h, out_w, out_h;
    double elapsed_s;
    float dt, mv_sx, mv_sy;
    int reset;
};

struct fg_motion_stats {
    unsigned valid, samples, sentinel_10000, in_range;
    unsigned diag_invalid, diag_invalid_depth_valid, diag_invalid_far;
    double mean_px, p95_px, in_range_mean_px, in_range_p95_px;
};

static const float fg_motion_far_epsilon = 1.0e-5f;

static struct fg_motion_stats fg_motion_measure(const void *bytes, NSUInteger row, int half,
                                                const void *depth, NSUInteger depth_row, int depth_reversed,
                                                struct fg_motion_sample s)
{
    enum { COLS = 64, ROWS = 36 };
    double values[COLS * ROWS], sum = 0.0;
    double in_range_values[COLS * ROWS], in_range_sum = 0.0;
    unsigned valid = 0, sentinel_10000 = 0, in_range = 0;
    unsigned diag_invalid = 0, diag_invalid_depth_valid = 0, diag_invalid_far = 0;
    double diagonal_px = hypot((double)s.out_w, (double)s.out_h);
    NSUInteger cols = s.in_w < COLS ? s.in_w : COLS;
    NSUInteger rows = s.in_h < ROWS ? s.in_h : ROWS;
    double sx = (double)s.mv_sx * s.out_w / s.in_w;
    double sy = (double)s.mv_sy * s.out_h / s.in_h;
    for (NSUInteger y = 0; y < rows; y++) {
        NSUInteger ty = (2 * y + 1) * s.in_h / (2 * rows);
        const void *line = (const uint8_t *)bytes + ty * row;
        const float *dline = depth ? (const float *)((const uint8_t *)depth + ty * depth_row) : NULL;
        for (NSUInteger x = 0; x < cols; x++) {
            NSUInteger tx = (2 * x + 1) * s.in_w / (2 * cols);
            NSUInteger i = tx * 2;
            double vx = half ? ((const _Float16 *)line)[i] : ((const float *)line)[i];
            double vy = half ? ((const _Float16 *)line)[i + 1] : ((const float *)line)[i + 1];
            int raw_finite = isfinite(vx) && isfinite(vy);
            double dx = raw_finite ? vx * sx : NAN;
            double dy = raw_finite ? vy * sy : NAN;
            double pixels = raw_finite ? hypot(dx, dy) : NAN;
            if (!isfinite(pixels) || pixels > diagonal_px) {
                diag_invalid++;
                if (dline) {
                    float d = dline[tx];
                    if (isfinite(d) && d >= 0.0f && d <= 1.0f) {
                        diag_invalid_depth_valid++;
                        float distance = depth_reversed ? d : 1.0f - d;
                        diag_invalid_far += distance <= fg_motion_far_epsilon;
                    }
                }
            }
            if (!raw_finite) continue;
            sentinel_10000 += fabs(vx) == 10000.0 && fabs(vy) == 10000.0;
            if (!isfinite(pixels)) continue;
            values[valid++] = pixels;
            sum += pixels;
            // At a full output width or height no two pixel centers can overlap.
            if (fabs(dx) < s.out_w && fabs(dy) < s.out_h) {
                in_range_values[in_range++] = pixels;
                in_range_sum += pixels;
            }
        }
    }
    qsort(values, valid, sizeof(values[0]), pacing_compare_gap);
    qsort(in_range_values, in_range, sizeof(in_range_values[0]), pacing_compare_gap);
    return (struct fg_motion_stats){
        .valid = valid, .samples = (unsigned)(cols * rows), .sentinel_10000 = sentinel_10000, .in_range = in_range,
        .diag_invalid = diag_invalid, .diag_invalid_depth_valid = diag_invalid_depth_valid,
        .diag_invalid_far = diag_invalid_far,
        .mean_px = valid ? sum / valid : NAN,
        .p95_px = valid ? values[(valid * 95 + 99) / 100 - 1] : NAN,
        .in_range_mean_px = in_range ? in_range_sum / in_range : NAN,
        .in_range_p95_px = in_range ? in_range_values[(in_range * 95 + 99) / 100 - 1] : NAN,
    };
}

static void fg_motion_sample_skip(struct fg_motion_sample s, const char *reason)
{
    fprintf(stderr, "macbox_metal: fg motion frame=%llu snapshot_serial=%llu skip=%s\n",
            s.frame, s.snapshot_serial, reason);
}

// Called only for a captured raw group under submit_lock. The slot remains
// busy until the utility writer finishes reading its shared buffer.
static void snapshot_motion_with_depth(id<MTLCommandBuffer> commands, id<MTLTexture> motion,
                                       id<MTLTexture> depth, id<MTLFence> producer,
                                       int depth_reversed, struct fg_motion_sample s)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *v = getenv("MACBOX_METAL_FG_MOTION_SAMPLE");
        enabled = v && !strcmp(v, "1");
    }
    if (!enabled) return;

    MTLPixelFormat format = motion.pixelFormat;
    NSUInteger pixel_bytes = format == MTLPixelFormatRG16Float ? 4 : format == MTLPixelFormatRG32Float ? 8 : 0;
    if (!pixel_bytes || motion.framebufferOnly || !s.in_w || !s.in_h || s.in_w > 16384 || s.in_h > 16384
        || motion.width != s.in_w || motion.height != s.in_h || !s.out_w || !s.out_h) {
        fg_motion_sample_skip(s, "invalid_texture");
        return;
    }
    const NSUInteger cap = 32u << 20;
    NSUInteger row = (s.in_w * pixel_bytes + 255) & ~(NSUInteger)255;
    NSUInteger motion_bytes = row * s.in_h;
    if (motion_bytes > cap) {
        fg_motion_sample_skip(s, "size");
        return;
    }
    NSUInteger depth_row = (s.in_w * sizeof(float) + 255) & ~(NSUInteger)255;
    NSUInteger depth_bytes = 0;
    if (depth.pixelFormat == MTLPixelFormatR32Float && depth.textureType == MTLTextureType2D
        && !depth.framebufferOnly && depth.width == s.in_w && depth.height == s.in_h
        && depth_row * s.in_h <= cap - motion_bytes)
        depth_bytes = depth_row * s.in_h;
    NSUInteger bytes = motion_bytes + depth_bytes;
    dispatch_queue_t writer = snapshot_writer;
    if (!writer) {
        fg_motion_sample_skip(s, "no_writer");
        return;
    }
    static struct snapshot_slot slot;
    if (atomic_load_explicit(&slot.busy, memory_order_acquire)) {
        fg_motion_sample_skip(s, "busy");
        return;
    }
    if (slot.buffer.length < bytes) {
        slot.buffer = nil;
        slot.buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> buffer = slot.buffer;
    if (buffer.length < bytes || !buffer.contents) {
        fg_motion_sample_skip(s, "alloc");
        return;
    }
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    if (!blit) {
        fg_motion_sample_skip(s, "blit");
        return;
    }
    atomic_store_explicit(&slot.busy, 1, memory_order_relaxed);
    [blit waitForFence:producer];
    [blit copyFromTexture:motion sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(s.in_w, s.in_h, 1) toBuffer:buffer destinationOffset:0
      destinationBytesPerRow:row destinationBytesPerImage:motion_bytes];
    if (depth_bytes) {
        [blit copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(s.in_w, s.in_h, 1) toBuffer:buffer destinationOffset:motion_bytes
          destinationBytesPerRow:depth_row destinationBytesPerImage:depth_bytes];
    }
    [blit updateFence:producer];
    [blit endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) {
            fg_motion_sample_skip(s, "gpu");
            atomic_store_explicit(&slot.busy, 0, memory_order_release);
            return;
        }
        dispatch_async(writer, ^{
            const uint8_t *readback = buffer.contents;
            const void *depth_data = depth_bytes ? readback + motion_bytes : NULL;
            struct fg_motion_stats m =
                fg_motion_measure(readback, row, pixel_bytes == 4, depth_data, depth_row, depth_reversed, s);
            fprintf(stderr, "macbox_metal: fg motion frame=%llu snapshot_serial=%llu "
                            "elapsed_ms=%.3f effect_dt_ms=%.3f reset=%d scale=%.4f,%.4f "
                            "valid=%u samples=%u mean_px=%.3f p95_px=%.3f "
                            "sentinel_10000=%u in_range=%u in_range_mean_px=%.3f in_range_p95_px=%.3f "
                            "diag_invalid=%u diag_invalid_fraction=%.6f depth_sampled=%d "
                            "depth_reversed=%d far_epsilon=%.5g diag_invalid_depth_valid=%u diag_invalid_far=%u\n",
                    s.frame, s.snapshot_serial, s.elapsed_s * 1e3, (double)s.dt * 1e3, s.reset,
                    s.mv_sx, s.mv_sy, m.valid, m.samples, m.mean_px, m.p95_px,
                    m.sentinel_10000, m.in_range, m.in_range_mean_px, m.in_range_p95_px,
                    m.diag_invalid, (double)m.diag_invalid / m.samples, depth_bytes != 0,
                    depth_reversed, fg_motion_far_epsilon, m.diag_invalid_depth_valid, m.diag_invalid_far);
            atomic_store_explicit(&slot.busy, 0, memory_order_release);
        });
    }];
}


static void snapshot_drawable(id<MTLCommandBuffer> commands, id<MTLTexture> target, u64 frame, const char *suffix)
{
    snapshot_texture(commands, target, frame, suffix, nil);
}

static int encode_present_frame(id<MTLCommandBuffer> commands, id<MTLTexture> src, id<MTLTexture> target,
                                id<MTLRenderPipelineState> pipeline, u64 frame, id<MTLTexture> overlay,
                                int generated, MTLScissorRect *probe_scissor)
{
    MTLViewport vp;
    MTLScissorRect sc;
    int letterboxed = 0;
    present_fit_rect(src, target, &vp, &sc, &letterboxed);
    if (probe_scissor) *probe_scissor = sc;
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    if (!pipeline) {
        double f = (double)(frame % 240) / 240.0;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
    } else if (letterboxed) {
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
    } else {
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    }
    id<MTLTexture> draw = src;
    if (pipeline && src && present_upscale_enabled())
        draw = present_upscale(commands, src, vp.width, vp.height, generated);
    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    if (!encoder) return 0;
    // Order reads of the title planes and writes to the presentation texture.
    [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
    if (rfence_armed) [encoder waitForFence:rfence beforeStages:MTLRenderStageFragment];
    if (letterboxed) {
        [encoder setViewport:vp];
        [encoder setScissorRect:sc];
    }
    if (pipeline) {
        [encoder setRenderPipelineState:pipeline];
        [encoder setFragmentTexture:draw atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (overlay && overlay_pipeline) {
            [encoder setRenderPipelineState:overlay_pipeline];
            [encoder setFragmentTexture:overlay atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    if (fps_overlay_enabled() && fps_hud_pipeline) {
        struct fps_hud_uniform hud;
        fill_fps_hud(&hud, (float)vp.width, (float)vp.height, !generated);
        [encoder setRenderPipelineState:fps_hud_pipeline];
        [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    [encoder updateFence:fence afterStages:MTLRenderStageFragment];
    rfence_armed = 0;
    render_barrier_pending = 0;
    [encoder endEncoding];
    return 1;
}

// Opt-in MetalFX frame interpolation input filter. Call under submit_lock
// on a retained command buffer after the motion snapshot producer encoders
// have ended, before binding the motion texture to the frame interpolator.
#include <float.h>

struct mfx_fg_motion_filter_args {
    float output_scale_x, output_scale_y;
    float diagonal_squared, reserved;
};
_Static_assert(sizeof(struct mfx_fg_motion_filter_args) == 16, "motion filter argument layout");

static id<MTLComputePipelineState> mfx_fg_motion_filter_pipeline(void)
{
    static id<MTLComputePipelineState> pipeline;
    static int attempted;
    if (attempted) return pipeline;
    attempted = 1;
    static NSString *const source =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct Args { float2 output_scale; float diagonal_squared, reserved; };\n"
        @"kernel void filter_motion(texture2d<float, access::read> src [[texture(0)]],\n"
        @"                          texture2d<float, access::write> dst [[texture(1)]],\n"
        @"                          constant Args &args [[buffer(0)]],\n"
        @"                          uint2 p [[thread_position_in_grid]]) {\n"
        @"    if (p.x >= src.get_width() || p.y >= src.get_height()) return;\n"
        @"    float2 motion = src.read(p).xy;\n"
        @"    float2 displacement = motion * args.output_scale;\n"
        @"    bool valid = all(isfinite(motion)) && all(isfinite(displacement))\n"
        @"                 && dot(displacement, displacement) <= args.diagonal_squared;\n"
        @"    dst.write(float4(valid ? motion : float2(0.0f), 0.0f, 0.0f), p);\n"
        @"}\n";
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"filter_motion"];
    if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline)
        fprintf(stderr, "macbox_metal: motion filter pipeline failed: %s\n",
                error.localizedDescription.UTF8String ?: "missing filter_motion function");
    return pipeline;
}

static id<MTLTexture> mfx_fg_filter_motion(id<MTLCommandBuffer> commands, id<MTLTexture> motion,
                                            NSUInteger input_width, NSUInteger input_height,
                                            NSUInteger output_width, NSUInteger output_height,
                                            float scale_x, float scale_y, MTLTextureUsage effect_usage)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *value = getenv("MACBOX_METALFX_FG_SANITIZE_MOTION");
        enabled = value && !strcmp(value, "1");
    }
    if (!enabled || !commands.retainedReferences || !motion || !input_width || !input_height
        || !output_width || !output_height
        || input_width != motion.width || input_height != motion.height
        || motion.textureType != MTLTextureType2D || motion.sampleCount != 1 || motion.isFramebufferOnly
        || (motion.usage != MTLTextureUsageUnknown && !(motion.usage & MTLTextureUsageShaderRead))
        || (motion.pixelFormat != MTLPixelFormatRG16Float && motion.pixelFormat != MTLPixelFormatRG32Float)
        || !isfinite(scale_x) || !isfinite(scale_y)) return motion;

    // The effect scales the raw field to input pixels. Convert to output
    // pixels only for classification, preserving the raw accepted vectors.
    double width = (double)output_width, height = (double)output_height;
    double output_scale_x = (double)scale_x * (width / (double)input_width);
    double output_scale_y = (double)scale_y * (height / (double)input_height);
    double diagonal_squared = width * width + height * height;
    if (fabs(output_scale_x) > FLT_MAX || fabs(output_scale_y) > FLT_MAX || diagonal_squared > FLT_MAX)
        return motion;
    struct mfx_fg_motion_filter_args args = {
        (float)output_scale_x, (float)output_scale_y, (float)diagonal_squared, 0,
    };

    id<MTLComputePipelineState> pipeline = mfx_fg_motion_filter_pipeline();
    if (!pipeline) return motion;
    static id<MTLTexture> filtered;
    MTLTextureUsage usage = effect_usage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!filtered || filtered.width != input_width || filtered.height != input_height
        || filtered.pixelFormat != motion.pixelFormat || (filtered.usage & usage) != usage) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:motion.pixelFormat
                                                                                  width:input_width height:input_height
                                                                              mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        d.usage = usage;
        filtered = [device newTextureWithDescriptor:d];
    }
    if (!filtered) return motion;

    id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
    if (!compute) return motion;
    [compute waitForFence:fence];
    if (rfence_armed) [compute waitForFence:rfence];
    [compute setComputePipelineState:pipeline];
    [compute setTexture:motion atIndex:0];
    [compute setTexture:filtered atIndex:1];
    [compute setBytes:&args length:sizeof(args) atIndex:0];
    [compute dispatchThreadgroups:MTLSizeMake((input_width + 15) / 16, (input_height + 15) / 16, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [compute updateFence:fence];
    [compute endEncoding];
    rfence_armed = 0;
    render_barrier_pending = 0;
    return filtered;
}

#if MACBOX_HAVE_MFX_FG
static NSString *const FG_WARP_SOURCE =
    @"#include <metal_stdlib>\n"
    @"using namespace metal;\n"
    @"\n"
    @"struct WarpFG {\n"
    @"    float phase;\n"
    @"    float motionScaleX;\n"
    @"    float motionScaleY;\n"
    @"    uint depthReversed;\n"
    @"    uint debug;\n"
    @"    uint reserved[3];\n"
    @"};\n"
    @"\n"
    @"struct WarpField {\n"
    @"    float2 scale;\n"
    @"    float diagonalSq;\n"
    @"    uint depthReversed;\n"
    @"};\n"
    @"\n"
    @"constexpr sampler colorFilter(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    @"constexpr sampler fieldFilter(coord::normalized, address::clamp_to_edge, filter::nearest);\n"
    @"\n"
    @"static bool in_image(float2 p, float2 extent)\n"
    @"{\n"
    @"    return all(p >= 0.0f) && all(p < extent);\n"
    @"}\n"
    @"\n"
    @"static bool depth_is_valid(float z)\n"
    @"{\n"
    @"    return isfinite(z) && z >= 0.0f && z <= 1.0f;\n"
    @"}\n"
    @"\n"
    @"// Larger is nearer. Reversed and conventional device depth both keep their\n"
    @"// relative ordering, and relative gaps approximate relative linear gaps.\n"
    @"static float nearness(float z, bool reversed)\n"
    @"{\n"
    @"    return reversed ? z : 1.0f - z;\n"
    @"}\n"
    @"\n"
    @"static bool same_surface(float n0, float n1)\n"
    @"{\n"
    @"    return fabs(n0 - n1) <= max(1e-6f, 0.10f * max(n0, n1));\n"
    @"}\n"
    @"\n"
    @"// Once per real frame at motion-plane resolution. The output holds A-to-B\n"
    @"// displacements in output pixels: xy from the nearest texel of a 5x5 window,\n"
    @"// so soft foreground rims travel with the foreground, and zw from the texel\n"
    @"// itself. Invalid vectors are excluded; a window without any valid texel is\n"
    @"// marked with a non-finite value.\n"
    @"kernel void warp_field(texture2d<float, access::read> motionB [[texture(0)]],\n"
    @"                       texture2d<float, access::read> depthB [[texture(1)]],\n"
    @"                       texture2d<float, access::write> field [[texture(2)]],\n"
    @"                       constant WarpField &args [[buffer(0)]],\n"
    @"                       uint2 gid [[thread_position_in_grid]])\n"
    @"{\n"
    @"    const uint2 size(field.get_width(), field.get_height());\n"
    @"    if (any(gid >= size)) return;\n"
    @"    const bool reversed = args.depthReversed != 0;\n"
    @"    const int2 last = int2(size) - 1;\n"
    @"    float bestN = -1.0f, ownN = -1.0f;\n"
    @"    float2 bestD = 0.0f, ownD = 0.0f;\n"
    @"    for (int i = 0; i < 25; ++i) {\n"
    @"        // Visit the center first so equal-depth neighbors keep their own vector.\n"
    @"        const int k = (i + 12) % 25;\n"
    @"        const int2 c = clamp(int2(gid) + int2(k % 5 - 2, k / 5 - 2), int2(0), last);\n"
    @"        const float z = depthB.read(uint2(c)).r;\n"
    @"        if (!depth_is_valid(z)) continue;\n"
    @"        const float2 d = -motionB.read(uint2(c)).xy * args.scale;\n"
    @"        if (!all(isfinite(d)) || dot(d, d) > args.diagonalSq) continue;\n"
    @"        const float n = nearness(z, reversed);\n"
    @"        if (i == 0) { ownN = n; ownD = d; }\n"
    @"        if (n > bestN * 1.01f + 1e-7f) { bestN = n; bestD = d; }\n"
    @"    }\n"
    @"    if (bestN < 0.0f) {\n"
    @"        field.write(float4(NAN), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    if (ownN < 0.0f) ownD = bestD;\n"
    @"    field.write(float4(bestD, ownD), gid);\n"
    @"}\n"
    @"\n"
    @"static float4 field_at(texture2d<float, access::sample> field, float2 p, float2 extent)\n"
    @"{\n"
    @"    return field.sample(fieldFilter, p / extent);\n"
    @"}\n"
    @"\n"
    @"static float near_at(texture2d<float, access::sample> depth, float2 p, float2 extent, bool reversed)\n"
    @"{\n"
    @"    const float z = depth.sample(fieldFilter, p / extent).r;\n"
    @"    return depth_is_valid(z) ? nearness(z, reversed) : -1.0f;\n"
    @"}\n"
    @"\n"
    @"// Nearest surface around p within two field texels. Soft rims of a\n"
    @"// foreground object carry the depth behind them; this keeps them out of the\n"
    @"// uncovered-region fill.\n"
    @"static float near_max_around(texture2d<float, access::sample> depth, float2 p, float2 extent, bool reversed)\n"
    @"{\n"
    @"    const float2 texel = 2.0f / float2(float(depth.get_width()), float(depth.get_height()));\n"
    @"    const float2 uv = p / extent;\n"
    @"    float best = -1.0f;\n"
    @"    for (int y = -1; y <= 1; ++y)\n"
    @"        for (int x = -1; x <= 1; ++x) {\n"
    @"            const float z = depth.sample(fieldFilter, uv + float2(float(x), float(y)) * texel).r;\n"
    @"            if (depth_is_valid(z)) best = max(best, nearness(z, reversed));\n"
    @"        }\n"
    @"    return best;\n"
    @"}\n"
    @"\n"
    @"static bool colors_agree(float4 a, float4 b)\n"
    @"{\n"
    @"    const float3 la = max(a.rgb, 0.0f), lb = max(b.rgb, 0.0f);\n"
    @"    const float3 w = float3(0.2126f, 0.7152f, 0.0722f);\n"
    @"    const float ya = dot(la, w), yb = dot(lb, w);\n"
    @"    const float3 rgbGate = max(float3(0.10f), 0.15f * max(la, lb));\n"
    @"    return fabs(ya - yb) < max(0.06f, 0.10f * max(ya, yb)) && all(fabs(la - lb) < rgbGate);\n"
    @"}\n"
    @"\n"
    @"enum WarpSource : uint {\n"
    @"    SOURCE_NONE,       // no usable vector near p\n"
    @"    SOURCE_B,          // B-anchored fixed point q\n"
    @"    SOURCE_B_LEAVING,  // fixed point outside B's image; A at q - d\n"
    @"    SOURCE_A_UNCOVERED,// no fixed point; A along the farthest visited motion\n"
    @"    SOURCE_B_FALLBACK, // no fixed point and A shows a nearer surface\n"
    @"};\n"
    @"\n"
    @"struct WarpSolve {\n"
    @"    float2 q, d, farD, first;\n"
    @"    float farN;\n"
    @"    uint source;\n"
    @"};\n"
    @"\n"
    @"// B-anchored solve of q = p + (1 - t) d(q). The farthest visited surface\n"
    @"// supplies the motion for regions uncovered between the frames.\n"
    @"static WarpSolve solve(texture2d<float, access::sample> field, texture2d<float, access::sample> depthA,\n"
    @"                       texture2d<float, access::sample> depthB, float2 p, float2 extent, float t, bool reversed)\n"
    @"{\n"
    @"    WarpSolve r;\n"
    @"    r.source = SOURCE_NONE;\n"
    @"    float4 f = field_at(field, p, extent);\n"
    @"    if (!all(isfinite(f))) return r;\n"
    @"    const float span = 1.0f - t;\n"
    @"    float2 q = p, d = f.xy;\n"
    @"    r.first = p + span * d;\n"
    @"    r.farN = near_at(depthB, p, extent, reversed);\n"
    @"    r.farD = f.zw;\n"
    @"    bool converged = false;\n"
    @"    for (uint step = 0; step < 4; ++step) {\n"
    @"        const float2 next = p + span * d;\n"
    @"        const float2 delta = next - q;\n"
    @"        q = next;\n"
    @"        // Vectors of one surface vary slightly; switching surfaces jumps.\n"
    @"        const float limit = max(1.5f, 0.1f * span * length(d));\n"
    @"        if (dot(delta, delta) <= limit * limit) { converged = true; break; }\n"
    @"        if (!in_image(q, extent)) break;\n"
    @"        f = field_at(field, q, extent);\n"
    @"        if (!all(isfinite(f))) break;\n"
    @"        d = f.xy;\n"
    @"        const float n = near_at(depthB, q, extent, reversed);\n"
    @"        if (n >= 0.0f && (r.farN < 0.0f || n < r.farN)) { r.farN = n; r.farD = f.zw; }\n"
    @"    }\n"
    @"    r.q = q;\n"
    @"    r.d = d;\n"
    @"    if (converged) {\n"
    @"        r.source = in_image(q, extent) ? SOURCE_B : SOURCE_B_LEAVING;\n"
    @"        return r;\n"
    @"    }\n"
    @"    const float2 pa = p - t * r.farD;\n"
    @"    r.source = SOURCE_B_FALLBACK;\n"
    @"    if (in_image(pa, extent)) {\n"
    @"        const float na = near_max_around(depthA, pa, extent, reversed);\n"
    @"        if (r.farN < 0.0f || na < 0.0f || na <= r.farN * 1.10f + 1e-6f) r.source = SOURCE_A_UNCOVERED;\n"
    @"    }\n"
    @"    return r;\n"
    @"}\n"
    @"\n"
    @"// Per phase at field resolution: 1 where the solver takes the uncovered-A\n"
    @"// branch. The output pass votes over these so single pixels cannot alternate\n"
    @"// between the two sources along dithered or soft edges.\n"
    @"kernel void warp_classify(texture2d<float, access::sample> field [[texture(0)]],\n"
    @"                          texture2d<float, access::sample> depthA [[texture(1)]],\n"
    @"                          texture2d<float, access::sample> depthB [[texture(2)]],\n"
    @"                          texture2d<float, access::write> mode [[texture(3)]],\n"
    @"                          constant WarpFG &args [[buffer(0)]],\n"
    @"                          constant float2 &outputExtent [[buffer(1)]],\n"
    @"                          uint2 gid [[thread_position_in_grid]])\n"
    @"{\n"
    @"    const uint2 size(mode.get_width(), mode.get_height());\n"
    @"    if (any(gid >= size)) return;\n"
    @"    const float t = isfinite(args.phase) ? clamp(args.phase, 0.0f, 1.0f) : 0.5f;\n"
    @"    const float2 p = (float2(gid) + 0.5f) * outputExtent / float2(size);\n"
    @"    const WarpSolve r = solve(field, depthA, depthB, p, outputExtent, t, args.depthReversed != 0);\n"
    @"    mode.write(float4(r.source == SOURCE_A_UNCOVERED ? 1.0f : 0.0f), gid);\n"
    @"}\n"
    @"\n"
    @"// Diagnostic view: tint the result by the decision taken.\n"
    @"static float4 tint(float4 c, float3 k, constant WarpFG &args)\n"
    @"{\n"
    @"    if (args.debug == 0) return c;\n"
    @"    const float y = dot(max(c.rgb, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));\n"
    @"    return float4(k * (0.25f + 0.75f * saturate(y)), 1.0f);\n"
    @"}\n"
    @"\n"
    @"// Compile with finite-math assumptions disabled. Colors and output share an\n"
    @"// extent; the field, mode and depth planes cover the same normalized viewport.\n"
    @"// One source per pixel is the rule. The B-anchored sample is used where the\n"
    @"// solver converges; A is blended in only where its sample shows the same\n"
    @"// surface (depth and color agree). A alone fills regions uncovered between\n"
    @"// the frames, chosen by a 3x3 vote of the classify pass.\n"
    @"kernel void warp_fg(texture2d<float, access::sample> colorA [[texture(0)]],\n"
    @"                    texture2d<float, access::sample> colorB [[texture(1)]],\n"
    @"                    texture2d<float, access::sample> field [[texture(2)]],\n"
    @"                    texture2d<float, access::sample> depthA [[texture(3)]],\n"
    @"                    texture2d<float, access::sample> depthB [[texture(4)]],\n"
    @"                    texture2d<float, access::write> output [[texture(5)]],\n"
    @"                    texture2d<float, access::sample> mode [[texture(6)]],\n"
    @"                    constant WarpFG &args [[buffer(0)]],\n"
    @"                    uint2 gid [[thread_position_in_grid]])\n"
    @"{\n"
    @"    const uint2 size(output.get_width(), output.get_height());\n"
    @"    if (any(gid >= size)) return;\n"
    @"    const float2 extent = float2(float(size.x), float(size.y));\n"
    @"    const float2 p = float2(float(gid.x), float(gid.y)) + 0.5f;\n"
    @"    const float2 uv = p / extent;\n"
    @"    const float t = isfinite(args.phase) ? clamp(args.phase, 0.0f, 1.0f) : 0.5f;\n"
    @"    if (t <= 0.0f) {\n"
    @"        output.write(colorA.sample(colorFilter, uv), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    if (t >= 1.0f) {\n"
    @"        output.write(colorB.sample(colorFilter, uv), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    const bool reversed = args.depthReversed != 0;\n"
    @"    const float span = 1.0f - t;\n"
    @"    const WarpSolve r = solve(field, depthA, depthB, p, extent, t, reversed);\n"
    @"    if (r.source == SOURCE_NONE) {\n"
    @"        // No reliable correspondence anywhere near p: unwarped nearer endpoint.\n"
    @"        output.write(tint(t < 0.5f ? colorA.sample(colorFilter, uv) : colorB.sample(colorFilter, uv),\n"
    @"                          float3(1, 0, 1), args), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    if (args.debug == 2) {\n"
    @"        const float4 f = field_at(field, p, extent);\n"
    @"        output.write(float4(0.5f + f.xy / 128.0f, 0.5f + length(f.zw - f.xy) / 32.0f, 1.0f), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"\n"
    @"    float vote = 0.0f;\n"
    @"    const float2 texel = 1.0f / float2(float(mode.get_width()), float(mode.get_height()));\n"
    @"    for (int y = -1; y <= 1; ++y)\n"
    @"        for (int x = -1; x <= 1; ++x)\n"
    @"            vote += mode.sample(fieldFilter, uv + float2(float(x), float(y)) * texel).r;\n"
    @"    const bool uncovered = r.source == SOURCE_A_UNCOVERED;\n"
    @"    const bool useA = uncovered ? vote >= 3.5f : vote >= 6.5f;\n"
    @"\n"
    @"    if (useA) {\n"
    @"        const float2 pa = p - t * r.farD;\n"
    @"        if (in_image(pa, extent)) {\n"
    @"            output.write(tint(colorA.sample(colorFilter, pa / extent), float3(1, 0.2, 0.1), args), gid);\n"
    @"            return;\n"
    @"        }\n"
    @"    }\n"
    @"    if (r.source == SOURCE_B) {\n"
    @"        const float4 b = colorB.sample(colorFilter, r.q / extent);\n"
    @"        const float2 pa = r.q - r.d;\n"
    @"        if (in_image(pa, extent)) {\n"
    @"            const float nb = near_at(depthB, r.q, extent, reversed);\n"
    @"            const float na = near_at(depthA, pa, extent, reversed);\n"
    @"            if (nb >= 0.0f && na >= 0.0f && same_surface(na, nb)) {\n"
    @"                const float4 a = colorA.sample(colorFilter, pa / extent);\n"
    @"                if (colors_agree(a, b)) {\n"
    @"                    output.write(tint(mix(a, b, t), float3(0, 1, 0), args), gid);\n"
    @"                    return;\n"
    @"                }\n"
    @"            }\n"
    @"        }\n"
    @"        output.write(tint(b, float3(0.2, 0.4, 1), args), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    if (r.source == SOURCE_B_LEAVING) {\n"
    @"        // The surface leaves B's image; A still shows it.\n"
    @"        const float2 pa = r.q - r.d;\n"
    @"        output.write(tint(in_image(pa, extent) ? colorA.sample(colorFilter, pa / extent)\n"
    @"                                               : colorB.sample(colorFilter, uv), float3(1, 1, 0), args), gid);\n"
    @"        return;\n"
    @"    }\n"
    @"    // Unresolved. Outvoted by resolved neighbors: follow them with B along the\n"
    @"    // nearest motion at p. A shows a nearer surface or its rim: B along the\n"
    @"    // farthest visited motion if B shows that far surface there, else B along\n"
    @"    // the nearest motion at p, which keeps B's own rim.\n"
    @"    const float2 qf = p + span * r.farD;\n"
    @"    if (r.source == SOURCE_B_FALLBACK && in_image(qf, extent)) {\n"
    @"        const float nf = near_max_around(depthB, qf, extent, reversed);\n"
    @"        if (r.farN < 0.0f || (nf >= 0.0f && nf <= r.farN * 1.10f + 1e-6f)) {\n"
    @"            output.write(tint(colorB.sample(colorFilter, qf / extent), float3(0, 1, 1), args), gid);\n"
    @"            return;\n"
    @"        }\n"
    @"    }\n"
    @"    const float2 q0 = in_image(r.first, extent) ? r.first : p;\n"
    @"    output.write(tint(colorB.sample(colorFilter, q0 / extent), float3(0.6, 0.2, 1), args), gid);\n"
    @"}\n";

enum fg_warp_history_result { FG_WARP_UNAVAILABLE, FG_WARP_SEEDED, FG_WARP_PAIR_READY };

struct fg_warp_pair {
    __strong id<MTLTexture> color_a, color_b;
    __strong id<MTLTexture> depth_a, depth_b;
};

struct fg_warp_history_slot {
    __strong id<MTLTexture> color, depth;
};

static struct {
    struct fg_warp_history_slot slot[2];
    unsigned current;
    u64 frame;
    int depth_reversed;
} fg_warp_history;
static _Atomic int fg_warp_history_gpu_error;

static void fg_warp_history_invalidate(void)
{
    fg_warp_history.frame = 0;
}

static int fg_warp_history_matches(id<MTLTexture> cached, id<MTLTexture> source)
{
    return cached && cached.width == source.width && cached.height == source.height
        && cached.pixelFormat == source.pixelFormat;
}

static id<MTLTexture> fg_warp_history_texture(id<MTLTexture> cached, id<MTLTexture> source)
{
    if (fg_warp_history_matches(cached, source)) return cached;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:source.pixelFormat
                                                                              width:source.width height:source.height mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeTracked;
    d.usage = MTLTextureUsageShaderRead;
    return [device newTextureWithDescriptor:d];
}

static void fg_warp_history_copy(id<MTLBlitCommandEncoder> blit, id<MTLTexture> source, id<MTLTexture> dest)
{
    MTLOrigin origin = MTLOriginMake(0, 0, 0);
    [blit copyFromTexture:source sourceSlice:0 sourceLevel:0 sourceOrigin:origin
               sourceSize:MTLSizeMake(source.width, source.height, 1)
                toTexture:dest destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
}

static enum fg_warp_history_result fg_warp_history_stage(
    id<MTLCommandBuffer> commands, u64 frame, id<MTLTexture> scene_color, id<MTLTexture> depth_r32f,
    int depth_reversed, int reset, struct fg_warp_pair *pair)
{
    *pair = (struct fg_warp_pair){0};
    if (atomic_exchange_explicit(&fg_warp_history_gpu_error, 0, memory_order_relaxed))
        fg_warp_history_invalidate();
    // A missing depth snapshot breaks adjacency; the caller can still show B.
    if (!commands || !commands.retainedReferences || !frame || !scene_color || !depth_r32f
        || scene_color.textureType != MTLTextureType2D || depth_r32f.textureType != MTLTextureType2D
        || scene_color.sampleCount != 1 || depth_r32f.sampleCount != 1
        || scene_color.isFramebufferOnly || depth_r32f.isFramebufferOnly
        || (scene_color.pixelFormat != MTLPixelFormatRGBA8Unorm && scene_color.pixelFormat != MTLPixelFormatRGBA16Float)
        || depth_r32f.pixelFormat != MTLPixelFormatR32Float) {
        fg_warp_history_invalidate();
        return FG_WARP_UNAVAILABLE;
    }

    unsigned current = fg_warp_history.current;
    unsigned next = current ^ 1u;
    struct fg_warp_history_slot *a = &fg_warp_history.slot[current];
    struct fg_warp_history_slot *b = &fg_warp_history.slot[next];
    int consecutive = !reset && frame > 1 && fg_warp_history.frame == frame - 1
        && fg_warp_history.depth_reversed == depth_reversed
        && fg_warp_history_matches(a->color, scene_color) && fg_warp_history_matches(a->depth, depth_r32f);
    // Retained command buffers keep any retired textures alive across resize.
    id<MTLTexture> color_b = fg_warp_history_texture(b->color, scene_color);
    id<MTLTexture> depth_b = fg_warp_history_texture(b->depth, depth_r32f);
    id<MTLBlitCommandEncoder> blit = color_b && depth_b ? [commands blitCommandEncoder] : nil;
    if (!blit) {
        fg_warp_history_invalidate();
        return FG_WARP_UNAVAILABLE;
    }
    [blit waitForFence:fence];
    if (rfence_armed) [blit waitForFence:rfence];
    fg_warp_history_copy(blit, scene_color, color_b);
    fg_warp_history_copy(blit, depth_r32f, depth_b);
    [blit updateFence:fence];
    [blit endEncoding];
    rfence_armed = 0;
    render_barrier_pending = 0;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError)
            atomic_store_explicit(&fg_warp_history_gpu_error, 1, memory_order_relaxed);
    }];

    *b = (struct fg_warp_history_slot){color_b, depth_b};
    fg_warp_history.current = next;
    fg_warp_history.frame = frame;
    fg_warp_history.depth_reversed = depth_reversed;
    pair->color_b = color_b;
    pair->depth_b = depth_b;
    if (!consecutive) return FG_WARP_SEEDED;
    pair->color_a = a->color;
    pair->depth_a = a->depth;
    return FG_WARP_PAIR_READY;
}

struct fg_warp_parameters {
    float phase, scale_x, scale_y;
    uint32_t depth_reversed;
    uint32_t debug, reserved[3];
};
_Static_assert(sizeof(struct fg_warp_parameters) == 32, "warp shader parameter layout");

// MACBOX_FG_WARP_DEBUG=1 tints generated frames by the source decision;
// 2 shows the dilated displacement field.
static uint32_t fg_warp_debug(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *value = getenv("MACBOX_FG_WARP_DEBUG");
        mode = value && (!strcmp(value, "1") || !strcmp(value, "2")) ? atoi(value) : 0;
    }
    return (uint32_t)mode;
}

struct fg_warp_field_parameters {
    float scale_x, scale_y, diagonal_squared;
    uint32_t depth_reversed;
};
_Static_assert(sizeof(struct fg_warp_field_parameters) == 16, "warp field parameter layout");

static int fg_warp_pipelines(id<MTLComputePipelineState> __autoreleasing *warp,
                             id<MTLComputePipelineState> __autoreleasing *field,
                             id<MTLComputePipelineState> __autoreleasing *classify)
{
    static int attempted;
    static id<MTLComputePipelineState> warp_pipeline, field_pipeline, classify_pipeline;
    if (!attempted) {
        attempted = 1;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:FG_WARP_SOURCE options:options error:&error];
        id<MTLFunction> warp_kernel = [library newFunctionWithName:@"warp_fg"];
        id<MTLFunction> field_kernel = [library newFunctionWithName:@"warp_field"];
        id<MTLFunction> classify_kernel = [library newFunctionWithName:@"warp_classify"];
        if (warp_kernel && field_kernel && classify_kernel) {
            warp_pipeline = [device newComputePipelineStateWithFunction:warp_kernel error:&error];
            if (warp_pipeline) field_pipeline = [device newComputePipelineStateWithFunction:field_kernel error:&error];
            if (field_pipeline)
                classify_pipeline = [device newComputePipelineStateWithFunction:classify_kernel error:&error];
        }
        if (!warp_pipeline || !field_pipeline || !classify_pipeline) {
            warp_pipeline = field_pipeline = classify_pipeline = nil;
            fprintf(stderr, "macbox_metal: warp frame generation unavailable: %s\n",
                    error.localizedDescription.UTF8String ?: "?");
        }
    }
    *warp = warp_pipeline;
    *field = field_pipeline;
    *classify = classify_pipeline;
    return warp_pipeline && field_pipeline && classify_pipeline;
}

static int fg_warp_encode(id<MTLCommandBuffer> commands, const struct fg_warp_pair *pair, id<MTLTexture> motion,
                          float scale_x, float scale_y, int reversed, unsigned count, id<MTLTexture> __strong out[3])
{
    static __strong id<MTLTexture> cached[3];
    static __strong id<MTLTexture> field, modes[3];
    if (!motion || !(motion.usage & MTLTextureUsageShaderRead) || !isfinite(scale_x) || !isfinite(scale_y)) return 0;
    if (motion.width != pair->depth_b.width || motion.height != pair->depth_b.height) return 0;
    id<MTLComputePipelineState> pipeline = nil, field_pipeline = nil, classify_pipeline = nil;
    if (!fg_warp_pipelines(&pipeline, &field_pipeline, &classify_pipeline)) return 0;
    for (unsigned i = 0; i < count; i++) {
        if (!fg_warp_history_matches(cached[i], pair->color_b)) {
            MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pair->color_b.pixelFormat
                                                                                             width:pair->color_b.width
                                                                                            height:pair->color_b.height mipmapped:NO];
            desc.storageMode = MTLStorageModePrivate;
            desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            cached[i] = [device newTextureWithDescriptor:desc];
        }
        if (!cached[i]) return 0;
        out[i] = cached[i];
    }
    if (!field || field.width != motion.width || field.height != motion.height) {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                                         width:motion.width
                                                                                        height:motion.height mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        field = [device newTextureWithDescriptor:desc];
        if (!field) return 0;
    }
    for (unsigned i = 0; i < count; i++) {
        if (modes[i] && modes[i].width == motion.width && modes[i].height == motion.height) continue;
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                         width:motion.width
                                                                                        height:motion.height mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        modes[i] = [device newTextureWithDescriptor:desc];
        if (!modes[i]) return 0;
    }
    // The field holds A-to-B displacements in output pixels.
    const double out_w = (double)pair->color_b.width, out_h = (double)pair->color_b.height;
    const struct fg_warp_field_parameters field_args = {
        (float)(scale_x * out_w / (double)motion.width), (float)(scale_y * out_h / (double)motion.height),
        (float)(out_w * out_w + out_h * out_h), reversed != 0,
    };
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!encoder) return 0;
    [encoder waitForFence:fence];
    [encoder setComputePipelineState:field_pipeline];
    [encoder setTexture:motion atIndex:0];
    [encoder setTexture:pair->depth_b atIndex:1];
    [encoder setTexture:field atIndex:2];
    [encoder setBytes:&field_args length:sizeof(field_args) atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(motion.width, motion.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeTextures];
    struct fg_warp_parameters args[3];
    const float extent[2] = {(float)out_w, (float)out_h};
    [encoder setComputePipelineState:classify_pipeline];
    [encoder setTexture:field atIndex:0];
    [encoder setTexture:pair->depth_a atIndex:1];
    [encoder setTexture:pair->depth_b atIndex:2];
    [encoder setBytes:extent length:sizeof(extent) atIndex:1];
    for (unsigned i = 0; i < count; i++) {
        args[i] = (struct fg_warp_parameters){(float)(i + 1) / (float)(count + 1), scale_x, scale_y, reversed != 0,
                                              fg_warp_debug(), {0, 0, 0}};
        [encoder setTexture:modes[i] atIndex:3];
        [encoder setBytes:&args[i] length:sizeof(args[i]) atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(motion.width, motion.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    }
    [encoder memoryBarrierWithScope:MTLBarrierScopeTextures];
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:pair->color_a atIndex:0];
    [encoder setTexture:pair->color_b atIndex:1];
    [encoder setTexture:field atIndex:2];
    [encoder setTexture:pair->depth_a atIndex:3];
    [encoder setTexture:pair->depth_b atIndex:4];
    for (unsigned i = 0; i < count; i++) {
        [encoder setTexture:out[i] atIndex:5];
        [encoder setTexture:modes[i] atIndex:6];
        [encoder setBytes:&args[i] length:sizeof(args[i]) atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(pair->color_b.width, pair->color_b.height, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    }
    [encoder updateFence:fence];
    [encoder endEncoding];
    return 1;
}

static unsigned fg_warp_prepare_present(id<MTLCommandBuffer> commands, struct fg_comp_slot *comp,
    u64 frame, id<MTLTexture> src, id<MTLRenderPipelineState> pipeline, id<MTLTexture> overlay,
    int take_snapshot, id<MTLTexture> __autoreleasing *real_src,
    id<MTLCommandBuffer> __autoreleasing *prepared, double *interval)
{
    static u64 last_ns;
    static double average = 1.0 / 30.0;
    u64 tick = now_ns();
    double elapsed = last_ns && tick > last_ns ? (double)(tick - last_ns) * 1e-9 : 0.0;
    last_ns = tick;
    int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
    fg_snap_w = fg_snap_h = 0;
    if (fg_provenance_enabled()) fg_snap_provenance = (struct fg_snapshot_provenance){0};
    const int reset = fg_snap_reset || elapsed >= 0.25;
    id<MTLCommandBuffer> work = comp ? [queue commandBuffer] : commands;
    struct fg_warp_pair pair;
    enum fg_warp_history_result ready = fg_warp_history_stage(work, frame, src, has_snap ? fg_depth_r32f : nil,
                                                              fg_snap_depth_rev, reset, &pair);
    if (pair.color_b) *real_src = pair.color_b;
    unsigned outputs = fg_comp_frame_count(elapsed);
    unsigned requested = 1 + fg_requested_generated_frames();
    if (outputs > requested) outputs = requested;
    unsigned count = ready == FG_WARP_PAIR_READY && outputs > 1 ? outputs - 1 : 0;
    if (fg_diag_enabled) fg_diag.warp_expected += count;
    // Keep the real pair current even when the display ring cannot accept it.
    if (!comp) return 1;
    if (work && elapsed > 0.0 && elapsed < 0.25)
        average = 0.85 * average + 0.15 * fmin(0.125, elapsed);
    id<MTLTexture> textures[3] = {nil, nil, nil};
    if (count && pipeline && work) {
        float sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
        float sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
        id<MTLTexture> motion = mfx_fg_filter_motion(work, fg_motion_snap, fg_motion_snap.width,
            fg_motion_snap.height, pair.color_b.width, pair.color_b.height, sx, sy, MTLTextureUsageShaderRead);
        if (!fg_warp_encode(work, &pair, motion, sx, sy, fg_snap_depth_rev, count, textures)) count = 0;
    } else {
        count = 0;
    }
    if (work && ready != FG_WARP_UNAVAILABLE) {
        unsigned generated = count;
        if (generated) {
            [work addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status != MTLCommandBufferStatusCompleted || done.GPUEndTime <= done.GPUStartTime) return;
                double elapsed_gpu = done.GPUEndTime - done.GPUStartTime;
                if (elapsed_gpu >= 60.0) return;
                if (gpu_word) atomic_fetch_add(gpu_word, (u64)(elapsed_gpu * 1e9));
                if (take_snapshot)
                    fprintf(stderr, "macbox_metal: warp sample frame=%llu generated=%u prep_ms=%.3f ms_per_generated=%.3f\n",
                            (unsigned long long)frame, generated, elapsed_gpu * 1e3, elapsed_gpu * 1e3 / generated);
            }];
        }
        *prepared = work;
        [work commit];
    }
    if (!count) return 1;
    static int said;
    if (!said) {
        said = 1;
        fprintf(stderr, "macbox_metal: warp frame generation active (%lux%lu, generated per group=%u)\n",
                (unsigned long)pair.color_b.width, (unsigned long)pair.color_b.height, count);
    }
    if (take_snapshot && count == 3
        && encode_present_frame(commands, pair.color_a, comp->textures[0], pipeline, frame, overlay, 1, NULL))
        snapshot_drawable(commands, comp->textures[0], frame, "-prev");
    for (unsigned i = 0; i < count; i++) {
        id<MTLTexture> target = comp->textures[i];
        if (!encode_present_frame(commands, textures[i], target, pipeline, frame, overlay, 1, NULL)) return 1;
        if (take_snapshot) {
            static const char *const quarters[] = {"-q1", "-mid", "-q3"};
            static const char *const thirds[] = {"-third", "-two-thirds"};
            const char *suffix = count == 3 ? quarters[i] : count == 2 ? thirds[i] : "-mid";
            snapshot_drawable(commands, target, frame, suffix);
        }
    }
    *interval = fmax(1.0 / 60.0, fmin(fg_pace_cap(), average / outputs));
    return outputs;
}
#endif

static NTSTATUS present(void *p)
{
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        CAMetalLayer *present_layer = layer;
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        int engine_warp = mfx_fg_enabled && mfx_fg_ok && !fg_comp_queue_failed && fg_engine_warp();
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && (engine_warp || atomic_load_explicit(&fg_prev_ready, memory_order_acquire)));
        // Menus use ordinary presentation until the compositor first takes ownership.
        int async_fg = mfx_fg_enabled && fg_comp_enabled() && !fg_comp_queue_failed && (want_fg || fg_comp_owned);
        id<CAMetalDrawable> drawable_interp = want_fg && !async_fg ? [present_layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = async_fg ? nil : [present_layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable && !async_fg) {
            if (fg_diag_enabled) {
                atomic_fetch_add_explicit(&fg_diag_no_drawable, 1, memory_order_relaxed);
                // A hidden layer can miss every drawable without reaching the normal reporter.
                if (pthread_mutex_trylock(&submit_lock) == 0) {
                    fg_diag_report_locked();
                    pthread_mutex_unlock(&submit_lock);
                }
            }
            drawable_interp = nil;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        id<MTLRenderPipelineState> pipeline = src ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        id<MTLTexture> overlay = a->overlay ? OBJ(a->overlay) : nil;
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        if (fg_diag_enabled) fg_diag.inputs++;
        struct fg_comp_slot *comp = NULL;
        id<MTLCommandBuffer> comp_commands = nil, comp_generated_commands = nil;
        int packed = 1;
        if (async_fg) {
            int result = fg_comp_acquire(present_layer, present_layer.drawableSize, &comp);
            if (result != FG_COMP_RESERVED && !engine_warp) {
                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_snap_w = fg_snap_h = 0;
                if (fg_provenance_enabled()) fg_snap_provenance = (struct fg_snapshot_provenance){0};
                fg_need_reset = 1;
                if (fg_diag_enabled) fg_diag.comp_reset++;
                fg_diag_report_locked();
                pthread_mutex_unlock(&submit_lock);
                a->cpu_ns = now_ns() - start;
                return 0;
            }
            if (fg_diag_enabled && comp) fg_diag.comp_reserved++;
            comp_commands = [queue commandBuffer];
            if (!comp_commands) {
                fg_comp_cancel(comp);
                fg_diag_report_locked();
                pthread_mutex_unlock(&submit_lock);
                a->cpu_ns = now_ns() - start;
                return 0;
            }
            if (comp) target = comp->textures[0];
        }
        int take_snapshot = (!async_fg || comp) && snapshot_due();
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
#if MACBOX_HAVE_MFX_FG
        if (engine_warp && async_fg) {
            packed = (int)fg_warp_prepare_present(comp_commands, comp, a->frame, src, pipeline, overlay,
                                                 take_snapshot, &present_src, &comp_generated_commands, &fg_pace_dt);
            if (!comp) {
                if (fg_diag_enabled) fg_diag.warp_admission_drops++;
                [comp_commands commit];
                fg_diag_report_locked();
                pthread_mutex_unlock(&submit_lock);
                a->cpu_ns = now_ns() - start;
                return 0;
            }
        } else
#endif
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            u64 snapshot_serial = 0;
            if (fg_provenance_enabled()) {
                if (take_snapshot) {
                    NSUInteger level = 0, slice = 0;
                    id<MTLTexture> base = producer_base_texture(src, &level, &slice);
                    const struct fg_snapshot_provenance *p = &fg_snap_provenance;
                    int known = has_snap && p->serial != 0;
                    snapshot_serial = known ? p->serial : 0;
                    const char *output_match = !known || !p->output || !base ? "unknown"
                        : (p->output == base && p->level == level && p->slice == slice ? "same" : "different");
                    fprintf(stderr, "macbox_metal: fg provenance frame=%llu snapshot=%d exec_token=%llu "
                                    "submit_serial=%llu word=%llu output_match=%s snapshot_size=%lux%lu\n",
                            a->frame, has_snap, known ? p->token : 0, snapshot_serial,
                            known ? p->word : 0, output_match, (unsigned long)snap_w, (unsigned long)snap_h);
                }
                fg_snap_provenance = (struct fg_snapshot_provenance){0};
            }
            if (has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                            MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                            if (comp) out_u |= fg.colorTextureUsage;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        unsigned wanted = 2;
                        if (comp) {
                            u64 tick = now_ns();
                            double interval = fg_prev_time_ns && tick > fg_prev_time_ns
                                ? (double)(tick - fg_prev_time_ns) * 1e-9 : 0.0;
                            wanted = fg_comp_frame_count(interval);
                        }
                        if (!prev_matches || wanted == 1 || (!drawable_interp && (!comp || !want_fg))) {
                            if (fg_diag_enabled) fg_diag.seed++;
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            id<MTLCommandBuffer> cb_interp = cur_c && out_c ? [queue commandBuffer] : nil;
                            if (cb_interp) {
                                static struct mfx_quarter_texture captured_input;
                                id<MTLTexture> prev_at_encode = nil;
                                if (fg_diag_enabled && take_snapshot) {
                                    prev_at_encode = mfx_quarter_texture_for(
                                        &captured_input, out_w, out_h, src.pixelFormat,
                                        MTLTextureUsageShaderRead, fg_retain);
                                }
                                os_unfair_lock_lock(&residency_lock);
                                if (residency_added) {
                                    [residency commit];
                                    residency_added = 0;
                                    residency_removed = 0;
                                }
                                os_unfair_lock_unlock(&residency_lock);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                if (elapsed_s > 0.25) {
                                    if (fg_diag_enabled) fg_diag.gap++;
                                    fg_need_reset = 1;
                                    fg_ema_dt = 1.0 / 30.0;
                                } else {
                                    double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                    fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                                }
                                float dt = (float)elapsed_s;
                                if (dt < 0.008f) dt = 0.008f;
                                if (dt > 0.125f) dt = 0.125f;
                                double half_dt = fg_ema_dt * fg_pace_fraction();
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > fg_pace_cap()) half_dt = fg_pace_cap();

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;

                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                [fg_blit waitForFence:fence];
                                if (rfence_armed) {
                                    [fg_blit waitForFence:rfence];
                                    rfence_armed = 0;
                                    render_barrier_pending = 0;
                                }
                                [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                if (prev_at_encode) {
                                    [fg_blit copyFromTexture:fg_prev_color sourceSlice:0 sourceLevel:0
                                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                                  sourceSize:MTLSizeMake(out_w, out_h, 1)
                                                    toTexture:prev_at_encode destinationSlice:0 destinationLevel:0
                                             destinationOrigin:MTLOriginMake(0, 0, 0)];
                                }
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];

                                id<MTLTexture> motion_for_fg = mfx_fg_filter_motion(
                                    cb_interp, fg_motion_snap, in_w, in_h, out_w, out_h, mv_sx, mv_sy, fg.motionTextureUsage);
                                if (motion_for_fg != fg_motion_snap) {
                                    static int filter_said;
                                    if (!filter_said) {
                                        filter_said = 1;
                                        fprintf(stderr, "macbox_metal: MetalFX frame-generation motion filter active\n");
                                    }
                                }
                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = motion_for_fg;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = 0.1f;
                                fg.farPlane = 1000.0f;
                                fg.fieldOfView = 60.0f;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                int fg_reset = fg_need_reset || fg_snap_reset;
                                fg.shouldResetHistory = fg_reset ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                id<MTLTexture> q1 = nil, q3 = nil;
                                if (comp && wanted == 4)
                                    mfx_quarter_encode(cb_interp, fg, fence, a->frame, fg_reset, dt, mv_sx, mv_sy,
                                                       fg_prev_color, out_c, cur_c, fg_depth_r32f, motion_for_fg,
                                                       fg_retain, &q1, &q3);
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;
                                if (fg_diag_enabled) {
                                    fg_diag.primary_encodes++;
                                    fg_diag.primary_unreset += !fg_reset;
                                    fg_diag.title += fg_snap_reset != 0;
                                }

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "macbox_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, drawable=%lux%lu)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            (unsigned long)target.width, (unsigned long)target.height);
                                }

                                if (take_snapshot && prev_at_encode && !fg_reset) {
                                    fprintf(stderr, "macbox_metal: fg capture frame=%llu elapsed_ms=%.3f effect_dt_ms=%.3f reset=%d filtered=%d\n",
                                            (unsigned long long)a->frame, elapsed_s * 1e3, (double)dt * 1e3, fg_reset,
                                            motion_for_fg != fg_motion_snap);
                                    snapshot_texture(cb_interp, prev_at_encode, a->frame, "-input-prev", fence);
                                    snapshot_texture(cb_interp, fg_prev_color, a->frame, "-raw-prev", fence);
                                    snapshot_texture(cb_interp, cur_c, a->frame, "-raw-real", fence);
                                    snapshot_texture(cb_interp, out_c, a->frame, "-raw-mid", fence);
                                    if (q1 && q3) {
                                        snapshot_texture(cb_interp, q1, a->frame, "-raw-q1", fence);
                                        snapshot_texture(cb_interp, q3, a->frame, "-raw-q3", fence);
                                    }
                                    snapshot_motion_with_depth(cb_interp, fg_motion_snap, fg_depth_r32f, fence,
                                        fg_snap_depth_rev, (struct fg_motion_sample){
                                            .frame = a->frame, .snapshot_serial = snapshot_serial,
                                            .in_w = in_w, .in_h = in_h, .out_w = out_w, .out_h = out_h,
                                            .elapsed_s = elapsed_s, .dt = dt, .mv_sx = mv_sx, .mv_sy = mv_sy,
                                            .reset = fg_reset,
                                        });
                                }
                                if (comp && q1 && q3 && take_snapshot
                                    && encode_present_frame(cb_interp, fg_prev_color, comp->textures[0], pipeline,
                                                            a->frame, overlay, 1, NULL))
                                    snapshot_drawable(cb_interp, comp->textures[0], a->frame, "-prev");
                                if (comp && q1 && q3
                                    && encode_present_frame(cb_interp, q1, comp->textures[0], pipeline, a->frame, overlay, 1, NULL)
                                    && encode_present_frame(cb_interp, out_c, comp->textures[1], pipeline, a->frame, overlay, 1, NULL)
                                    && encode_present_frame(cb_interp, q3, comp->textures[2], pipeline, a->frame, overlay, 1, NULL)) {
                                    packed = 4;
                                    if (take_snapshot) {
                                        snapshot_drawable(cb_interp, comp->textures[0], a->frame, "-q1");
                                        snapshot_drawable(cb_interp, comp->textures[1], a->frame, "-mid");
                                        snapshot_drawable(cb_interp, comp->textures[2], a->frame, "-q3");
                                    }
                                } else if (!comp || !fg_reset) {
                                    id<MTLTexture> itarget = comp ? comp->textures[0] : drawable_interp.texture;
                                    if (encode_present_frame(cb_interp, out_c, itarget, pipeline, a->frame, overlay, 1, NULL)) {
                                        if (take_snapshot) snapshot_drawable(cb_interp, itarget, a->frame, "-mid");
                                        if (comp) packed = 2;
                                    }
                                }

                                [fg_retain addObject:fg];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4)
                                            fprintf(stderr, "macbox_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                if (!comp) {
                                    fg_diag_offer_generated(1);
                                    pacing_watch(drawable_interp, 1);
                                    [cb_interp presentDrawable:drawable_interp];
                                } else if (packed > 1) {
                                    comp_generated_commands = cb_interp;
                                }
                                [cb_interp commit];

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame.
                                present_src = cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                fg_paced_real = 1;
                                fg_pace_dt = half_dt;
                                drawable_interp = nil;
                            } else {
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            } else {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                if (fg_diag_enabled) {
                    if (has_snap) fg_diag.snap_inputs++;
                    else fg_diag.nosnap++;
                }
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        id<MTLCommandBuffer> commands = comp_commands ? comp_commands : [queue commandBuffer];
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            os_unfair_lock_lock(&residency_lock);
            if (residency_added) {
                [residency commit];
                residency_added = 0;
                residency_removed = 0;
            }
            os_unfair_lock_unlock(&residency_lock);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            [sblit waitForFence:fence];
            if (rfence_armed) {
                [sblit waitForFence:rfence];
                rfence_armed = 0;
                render_barrier_pending = 0;
            }
            [sblit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        MTLScissorRect sc;
        if (comp) target = comp->textures[packed - 1];
        int encoded_real = encode_present_frame(commands, present_src, target, pipeline, a->frame, overlay, 0, &sc);
        if (encoded_real) {
            if (__builtin_expect(present_probe_mode != 0, 0))
                present_probe(commands, a->frame, present_src, overlay_pipeline ? overlay : nil,
                              present_probe_mode == 2 ? target : nil, sc);
            if (take_snapshot) snapshot_drawable(commands, target, a->frame, "");
        }
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "macbox_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        if (comp) {
            if (encoded_real) {
                double step = !engine_warp && packed == 4 ? fmin(fg_pace_cap(), fg_ema_dt / 4.0) : fg_pace_dt;
                if (packed > 1) step = fmax(1.0 / 60.0, step);
                fg_comp_submit(comp, commands, comp_generated_commands, packed, step);
                if (fg_diag_enabled) fg_diag.real_offered++;
                fg_diag_offer_generated(packed - 1);
            } else {
                // A generated render may still be writing the reserved slot.
                [commands addCompletedHandler:^(id<MTLCommandBuffer> done) { (void)done; fg_comp_cancel(comp); }];
            }
        } else if (fg_paced_real) {
            pacing_watch(drawable, 0); [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        } else {
            pacing_watch(drawable, 0); [commands presentDrawable:drawable];
        }
        if (!comp && commands && fg_diag_enabled) fg_diag.real_offered++;
        [commands commit];
        os_unfair_lock_lock(&residency_lock);
        if (residency_removed >= 64 || (residency_removed > 0 && (a->frame & 31) == 0)) {
            u64 r0 = stats_enabled() ? now_ns() : 0;
            [residency commit];
            residency_added = 0;
            residency_removed = 0;
            if (stats_enabled()) {
                gstats.res_commits++;
                gstats.res_commit_ns += now_ns() - r0;
            }
        }
        os_unfair_lock_unlock(&residency_lock);
        stats_maybe_report_locked();
        fg_diag_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        u64 started = metal_hitch_trace ? now_ns() : 0;
        int lifted_initial = lift_readonly(a->va, a->len);
        u64 first_lift_ns = started ? now_ns() - started : 0;
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        u64 first_map_ns = started ? now_ns() - started - first_lift_ns : 0;
        u64 retry_ns = 0;
        int retries = 0;
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            u64 retry_start = started ? now_ns() : 0;
            ++retries;
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            if (retry_start) {
                u64 elapsed = now_ns() - retry_start;
                retry_ns += elapsed;
                if (elapsed > 50000000ull)
                    fprintf(stderr, "macbox_metal: slow wrap retry attempt=%d elapsed_ms=%.2f lifted=%d len=%llu made=%d\n",
                            k, elapsed / 1e6, lifted, (unsigned long long)a->len, b != nil);
            }
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "macbox_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (first_lift_ns + first_map_ns + retry_ns > 50000000ull)
            fprintf(stderr, "macbox_metal: slow wrap lift_ms=%.2f map_ms=%.2f retry_ms=%.2f retries=%d lifted=%d len=%llu made=%d\n",
                    first_lift_ns / 1e6, first_map_ns / 1e6, retry_ns / 1e6, retries, lifted_initial,
                    (unsigned long long)a->len, b != nil);
        if (!b) {
            if (atomic_fetch_add(&wrap_refused_total, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        make_resident(b);
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                if ([(id<MTLBuffer>)object label] == WRAP_LABEL) {
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:object];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 63) == 63)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MACBOX_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MACBOX_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MACBOX_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

static int fast_ir_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("MACBOX_METAL_FAST_IR");
        mode = (v && v[0]) ? atoi(v) : 1;
    }
    return mode;
}

static uint64_t ir_compat_flags(void)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), and D3DMetal's 0x80 and 0x600.
    // Bit 0x100 rewrites regular 2D reads as array reads. The bridge binds
    // regular Metal 2D textures, including on Apple 7.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) flags |= 8 | 32;
    if (fast >= 1) flags &= ~(uint64_t)(1 | 32);
    if (fast >= 2) flags &= ~(uint64_t)(2 | 16);
    return flags;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10).
static void configure(IRCompiler *compiler)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    int yield = (fast == 0) && (family == 1009 || family == 1010);
    uint64_t flags = ir_compat_flags();
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, fast >= 2 ? 0 : 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, fast >= 2 ? 0 : 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    uint64_t flags = ir_compat_flags();
    CC_SHA256_Update(&ctx, &flags, sizeof(flags));
    int fast = fast_ir_mode();
    if (fast) {
        uint32_t fv = (uint32_t)fast;
        CC_SHA256_Update(&ctx, &fv, sizeof(fv));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if (external_cache_path(tmp) && external_cache_path(file_path) && [out_blob writeToFile:tmp atomically:YES]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && read_archives.count > 0;
}

static int is_transient_compiler_error(NSError *error)
{
    if (!error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}

// Cap concurrent live Metal compiler XPC requests (archive hits stay unthrottled)
// and serialize transient XPC retries so worker bursts never thundering-herd
// MTLCompilerService into dropping connections.
static dispatch_semaphore_t compiler_xpc_sem(void)
{
    static dispatch_semaphore_t sem;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("MACBOX_METAL_COMPILER_JOBS");
        long n = (v && v[0]) ? strtol(v, NULL, 10) : 4;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        sem = dispatch_semaphore_create(n);
    });
    return sem;
}
static pthread_mutex_t compiler_retry_lock = PTHREAD_MUTEX_INITIALIZER;

static id compile_with_retry(const char *kind_name, NSError **out_error, id (^build)(NSError **))
{
    dispatch_semaphore_t sem = compiler_xpc_sem();
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    NSError *err = nil;
    id obj = build(&err);
    dispatch_semaphore_signal(sem);
    if (!obj && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        for (int retry = 0; !obj && retry < 2 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "macbox_metal: compiler service interrupted; retrying %s pipeline (%d/2)\n", kind_name, retry + 1);
            usleep((useconds_t)(100000u << retry));
            err = nil;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            obj = build(&err);
            dispatch_semaphore_signal(sem);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    if (out_error) *out_error = err;
    return obj;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        u64 cthreads = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        if (cthreads > 0 && cthreads <= 1024) {
            cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
            if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (use_binary_archive()) {
            cd.binaryArchives = read_archives;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        }
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = compile_with_retry("compute", &error, ^id(NSError **e) {
                return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
            });
            if (pipeline) {
                enqueue_archive_add(ARCHIVE_KIND_COMPUTE, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                    NSError *e = nil;
                    if (![wa addComputePipelineFunctionsWithDescriptor:cd error:&e]) archive_warn(&archive_add_failures, "compute pipeline registration", wp, e.localizedDescription.UTF8String);
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        if (stats_enabled() >= 2) {
            gprof_note_cpipe(a->handle, (const uint8_t *)(uintptr_t)a->dxil, a->len,
                             a->threads_x, a->threads_y, a->threads_z);
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    uint8_t fragment_color_exports[8];
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("render", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithDescriptor:d error:e];
                    });
                    // Depth-only render pipelines (fragment == nil) trigger Apple gpuarchiver
                    // serialization failures ("expecting 'fragment' stage") and compile fast.
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_RENDER, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "render pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_MESH, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "mesh pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("geom", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_GEOM, ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "geom pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            if (upscale_producer_mode == PRODUCER_METADATA) {
                struct producer_pso_state states[8];
                for (unsigned i = 0; i < 8; ++i) {
                    states[i] = (struct producer_pso_state){
                        .blend_and_flags = producer_pso_flags(a->blend[i], a->colors[i] != 0, fragment != nil),
                        // In dual-source mode SV_Target1 becomes attachment 0's second operand.
                        .export_mask = dual && i == 1 ? 0 : a->fragment_color_exports[i],
                        .source1_mask = dual && i == 0 ? a->fragment_color_exports[1] : UINT8_MAX,
                        .dual_source = dual != 0,
                    };
                }
                objc_setAssociatedObject(pipeline, &producer_pso_key,
                    [NSData dataWithBytes:states length:sizeof(states)], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdk-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_SPATIAL_UPSCALE = 27,
    K_TEMPORAL_UPSCALE = 28,
    K_RESOLVE = 29, // src tex, src_lvl | src_slc<<16, dst tex, dst_lvl | dst_slc<<16, format (0: src), flags (bit0: depth)
    K_METALFX_INTERPOLATE = 31, // flags, color, prev_color, depth, motion, ui, output, mv_scale, jitter, dt|near, far|fov, aspect, pad
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
};
// Header bit 32 on K_BARRIER: texture-only barrier that cannot synchronize
// indirect argument buffers, so clamp look-ahead may batch across it while
// the barrier itself still executes at its exact stream position.
static const u64 K_BARRIER_NO_IND = 1ull << 32;

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, stats_off;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "#ifdef MACBOX_CLAMP_STATS\n"
    "    uint nonempty = 0, budget_zeroed = 0;\n"
    "#endif\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "#ifdef MACBOX_CLAMP_STATS\n"
    "                nonempty += costs[i] != 0;\n"
    "                budget_zeroed += costs[i] > left;\n"
    "#endif\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "#ifdef MACBOX_CLAMP_STATS\n"
    "    if (lane == 0 && r.stats_off) {\n"
    "        device uint4 *stats = (device uint4 *)(dest_base + r.stats_off);\n"
    "        stats[0] = uint4(r.records, walked, nonempty, budget_zeroed);\n"
    "    }\n"
    "#endif\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdk-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes) {
            *out_slot = i;
            return ring[i];
        }
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which setup.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "macbox_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Run ./setup.sh to sign Wine's loader, or set MACBOX_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:mfx_out];
        residency_removed++;
        os_unfair_lock_unlock(&residency_lock);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *options = nil;
        if (producer_probe_indirect) {
            options = [MTLCompileOptions new];
            options.preprocessorMacros = @{@"MACBOX_CLAMP_STATS": @1};
        }
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:options error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "macbox_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, stats_off;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "macbox_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
}

// `MACBOX_METAL_FENCES=0` (diagnostic, off by default): the stream's encoders
// signal a fence nothing waits on, so no encoder waits for the one before
// it and the GPU may overlap passes. An upper bound on what the ordering
// costs; the picture may be wrong where a pass reads what an earlier one
// wrote through untracked memory.
static id<MTLFence> scratch_fence;
static int fences_off(void)
{
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("MACBOX_METAL_FENCES");
        off = (e && e[0] == '0' && !e[1]) ? 1 : 0;
        if (off) {
            scratch_fence = [device newFence];
            fprintf(stderr, "macbox_metal: MACBOX_METAL_FENCES=0: encoders do not wait for each other (diagnostic)\n");
        }
    }
    return off;
}
// `MACBOX_METAL_BARRIERS=0` (diagnostic): the title's own barriers encode
// nothing. With MACBOX_METAL_FENCES=0 and MACBOX_METAL_SERIAL_COMPUTE=0, the
// GPU is free to run everything it is given at once.
static int barriers_off(void)
{
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("MACBOX_METAL_BARRIERS");
        off = (e && e[0] == '0' && !e[1]) ? 1 : 0;
        if (off) fprintf(stderr, "macbox_metal: MACBOX_METAL_BARRIERS=0: the title's barriers encode nothing (diagnostic)\n");
    }
    return off;
}
#define UFENCE (fences_off() ? scratch_fence : fence)
#define URFENCE (fences_off() ? scratch_fence : rfence)

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        NSMutableArray *cb_retain = nil;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        struct producer_pass traced_pass = {0};
        id<MTLBuffer> traced_visibility = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        // Compute encoder dispatch mode (`MACBOX_METAL_SERIAL_COMPUTE`):
        // - default (`pipeline`): `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier on every compute pipeline switch (both direct and
        //   indirect).
        // - `direct`: opt-in `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier only on direct compute (`K_DISPATCH`) pipeline
        //   switches, letting back-to-back indirect compute (`K_INDIRECT`)
        //   passes overlap until an explicit `K_BARRIER`.
        // - `1`: strict `MTLDispatchTypeSerial` (drains after every dispatch).
        // - `0`: full `MTLDispatchTypeConcurrent` (only explicit barriers sync).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MACBOX_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "pipeline") == 0) serial_compute = 2;
            else if (strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "0") == 0) serial_compute = 0;
            else serial_compute = 1;
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        int fwait_on = fwait_enabled(st_on);
        struct fwait_scope fwait;
        if (fwait_on) fwait = (struct fwait_scope){ .pending = FWAIT_CROSS };
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_br = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_extra_cbs = 0;
        u64 pass_w = 0, pass_h = 0;
        int depth_scratch_dirty = 0, cb_encoded = 0, sub_cb_committed = 0;
        static int tbdr_pipeline = -1;
        if (tbdr_pipeline < 0) {
            const char *v = getenv("MACBOX_METAL_TBDR_PIPELINE");
            tbdr_pipeline = (!v || strcmp(v, "0") != 0);
        }
        // Keep record limits and clamp fences by default. Modes 1 and 2 opt
        // into direct dispatch for single uncounted compute records. Mode 2
        // can split the encoder to order preceding writes.
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MACBOX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 0;
        }
        int compute_wrote_since_enc = 0;
        int ind_c_saw_barrier = 0;
        int saved_rfence_armed = rfence_armed;
        int saved_render_barrier = render_barrier_pending;
        // Command buffers split across separate submissions always serialize at entry.
        if (rfence_armed) render_barrier_pending = 1;
        int gprof_slot = -1;
        id<MTLCounterSampleBuffer> gprof_sb = (st_on >= 2) ? gprof_acquire_sb(&gprof_slot) : nil;
        MTLTimestamp gprof_min_ts = 0;
        if (gprof_sb) {
            MTLTimestamp _c = 0;
            [device sampleTimestamps:&_c gpuTimestamp:&gprof_min_ts];
        }
        struct gprof_rec gprof_recs[GPROF_MAX_RECS];
        u64 gprof_rc = 0, gprof_nsamp = 0;
        int gprof_cur = -1;
#define GPROF_TAG(bit) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].flags |= (uint16_t)(bit); } while (0)
#define GPROF_CPIPE(h) do { if (gprof_cur >= 0 && (h)) { \
            u64 _cp = gprof_recs[gprof_cur].cpipe; \
            if (_cp == 0) gprof_recs[gprof_cur].cpipe = (h); \
            else if (_cp != (h)) gprof_recs[gprof_cur].cpipe = ~0ull; \
        } } while (0)
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); } while (0)
#define FWAIT_BEGIN(kind, encoder) do { \
            if (fwait_on) fwait_begin(&fwait, (kind), (encoder) != nil, rfence_armed); \
        } while (0)
#define FWAIT_MARK(role) do { if (fwait_on) fwait_mark(&fwait, (role)); } while (0)
#define FWAIT_END() do { if (fwait_on) fwait_end(&fwait); } while (0)
#define FWAIT_HANDOFF(reason) do { if (fwait_on) fwait.pending |= (reason); } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:UFENCE]; [compute endEncoding]; FWAIT_END(); compute = nil; compute_dirty = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:UFENCE]; [blit endEncoding]; FWAIT_END(); blit = nil; depth_scratch_dirty = 0; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; }
#define END_PRODUCER_PASS(pipeline) if (traced_pass.event) { \
            u64 draws = st_draw + st_mesh + st_irc; \
            if (upscale_producer_mode == PRODUCER_METADATA) producer_count_pipeline_span(traced_pass.slot, pipeline, draws); \
            if (producer_end_pass(commands, traced_pass, (struct producer_draw_counts){st_draw, st_mesh, st_irc}, traced_visibility, scratch)) { \
                rfence_armed = 0; render_barrier_pending = 0; \
                FWAIT_HANDOFF(FWAIT_HELPER); \
            } \
            traced_pass = (struct producer_pass){0}; \
            traced_visibility = nil; \
        }
#define END_RENDER if (render) { \
            [render updateFence:URFENCE afterStages:ALL_RENDER]; [render endEncoding]; FWAIT_END(); \
            render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; rfence_armed = 1; gprof_cur = -1; \
            END_PRODUCER_PASS(cur_rpipe) \
            RESET_RENDER_CACHE(); \
        }
#define TRACE_UPSCALE_SOURCE(texture, width, height) do { \
            if (__builtin_expect(upscale_producer_mode, 0)) { \
                if (producer_matches(texture, 0, 0)) { \
                    if (upscale_producer_mode == PRODUCER_PIXELS) { END_COMPUTE END_BLIT END_RENDER } \
                    else { END_PRODUCER_PASS(cur_rpipe) } \
                    if (producer_close(commands, last_serial + 1, at)) { \
                        cb_encoded = 1; rfence_armed = 0; render_barrier_pending = 0; \
                        FWAIT_HANDOFF(FWAIT_HELPER); \
                    } \
                } \
                producer_arm(texture, width, height, last_serial + 1); \
            } \
        } while (0)
#define COMPUTE if (!compute) { END_BLIT END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 0, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
                gprof_cur = -1; \
            } \
            [compute waitForFence:fence]; if (rfence_armed) [compute waitForFence:rfence]; FWAIT_BEGIN(FWAIT_COMPUTE, compute); st_cenc++; cb_encoded = 1; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 2, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                blit = [commands blitCommandEncoder]; \
                gprof_cur = -1; \
            } \
            [blit waitForFence:fence]; if (rfence_armed) [blit waitForFence:rfence]; FWAIT_BEGIN(FWAIT_BLIT, blit); st_benc++; cb_encoded = 1; }
#define FLUSH_RESIDENCY() do { \
            os_unfair_lock_lock(&residency_lock); \
            if (residency_added) { \
                u64 _r0 = st_on ? now_ns() : 0; \
                [residency commit]; \
                if (st_on) st_rcom_ns += now_ns() - _r0; \
                residency_added = 0; \
                residency_removed = 0; \
                st_rcom++; \
            } \
            os_unfair_lock_unlock(&residency_lock); \
        } while (0)
#define FLUSH_PRE_MFX() do { \
            if (render || rfence_armed) { BLIT END_BLIT } \
            else { END_COMPUTE END_BLIT END_RENDER } \
            FLUSH_RESIDENCY(); \
            if (cb_encoded) { \
                id<MTLCommandBuffer> _pre_cb = commands; \
                u64 _pre_ser = last_serial + 1; \
                [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                    if (done.status == MTLCommandBufferStatusError && error_word) { \
                        atomic_fetch_add(error_word, 1); \
                        report_error(done, _pre_ser); \
                    } \
                    if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) { \
                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9); \
                        atomic_fetch_add(gpu_word, cb_ns); \
                        if (gprof_sb) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns); \
                        if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime); \
                    } \
                }]; \
                [_pre_cb commit]; \
                if (fwait_on) fwait_publish(&fwait); \
                FWAIT_HANDOFF(FWAIT_CROSS); \
                commands = [queue commandBufferWithUnretainedReferences]; \
                cb_encoded = 0; \
                sub_cb_committed = 1; \
                st_extra_cbs++; \
            } \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) {
                        sync_depth_run_bytes = 0;
                        sync_depth_run_count = 0;
                    }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            }
            if (!is_write_sdepth) {
                sync_depth_run_bytes = 0;
                sync_depth_run_count = 0;
            }
            i += l;
        }
        static u64 rect_ring_serial[16], depth_ring_serial[16];
        static __strong id<MTLBuffer> rect_ring_buf[16], depth_ring_buf[16];
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        u64 clamp_stats_base = 0;
        if (producer_probe_indirect && scratch_bytes < UINT32_MAX && indirect <= (UINT32_MAX - scratch_bytes) / 16) {
            clamp_stats_base = scratch_bytes;
            scratch_bytes += 16 * indirect;
        }
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) ? event.signaledValue : 0;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, 16, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, 16, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        u64 at = 0;
        int ok = 1;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    if (direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1]) {
                        if (direct_ind_c == 2 && compute_wrote_since_enc && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8]))) {
                            END_COMPUTE
                            COMPUTE
                        } else if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            st_bc_imp++;
                            compute_dirty = 0;
                        }
                        if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[8]) { END_COMPUTE COMPUTE }
                        st_icu1++;
                        if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; if (st_on >= 3 && !compute.label) compute.label = gprof_cpipe_label(o[8]); }
                        if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                            else [compute setBufferOffset:toff atIndex:2];
                        } else {
                            [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                            cur_ctlab = 0;
                        }
                        [compute dispatchThreadgroupsWithIndirectBuffer:OBJ(o[1]) indirectBufferOffset:o[2]
                                                  threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        FWAIT_MARK(FWAIT_TITLE | FWAIT_INDIRECT);
                        GPROF_TAG(1);
                        GPROF_CPIPE(o[8]);
                        st_icc += 1;
                        compute_dirty = 1;
                        compute_wrote_since_enc = 1;
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs across barrier-free compute dispatches,
                        // texture-only barriers (K_BARRIER_NO_IND), and texture-only UAV clears,
                        // cutting redundant clamp + MTLFence compute encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if ((skind == K_DISPATCH && sl == 12)
                                       || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                       || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                // Cannot modify indirect argument buffers: safe to look past.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            .stats_off = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if ((skind == K_DISPATCH && sl == 12)
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                    // Cannot modify indirect argument buffers: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            FWAIT_MARK(FWAIT_AUX);
                            GPROF_TAG(2);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[8]) { END_COMPUTE COMPUTE }
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        st_bc_imp++;
                        compute_dirty = 0;
                    }
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; if (st_on >= 3 && !compute.label) compute.label = gprof_cpipe_label(o[8]); }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    FWAIT_MARK(FWAIT_TITLE | FWAIT_INDIRECT);
                    GPROF_TAG(1);
                    GPROF_CPIPE(o[8]);
                    st_icc += records;
                    compute_dirty = 1;
                    compute_wrote_since_enc = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                st_irc += records;
                // These are the queued record counts. GPU count buffers and
                // clamp rules can leave some records empty at execution time.
                if (__builtin_expect(traced_pass.event != 0, 0) && o[0] < 6)
                    traced_pass.indirect_by_kind[o[0]] += records;
                if (__builtin_expect(producer_probe_indirect, 0) && traced_pass.sample
                    && traced_pass.indirect_jobs < PRODUCER_INDIRECT_JOBS && o[0] < 6) {
                    unsigned sampled = (unsigned)MIN(records, PRODUCER_INDIRECT_RECORDS_PER_JOB);
                    NSUInteger bytes = sampled * (o[0] >= 4 ? 32 : 20);
                    if (off <= scratch.length && bytes <= scratch.length - off) {
                        traced_pass.jobs[traced_pass.indirect_jobs++] =
                            (struct producer_indirect_job){
                                off, clamp_stats_base ? clamp_stats_base + k * 16 : 0, sampled, (unsigned)o[0],
                            };
                    }
                }
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    FWAIT_MARK(FWAIT_TITLE | FWAIT_INDIRECT);
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                }
                FWAIT_MARK(FWAIT_TITLE | FWAIT_INDIRECT);
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                if (st_on >= 3 && compute && cur_cpipe && cur_cpipe != o[0]) { END_COMPUTE }
                COMPUTE
                if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc_imp++;
                    compute_dirty = 0;
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; if (st_on >= 3 && !compute.label) compute.label = gprof_cpipe_label(o[0]); }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                FWAIT_MARK(FWAIT_TITLE);
                GPROF_TAG(1);
                GPROF_CPIPE(o[0]);
                st_disp++;
                compute_dirty = 1;
                compute_wrote_since_enc = 1;
                break;
            case K_BARRIER:
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                if (fwait_on) fwait_declare(&fwait);
                if (compute && compute_dirty && !barriers_off()) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc++;
                    compute_dirty = 0;
                }
                if (compute && (header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                if (render && render_dirty && !barriers_off()) {
                    [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                       afterStages:ALL_RENDER
                                      beforeStages:ALL_RENDER];
                    st_br++;
                    render_dirty = 0;
                }
                if (rfence_armed) render_barrier_pending = 1;
                END_BLIT
                break;
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                FWAIT_MARK(FWAIT_AUX);
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                FWAIT_MARK(FWAIT_AUX);
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                END_BLIT
                END_RENDER
                // Hoist indirect-draw clamping across all consecutive barrier-free render
                // passes (no intervening K_BARRIER / compute / blit), avoiding redundant
                // RENDER -> COMPUTE(clamp) -> RENDER pipeline drains between back-to-back
                // render passes and keeping TBDR vertex/fragment overlap intact.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                            // Barrier-free render pass or texture-only barrier: safe to hoist clamps across.
                        } else {
                            break;
                        }
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        .stats_off = clamp_stats_base ? (uint32_t)(clamp_stats_base + k * 16) : 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                       || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                                // Keep scanning the same render-pass region.
                            } else {
                                break;
                            }
                            i += l;
                        }
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        FWAIT_MARK(FWAIT_AUX);
                        GPROF_TAG(2);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                            FWAIT_MARK(FWAIT_AUX);
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        FWAIT_MARK(FWAIT_AUX);
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = MTLClearColorMake(as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32));
                    if (__builtin_expect(upscale_producer_mode, 0) && !traced_pass.event
                        && producer_matches(ct, d.level, d.slice)) {
                        traced_pass = producer_prepare_pass(d, (unsigned)i, last_serial + 1, at,
                                                            (struct producer_draw_counts){st_draw, st_mesh, st_irc});
                        if (traced_pass.sample) {
                            traced_visibility = [device newBufferWithLength:sizeof(u64) options:MTLResourceStorageModeShared];
                            if (traced_visibility) {
                                memset(traced_visibility.contents, 0, sizeof(u64));
                                pass.visibilityResultBuffer = traced_visibility;
                            }
                        }
                    }
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                int has_color_att = 0;
                for (int ci = 0; ci < 8; ci++) {
                    if (o[5 * ci]) { has_color_att = 1; break; }
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_cur = (int)gprof_rc;
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)o[48], .rh = (uint16_t)o[49], .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else {
                    gprof_cur = -1;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                if (traced_visibility) [render setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:0];
                st_renc++;
                cb_encoded = 1;
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) {
                    if (render_barrier_pending || !tbdr_pipeline) {
                        [render waitForFence:rfence beforeStages:ALL_RENDER];
                        render_barrier_pending = 0;
                    } else {
                        [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                        st_rpipe++;
                    }
                }
                FWAIT_BEGIN(FWAIT_RENDER, render);
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) {
                    if (traced_pass.event && upscale_producer_mode == PRODUCER_METADATA)
                        producer_count_pipeline_span(traced_pass.slot, cur_rpipe, st_draw + st_mesh + st_irc);
                    [render setRenderPipelineState:OBJ(o[0])];
                    cur_rpipe = o[0];
                }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 vn = o[0];
                if (cur_vp_n == vn && memcmp(cur_vp, o + 1, vn * 3 * sizeof(u64)) == 0) break;
                cur_vp_n = vn;
                memcpy(cur_vp, o + 1, vn * 3 * sizeof(u64));
                MTLViewport v[16];
                for (u64 i = 0; i < vn; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 sn = o[0];
                if (cur_sc_n == sn && memcmp(cur_sc, o + 1, sn * 2 * sizeof(u64)) == 0) break;
                cur_sc_n = sn;
                memcpy(cur_sc, o + 1, sn * 2 * sizeof(u64));
                MTLScissorRect r[16];
                for (u64 i = 0; i < sn; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                FWAIT_MARK(FWAIT_TITLE);
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                FWAIT_MARK(FWAIT_TITLE);
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])];
                FWAIT_MARK(FWAIT_AUX);
                if (__builtin_expect(upscale_producer_mode, 0))
                    producer_note("upload", OBJ(o[4]), o[5], o[6], last_serial + 1, at);
                break;
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                FWAIT_MARK(FWAIT_AUX);
                if (__builtin_expect(upscale_producer_mode, 0))
                    producer_note("copy", OBJ(o[9]), o[11], o[10], last_serial + 1, at);
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]];
                FWAIT_MARK(FWAIT_AUX);
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 32 && cur_vb_set[slot] && cur_vb_buf[slot] == b[1]
                        && cur_vb_off[slot] == b[2] && cur_vb_str[slot] == b[3]) {
                        continue;
                    }
                    if (slot < 32) {
                        cur_vb_set[slot] = 1;
                        cur_vb_buf[slot] = b[1];
                        cur_vb_off[slot] = b[2];
                        cur_vb_str[slot] = b[3];
                    }
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + slot];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                FWAIT_MARK(FWAIT_TITLE);
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                FWAIT_MARK(FWAIT_TITLE);
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], dw = o[3], dh = o[4];
                if (mode == 1 || mode == 3 || mode == 5) {
                    if (!o[1] || !o[2] || !dw || !dh) break;
                    st_sdepth++;
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    COMPUTE
                    if (compute_dirty) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                    }
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((dw + 7) / 8, (dh + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    FWAIT_MARK(FWAIT_AUX);
                    GPROF_TAG(4);
                    int next_read_sync = 0;
                    if (at + len < a->words) {
                        const u64 *nc = w + at + len;
                        u64 nh = nc[0];
                        if ((nh & 0xffff) == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            next_read_sync = (nm == 1 || nm == 3 || nm == 5);
                        }
                    }
                    if (!next_read_sync) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: batch consecutive write-syncs
                    // (e.g. 6-slice shadow cubemaps) into disjoint `depth_scratch` offsets
                    // so all source reads and all depth writes each share one encoder.
                    struct dsync_item {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off;
                        MTLBlitOption bopt;
                        int upgraded;
                    };
                    struct dsync_item items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0, any_native = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 sh = w[run_end], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || run_end + slen > a->words) break;
                        const u64 *so = w + run_end + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) {
                            run_end += slen;
                            continue;
                        }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]);
                        __unsafe_unretained id<MTLTexture> dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                        NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                        NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = MTLBlitOptionNone;
                        if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                            bopt = (sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                        }
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * shh;
                        u64 aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        items[n_items++] = (struct dsync_item){
                            .sv = sv, .st = st, .dt = dt,
                            .sl = sl, .ss = ss, .dl = dl, .ds = ds,
                            .dw = sw, .dh = shh, .bpr = bpr, .bytes = bytes, .off = run_off,
                            .bopt = bopt, .upgraded = upgraded,
                        };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1;
                        else any_native = 1;
                        st_sdepth++;
                        run_end += slen;
                    }
                    if (n_items > 0) {
                        __unsafe_unretained id<MTLComputePipelineState> sp_up = any_upgraded ? sync_depth_pipeline(0) : nil;
                        if (any_upgraded && sp_up) {
                            COMPUTE
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            [compute setComputePipelineState:sp_up];
                            RESET_COMPUTE_CACHE();
                            for (u64 k = 0; k < n_items; k++) {
                                if (!items[k].upgraded) continue;
                                uint32_t stride = (uint32_t)(items[k].bpr / 4);
                                [compute setTexture:items[k].sv atIndex:0];
                                [compute setBuffer:depth_scratch offset:items[k].off atIndex:0];
                                [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                                [compute dispatchThreadgroups:MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                FWAIT_MARK(FWAIT_AUX);
                            }
                            GPROF_TAG(4);
                            compute_dirty = 1;
                        }
                        if (any_native) {
                            if (blit && depth_scratch_dirty) {
                                END_BLIT
                            }
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded) continue;
                                [blit copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                             toBuffer:depth_scratch destinationOffset:items[k].off
                                 destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                                FWAIT_MARK(FWAIT_AUX);
                            }
                            // Separate write and read on the untracked scratch buffer via a fence.
                            END_BLIT
                        }
                        if (any_native || sp_up) {
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && !sp_up) continue;
                                [blit copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                   sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                          sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                           toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                   destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                                FWAIT_MARK(FWAIT_AUX);
                            }
                            depth_scratch_dirty = 1;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                TRACE_UPSCALE_SOURCE(src_tex, sizes[0], sizes[1]);
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                FWAIT_MARK(FWAIT_AUX);
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                GPROF_TAG(4);
                compute_dirty = 0;
                if (upscale_probe_due(PROBE_BILINEAR)) {
                    END_COMPUTE
                    upscale_probe(commands, "bilinear upscale", last_serial + 1,
                                  src_view, sizes[0], sizes[1], dst_tex, sizes[2], sizes[3], dst_rgb9e5);
                    FWAIT_HANDOFF(FWAIT_HELPER);
                }
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 15) { ok = 0; break; }
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                static float env_j_sign_x = 1.0f, env_j_sign_y = 1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("MACBOX_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *js = getenv("MACBOX_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("MACBOX_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                TRACE_UPSCALE_SOURCE(color_tex, in_w, in_h);
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    int auto_exp = ((uflags & 0x20ull) != 0) || !exp_tex;
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, dyn_res);
                        } else {
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((color_view.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = nil;
                            if (!auto_exp && exp_tex) {
                                if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                    exp_r16 = exp_tex;
                                } else {
                                    exp_r16 = ensure_mfx_exp();
                                    id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                    if (exp_r16 && ep) {
                                        COMPUTE
                                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                        [compute setComputePipelineState:ep];
                                        RESET_COMPUTE_CACHE();
                                        [compute setTexture:exp_tex atIndex:0];
                                        [compute setTexture:exp_r16 atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        FWAIT_MARK(FWAIT_AUX);
                                        compute_dirty = 1;
                                    }
                                }
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = color_view;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = fence;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            if (upscale_probe_due(PROBE_TEMPORAL))
                                upscale_probe(mfx_cb, "temporal upscale", last_serial + 1,
                                              color_view, in_w, in_h, out_tex, out_w, out_h, 0);
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_err_said;
                                    if (atomic_fetch_add(&mfx_err_said, 1) < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            [mfx_cb commit];
                            FWAIT_HANDOFF(FWAIT_CROSS | FWAIT_HELPER);
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                FWAIT_MARK(FWAIT_AUX);
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Snapshot exact depth (as R32Float) and motion vectors for live
                // MetalFX Frame Interpolation (`MACBOX_METALFX_FG=1`) before later
                // passes can reuse or clear those transient textures. Keep the largest
                // viewport snapshot per frame so smaller secondary passes don't clobber it.
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex
                    && depth_tex.width == motion_tex.width && depth_tex.height == motion_tex.height
                    && depth_tex.width >= 64 && depth_tex.height >= 64) {
                    NSUInteger sw = depth_tex.width, sh = depth_tex.height;
                    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
                    if (!snap_active || (u64)sw * (u64)sh >= (u64)fg_snap_w * (u64)fg_snap_h) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> snap_d = mfx_ensure_private_tex(
                            &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
                            sw, sh, MTLPixelFormatR32Float,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                        id<MTLTexture> snap_m = mfx_ensure_private_tex(
                            &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
                            sw, sh, motion_tex.pixelFormat, MTLTextureUsageShaderRead, cb_retain);
                        if (snap_d && snap_m) {
                            int d_ok = 0;
                            if (depth_tex.pixelFormat == MTLPixelFormatR32Float) {
                                BLIT
                                [blit copyFromTexture:depth_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1)
                                            toTexture:snap_d destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                FWAIT_MARK(FWAIT_AUX);
                                d_ok = 1;
                            } else if ((depth_tex.usage & MTLTextureUsageShaderRead) != 0
                                       && mfx_is_depth_format(depth_tex.pixelFormat)) {
                                id<MTLComputePipelineState> dpso = mfx_depth_r32f_pipeline();
                                if (dpso) {
                                    COMPUTE
                                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                    [compute setComputePipelineState:dpso];
                                    RESET_COMPUTE_CACHE();
                                    [compute setTexture:depth_tex atIndex:0];
                                    [compute setTexture:snap_d atIndex:1];
                                    [compute dispatchThreadgroups:MTLSizeMake((sw + 15) / 16, (sh + 15) / 16, 1)
                                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                    FWAIT_MARK(FWAIT_AUX);
                                    compute_dirty = 1;
                                    d_ok = 1;
                                }
                            }
                            if (d_ok) {
                                BLIT
                                [blit copyFromTexture:motion_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1)
                                            toTexture:snap_m destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                FWAIT_MARK(FWAIT_AUX);
                                fg_snap_w = sw;
                                fg_snap_h = sh;
                                fg_snap_mv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                                fg_snap_mv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                                fg_snap_depth_rev = (uflags & 0x8ull) != 0 ? 1 : 0;
                                fg_snap_reset = reset ? 1 : 0;
                                if (fg_provenance_enabled()) {
                                    struct fg_snapshot_provenance p = {0};
                                    if (blit) {
                                        p.token = o[13]; // Reserved in uninstrumented streams (zero).
                                        p.serial = last_serial + 1;
                                        p.word = at;
                                        p.output = producer_base_texture(dst_tex, &p.level, &p.slice);
                                    }
                                    fg_snap_provenance = p;
                                }
                                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
                            }
                        }
                    }
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            if (upscale_probe_due(PROBE_SPATIAL))
                                upscale_probe(mfx_cb, "spatial upscale", last_serial + 1,
                                              color_view, in_w, in_h, out_tex, out_w, out_h, 0);
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            [mfx_cb commit];
                            FWAIT_HANDOFF(FWAIT_CROSS | FWAIT_HELPER);
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                FWAIT_MARK(FWAIT_AUX);
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    FWAIT_MARK(FWAIT_AUX);
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    GPROF_TAG(4);
                    compute_dirty = 0;
                    if (upscale_probe_due(PROBE_BILINEAR)) {
                        END_COMPUTE
                        upscale_probe(commands, "bilinear upscale", last_serial + 1,
                                      color_view, in_w, in_h, dst_tex, out_w, out_h, dst_rgb9e5);
                        FWAIT_HANDOFF(FWAIT_HELPER);
                    }
                }
                break;
            }
            case K_METALFX_INTERPOLATE: {
                if (len != 14) { ok = 0; break; }
                id<MTLTexture> color_t = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> out_t = o[6] ? OBJ(o[6]) : nil;
                if (!color_t || !out_t) { ok = 0; break; }
                int encoded = 0;
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    u64 fg_flags = o[0];
                    int reset_hist = (fg_flags & 1u) != 0;
                    int depth_rev = ((fg_flags >> 1) & 1u) != 0;
                    int ui_comp = ((fg_flags >> 2) & 1u) != 0;
                    id<MTLTexture> prev_t = o[2] ? OBJ(o[2]) : nil;
                    id<MTLTexture> depth_t = o[3] ? OBJ(o[3]) : nil;
                    id<MTLTexture> motion_t = o[4] ? OBJ(o[4]) : nil;
                    id<MTLTexture> ui_t = o[5] ? OBJ(o[5]) : nil;
                    if (mfx_fg_ok && prev_t && depth_t && motion_t
                        && prev_t.width == color_t.width && prev_t.height == color_t.height
                        && prev_t.pixelFormat == color_t.pixelFormat
                        && motion_t.width == depth_t.width && motion_t.height == depth_t.height
                        && out_t.storageMode == MTLStorageModePrivate) {
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, depth_t.pixelFormat, motion_t.pixelFormat,
                            uifmt, out_t.pixelFormat,
                            depth_t.width, depth_t.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (depth_t.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (motion_t.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            FLUSH_PRE_MFX();
                            fg.colorTexture = color_t;
                            fg.prevColorTexture = prev_t;
                            fg.depthTexture = depth_t;
                            fg.motionTexture = motion_t;
                            if (ui_t) {
                                fg.uiTexture = ui_t;
                                fg.uiTextureComposited = ui_comp ? YES : NO;
                            } else {
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                            }
                            fg.outputTexture = out_t;
                            fg.motionVectorScaleX = as_float(o[7] & 0xffffffffu);
                            fg.motionVectorScaleY = as_float(o[7] >> 32);
                            fg.jitterOffsetX = as_float(o[8] & 0xffffffffu);
                            fg.jitterOffsetY = as_float(o[8] >> 32);
                            float dt = as_float(o[9] & 0xffffffffu);
                            float near_p = as_float(o[9] >> 32);
                            float far_p = as_float(o[10] & 0xffffffffu);
                            float fov = as_float(o[10] >> 32);
                            float aspect = as_float(o[11] & 0xffffffffu);
                            fg.deltaTime = dt > 0.0f ? dt : (1.0f / 30.0f);
                            fg.nearPlane = near_p > 0.0f ? near_p : 0.1f;
                            fg.farPlane = far_p > 0.0f ? far_p : 1000.0f;
                            fg.fieldOfView = fov > 0.0f ? fov : 60.0f;
                            fg.aspectRatio = aspect > 0.0f ? aspect : ((float)out_t.width / (float)out_t.height);
                            fg.shouldResetHistory = reset_hist ? YES : NO;
                            fg.depthReversed = depth_rev ? YES : NO;
                            fg.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [fg encodeToCommandBuffer:mfx_cb];
                            fg.colorTexture = nil;
                            fg.prevColorTexture = nil;
                            fg.depthTexture = nil;
                            fg.motionTexture = nil;
                            fg.uiTexture = nil;
                            fg.outputTexture = nil;
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                (void)fg;
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 fg_err_said;
                                    if (atomic_fetch_add(&fg_err_said, 1) < 8) {
                                        say_memory("a MetalFX frame interpolator GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX frame interpolator failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            [mfx_cb commit];
                            FWAIT_HANDOFF(FWAIT_CROSS | FWAIT_HELPER);
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            encoded = 1;
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        BLIT
                        [blit copyFromTexture:color_t sourceSlice:0 sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                    toTexture:out_t destinationSlice:0 destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                        FWAIT_MARK(FWAIT_AUX);
                    } else {
                        ok = 0;
                    }
                }
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    FWAIT_MARK(FWAIT_AUX);
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        FWAIT_MARK(FWAIT_AUX);
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        FWAIT_MARK(FWAIT_AUX);
                    }
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                    if (__builtin_expect(upscale_producer_mode, 0) && mode <= 3)
                        producer_note("clear_uav", OBJ(o[1]), 0, 0, last_serial + 1, at);
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 32) cur_vb_set[rslot] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                END_COMPUTE
                END_BLIT
                END_RENDER
                id<MTLTexture> src_t = OBJ(o[0]);
                id<MTLTexture> dst_t = OBJ(o[2]);
                NSUInteger slvl = (NSUInteger)(o[1] & 0xffff), sslc = (NSUInteger)((o[1] >> 16) & 0xffff);
                NSUInteger dlvl = (NSUInteger)(o[3] & 0xffff), dslc = (NSUInteger)((o[3] >> 16) & 0xffff);
                if (slvl >= src_t.mipmapLevelCount || sslc >= src_t.arrayLength
                    || dlvl >= dst_t.mipmapLevelCount || dslc >= dst_t.arrayLength) break;
                NSUInteger sw = src_t.width >> slvl; if (!sw) sw = 1;
                NSUInteger sh = src_t.height >> slvl; if (!sh) sh = 1;
                NSUInteger dw = dst_t.width >> dlvl; if (!dw) dw = 1;
                NSUInteger dh = dst_t.height >> dlvl; if (!dh) dh = 1;
                if (src_t.sampleCount <= 1) {
                    id<MTLTexture> copy_src = src_t;
                    if (src_t.pixelFormat != dst_t.pixelFormat) {
                        if (src_t.usage & MTLTextureUsagePixelFormatView) {
                            id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                            if (!v) break;
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            copy_src = v;
                        } else {
                            break;
                        }
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    FWAIT_MARK(FWAIT_AUX);
                    GPROF_TAG(2);
                    if (__builtin_expect(upscale_producer_mode, 0))
                        producer_note("resolve_copy", dst_t, dlvl, dslc, last_serial + 1, at);
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        src_v = v;
                    } else {
                        fmt = src_t.pixelFormat;
                    }
                } else {
                    fmt = src_t.pixelFormat;
                }
                id<MTLTexture> tmp_t = nil;
                id<MTLTexture> blit_src = nil;
                id<MTLTexture> target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            target_dst = v;
                        } else {
                            direct_ok = 0;
                        }
                    } else {
                        direct_ok = 0;
                    }
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                                  width:sw height:sh mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead
                        | (dst_t.pixelFormat != fmt ? MTLTextureUsagePixelFormatView : 0);
                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    tmp_t = [device newTextureWithDescriptor:td];
                    if (!tmp_t) break;
                    blit_src = tmp_t;
                    if (dst_t.pixelFormat != fmt) {
                        id<MTLTexture> v = [tmp_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                        if (!v) break;
                        blit_src = v;
                    }
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:tmp_t];
                    if (blit_src != tmp_t) [cb_retain addObject:blit_src];
                    target_dst = tmp_t;
                    target_lvl = 0;
                    target_slc = 0;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v;
                    rpd.depthAttachment.level = slvl;
                    rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst;
                    rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v;
                    rpd.colorAttachments[0].level = slvl;
                    rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst;
                    rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(o[5] & 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)sw, .rh = (uint16_t)sh,
                    };
                    gprof_nsamp += 4;
                }
                id<MTLRenderCommandEncoder> renc = [commands renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                [renc waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) [renc waitForFence:rfence beforeStages:ALL_RENDER];
                FWAIT_BEGIN(FWAIT_RENDER, renc);
                FWAIT_MARK(FWAIT_AUX);
                [renc updateFence:fence afterStages:ALL_RENDER];
                [renc endEncoding];
                FWAIT_END();
                rfence_armed = 0;
                render_barrier_pending = 0;
                st_renc++;
                cb_encoded = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:blit_src sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    FWAIT_MARK(FWAIT_AUX);
                    GPROF_TAG(2);
                }
                if (__builtin_expect(upscale_producer_mode, 0))
                    producer_note("resolve", dst_t, dlvl, dslc, last_serial + 1, at);
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        free(clamped_at);
        free(rect_offs);
#undef GPROF_CPIPE
#undef GPROF_TAG
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef FWAIT_BEGIN
#undef FWAIT_MARK
#undef FWAIT_END
#undef FWAIT_HANDOFF
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef END_PRODUCER_PASS
#undef TRACE_UPSCALE_SOURCE
#undef FLUSH_PRE_MFX
#undef FLUSH_RESIDENCY
#undef COMPUTE
#undef BLIT
        if (!ok) {
            if (fg_provenance_enabled() && fg_snap_provenance.serial == last_serial + 1)
                fg_snap_provenance = (struct fg_snapshot_provenance){0};
            if (!sub_cb_committed) {
                rfence_armed = saved_rfence_armed;
                render_barrier_pending = saved_render_barrier;
            }
            if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) {
            u64 r0 = st_on ? now_ns() : 0;
            [residency commit];
            if (st_on) st_rcom_ns += now_ns() - r0;
            residency_added = 0;
            residency_removed = 0;
            st_rcom++;
        }
        os_unfair_lock_unlock(&residency_lock);
        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_c_imp += st_bc_imp;
            gstats.barriers_r += st_br;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.enc_cpu_ns += now_ns() - st_enc_t0;
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        struct gprof_rec *recs_heap = NULL;
        if (gprof_sb && gprof_rc > 0 && gprof_nsamp > 0) {
            recs_heap = malloc(gprof_rc * sizeof(struct gprof_rec));
            if (recs_heap) memcpy(recs_heap, gprof_recs, gprof_rc * sizeof(struct gprof_rec));
        }
        if (gprof_slot >= 0 && !recs_heap) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        u64 recs_count = recs_heap ? gprof_rc : 0;
        u64 nsamp_cap = recs_heap ? gprof_nsamp : 0;
        [commands encodeSignalEvent:event value:serial];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, depth-sync, and transient view objects alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)cb_retain;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (gprof_sb && recs_heap) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
            }
            if (gprof_sb && recs_heap) {
                if (done.status == MTLCommandBufferStatusCompleted && nsamp_cap > 0) {
                    NSData *resolved = [gprof_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nsamp_cap)];
                    if (resolved && resolved.length >= nsamp_cap * sizeof(MTLCounterResultTimestamp)) {
                        const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                        u64 loc[GPROF_BUCKETS] = {0};
                        struct gprof_chot lchot[256];
                        struct gprof_rhot lrhot[32];
                        u64 lcn = 0, lrn = 0;
                        for (u64 ri = 0; ri < recs_count; ri++) {
                            struct gprof_rec rec = recs_heap[ri];
                            if (rec.kind == 0) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    u64 dt = a1 - a0;
                                    int b = GPROF_COMP_AUX;
                                    if ((rec.flags & 3) == 3) b = GPROF_COMP_MIX;
                                    else if (rec.flags & 1) b = GPROF_COMP_TITLE;
                                    else if (rec.flags & 2) b = GPROF_COMP_CLAMP;
                                    loc[b] += dt;
                                    if (rec.cpipe) {
                                        u64 found = lcn;
                                        for (u64 ci = 0; ci < lcn; ci++) if (lchot[ci].cpipe == rec.cpipe) { found = ci; break; }
                                        if (found < lcn) { lchot[found].ticks += dt; lchot[found].encs++; }
                                        else if (lcn < 256) lchot[lcn++] = (struct gprof_chot){ rec.cpipe, dt, 1 };
                                    }
                                }
                            } else if (rec.kind == 1) {
                                u64 v0 = ts[rec.s0].timestamp, v1 = ts[rec.s1].timestamp;
                                u64 f0 = ts[rec.s2].timestamp, f1 = ts[rec.s3].timestamp;
                                int v_ok = (v0 != 0 && v1 != 0 && v0 != MTLCounterErrorValue && v1 != MTLCounterErrorValue
                                            && v0 >= gprof_min_ts && v1 >= v0);
                                int f_ok = (f0 != 0 && f1 != 0 && f0 != MTLCounterErrorValue && f1 != MTLCounterErrorValue
                                            && f0 >= gprof_min_ts && f1 >= f0);
                                if (v_ok) loc[GPROF_REND_VTX] += (v1 - v0);
                                if (f_ok) loc[GPROF_REND_FRAG] += (f1 - f0);
                                u64 span = 0;
                                if (v_ok && f_ok) {
                                    u64 lo = v0 < f0 ? v0 : f0;
                                    u64 hi = v1 > f1 ? v1 : f1;
                                    if (hi >= lo) span = hi - lo;
                                } else if (v_ok) span = v1 - v0;
                                else if (f_ok) span = f1 - f0;
                                uint16_t d_only = (uint16_t)(rec.flags & 1);
                                loc[d_only ? GPROF_REND_DEPTH : GPROF_REND_COLOR] += span;
                                if (span && rec.rw && rec.rh) {
                                    u64 found = lrn;
                                    for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                        if (lrhot[ri2].w == rec.rw && lrhot[ri2].h == rec.rh && lrhot[ri2].depth_only == d_only) {
                                            found = ri2; break;
                                        }
                                    }
                                    if (found < lrn) { lrhot[found].ticks += span; lrhot[found].encs++; }
                                    else if (lrn < 32) lrhot[lrn++] = (struct gprof_rhot){ rec.rw, rec.rh, d_only, span, 1 };
                                }
                            } else if (rec.kind == 2) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    loc[(rec.flags & 1) ? GPROF_BLIT_SDEPTH : GPROF_BLIT_OTHER] += (a1 - a0);
                                }
                            }
                        }
                        for (int b = 0; b < GPROF_CB_WALL_NS; b++) {
                            if (loc[b]) atomic_fetch_add(&gprof_accum[b], loc[b]);
                        }
                        if (lcn || lrn) {
                            os_unfair_lock_lock(&gprof_hot_lock);
                            for (u64 ci = 0; ci < lcn; ci++) {
                                u64 f2 = gprof_chot_n;
                                for (u64 g = 0; g < gprof_chot_n; g++) if (gprof_chot_tab[g].cpipe == lchot[ci].cpipe) { f2 = g; break; }
                                if (f2 < gprof_chot_n) { gprof_chot_tab[f2].ticks += lchot[ci].ticks; gprof_chot_tab[f2].encs += lchot[ci].encs; }
                                else if (gprof_chot_n < 512) gprof_chot_tab[gprof_chot_n++] = lchot[ci];
                            }
                            for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                u64 f2 = gprof_rhot_n;
                                for (u64 g = 0; g < gprof_rhot_n; g++) {
                                    if (gprof_rhot_tab[g].w == lrhot[ri2].w && gprof_rhot_tab[g].h == lrhot[ri2].h && gprof_rhot_tab[g].depth_only == lrhot[ri2].depth_only) {
                                        f2 = g; break;
                                    }
                                }
                                if (f2 < gprof_rhot_n) { gprof_rhot_tab[f2].ticks += lrhot[ri2].ticks; gprof_rhot_tab[f2].encs += lrhot[ri2].encs; }
                                else if (gprof_rhot_n < 64) gprof_rhot_tab[gprof_rhot_n++] = lrhot[ri2];
                            }
                            os_unfair_lock_unlock(&gprof_hot_lock);
                        }
                    }
                }
                free(recs_heap);
                if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        [commands commit];
        if (fwait_on) fwait_publish(&fwait);
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_BYTES = 32ull << 20;
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            u64 sz = (u64)eh.allocatedSize;
            atomic_fetch_sub(cnt_p, 1);
            atomic_fetch_sub(bytes_p, sz);
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:eh];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

static void prune_empty_tex_heaps(void)
{
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, 2, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(rt_heaps, 1, &res_rh_cnt, &res_rh_bytes);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : TEX_HEAP_BYTES;
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        prune_heap_pool_locked(pool, is_rt ? 1 : 2, is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) {
            make_resident(t);
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES = 256ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed unless
// `flags & 1`, for overwrite-only staging/copy buffers) for backing a
// physical-page section or staging chunk, made resident (directly or via its heap).
struct new_buffer_args { u64 len, flags, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal; skip
            // zero-fill when the caller will overwrite all bytes (`flags & 1`).
            if ((a->flags & 1) == 0) {
                memset(b.contents, 0, a->len);
            }
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: the pipeline archive's counters; with `flush`, first waits for queued
// registrations and writes the shard if it changed.
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures; };
static NTSTATUS archive_stats(void *p)
{
    struct archive_stats_args *a = p;
    if (a->flush && archive_save_queue) {
        dispatch_sync(archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
        });
    }
    a->enabled = archive_write_enabled();
    a->hits = atomic_load(&archive_hits);
    a->misses = atomic_load(&archive_misses);
    a->shards_loaded = atomic_load(&archive_shards_loaded);
    a->shards_written = atomic_load(&archive_shards_written);
    a->add_failures = atomic_load(&archive_add_failures);
    a->save_failures = atomic_load(&archive_save_failures);
    a->rename_failures = atomic_load(&archive_rename_failures);
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    archive_stats,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   macbox_metal.so to. MacBox finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
