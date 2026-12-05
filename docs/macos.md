# MacBox GDK on Apple Silicon macOS

MacBox GDK runs Xbox Series X|S (GDK) executables on Apple Silicon Macs under Rosetta 2 + patched x86_64 CrossOver Wine, translating D3D12.X directly to **Apple Metal** (`MACBOX_GPU=metal`) or via Apple's D3DMetal (`MACBOX_GPU=d3d12`).

## Setup

Run `./setup.sh` from the repository root on macOS 15+ (Apple Silicon):
1. Installs required build tools via Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support and the compatibility patches in `tools/macos/patches/` (virtual-memory fixes, `NtQueryDirectoryObject` restart-byte fix, and skipping the WASAPI CoreAudio event timer for polling streams).
4. Extracts the D3DMetal framework, shader converter, and paired Windows and Unix Wine modules from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling needs a process with a valid code signature.
6. Builds `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh`
with MinGW-w64 installed and a default audio output device available. Set
`WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to
check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

If setup reports incomplete D3DMetal Wine modules, rerun it with the evaluation
environment in Downloads or set `GPTK_DMG` to its disk image. Setup can use an
installed shader converter for native Metal while the D3DMetal modules are missing.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `MACBOX_GPU=metal`, builds `target/metal` automatically if missing or outdated, wires `MACBOX_METAL_DLL`, `MACBOX_MSC_LIB`, `WINEDLLPATH`, and `MACBOX_METAL_CACHE`, sets Apple Silicon RDNA2/D3D12.X compatibility defaults, keeps the default Wine prefix outside the repository (`~/Library/Caches/macbox-gdk/wineprefix`), and converts POSIX `/...` paths in arguments and `MACBOX_*` variables to Wine `Z:\...` paths:

```bash
# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

D3DMetal can serve a title's FidelityFX upscaling calls with AMD's PC
implementation. Set `MACBOX_GPU=d3d12` and point `MACBOX_FIDELITYFX_DIR` to
the directory containing `amd_fidelityfx_upscaler_dx12.dll`. The launcher logs
the selected provider and version when a title creates an upscaler.
[AMD FSR SDK 2.4.0](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v2.4.0)

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/macbox_metal.so` and `target/metal/x86_64-windows/macbox_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `MACBOX_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `MACBOX_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\macbox_metal.dll`, and `MACBOX_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal) |
| `MACBOX_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables) |
| `MACBOX_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository) |
| `MACBOX_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these shaders (16-digit hashes), e.g. to drop an effect that renders wrongly. A workaround, not a fix |
| `MACBOX_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository) |
| `MACBOX_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores) |
| `MACBOX_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking: `count`, `copies`, `views`, `heaps` (picture risk), or `1` = `count,copies,views`. `tools/macos/run.sh` defaults to `1` with fault tracking on (macOS 27+) and the Metal backend; `0`/`off` guards everything as before |
| `MACBOX_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries (`DeserializeComputePipelineStateX` currently returns `E_NOTIMPL`; use `MACBOX_FIDELITYFX_METALFX` to choose the upscaler mode) |
| `MACBOX_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal needs Wine's loader to have a valid code signature, which `setup.sh` gives it. Without one the bridge uses the spatial scaler and says why, but the title still jitters its frames for temporal, so the image shimmers until `./setup.sh` is run or `spatial` is set |
| `MACBOX_FIDELITYFX_QUERY_TRACE=1` | Log the first native FidelityFX query and the first requested ratio or render resolution. Enable the `gdk_hle::modules::fidelityfx::spatial=info` log target. |
| `MACBOX_METALFX_SHARPNESS=<0..1>` | Optional perceptual RCAS post-upscale sharpening strength (default `0`, or title-requested sharpness when non-zero) |
| `MACBOX_FG_PACE=<fraction>` | With `MACBOX_METALFX_FG=1`, delay the real frame by this fraction of the current frame interval after a generated frame. The default is `0.35`. Use `0.5` for even spacing. |
| `MACBOX_FG_PACE_MAX_MS=<ms>` | Cap that delay in milliseconds. The default is `14`. A higher value may help space frames at low render rates. |
| `MACBOX_SCARLET_RENDER_SCALE=<ratio>` | Override the supported retail Scarlett build's FidelityFX scene scale from one third to `1.0`. For 1920×1080 output, `0.5` renders the scene at 960×540. Off by default. |
| `MACBOX_SCARLET_GI_RAYS=<ratio>` | Scale ScreenProbe GI ray density from `0.25` to `1.0` on the supported retail Scarlett build. Off by default. |
| `MACBOX_METAL_STRETCH=1` | Stretch presented frame to fill the drawable instead of aspect-preserving letterboxing |
| `MACBOX_METAL_RETINA=0` | Keep the Metal layer at scale 1 instead of the window's screen scale (by default the drawable matches the window's pixels on Retina displays, so the picture is not upscaled again by the system) |
| `MACBOX_COMPUTE_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled compute pipelines (adaptive default: `100` ms on first use when `<= 8` pipelines are queued, dropping to `20` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_GRAPHICS_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled graphics pipelines (adaptive default: `80` ms on first use when `<= 8` pipelines are queued, dropping to `12` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_WINDOW_MAX=<WxH>` | Maximum initial window size (e.g. `1280x720`) |
| `MACBOX_DXGI_MODE_TRACE=1` | Log each display-mode enumeration phase once, including the console mode returned. Enable the `gdk_gpu::dxgi=info` log target. |
| `MACBOX_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`) |
| `MACBOX_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`) |
| `MACBOX_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables) |
| `MACBOX_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: counters, `2`: GPU pass timings, `3`: per-pipeline compute timing). Also report confirmed display intervals and counts of real and generated frames. |
| `MACBOX_METAL_FPS_OVERLAY=0` | Disable the Metal present FPS HUD overlay |
| `MACBOX_METAL_PRESENT_PROBE=1\|2` | Log coarse RGB ranges and non-dark sample counts from native present and each upscaler’s color input and output at most every five seconds. Mode `2` also reads the composited drawable and disables its framebuffer-only optimization. Reads RGBA8, BGRA8, RGBA16Float, and RGB9E5. |
| `MACBOX_METAL_UPSCALE_PROVENANCE=1` | Log the native upscaler input’s guest allocation, Metal handle, and same-address texture candidates. Recorded write frames describe command recording and may omit shader UAV writes. |
| `MACBOX_METAL_UPSCALE_PRODUCERS=1\|2` | Trace render passes and explicit writes to the native upscaler’s input. Mode `1` samples color and visibility. Mode `2` logs draw types, fragment color exports, target write masks, and blending without adding GPU work. |
| `MACBOX_METAL_PRODUCER_INDIRECT=1` | In producer trace mode `1`, sample indirect work before and after the clamp budget for up to 32 commands per sampled pass. |
| `MACBOX_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory |
| `MACBOX_METAL_NO_CACHE=1` | Disable `MTLBinaryArchive` persistence |
| `MACBOX_METAL_SERIAL_COMPUTE=pipeline\|1\|0` | Compute encoder sync mode (default `pipeline`: concurrent within same pipeline, barrier on pipeline switch; `1`: strict serial; `0`: concurrent) |
| `MACBOX_METAL_DIRECT_INDIRECT_COMPUTE=0\|1\|2` | Clamp indirect compute records by default (`0`). Modes `1` and `2` use the original argument buffer for eligible single uncounted records. Mode `2` can split the encoder to order preceding writes. |
| `MACBOX_METAL_FAST_IR=0\|1\|2` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `1`: drops loop-yield / redundant bounds checks while keeping LOD clamps, position invariance, and coherent views) |
| `MACBOX_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta / non-AMD hosts) |
| `MACBOX_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_CLEAN_PASSES=<mask>` | Select the cleanup passes. The default is `31`. Opt-in bits are `128` for dominating buffer reads, `256` for integer folds, `512` for guarded selects, `1024` for bitcasts of selects, `2048` for scalar intrinsics, and `4096` for packed integer extraction. The full mask is `8095`. |
| `MACBOX_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, e.g. `16:Enter:0.4`) |
| `MACBOX_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`) |
| `MACBOX_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature |
| `MACBOX_TRACE_READFILE=1` | In a diagnostics build, trace overlapped reads and MacBox's internal waits by request ID. Enable the `gdk_hle::read_file` target with `MACBOX_LOG=info,gdk_hle::read_file=debug`. |
| `MACBOX_DSTORAGE_PROGRESS=1` | Sample a pending DirectStorage status and its queue at most every five seconds. Enable the `gdk_hle::modules::dstorage=info` log target. |

## Controllers

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 / DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

### Keyboard and mouse

With the game window focused, WASD drives the left stick, IJKL drives the
right stick, and the arrow keys drive the directional pad. Enter is A,
Backspace is B, Escape is Menu, and Z and C are the triggers.

Set `MACBOX_MOUSE_PAD=1` to map mouse movement to the right stick and the
primary and secondary mouse buttons to the right and left triggers. Use
`MACBOX_HOST_PADS=0` to keep this virtual controller active when a physical
controller is connected. The title applies its usual controller sensitivity.

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `MACBOX_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.
