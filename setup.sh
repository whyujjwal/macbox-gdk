#!/bin/zsh
# One-step setup of MacBox for macOS on an Apple Silicon Mac.
#
#   ./setup.sh
#
# It installs the tools it needs with Homebrew, builds an x86_64 Wine from
# CodeWeavers' CrossOver source, adds Apple's D3DMetal from the Game Porting
# Toolkit in your Downloads folder, and builds MacBox. Run it again at any
# time: finished steps are skipped. The first run takes about an hour.
set -eu
ROOT="${0:A:h}"
cd "$ROOT"
say() { print -P "%F{cyan}==>%f $*"; }
die() { print -P "%F{red}error:%f $*" >&2; exit 1; }

# 1. The Mac itself.
[[ $(uname -m) == arm64 ]] || die "this needs an Apple Silicon Mac (M1 or newer)"
(( ${$(sw_vers -productVersion)%%.*} >= 15 )) || die "this needs macOS 15 Sequoia or newer"
arch -x86_64 /usr/bin/true 2> /dev/null || die "Rosetta 2 is missing. Install it with: softwareupdate --install-rosetta"
xcode-select -p > /dev/null 2>&1 || die "the Xcode command line tools are missing. Install them with: xcode-select --install"
command -v brew > /dev/null || die "Homebrew is missing. Install it from https://brew.sh and run ./setup.sh again"
# The first run builds Wine and needs about 15 GB. Later runs reuse that build,
# so only check the space before Wine exists.
if [[ ! -x $ROOT/target/wine-cx/bin/wine ]]; then
  free_gb=$(( $(df -Pk "$ROOT" | awk 'NR == 2 { print $4 }') / 1024 / 1024 ))
  (( free_gb >= 15 )) || die "the first setup needs about 15 GB free and this disk has ${free_gb} GB. Free some space and run ./setup.sh again"
fi

# 2. Tools from Homebrew.
BREW="$(brew --prefix)"
wanted=(rustup llvm lld mingw-w64 bison flex pkgconf)
missing=()
for f in $wanted; do brew list --formula "$f" > /dev/null 2>&1 || missing+=("$f"); done
if (( ${#missing} )); then
  say "installing ${missing[*]} with Homebrew"
  # brew exits with an error when a post-install step fails, even if the
  # formula itself installed (rustup's can fail on a completion link it may
  # not write). Ask Homebrew what is installed instead of trusting the exit.
  brew install "${missing[@]}" || true
  failed=()
  for f in $missing; do brew list --formula "$f" > /dev/null 2>&1 || failed+=("$f"); done
  (( ${#failed} == 0 )) || die "Homebrew could not install ${failed[*]}. See its output above, fix that and run ./setup.sh again"
fi
export PATH="$BREW/opt/rustup/bin:$PATH"

# 3. Rust with the Windows target MacBox is built for on a Mac.
say "setting up Rust"
rustup show active-toolchain > /dev/null 2>&1 || rustup toolchain install "$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)" --profile minimal
rustup target add x86_64-pc-windows-gnullvm > /dev/null

# Wine's build breaks on paths with spaces, so the large build folders live
# under a space-free link in the cache folder. There is one link for every
# checkout, so it names whichever checkout ran setup last (a fleet task's
# too): the build goes through it, and tools/macos/run.sh and
# test-wine.sh take this checkout's own target/wine-cx first.
ALIAS="$HOME/Library/Caches/macbox-gdk"
mkdir -p "$ALIAS" "$ROOT/target"
ln -sfn "$ROOT/target" "$ALIAS/target"
WINE_DIR="$ALIAS/target/wine-cx"

# 4. x86_64 libraries for Wine.
say "building the x86_64 libraries Wine needs (about 10 minutes the first time)"
tools/macos/build-deps.sh "$ALIAS/target/deps-x86"

# 5. CrossOver Wine with the patches in tools/macos/patches and SDL2 for
# controllers. Older installs get their server, ntdll and HID bus rebuilt.
if [[ -x $WINE_DIR/bin/wine && "$(cat "$WINE_DIR/.macbox-patches" 2> /dev/null)" == "$(tools/macos/build-crossover-wine.sh --stamp)" ]]; then
  say "Wine already built"
elif [[ -x $WINE_DIR/bin/wine ]]; then
  say "rebuilding Wine's server, ntdll and HID bus (a few minutes)"
  DEPS="$ALIAS/target/deps-x86" tools/macos/build-crossover-wine.sh
else
  say "building CrossOver Wine (about 30 minutes the first time)"
  DEPS="$ALIAS/target/deps-x86" tools/macos/build-crossover-wine.sh
fi

# 6. D3DMetal from Apple's Game Porting Toolkit.
# Native Metal only needs the shader converter. D3DMetal also needs the
# Windows and Unix Wine modules from the same evaluation environment.
d3dmetal_pair() {
  local lib="$1" module
  [[ -s $lib/external/D3DMetal.framework/Versions/A/D3DMetal &&
     -s $lib/external/libd3dshared.dylib ]] || return 1
  for module in d3d12 dxgi; do
    [[ -s $lib/wine/x86_64-windows/$module.dll &&
       -s $lib/wine/x86_64-unix/$module.so ]] || return 1
  done
}

d3dmetal_installed() {
  local module stock
  [[ ! -e $WINE_DIR/.macbox-d3dmetal-incomplete ]] && d3dmetal_pair "$WINE_DIR/lib" || return 1
  # A source Wine build can replace the Windows modules while leaving the
  # toolkit's Unix modules in place. Compare with our own build if retained.
  for module in d3d12 dxgi; do
    stock="$ROOT/target/crossover/build/dlls/$module/x86_64-windows/$module.dll"
    if [[ -f $stock ]] && cmp -s "$stock" "$WINE_DIR/lib/wine/x86_64-windows/$module.dll"; then
      return 1
    fi
  done
  return 0
}

if d3dmetal_installed; then
  say "D3DMetal already added"
else
  # (N) keeps zsh quiet when nothing matches, (om) puts the newest first.
  downloads=("$HOME"/Downloads/Game_Porting_Toolkit*.dmg(Nom))
  dmg="${GPTK_DMG:-${downloads[1]:-}}"
  if [[ -z $dmg || ! -f $dmg ]]; then
    converter="${MACBOX_MSC_LIB:-$WINE_DIR/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib}"
    if [[ -s $converter ]]; then
      print -P "%F{yellow}D3DMetal's Wine modules are incomplete.%f Continuing with native Metal."
    else
      print -P "%F{yellow}The Metal shader converter is missing.%f"
    fi
    print "Download the Game Porting Toolkit from https://developer.apple.com/download/all/?q=game%20porting%20toolkit"
    print "Then run ./setup.sh again with the .dmg in Downloads or set GPTK_DMG to its path."
    [[ -s $converter ]] || exit 1
  else
    say "installing D3DMetal from ${dmg:t}"
    outer="$(mktemp -d)"; inner="$(mktemp -d)"
    # Detach both images however this step ends, so a failed run does not
    # leave the toolkit mounted for the next one.
    unmount() {
      hdiutil detach -quiet "$inner" 2> /dev/null || true
      hdiutil detach -quiet "$outer" 2> /dev/null || true
      rmdir "$inner" "$outer" 2> /dev/null || true
    }
    trap unmount EXIT
    hdiutil attach -quiet -nobrowse -readonly -mountpoint "$outer" "$dmg" \
      || die "could not open ${dmg:t}. It may be an incomplete download: delete it, download it again and run ./setup.sh again"
    eval_dmg=("$outer"/Evaluation*.dmg(N))
    (( ${#eval_dmg} )) || die "${dmg:t} has no Evaluation .dmg inside. Check that it is Apple's Game Porting Toolkit"
    hdiutil attach -quiet -nobrowse -readonly -mountpoint "$inner" "$eval_dmg[1]" \
      || die "could not open ${eval_dmg[1]:t} inside ${dmg:t}"
    d3dmetal_pair "$inner/redist/lib" \
      || die "${dmg:t} has an incomplete D3DMetal toolkit payload in redist/lib. Select the Game Porting Toolkit evaluation environment"
    # A failed copy must be retried even if all expected paths now exist.
    touch "$WINE_DIR/.macbox-d3dmetal-incomplete"
    ditto "$inner/redist/lib/" "$WINE_DIR/lib/" && d3dmetal_pair "$WINE_DIR/lib" \
      || die "copying D3DMetal into Wine failed. Check the free space on this disk and run ./setup.sh again"
    rm "$WINE_DIR/.macbox-d3dmetal-incomplete"
    unmount
    trap - EXIT
  fi
fi

# Wine runs every Windows program as its loader, lib/wine/x86_64-unix/wine,
# through a link named after the .exe. macOS services that check their
# caller, such as the Neural Engine behind MetalFX temporal upscaling, refuse
# a process without a valid code signature, and a source build of Wine is
# unsigned. An ad hoc signature is enough. Signing replaces the file, so Wine
# makes fresh links to it. Checked on every run, as installs that are already
# up to date are never rebuilt.
for loader in "$WINE_DIR/bin/wine" "$WINE_DIR/lib/wine/x86_64-unix/wine"; do
  codesign --verify "$loader" 2> /dev/null && continue
  say "signing ${loader#$WINE_DIR/}"
  codesign -f -s - "$loader" > /dev/null || die "could not sign $loader (codesign's message is above). Run ./setup.sh again once that's fixed"
done

# 7. Native Metal bridge and MacBox itself.
say "building the native Metal bridge"
sh tools/macos/metal-bridge.sh target/metal "${CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER:-$ROOT/tools/macos/gnullvm-cc.sh}"
say "building MacBox"
cargo build --quiet --release -p gdk-run --target x86_64-pc-windows-gnullvm
[[ -f macbox.toml ]] || cp macbox.example.toml macbox.toml
# --version starts MacBox under Wine without reading macbox.toml, whose
# example game_dir does not exist yet, so a fresh setup does not fail here.
tools/macos/run.sh --version > /dev/null 2>&1 || die "MacBox did not start under Wine. Run tools/macos/run.sh --version to see why"

print
print -P "%F{green}Setup finished.%f"
print "To run the synthetic Metal GPU tests:"
print "  tools/macos/test-metal.sh"
print "To inspect or run a user-supplied GDK or homebrew executable (stored outside this repo):"
print "  tools/macos/run.sh inspect /path/to/your/gdk-title/title.exe"
print "  tools/macos/run.sh run --execute /path/to/your/gdk-title/title.exe"
