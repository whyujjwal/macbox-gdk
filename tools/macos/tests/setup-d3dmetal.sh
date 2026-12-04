#!/bin/zsh -f
# Exercise setup with a synthetic toolkit payload. The commands below never mount a disk image.
set -eu
ROOT="${0:A:h:h:h:h}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/macbox-d3dmetal.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
fail() { print -u2 -- "$*"; exit 1; }

pair() {
  local lib="$1" module
  mkdir -p "$lib/wine/x86_64-unix" "$lib/wine/x86_64-windows"
  print 'toolkit Unix library' > "$lib/external/libd3dshared.dylib"
  for module in d3d12 dxgi; do
    print "toolkit $module" > "$lib/wine/x86_64-windows/$module.dll"
    ln -s ../../external/libd3dshared.dylib "$lib/wine/x86_64-unix/$module.so"
  done
}

framework() {
  local framework="$1/external/D3DMetal.framework/Versions/A"
  mkdir -p "$framework/Resources"
  print 'toolkit framework' > "$framework/D3DMetal"
  print 'toolkit shader converter' > "$framework/Resources/libmetalirconverter.dylib"
}

payload="$tmp/toolkit/redist"
framework "$payload/lib"
pair "$payload/lib"
touch "$tmp/toolkit.dmg"
mkdir "$tmp/bin"
cat > "$tmp/bin/stub" <<'STUB'
#!/bin/zsh -f
set -eu
case "${0:t}" in
  uname) print arm64 ;;
  sw_vers) print 27.0 ;;
  brew) if [[ "$1" == --prefix ]]; then print "$BREW_STUB_PREFIX"; fi ;;
  cargo) print 'native build reached' >> "$FIXTURE_LOG" ;;
  hdiutil)
    print "$1" >> "$FIXTURE_LOG"
    [[ "$1" == attach ]] || exit 0
    if [[ "$7" == "$GPTK_DMG" ]]; then
      touch "$6/Evaluation fixture.dmg"
    else
      cp -RP "$GPTK_FIXTURE_PAYLOAD" "$6/redist"
    fi
    ;;
  ditto)
    print 'copy toolkit' >> "$FIXTURE_LOG"
    cp -RP "$1/." "$2"
    [[ ${FIXTURE_COPY_FAIL:-0} == 0 ]]
    ;;
esac
STUB
chmod +x "$tmp/bin/stub"
for tool in uname sw_vers arch xcode-select brew rustup cargo codesign hdiutil ditto; do
  ln -s stub "$tmp/bin/$tool"
done

prepare() {
  fixture="$tmp/$1"
  lib="$fixture/target/wine-cx/lib"
  mkdir -p "$fixture/tools/macos" "$fixture/target/wine-cx/bin" "$lib/wine/x86_64-windows"
  # Keep the fixture isolated from every real checkout and the real Downloads folder.
  sed -e 's|ALIAS="$HOME/Library/Caches/macbox-gdk"|ALIAS="$ROOT/cache"|' \
      -e 's|"$HOME"/Downloads|"$ROOT"/Downloads|' "$ROOT/setup.sh" > "$fixture/setup.sh"
  for stub in build-deps.sh metal-bridge.sh run.sh; do
    printf '#!/bin/zsh -f\nexit 0\n' > "$fixture/tools/macos/$stub"
    chmod +x "$fixture/tools/macos/$stub"
  done
  printf '#!/bin/zsh -f\nprint fixture\n' > "$fixture/tools/macos/build-crossover-wine.sh"
  chmod +x "$fixture/tools/macos/build-crossover-wine.sh"
  touch "$fixture/target/wine-cx/bin/wine" "$fixture/macbox.toml"
  chmod +x "$fixture/target/wine-cx/bin/wine"
  print fixture > "$fixture/target/wine-cx/.macbox-patches"
}

setup_fixture() {
  PATH="$tmp/bin:$PATH" TMPDIR="$fixture" BREW_STUB_PREFIX="$tmp" FIXTURE_LOG="$fixture/calls" \
    GPTK_FIXTURE_PAYLOAD="${fixture_payload:-$payload}" GPTK_DMG="$1" \
    MACBOX_MSC_LIB="${fixture_converter:-}" FIXTURE_COPY_FAIL="${fixture_copy_fail:-0}" \
    /bin/zsh -f "$fixture/setup.sh" > "$fixture/output" 2>&1
}

prepare framework-only
framework "$lib"
setup_fixture "$tmp/toolkit.dmg" || fail "repair setup failed: $(cat "$fixture/output")"
grep -q '^copy toolkit$' "$fixture/calls" || fail 'setup skipped repair despite both Unix modules being absent'
[[ -s "$lib/wine/x86_64-unix/d3d12.so" && -s "$lib/wine/x86_64-unix/dxgi.so" ]] || fail 'repair omitted Unix modules'
[[ $(cat "$lib/wine/x86_64-windows/d3d12.dll") == 'toolkit d3d12' &&
   $(cat "$lib/wine/x86_64-windows/dxgi.dll") == 'toolkit dxgi' ]] || fail 'repair omitted Windows modules'
: > "$fixture/calls"
setup_fixture "$tmp/toolkit.dmg" || fail "complete setup failed: $(cat "$fixture/output")"
! grep -q '^attach$' "$fixture/calls" || fail 'complete toolkit was reinstalled'

prepare offline
framework "$lib"
setup_fixture "$tmp/missing.dmg" || fail "offline native setup failed: $(cat "$fixture/output")"
grep -q 'D3DMetal.*incomplete' "$fixture/output" || fail 'setup did not explain the missing pair'
grep -q '^native build reached$' "$fixture/calls" || fail 'offline setup did not build native Metal'
! grep -q '^attach$' "$fixture/calls" || fail 'offline setup attached a toolkit'

prepare stock-stubs
framework "$lib"
pair "$lib"
for module in d3d12 dxgi; do
  stock="$fixture/target/crossover/build/dlls/$module/x86_64-windows/$module.dll"
  mkdir -p "${stock:h}"
  print "stock $module" > "$stock"
  cp "$stock" "$lib/wine/x86_64-windows/$module.dll"
done
setup_fixture "$tmp/toolkit.dmg" || fail "stock DLL repair failed: $(cat "$fixture/output")"
[[ $(cat "$lib/wine/x86_64-windows/d3d12.dll") == 'toolkit d3d12' ]] || fail 'stock Windows module stayed in place'

prepare incomplete-payload
framework "$lib"
fixture_payload="$tmp/incomplete/redist"
framework "$fixture_payload/lib"
setup_fixture "$tmp/toolkit.dmg" && fail 'setup accepted a payload without its Wine modules'
! grep -q '^copy toolkit$' "$fixture/calls" || fail 'setup copied an incomplete payload'
unset fixture_payload

prepare converter-override
fixture_converter="$tmp/external-converter.dylib"
print 'standalone converter' > "$fixture_converter"
setup_fixture "$tmp/missing.dmg" || fail "standalone converter setup failed: $(cat "$fixture/output")"
grep -q '^native build reached$' "$fixture/calls" || fail 'external converter did not allow native setup'
unset fixture_converter

prepare interrupted-copy
framework "$lib"
fixture_copy_fail=1
setup_fixture "$tmp/toolkit.dmg" && fail 'setup accepted an interrupted copy'
unset fixture_copy_fail
[[ -s "$lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib" ]] || fail 'interrupted repair removed the converter'
: > "$fixture/calls"
setup_fixture "$tmp/toolkit.dmg" || fail "retry setup failed: $(cat "$fixture/output")"
grep -q '^copy toolkit$' "$fixture/calls" || fail 'setup skipped retry after an incomplete copy'

print 'D3DMetal setup fixtures passed.'
