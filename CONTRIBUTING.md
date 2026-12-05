# Contributing to MacBox GDK

## Core Rules

1. **Generic first, title-specific apart:** Platform code targets general-purpose Xbox Series X|S (GDK), D3D12.X, RDNA2, DXIL, or Metal behavior. Code written for one title (names, executable offsets, per-build patches, shader hashes, single-title workarounds) is allowed in its own module behind a switch that is off by default. Never add screenshots, videos, or any of the title's own files.
2. **Pass the asset policy:** Run `cargo xtask policy` and `cargo test --workspace` before opening a PR. Install hooks with `cargo xtask install-hooks`.
3. **Tests required:** Bug fixes and new platform features must include synthetic unit tests (or synthetic Metal/DXIL shader tests) that do not rely on external commercial game files.
4. **License compatibility:** This project is licensed under **GPL-3.0-or-later**. Only contribute code you authored or that is compatible with GPL-3.0-or-later, and never copy proprietary SDK headers or binaries.

## Verification Checklist

- `cargo xtask policy` passes with 0 violations
- `cargo test --workspace` passes
- `cargo clippy --workspace --all-targets -- -D warnings` passes
- For Metal backend changes: `sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh` builds with zero warnings and `tools/macos/test-wine.sh -p gdk-gpu --lib metal::` passes
