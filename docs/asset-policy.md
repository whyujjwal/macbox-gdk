# Asset & Compliance Policy

Keep proprietary inputs and derived output outside this repository. Use authored fixtures and authorized platform documentation for development.

## Strictly Prohibited

In any form (files, string literals, comments, tests, fixtures, docs, or URLs):

- Proprietary assets: models, textures, shaders, audio, video, text, archives, screenshots, or gameplay clips (including external links to hosted screenshot/video attachments or release-hosted media galleries).
- Commercial game executables, DLLs, or excerpts: data sections, strings, tables, or resources.
- Console SDK headers, binaries, or executables.
- Anything copied or converted from proprietary titles: converted assets, decompiler or disassembler output, shader dumps, frame captures, or extracted tables.

## Allowed

- Title-specific code written here, in its own module behind a switch that is off by default: title names, executable hashes and offsets, per-build patches, shader hashes, single-title workarounds, and our own re-implementations of a title's functions.
- Clean-room platform-level code implementing public/documented GDK, D3D12.X, RDNA2, DXIL, and Metal specifications.
- Small interoperability constants (magic numbers, enum values, ABI structs) written clean-room.
- The single explicitly exempted 77,982-byte BCPack format constant-table file (`crates/gdk-formats/src/bcpack-tables.bin`), checked by exact path and size in `xtask/src/policy.rs`.
- Synthetic test data, HLSL test shaders, and clean-room probe binaries (`tests/fixtures/hle-probe`) authored in this repository.

## Runtime data

Store caches, captures, recordings and shader output outside the source tree. Configure external paths in `macbox.toml` or through the documented environment variables.

## Automated checks

The pre-commit hook checks staged files. Run `cargo xtask policy` to inspect the working tree, including non-ignored untracked files. The checker inspects Git file modes, UTF-8, file sizes, encoded data, long decimal byte arrays, fingerprint-shaped Rust strings and media markers. Optionally set `MACBOX_POLICY_TERMS` to an external UTF-8 file with one restricted identifier per line. Keep the restricted inventory outside version control.

Review the origin of fixtures, short numeric tables and platform interfaces before distribution. Automated checks cannot establish authorship or permission. See [source provenance](provenance.md).
