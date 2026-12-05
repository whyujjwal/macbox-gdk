//! Checks source-tree file types, text encodings, embedded payloads and media links.

use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

const MAX_FILE_SIZE: usize = 512 * 1024;
const MAX_ENCODED_RUN: usize = 512;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "txt", "lock", "yml", "yaml", "json", "hlsl", "hlsli", "ps1", "cmd", "sh",
    // Source patches applied to the Wine MacBox runs on (tools/macos/patches).
    "patch",
];
const ALLOWED_NAMES: &[&str] = &[
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".macbox-root",
    "pre-commit",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-APACHE",
];

/// Signatures of formats that must never be committed.
const FORBIDDEN_MAGIC: &[(&[u8], &str)] = &[
    (b"MZ", "PE executable"),
    (b"DXBC", "shader container"),
    (b"DDS ", "DDS texture"),
    (b"RIFF", "RIFF (audio/video)"),
    (b"\x89PNG", "PNG image"),
    (b"\xFF\xD8\xFF", "JPEG image"),
    (b"GIF8", "GIF image"),
    (b"BC\xC0\xDE", "LLVM bitcode"),
    (b"Microsoft C/C++ MSF", "PDB"),
    (b"!<arch>", "library archive"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xBC\xAF", "7-zip"),
    (b"MSCF", "cabinet"),
    (b"\xD0\xCF\x11\xE0", "MSI/OLE"),
];

/// Explicitly exempted format-constant tables checked by exact path and size.
const BINARY_EXCEPTIONS: &[(&str, usize)] = &[(
    "crates/gdk-formats/src/bcpack-tables.bin",
    77_982,
)];

/// Split marker literals so the checker can scan its own source.
const FORBIDDEN_TEXT: &[(&str, &str)] = &[
    (concat!("user-", "attachments/assets"), "external media attachment"),
    (concat!("gallery-", "media"), "external media gallery"),
    (concat!("data:", "image/"), "embedded image"),
    (concat!("data:", "video/"), "embedded video"),
    (concat!("data:", "audio/"), "embedded audio"),
];

pub fn run(root: &Path, staged: bool) -> Result<()> {
    let files = list_files(root, staged)?;
    let mut violations = Vec::new();
    let restricted = std::env::var_os("MACBOX_POLICY_TERMS")
        .map(std::fs::read_to_string)
        .transpose()
        .context("reading MACBOX_POLICY_TERMS")?
        .unwrap_or_default();
    let terms: Vec<_> = restricted.lines().map(str::trim)
        .filter(|s| !s.is_empty()).map(str::to_lowercase).collect();
    for path in &files {
        let content = if staged {
            let out = Command::new("git")
                .args(["show", &format!(":{path}")])
                .current_dir(root)
                .output()?;
            if !out.status.success() {
                bail!("could not read staged file {path}");
            }
            out.stdout
        } else {
            let file = root.join(path);
            let metadata = std::fs::symlink_metadata(&file).with_context(|| format!("inspecting {path}"))?;
            if !metadata.file_type().is_file() {
                bail!("unsupported file type at {path}");
            }
            std::fs::read(file).with_context(|| format!("reading {path}"))?
        };
        if let Some((_, expected_len)) = BINARY_EXCEPTIONS.iter().find(|(p, _)| *p == path) {
            if content.len() != *expected_len {
                violations.push(format!("{path}: unexpected size ({} != {expected_len})", content.len()));
            }
            continue;
        }
        if !terms.is_empty() && let Ok(value) = std::str::from_utf8(&content) {
            let lower = value.to_lowercase();
            let name = path.to_lowercase();
            if terms.iter().any(|term| lower.contains(term) || name.contains(term)) {
                violations.push(format!("{path}: restricted term"));
            }
        }
        for problem in check(path, &content) {
            violations.push(format!("{path}: {problem}"));
        }
    }
    if violations.is_empty() {
        println!("asset policy: {} files ok", files.len());
        return Ok(());
    }
    for v in &violations {
        eprintln!("POLICY: {v}");
    }
    bail!(
        "{} asset-policy violation(s). Nothing proprietary or from external titles may be committed; \
         see docs/asset-policy.md",
        violations.len()
    )
}

fn list_files(root: &Path, staged: bool) -> Result<Vec<String>> {
    let git = |args: &[&str]| -> Result<Option<Vec<String>>> {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .context("running git")?;
        if !out.status.success() {
            if root.join(".git").exists() {
                bail!("Git could not enumerate repository files: {}", String::from_utf8_lossy(&out.stderr));
            }
            return Ok(None);
        }
        Ok(Some(
            out.stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| std::str::from_utf8(s).map(str::to_owned))
                .collect::<Result<_, _>>().context("non-UTF-8 Git path")?,
        ))
    };
    if let Some(entries) = git(&["ls-files", "--stage", "-z"])? {
        for entry in entries {
            let (fields, path) = entry.split_once('\t').context("invalid Git index entry")?;
            let mut fields = fields.split_whitespace();
            if !matches!(fields.next(), Some("100644" | "100755")) || fields.nth(1) != Some("0") {
                bail!("unsupported Git index entry at {path}");
            }
        }
    }
    if staged {
        return git(&[
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMRT",
            "-z",
        ])?
        .context("--staged needs a git repository");
    }
    if let Some(mut tracked) = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])? {
        // A deliberate working-tree deletion has no payload. All other
        // inspection and read errors are reported by the checker.
        let deleted: HashSet<_> = git(&["ls-files", "--deleted", "-z"])?
            .context("listing working-tree deletions")?.into_iter().collect();
        tracked.retain(|path| !deleted.contains(path));
        tracked.sort();
        tracked.dedup();
        return Ok(tracked);
    }
    // Not a git repository: walk everything except build output.
    let mut files = Vec::new();
    for entry in walkdir::WalkDir::new(root).into_iter()
        .filter_entry(|e| !matches!(e.file_name().to_str(), Some("target" | ".git")))
    {
        let entry = entry?;
        if entry.file_type().is_dir() {
            continue;
        }
        let path = entry.path().strip_prefix(root)?.to_str().context("non-UTF-8 path")?;
        files.push(path.to_owned());
    }
    Ok(files)
}

/// All problems with one file. Pure, for testing.
pub fn check(path: &str, content: &[u8]) -> Vec<String> {
    let mut problems = Vec::new();
    let name = path.rsplit('/').next().unwrap_or(path);
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    let allowed = ALLOWED_NAMES.contains(&name)
        || ext
            .as_deref()
            .is_some_and(|e| ALLOWED_EXTENSIONS.contains(&e));
    if !allowed {
        problems.push("file type not on the allowlist".to_owned());
    }
    if content.len() > MAX_FILE_SIZE {
        problems.push(format!(
            "{} bytes exceeds the {MAX_FILE_SIZE}-byte limit",
            content.len()
        ));
    }
    for (magic, what) in FORBIDDEN_MAGIC {
        if content.starts_with(magic) {
            problems.push(format!("looks like a {what}"));
        }
    }
    if let Ok(text) = std::str::from_utf8(content) {
        if text.chars().any(|c| matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')) {
            problems.push("invisible or directional text control".to_owned());
        }
        let lower = text.to_ascii_lowercase();
        for (needle, what) in FORBIDDEN_TEXT {
            if lower.contains(needle) {
                problems.push(format!("contains prohibited {what}"));
            }
        }
        // Rust sources should compute fingerprints from their input. These
        // deliberately patterned strings are used by parser and cache tests.
        const TEST_VALUES: &[&str] = &[
            "0123456789abcdef", "fedcba9876543210", "0011223344556677", "8899aabbccddeeff",
        ];
        if ext.as_deref() == Some("rs") && lower.lines().any(|line| {
            let permitted_build_guard = (path == "crates/gdk-loader/src/scarlet_resolution.rs")
                .then(|| line.trim().strip_prefix("const retail_build: &str = \"")?.strip_suffix("\";"))
                .flatten();
            line.split('"').skip(1).any(|value| {
                matches!(value.len(), 16 | 64)
                    && value.bytes().all(|b| b.is_ascii_hexdigit())
                    && !TEST_VALUES.contains(&value)
                    && !(value.len() == 64 && permitted_build_guard == Some(value))
            })
        }) {
            problems.push("hardcoded fingerprint-shaped string".to_owned());
        }
        let media_tags = ["<svg", "<img", "<video", "<audio", "<picture", "<iframe"];
        if (ext.as_deref() == Some("md") && lower.contains("!["))
            || (matches!(ext.as_deref(), Some("md" | "txt" | "json" | "yaml" | "yml"))
                && media_tags.iter().any(|tag| lower.contains(tag)))
        {
            problems.push("embedded media markup".to_owned());
        }
        let media_extensions = [".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp4", ".webm", ".mov", ".mp3", ".wav"];
        if lower.match_indices("http").map(|(at, _)| &lower[at..])
            .filter(|url| url.starts_with("https://") || url.starts_with("http://"))
            .filter_map(|url| url.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | ']' | '`' | '?' | '#')).next())
            .any(|path| media_extensions.iter().any(|ext| path.ends_with(ext)))
        {
            problems.push("external media URL".to_owned());
        }
        let mut decimal_bytes = 0;
        for field in text.split(',') {
            decimal_bytes = if field.trim().bytes().all(|b| b.is_ascii_digit()) && field.trim().parse::<u8>().is_ok() {
                decimal_bytes + 1
            } else {
                0
            };
            if decimal_bytes > MAX_ENCODED_RUN {
                problems.push("long decimal byte array".to_owned());
                break;
            }
        }
    } else {
        problems.push("invalid UTF-8".to_owned());
    }
    // A patch can carry binary files as text (base85 lines, short and full
    // of punctuation, so the run checks below do not see them).
    if ext.as_deref() == Some("patch") && has_binary_patch(content) {
        problems.push("a binary patch (embedded data)".to_owned());
    }
    if content.contains(&0) {
        problems.push("binary content (NUL bytes)".to_owned());
    } else if let Some(run) = longest_encoded_run(content)
        && run > MAX_ENCODED_RUN
    {
        problems.push(format!("{run}-character hex/base64 run (embedded data?)"));
    } else {
        let digits = longest_hex_literal_run(content);
        if digits > MAX_ENCODED_RUN {
            problems.push(format!(
                "{digits} hex digits in one run of \\x/0x literals (embedded data?)"
            ));
        }
    }
    problems
}

/// Whether a patch has a section that carries a binary change as text,
/// which is how `git diff --binary` writes one.
fn has_binary_patch(content: &[u8]) -> bool {
    content
        .split(|&b| b == b'\n')
        .any(|line| line.starts_with(b"GIT binary patch"))
}

/// Longest run of characters that could be hex or base64 payload.
fn longest_encoded_run(content: &[u8]) -> Option<usize> {
    let is_payload = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    content.split(|b| !is_payload(b)).map(<[u8]>::len).max()
}

/// Most hex digits in `\xNN` escapes or `0x` literals with only commas,
/// whitespace or backslashes between them: a byte string or `xxd -i` array,
/// which `longest_encoded_run` sees as many 3- or 4-character runs.
fn longest_hex_literal_run(content: &[u8]) -> usize {
    let (mut i, mut run, mut longest) = (0, 0, 0);
    while i < content.len() {
        match &content[i..] {
            [b'\\' | b'0', b'x' | b'X', rest @ ..] => {
                let len = rest
                    .iter()
                    .take_while(|b| b.is_ascii_hexdigit() || **b == b'_')
                    .count();
                run += rest[..len].iter().filter(|b| b.is_ascii_hexdigit()).count();
                longest = longest.max(run);
                // Skip a type suffix such as `u8` or `u32`.
                let suffix = rest[len..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric())
                    .count();
                i += 2 + len + suffix;
            }
            [b, ..] if matches!(b, b',' | b'\\') || b.is_ascii_whitespace() => i += 1,
            _ => {
                run = 0;
                i += 1;
            }
        }
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    fn the_title_build_guard_does_not_exempt_other_payloads() {
        let path = "crates/gdk-loader/src/scarlet_resolution.rs";
        let value = "ab".repeat(32);
        let guard = format!("const RETAIL_BUILD: &str = \"{value}\";");
        assert!(check(path, guard.as_bytes()).is_empty());
        assert!(!check("crates/gdk-loader/src/lib.rs", guard.as_bytes()).is_empty());
        let second = format!("{guard}\nconst OTHER: &str = \"{value}\";");
        assert!(!check(path, second.as_bytes()).is_empty());
        assert!(!check(path, b"MZ\0").is_empty());
    }

    /// Enforces the policy wherever tests run, even in clones without the hook.
    #[test]
    fn repository_passes_policy() {
        // The check lists files with git. Where git cannot be started, as
        // inside Wine on the macOS test runs, there is nothing to check.
        if std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("git cannot be started here: policy not checked");
            return;
        }
        super::run(&crate::workspace_root(), false).unwrap();
    }

    #[test]
    fn staged_check_reads_index_blobs_and_rejects_links() {
        use std::process::Command;

        if Command::new("git").arg("--version").output().is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let git = |args: &[&str]| {
            let out = Command::new("git").args(args).current_dir(root).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        git(&["init", "--quiet"]);
        let file = root.join("fixture.md");
        std::fs::write(&file, [0xff]).unwrap();
        git(&["add", "fixture.md"]);
        std::fs::write(&file, "Synthetic fixture").unwrap();
        assert!(super::run(root, true).is_err());
        assert!(super::run(root, false).is_ok());
        git(&["add", "fixture.md"]);
        let hash = git(&["rev-parse", ":fixture.md"]);
        git(&["update-index", "--add", "--cacheinfo", "120000", hash.trim(), "link.md"]);
        assert!(super::run(root, true).is_err());
    }

    #[test]
    fn accepts_source() {
        assert!(check("crates/x/src/lib.rs", b"fn main() {}\n").is_empty());
        assert!(check(".gitignore", b"/target/\n").is_empty());
        assert!(check(".githooks/pre-commit", b"#!/bin/sh\n").is_empty());
        assert!(check("tools/macos/patches/x.patch", b"--- a/x.c\n+++ b/x.c\n").is_empty());
    }

    /// `.patch` files get the same size, magic, binary and hex checks as
    /// any other file, and a binary patch is refused.
    #[test]
    fn patches_pass_the_same_checks() {
        let diff = |body: &str| format!("--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n{body}\n");
        assert!(check("p.patch", diff("+int x;").as_bytes()).is_empty());
        let hex: String = synthetic(600).map(|b| format!("{b:02x}")).collect();
        assert!(
            !check("p.patch", diff(&format!("+\"{hex}\"")).as_bytes()).is_empty(),
            "hex run"
        );
        let escapes: String = synthetic(600).map(|b| format!("\\x{b:02x}")).collect();
        assert!(
            !check("p.patch", diff(&format!("+\"{escapes}\"")).as_bytes()).is_empty(),
            "escaped run"
        );
        let mut nul = diff("+int x;").into_bytes();
        nul.push(0);
        assert!(!check("p.patch", &nul).is_empty(), "NUL byte");
        assert!(!check("p.patch", b"DXBC\x01").is_empty(), "magic");
        assert!(
            !check("p.patch", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
        let binary = "diff --git a/f b/f\nGIT binary patch\nliteral 5\nMcmZQz00;m8000000\n\n";
        assert!(
            !check("p.patch", binary.as_bytes()).is_empty(),
            "binary patch"
        );
        // Other extensions are unchanged.
        assert!(check("notes.md", b"GIT binary patch is a phrase\n").is_empty());
    }

    #[test]
    fn rejects_game_like_files() {
        assert!(!check("assets/tex.dds", b"DDS \x7c\0\0\0").is_empty());
        assert!(
            !check("notes.txt", b"MZ\x90\0").is_empty(),
            "magic wins over extension"
        );
        assert!(
            !check("data.bin", b"hello").is_empty(),
            "extension not allowed"
        );
        assert!(
            !check("a.rs", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
    }

    #[test]
    fn rejects_data_smuggled_into_text() {
        let blob = format!("const DATA: &str = \"{}\";", "A1".repeat(400));
        assert!(!check("src/blob.rs", blob.as_bytes()).is_empty());
    }

    /// Synthetic bytes, never game data.
    fn synthetic(n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(|i| (i * 37 + 11) % 256)
    }

    #[test]
    fn rejects_data_smuggled_as_an_escaped_byte_string() {
        // 4096 bytes as one unbroken `\xNN` hex run, the shape a byte-string
        // literal of copied data takes.
        let esc: String = synthetic(4096).map(|b| format!("\\x{b:02x}")).collect();
        let src = format!("pub const DATA: &[u8] = b\"{esc}\";\n");
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of \\x-escaped hex passed",
            src.len()
        );
    }

    #[test]
    fn rejects_data_smuggled_as_a_hex_byte_array() {
        // `xxd -i` style: 4096 bytes as hex literals.
        let lits: Vec<String> = synthetic(4096).map(|b| format!("0x{b:02x}")).collect();
        let src = format!("pub const DATA: [u8; 4096] = [{}];\n", lits.join(", "));
        assert!(
            !check("src/data.rs", src.as_bytes()).is_empty(),
            "{} bytes of hex array passed",
            src.len()
        );
        // A short constant table, like the 16-entry ones in the tree, stays legal.
        let table: Vec<String> = synthetic(16).map(|w| format!("0x{w:08x}_u32")).collect();
        let src = format!(
            "const T: [u32; 16] = [\n    {},\n];\n",
            table.join(",\n    ")
        );
        assert!(check("src/table.rs", src.as_bytes()).is_empty());
    }

    #[test]
    fn rejects_images_media_urls_and_prohibited_markers() {
        assert!(!check("docs/images/banner.svg", b"<svg/>").is_empty());
        assert!(!check("docs/images/shot.png", b"\x89PNG\r\n").is_empty());
        let media = format!("![](https://github.com/{}{}/1234)\n", "user-", "attachments/assets");
        assert!(!check("README.md", media.as_bytes()).is_empty());
        assert!(!check("notes.md", b"<svg/>").is_empty());
        let url = format!("https://example.invalid/demo.{}", "mp4");
        assert!(!check("notes.txt", url.as_bytes()).is_empty());
        assert!(!check("notes.txt", &[0xff]).is_empty());
        let unknown_hash = format!("const TEST: &str = \"{}\";", "8fa1".repeat(4));
        assert!(!check("example.rs", unknown_hash.as_bytes()).is_empty());
        assert!(!check("notes.md", "hidden\u{200b}text".as_bytes()).is_empty());
        let decimals = vec!["42"; 600].join(",");
        assert!(!check("data.rs", decimals.as_bytes()).is_empty());
    }
}
