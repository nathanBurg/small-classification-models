use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

fn check(root: &Path, live: &BTreeSet<String>) -> Vec<String> {
    let root = root.canonicalize().unwrap();
    let readme = root.join("README.md");
    let cli = root.join("docs/cli.md");
    let mut findings = Vec::new();
    let mut docs = match fs::read_dir(root.join("docs")) {
        Ok(entries) => entries
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".md"))
            })
            .collect::<Vec<_>>(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => panic!("could not list docs: {error}"),
    };
    docs.sort();
    if readme.is_file() {
        docs.insert(0, readme);
    } else {
        findings.push("README.md: missing".to_owned());
    }

    // Deduplicate by resolved path, keeping the first page's position.
    let mut seen = BTreeSet::new();
    let pages: Vec<_> = docs
        .into_iter()
        .filter_map(|path| {
            let resolved = path.canonicalize().unwrap();
            seen.insert(resolved.clone())
                .then(|| (resolved, strip_fences(&read_page(&path))))
        })
        .collect();
    let slugs: HashMap<_, _> = pages
        .iter()
        .map(|(path, text)| (path, headings(text)))
        .collect();
    for (path, text) in &pages {
        let Ok(relative) = path.strip_prefix(&root) else {
            findings.push(format!(
                "{}: symlink resolves outside the repo",
                path.display()
            ));
            continue;
        };
        let relative = relative
            .to_string_lossy()
            .replace(std::path::MAIN_SEPARATOR, "/");
        for (_, _, raw) in links(text, false) {
            let target = raw
                .split(whitespace)
                .find(|part| !part.is_empty())
                .unwrap_or("");
            if target.is_empty() || has_scheme(target) {
                continue;
            }
            let (file, fragment) = target.split_once('#').unwrap_or((target, ""));
            let dest = if file.is_empty() {
                path.clone()
            } else {
                let joined = path.parent().unwrap().join(file);
                joined
                    .canonicalize()
                    .unwrap_or_else(|_| resolve(&joined, 0))
            };
            let problem = if !dest.starts_with(&root) {
                "link escapes the repo"
            } else if !dest.exists() {
                "broken link"
            } else if fragment.is_empty() {
                continue;
            } else {
                let fragment = percent_decode(fragment);
                let valid = if dest
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
                {
                    slugs
                        .get(&dest)
                        .is_some_and(|anchors| anchors.contains(&fragment))
                } else {
                    line_anchor(&fragment)
                };
                if valid {
                    continue;
                }
                "broken anchor"
            };
            findings.push(format!("{relative}: {problem}: {target}"));
        }
    }

    if cli.is_file() {
        let text = read_page(&cli);
        let documented = documented_commands(&text);
        for name in documented.difference(live) {
            findings.push(format!("docs/cli.md: unknown subcommand: {name}"));
        }
        for name in live.difference(&documented) {
            findings.push(format!("docs/cli.md: undocumented subcommand: {name}"));
        }
    } else {
        findings.push("docs/cli.md: missing".to_owned());
    }
    findings
}

fn read_page(path: &Path) -> String {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("could not read {}: {error}", path.display()))
        .replace("\r\n", "\n")
        .replace('\r', "\n")
}

// Resolve symlinks and parents even when the final destination does not exist.
fn resolve(path: &Path, depth: usize) -> PathBuf {
    assert!(depth < 64, "symlink loop at {}", path.display());
    let mut resolved = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                if let Ok(target) = fs::read_link(&resolved) {
                    resolved.pop();
                    resolved = resolve(&resolved.join(target), depth + 1);
                }
            }
            _ => resolved.push(component),
        }
    }
    resolved
}

fn strip_fences(mut text: &str) -> String {
    let mut visible = String::new();
    while let Some((before, rest)) = text.split_once("```") {
        let Some((_, after)) = rest.split_once("```") else {
            break;
        };
        visible.push_str(before);
        text = after;
    }
    visible.push_str(text);
    visible
}

// The image marker shares the same bracket match as an ordinary link.
// Heading links require a label and allow an empty destination.
fn links(text: &str, heading: bool) -> impl Iterator<Item = (usize, &str, &str)> {
    let mut rest = text;
    std::iter::from_fn(move || {
        while let Some((_, after_open)) = rest.split_once('[') {
            rest = after_open;
            let (label, after_label) = after_open.split_once(']')?;
            let Some((target, after_link)) = after_label
                .strip_prefix('(')
                .and_then(|s| s.split_once(')'))
            else {
                continue;
            };
            if (heading && label.is_empty()) || (!heading && target.is_empty()) {
                continue;
            }
            rest = after_link;
            let start = text.len() - after_open.len() - 1;
            return Some((start, label, target));
        }
        None
    })
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn headings(text: &str) -> BTreeSet<String> {
    let mut counts = HashMap::new();
    let mut slugs = BTreeSet::new();
    for line in text.split('\n') {
        let body = line.trim_start_matches('#');
        if !(1..=6).contains(&(line.len() - body.len()))
            || !body.starts_with([' ', '\t'])
            || body.len() == 1
        {
            continue;
        }
        let body = body
            .trim_matches(whitespace)
            .trim_end_matches('#')
            .trim_end_matches(whitespace)
            .to_lowercase();
        let mut plain = String::new();
        let mut end = 0;
        for (start, label, target) in links(&body, true) {
            plain.push_str(&body[end..start]);
            plain.push_str(label);
            end = start + label.len() + target.len() + 4;
        }
        plain.push_str(&body[end..]);
        let slug: String = plain
            .chars()
            .filter(|&c| word(c) || whitespace(c) || c == '-')
            .map(|c| if c == ' ' { '-' } else { c })
            .collect();
        let count = counts.entry(slug.clone()).or_insert(0);
        slugs.insert(if *count == 0 {
            slug
        } else {
            format!("{slug}-{count}")
        });
        *count += 1;
    }
    slugs
}

fn has_scheme(target: &str) -> bool {
    // Python's case-insensitive ASCII letter range also matches these four letters.
    let letter = |c: char| c.is_ascii_alphabetic() || matches!(c, 'İ' | 'ı' | 'ſ' | 'K');
    target.split_once(':').is_some_and(|(scheme, _)| {
        let mut chars = scheme.chars();
        chars.next().is_some_and(letter)
            && chars.all(|c| letter(c) || c.is_ascii_digit() || "+.-".contains(c))
    })
}

fn percent_decode(fragment: &str) -> String {
    let mut bytes = fragment.as_bytes();
    let mut decoded = Vec::new();
    while let Some((&first, rest)) = bytes.split_first() {
        if let [b'%', high, low, tail @ ..] = bytes {
            if let (Some(high), Some(low)) =
                ((*high as char).to_digit(16), (*low as char).to_digit(16))
            {
                decoded.push((high * 16 + low) as u8);
                bytes = tail;
                continue;
            }
        }
        decoded.push(first);
        bytes = rest;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

fn line_anchor(fragment: &str) -> bool {
    let line = |part: &str| {
        part.strip_prefix('L')
            .is_some_and(|digits| !digits.is_empty() && digits.chars().all(decimal_digit))
    };
    match fragment.split_once('-') {
        Some((start, end)) => line(start) && line(end),
        None => line(fragment),
    }
}

fn documented_commands(text: &str) -> BTreeSet<String> {
    let mut consumed = 0;
    text.match_indices("scm")
        .filter_map(|(start, _)| {
            if start < consumed
                || text[..start]
                    .chars()
                    .next_back()
                    .is_some_and(|c| word(c) || "./-".contains(c))
            {
                return None;
            }
            let rest = &text[start + 3..];
            let name = rest.trim_start_matches([' ', '\t']);
            if rest.len() == name.len() || !name.starts_with(|c: char| c.is_ascii_lowercase()) {
                return None;
            }
            let limit = name
                .find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'))
                .unwrap_or(name.len());
            // A greedy match can backtrack to the last word boundary within the token.
            let end = (1..=limit).rev().find(|&end| {
                let left = name.as_bytes()[end - 1] != b'-';
                let right = name[end..].chars().next().is_some_and(word);
                left != right
            })?;
            consumed = text.len() - name.len() + end;
            Some(name[..end].to_owned())
        })
        .collect()
}

fn decimal_digit(c: char) -> bool {
    // Unicode decimal-digit ranges, matching Python's \d.
    let code = u32::from(c);
    [
        0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
        0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
        0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0,
        0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0,
        0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60,
        0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0,
        0x1e950, 0x1fbf0,
    ]
    .iter()
    .any(|&zero| (zero..zero + 10).contains(&code))
}

fn fixture(root: &Path, readme: &str, cli: &str) -> BTreeSet<String> {
    fs::create_dir_all(root.join("docs")).unwrap();
    fs::write(root.join("README.md"), readme).unwrap();
    fs::write(root.join("docs/cli.md"), cli).unwrap();
    BTreeSet::from(["train".to_owned()])
}

#[test]
fn broken_link() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(tmp.path(), "[gone](missing.md)\n", "scm train\n");
    assert_eq!(
        check(tmp.path(), &live),
        ["README.md: broken link: missing.md"]
    );
}

#[test]
fn link_escaping_the_repo() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(tmp.path(), "[out](../../..)\n", "scm train\n");
    assert_eq!(
        check(tmp.path(), &live),
        ["README.md: link escapes the repo: ../../.."]
    );
}

#[test]
fn broken_anchor() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(tmp.path(), "# Hello\n\n[bad](#missing)\n", "scm train\n");
    assert_eq!(
        check(tmp.path(), &live),
        ["README.md: broken anchor: #missing"]
    );
}

#[test]
fn unknown_subcommand() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(
        tmp.path(),
        "# Hello\n",
        "scm train\n```sh\nscm not-a-command\n```\n",
    );
    assert_eq!(
        check(tmp.path(), &live),
        ["docs/cli.md: unknown subcommand: not-a-command"]
    );
}

#[cfg(unix)]
#[test]
fn symlink_outside_root() {
    let tmp = tempfile::tempdir().unwrap();
    let outside = tmp.path().join("outside.md");
    fs::write(&outside, "# Outside\n").unwrap();
    let root = tmp.path().join("repo");
    let live = fixture(&root, "# Hello\n", "scm train\n");
    std::os::unix::fs::symlink(&outside, root.join("docs/linked.md")).unwrap();
    assert_eq!(
        check(&root, &live),
        [format!(
            "{}: symlink resolves outside the repo",
            outside.canonicalize().unwrap().display()
        )]
    );
}

#[test]
fn undocumented_subcommand() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(tmp.path(), "# Hello\n", "target/scm train\n");
    assert_eq!(
        check(tmp.path(), &live),
        ["docs/cli.md: undocumented subcommand: train"]
    );
}

#[test]
fn duplicate_and_percent_encoded_anchors() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(
        tmp.path(),
        "# [Café](#caf%C3%A9)\n# Café\n\n[second](#caf%C3%A9-1)\n",
        "scm train\n",
    );
    assert_eq!(check(tmp.path(), &live), Vec::<String>::new());
}

#[test]
fn line_anchor_and_fenced_link() {
    let tmp = tempfile::tempdir().unwrap();
    let live = fixture(
        tmp.path(),
        "![lines](sample.txt#L10-L20)\n```md\n[ignored](missing.md)\n```\n",
        "scm train\n",
    );
    fs::write(tmp.path().join("sample.txt"), "").unwrap();
    assert_eq!(check(tmp.path(), &live), Vec::<String>::new());
}

#[test]
fn repo_docs_are_clean() {
    let output = Command::new(env!("CARGO_BIN_EXE_scm"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "scm --help failed: {:?}",
        output.status
    );
    let help = String::from_utf8(output.stdout).unwrap();
    let live: BTreeSet<_> = help
        .lines()
        .skip_while(|line| *line != "Commands:")
        .skip(1)
        .take_while(|line| line.starts_with(' '))
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| *name != "help")
        .map(str::to_owned)
        .collect();
    assert!(!live.is_empty(), "no commands in scm --help");
    let findings = check(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."), &live);
    assert!(findings.is_empty(), "\n{}", findings.join("\n"));
}
