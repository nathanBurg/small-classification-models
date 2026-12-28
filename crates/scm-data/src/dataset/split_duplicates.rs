//! Cross-role checks for mapped imports, before same-content rows are collapsed.

use super::{CliError, Item, invalid, python_id_repr};
use scm_core::fingerprint::text_comparison_key;
use std::collections::{BTreeMap, HashMap, HashSet, hash_map::Entry};

pub(super) fn check(items: &[Item], multilabel: bool, has_text: bool) -> Result<(), CliError> {
    if items.iter().all(|item| item.split == items[0].split) {
        return Ok(());
    }

    // Check whole-item hashes across the entire input before considering text.
    let mut exact = HashMap::new();
    for item in items {
        let prior = *exact.entry(&item.hash).or_insert(item);
        if prior.split != item.split {
            let pair = describe_pair(prior, item);
            return Err(if multilabel {
                invalid("duplicate multilabel content crosses split roles").with_hint(pair)
            } else {
                invalid(format!(
                    "duplicate content_sha256 {} across split roles: {pair}",
                    item.hash
                ))
            });
        }
    }
    if has_text {
        drop(exact);
        check_text(items)?;
    }
    Ok(())
}

fn check_text(items: &[Item]) -> Result<(), CliError> {
    let keys: Vec<_> = items
        .iter()
        .map(|item| text_comparison_key(&item.cells["text"].1))
        .collect();
    let mut normalized: HashMap<&str, &Item> = HashMap::new();
    let mut unique = Vec::new();
    for (key, item) in keys.iter().zip(items) {
        if key.is_empty() {
            continue;
        }
        match normalized.entry(key) {
            Entry::Occupied(entry) => {
                let prior = *entry.get();
                if prior.split != item.split {
                    return Err(invalid(format!(
                        "near-duplicate text (normalized match) across split roles: {}",
                        describe_pair(prior, item)
                    )));
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(item);
                unique.push((item, key));
            }
        }
    }

    let mut by_role = BTreeMap::<&str, Vec<Document>>::new();
    for (item, key) in unique {
        let shingles = shingles(key);
        if shingles.len() >= MIN_SHINGLES {
            by_role
                .entry(role(item))
                .or_default()
                .push(Document { item, shingles });
        }
    }

    // Index one role at a time. Sorted roles and input row order determine
    // which pair is reported, independently of the hash maps' iteration order.
    while let Some((_, indexed)) = by_role.pop_first() {
        if by_role.is_empty() {
            break;
        }
        let mut postings = HashMap::<&str, Vec<usize>>::new();
        for (row, doc) in indexed.iter().enumerate() {
            for &shingle in &doc.shingles {
                postings.entry(shingle).or_default().push(row);
            }
        }
        for query in by_role.values().flatten() {
            if let Some(row) = matching_row(query, &indexed, &postings) {
                return Err(invalid(format!(
                    "near-duplicate text (5-character shingle Jaccard >= 0.85) across split roles: {}",
                    describe_pair(indexed[row].item, query.item)
                )));
            }
        }
    }
    Ok(())
}

// Probe the rarest shared shingles first, with a lexical tie-break. Each
// posting contains distinct rows, so at most MAX_CANDIDATES entries per
// posting can be visited before the verification budget is exhausted.
fn matching_row(
    query: &Document,
    indexed: &[Document],
    postings: &HashMap<&str, Vec<usize>>,
) -> Option<usize> {
    let mut shared: Vec<_> = query
        .shingles
        .iter()
        .filter_map(|&shingle| postings.get(shingle).map(|rows| (shingle, rows)))
        .collect();
    shared.sort_unstable_by_key(|&(shingle, rows)| (rows.len(), shingle));
    let mut seen = HashSet::new();
    for (_, rows) in shared {
        for &row in rows {
            if seen.insert(row) {
                if similar(&indexed[row].shingles, &query.shingles) {
                    return Some(row);
                }
                if seen.len() == MAX_CANDIDATES {
                    return None;
                }
            }
        }
    }
    None
}

fn role(item: &Item) -> &str {
    item.split.as_deref().expect("validated split column")
}

fn describe_pair(a: &Item, b: &Item) -> String {
    format!(
        "{} ({}) and {} ({})",
        python_id_repr(&a.id),
        role(a),
        python_id_repr(&b.id),
        role(b)
    )
}

const WIDTH: usize = 5;
const MIN_SHINGLES: usize = 32;
const MAX_CANDIDATES: usize = 256;

struct Document<'a> {
    item: &'a Item,
    shingles: Vec<&'a str>,
}

fn shingles(text: &str) -> Vec<&str> {
    let min_chars = MIN_SHINGLES + WIDTH - 1;
    if text.len() < min_chars || text.chars().take(min_chars).count() < min_chars {
        return Vec::new();
    }
    let starts = text.char_indices().map(|(i, _)| i);
    let ends = starts
        .clone()
        .skip(WIDTH)
        .chain(std::iter::once(text.len()));
    let mut set: Vec<_> = starts
        .zip(ends)
        .map(|(start, end)| &text[start..end])
        .collect();
    set.sort_unstable();
    set.dedup();
    set
}

// Exact Jaccard on sorted, distinct strings. For a score of at least 17/20,
// the intersection must contain at least ceil(17 * (|A| + |B|) / 37) shingles.
fn similar(a: &[&str], b: &[&str]) -> bool {
    let required = (17 * (a.len() as u64 + b.len() as u64)).div_ceil(37) as usize;
    let (mut i, mut j, mut common) = (0, 0, 0);
    while i < a.len() && j < b.len() && common + (a.len() - i).min(b.len() - j) >= required {
        match a[i].cmp(b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                if common == required {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shingles_count_characters_and_ignore_repetitions() {
        let text = "🌿abcdefghijklmnopqrstuvwxyzαβγδεζηθικλμνξοπ";
        let set = shingles(text);
        assert_eq!(set.len(), text.chars().count() - WIDTH + 1);
        assert!(set.contains(&"🌿abcd"));
        assert!(set.contains(&"μνξοπ"));
        assert_eq!(shingles(&"é".repeat(100)), vec!["ééééé"]);
        assert!(shingles("cat sat on mat").is_empty());
    }

    #[test]
    fn rare_shingles_find_matches_beyond_ambiguous_boilerplate() {
        let row = |id: usize, split: &str, text: String| {
            let hash = scm_core::content_hash_text(&text);
            Item {
                id: id.to_string(),
                split: Some(split.into()),
                cells: BTreeMap::from([("text".into(), (hash.clone(), text))]),
                hash,
                ..Default::default()
            }
        };
        let prefix = "The quarterly report for this region includes";
        let mut items: Vec<_> = (0..MAX_CANDIDATES)
            .map(|i| row(i, "test", format!("{prefix} account number {i}.")))
            .collect();
        let target = format!(
            "{prefix} a breakdown of local shipping charges and inventory held for collection at the depot."
        );
        items.push(row(1000, "test", target.clone()));
        items.push(row(1001, "train", target.replace("local", "total")));
        let error = check(&items, false, true).unwrap_err();
        assert!(error.message.contains("Jaccard"));
        assert!(error.message.contains("'1000' (test) and '1001' (train)"));
    }

    #[test]
    fn jaccard_threshold_includes_exactly_eighty_five_percent() {
        let names: Vec<_> = (0..100).map(|i| format!("{i:02}")).collect();
        let all: Vec<_> = names.iter().map(String::as_str).collect();
        for (overlap, expected) in [(84, false), (85, true), (86, true)] {
            assert_eq!(similar(&all[..90], &all[90 - overlap..]), expected);
            assert_eq!(similar(&all[90 - overlap..], &all[..90]), expected);
        }
    }
}
