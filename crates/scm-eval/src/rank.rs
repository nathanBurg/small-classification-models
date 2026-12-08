//! nDCG. [`ndcg`] scores a list that is already ranked. [`ndcg_scores`]
//! orders by score first and breaks ties toward the smaller relevance.
use crate::check::{finite, invalid, lengths, positive_k};
use scm_core::Result;
use std::collections::{BTreeMap, HashMap};

pub fn ndcg(relevances: &[f32], k: usize) -> Result<f64> {
    positive_k(k)?;
    lengths(&[("relevances", relevances.len())])?;
    crate::check::finite32(relevances)?;
    let values: Vec<f64> = relevances.iter().copied().map(f64::from).collect();
    ndcg_at(&values, k)
}

/// nDCG after ordering `scores` descending. Equal scores put the smaller relevance first.
pub fn ndcg_scores(scores: &[f64], relevance: &[f64], k: usize) -> Result<f64> {
    positive_k(k)?;
    lengths(&[("scores", scores.len()), ("relevance", relevance.len())])?;
    finite(scores)?;
    finite(relevance)?;
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        scores[right]
            .partial_cmp(&scores[left])
            .unwrap()
            .then(relevance[left].partial_cmp(&relevance[right]).unwrap())
            .then(left.cmp(&right))
    });
    let ranked: Vec<f64> = order.iter().map(|&index| relevance[index]).collect();
    ndcg_at(&ranked, k)
}

fn ndcg_at(relevance: &[f64], k: usize) -> Result<f64> {
    positive_k(k)?;
    if relevance.is_empty() {
        return Err(invalid("empty input"));
    }
    let top = k.min(relevance.len());
    let mut ideal: Vec<f64> = relevance.iter().copied().filter(|gain| *gain > 0.0).collect();
    ideal.sort_by(|left, right| right.partial_cmp(left).unwrap());
    ideal.truncate(top);
    if ideal.is_empty() {
        return Ok(0.0);
    }
    Ok(discounted(&relevance[..top]) / discounted(&ideal))
}

fn discounted(gains: &[f64]) -> f64 {
    gains
        .iter()
        .enumerate()
        .map(|(index, gain)| gain / (index as f64 + 2.0).log2())
        .sum()
}

/// Mean of per-query `map`, `mrr`, `ndcg`, `ndcg@k`, `mrr@k`, and `recall@k`.
///
/// Queries are grouped in first-seen order. A higher score ranks first. Equal
/// scores put the smaller relevance first, then the earlier row. A query with
/// no positive relevance contributes 0. `k` past a query uses that query's list.
pub fn ranking_metrics(scores: &[f64], relevance: &[f64], query_ids: &[&str], k: usize) -> Result<BTreeMap<String, f64>> {
    positive_k(k)?;
    lengths(&[
        ("scores", scores.len()),
        ("relevance", relevance.len()),
        ("query_ids", query_ids.len()),
    ])?;
    finite(scores)?;
    finite(relevance)?;
    let groups = group_rows(query_ids);
    let mut map = 0.0;
    let mut mrr = 0.0;
    let mut mrr_at = 0.0;
    let mut ndcg = 0.0;
    let mut ndcg_at_k = 0.0;
    let mut recall = 0.0;
    for rows in &groups {
        let ranked = rank_relevance(scores, relevance, rows);
        map += average_precision(&ranked);
        mrr += reciprocal_rank(&ranked, None);
        mrr_at += reciprocal_rank(&ranked, Some(k));
        ndcg += ndcg_at(&ranked, ranked.len())?;
        ndcg_at_k += ndcg_at(&ranked, k)?;
        recall += recall_at(&ranked, k);
    }
    let n = groups.len() as f64;
    let mut metrics = BTreeMap::new();
    metrics.insert("map".to_string(), map / n);
    metrics.insert("mrr".to_string(), mrr / n);
    metrics.insert("ndcg".to_string(), ndcg / n);
    metrics.insert(format!("ndcg@{k}"), ndcg_at_k / n);
    metrics.insert(format!("mrr@{k}"), mrr_at / n);
    metrics.insert(format!("recall@{k}"), recall / n);
    Ok(metrics)
}

fn group_rows(query_ids: &[&str]) -> Vec<Vec<usize>> {
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    let mut groups = Vec::new();
    for (row, id) in query_ids.iter().copied().enumerate() {
        let slot = *index_of.entry(id).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[slot].push(row);
    }
    groups
}

fn rank_relevance(scores: &[f64], relevance: &[f64], rows: &[usize]) -> Vec<f64> {
    let mut order = rows.to_vec();
    order.sort_by(|&left, &right| {
        scores[right]
            .partial_cmp(&scores[left])
            .unwrap()
            .then(relevance[left].partial_cmp(&relevance[right]).unwrap())
            .then(left.cmp(&right))
    });
    order.into_iter().map(|index| relevance[index]).collect()
}

fn average_precision(ranked: &[f64]) -> f64 {
    let hits: Vec<usize> = ranked
        .iter()
        .enumerate()
        .filter(|&(_, gain)| *gain > 0.0)
        .map(|(index, _)| index)
        .collect();
    if hits.is_empty() {
        return 0.0;
    }
    let total: f64 = hits
        .iter()
        .enumerate()
        .map(|(offset, rank)| (offset as f64 + 1.0) / (*rank as f64 + 1.0))
        .sum();
    total / hits.len() as f64
}

fn reciprocal_rank(ranked: &[f64], k: Option<usize>) -> f64 {
    let limit = k.map(|cutoff| cutoff.min(ranked.len())).unwrap_or(ranked.len());
    for (index, gain) in ranked.iter().take(limit).enumerate() {
        if *gain > 0.0 {
            return 1.0 / (index as f64 + 1.0);
        }
    }
    0.0
}

fn recall_at(ranked: &[f64], k: usize) -> f64 {
    let total = ranked.iter().filter(|gain| **gain > 0.0).count();
    if total == 0 {
        return 0.0;
    }
    let limit = k.min(ranked.len());
    let hits = ranked[..limit].iter().filter(|gain| **gain > 0.0).count();
    hits as f64 / total as f64
}
