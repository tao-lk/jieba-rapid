use crate::core::{IdfStore, TokenizerCore};
use crate::pos::PosCore;
use crate::segment::is_py_space;
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;

fn trim_py(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

fn pass_stop(word: &str, stop_words: &FxHashSet<String>) -> bool {
    trim_py(word).chars().count() < 2 || stop_words.contains(&word.to_lowercase())
}

#[pyfunction]
#[pyo3(signature = (tokenizer, pos, idf, sentence, allow_pos, with_flag, stop_words))]
pub fn tfidf_extract(
    tokenizer: PyRef<'_, TokenizerCore>,
    pos: PyRef<'_, PosCore>,
    idf: PyRef<'_, IdfStore>,
    sentence: &str,
    allow_pos: Vec<String>,
    with_flag: bool,
    stop_words: Vec<String>,
) -> Vec<(String, Option<String>, f64)> {
    let stop_set: FxHashSet<String> = stop_words.into_iter().collect();
    let allow_set: FxHashSet<String> = allow_pos.iter().cloned().collect();
    let use_pos = !allow_pos.is_empty();
    let mut index: FxHashMap<(String, Option<String>), usize> = FxHashMap::default();
    let mut items: Vec<(String, Option<String>, f64)> = Vec::new();

    if use_pos {
        let words = pos.cut_pairs(sentence, true);
        for (word, flag) in words {
            if !allow_set.contains(&flag) {
                continue;
            }
            if pass_stop(&word, &stop_set) {
                continue;
            }
            let flag_opt = if with_flag { Some(flag) } else { None };
            let key = (word, flag_opt);
            let pos_idx = match index.get(&key) {
                Some(&i) => i,
                None => {
                    let i = items.len();
                    index.insert(key.clone(), i);
                    items.push((key.0, key.1, 0.0));
                    i
                }
            };
            items[pos_idx].2 += 1.0;
        }
    } else {
        let words = tokenizer.cut_words(sentence, true);
        for word in words {
            if pass_stop(&word, &stop_set) {
                continue;
            }
            let key = (word, None);
            let pos_idx = match index.get(&key) {
                Some(&i) => i,
                None => {
                    let i = items.len();
                    index.insert(key.clone(), i);
                    items.push((key.0, None, 0.0));
                    i
                }
            };
            items[pos_idx].2 += 1.0;
        }
    }

    let total: f64 = items.iter().map(|it| it.2).sum();
    {
        let guard = idf.inner.read().unwrap();
        let median = guard.median;
        for it in items.iter_mut() {
            let idf_val = guard.values.get(&it.0).copied().unwrap_or(median);
            it.2 = it.2 * (idf_val / total);
        }
    }
    items.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
    items
}

#[pyfunction]
#[pyo3(signature = (pos, sentence, allow_pos, with_flag, stop_words, span))]
pub fn textrank_extract(
    pos: PyRef<'_, PosCore>,
    sentence: &str,
    allow_pos: Vec<String>,
    with_flag: bool,
    stop_words: Vec<String>,
    span: usize,
) -> Vec<(String, Option<String>, f64)> {
    let stop_set: FxHashSet<String> = stop_words.into_iter().collect();
    let allow_set: FxHashSet<String> = allow_pos.iter().cloned().collect();
    let words = pos.cut_pairs(sentence, true);
    let keep: Vec<bool> = words
        .iter()
        .map(|(w, f)| allow_set.contains(f) && !pass_stop(w, &stop_set))
        .collect();
    let pair_mode = !allow_pos.is_empty() && with_flag;

    let mut cm_index: FxHashMap<((String, Option<String>), (String, Option<String>)), usize> =
        FxHashMap::default();
    let mut cm: Vec<((String, Option<String>), (String, Option<String>), f64)> = Vec::new();
    let n = words.len();
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let upper = (i + span).min(n);
        for j in (i + 1)..upper {
            if !keep[j] {
                continue;
            }
            let a = if pair_mode {
                (words[i].0.clone(), Some(words[i].1.clone()))
            } else {
                (words[i].0.clone(), None)
            };
            let b = if pair_mode {
                (words[j].0.clone(), Some(words[j].1.clone()))
            } else {
                (words[j].0.clone(), None)
            };
            let key = (a, b);
            let pos_idx = match cm_index.get(&key) {
                Some(&idx) => idx,
                None => {
                    let idx = cm.len();
                    cm_index.insert(key.clone(), idx);
                    cm.push((key.0, key.1, 0.0));
                    idx
                }
            };
            cm[pos_idx].2 += 1.0;
        }
    }

    let mut node_index: FxHashMap<(String, Option<String>), usize> = FxHashMap::default();
    let mut nodes: Vec<(String, Option<String>)> = Vec::new();
    let mut adj: Vec<Vec<(usize, f64)>> = Vec::new();
    for (a, b, w) in cm {
        let ai = match node_index.get(&a) {
            Some(&i) => i,
            None => {
                let i = nodes.len();
                node_index.insert(a.clone(), i);
                nodes.push(a);
                adj.push(Vec::new());
                i
            }
        };
        let bi = match node_index.get(&b) {
            Some(&i) => i,
            None => {
                let i = nodes.len();
                node_index.insert(b.clone(), i);
                nodes.push(b);
                adj.push(Vec::new());
                i
            }
        };
        adj[ai].push((bi, w));
        adj[bi].push((ai, w));
    }

    let node_count = nodes.len();
    if node_count == 0 {
        return Vec::new();
    }
    let wsdef = 1.0
        / if node_count == 0 {
            1.0
        } else {
            node_count as f64
        };
    let mut ws = vec![wsdef; node_count];
    let mut out_sum = vec![0.0f64; node_count];
    for i in 0..node_count {
        let mut s = 0.0;
        for &(_, w) in &adj[i] {
            s += w;
        }
        out_sum[i] = s;
    }
    let mut sorted_keys: Vec<usize> = (0..node_count).collect();
    sorted_keys.sort_by(|&a, &b| nodes[a].0.cmp(&nodes[b].0));
    let d = 0.85f64;
    for _ in 0..10 {
        for &idx in &sorted_keys {
            let mut s = 0.0f64;
            for &(target, w) in &adj[idx] {
                s += w / out_sum[target] * ws[target];
            }
            ws[idx] = (1.0 - d) + d * s;
        }
    }
    let mut min_rank = f64::MAX;
    let mut max_rank = f64::MIN_POSITIVE;
    for &w in &ws {
        if w < min_rank {
            min_rank = w;
        }
        if w > max_rank {
            max_rank = w;
        }
    }
    let base = min_rank / 10.0;
    let denom = max_rank - base;
    let mut result: Vec<(String, Option<String>, f64)> = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let weight = (ws[i] - base) / denom;
        result.push((nodes[i].0.clone(), nodes[i].1.clone(), weight));
    }
    result.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
    result
}
