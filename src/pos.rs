use crate::core::{DictInner, TokenizerCore};
use crate::model::{pos_model, MIN_FLOAT};
use crate::segment::{
    is_ascii_alnum, is_han, is_han_internal, is_skip_piece, split_detail_skip, split_han_blocks,
    split_skip_preserve,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::{Arc, RwLock};

#[pyclass(module = "jiaba_rapid._core")]
pub struct PosCore {
    dict: Arc<DictInner>,
    tags: RwLock<FxHashMap<String, String>>,
}

fn mask_to_vec(mask: &[u64]) -> Vec<u16> {
    let mut out = Vec::new();
    for (wi, &word) in mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            out.push((wi * 64 + tz) as u16);
            bits &= bits - 1;
        }
    }
    out
}

#[inline]
fn mask_has(mask: &[u64], idx: usize) -> bool {
    (mask[idx / 64] >> (idx % 64)) & 1 != 0
}

fn pos_viterbi(chars: &[char]) -> Vec<u16> {
    let model = pos_model();
    let s = model.state_count;
    let n = chars.len();
    let first = chars[0] as u32;
    let init_states: Vec<u16> = match model.char_states.get(&first) {
        Some(v) => v.clone(),
        None => (0..s as u16).collect(),
    };
    let mut v_prev = vec![f64::NEG_INFINITY; s];
    let mut active_prev: Vec<u16> = Vec::with_capacity(s);
    for &y in &init_states {
        let yi = y as usize;
        let em = model.emit[yi].get(&first).copied().unwrap_or(MIN_FLOAT);
        v_prev[yi] = model.start[yi] + em;
        active_prev.push(y);
    }
    let mut layers: Vec<(Vec<u16>, Vec<u16>)> = Vec::with_capacity(n);
    layers.push((active_prev.clone(), vec![0u16; active_prev.len()]));

    let mut expected_mask = vec![0u64; model.mask_words];
    for t in 1..n {
        expected_mask.iter_mut().for_each(|v| *v = 0);
        let mut prev_with_trans: Vec<u16> = Vec::with_capacity(active_prev.len());
        for &x in &active_prev {
            let xi = x as usize;
            if model.has_trans[xi] {
                prev_with_trans.push(x);
                let tm = &model.trans_mask[xi];
                for w in 0..model.mask_words {
                    expected_mask[w] |= tm[w];
                }
            }
        }
        let ch = chars[t] as u32;
        let mut obs: Vec<u16> = match model.char_states.get(&ch) {
            Some(cs) => cs
                .iter()
                .copied()
                .filter(|&y| mask_has(&expected_mask, y as usize))
                .collect(),
            None => mask_to_vec(&expected_mask),
        };
        if obs.is_empty() {
            if expected_mask.iter().any(|&v| v != 0) {
                obs = mask_to_vec(&expected_mask);
            } else {
                obs = (0..s as u16).collect();
            }
        }
        let mut v_next = vec![f64::NEG_INFINITY; s];
        let mut backs: Vec<u16> = Vec::with_capacity(obs.len());
        for &y in &obs {
            let yi = y as usize;
            let em = model.emit[yi].get(&ch).copied().unwrap_or(MIN_FLOAT);
            let mut best = f64::NEG_INFINITY;
            let mut best_x: u16 = 0;
            let mut has = false;
            for &x in &prev_with_trans {
                let xi = x as usize;
                let tr = model.trans[xi * s + yi];
                let cand = v_prev[xi] + tr + em;
                if !has
                    || cand > best
                    || (cand == best && model.state_rank[xi] > model.state_rank[best_x as usize])
                {
                    has = true;
                    best = cand;
                    best_x = x;
                }
            }
            v_next[yi] = best;
            backs.push(best_x);
        }
        layers.push((obs.clone(), backs));
        v_prev = v_next;
        active_prev = obs;
    }

    let mut last_state = active_prev[0];
    let mut last_val = v_prev[last_state as usize];
    for &y in active_prev.iter().skip(1) {
        let val = v_prev[y as usize];
        if val > last_val
            || (val == last_val
                && model.state_rank[y as usize] > model.state_rank[last_state as usize])
        {
            last_val = val;
            last_state = y;
        }
    }
    let mut route = vec![0u16; n];
    route[n - 1] = last_state;
    let mut state = last_state;
    for t in (1..n).rev() {
        let (states, backs) = &layers[t];
        if let Some(pos) = states.iter().position(|&x| x == state) {
            state = backs[pos];
        }
        route[t - 1] = state;
    }
    route
}

impl PosCore {
    fn tag_of(&self, word: &str) -> String {
        self.tags
            .read()
            .unwrap()
            .get(word)
            .cloned()
            .unwrap_or_else(|| "x".to_string())
    }

    fn push_tagged(&self, word: &str, out: &mut Vec<(String, String)>) {
        out.push((word.to_string(), self.tag_of(word)));
    }

    fn cut_hmm_detail(&self, sentence: &str, out: &mut Vec<(String, String)>) {
        for blk in split_han_blocks(sentence, is_han) {
            let first = blk.chars().next().unwrap();
            if is_han(first) {
                let chars: Vec<char> = blk.chars().collect();
                let route = pos_viterbi(&chars);
                let model = pos_model();
                let mut begin = 0usize;
                let mut nexti = 0usize;
                for (i, &st) in route.iter().enumerate() {
                    let st_name = &model.state_names[st as usize];
                    let pos = st_name.0.as_str();
                    if pos == "B" {
                        begin = i;
                    } else if pos == "E" {
                        let word: String = chars[begin..=i].iter().collect();
                        out.push((word, model.state_names[st as usize].1.clone()));
                        nexti = i + 1;
                    } else if pos == "S" {
                        out.push((
                            chars[i].to_string(),
                            model.state_names[st as usize].1.clone(),
                        ));
                        nexti = i + 1;
                    }
                }
                if nexti < chars.len() {
                    let word: String = chars[nexti..].iter().collect();
                    let st = route[nexti] as usize;
                    out.push((word, model.state_names[st].1.clone()));
                }
            } else {
                for piece in split_detail_skip(blk) {
                    if piece.is_empty() {
                        continue;
                    }
                    let c = piece.chars().next().unwrap();
                    if c == '.' || c.is_ascii_digit() {
                        out.push((piece.to_string(), "m".to_string()));
                    } else if is_ascii_alnum(c) {
                        out.push((piece.to_string(), "eng".to_string()));
                    } else {
                        out.push((piece.to_string(), "x".to_string()));
                    }
                }
            }
        }
    }

    fn cut_accurate_block(&self, block: &str, out: &mut Vec<(String, String)>) {
        let trie = self.dict.trie.read().unwrap();
        let chars: Vec<char> = block.chars().collect();
        let mut offs: Vec<usize> = block.char_indices().map(|(i, _)| i).collect();
        offs.push(block.len());
        let log_total = (trie.total as f64).ln();
        let next = trie.best_path(&chars, log_total);
        let n = chars.len();
        let mut x = 0usize;
        let mut buf = String::new();
        while x < n {
            let y = next[x];
            let word = &block[offs[x]..offs[y]];
            if y - x == 1 {
                buf.push_str(word);
            } else {
                if !buf.is_empty() {
                    self.flush_pos_buf(&trie, &buf, out);
                    buf.clear();
                }
                self.push_tagged(word, out);
            }
            x = y;
        }
        if !buf.is_empty() {
            self.flush_pos_buf(&trie, &buf, out);
        }
    }

    fn flush_pos_buf(&self, trie: &crate::trie::Trie, buf: &str, out: &mut Vec<(String, String)>) {
        if buf.chars().count() == 1 {
            self.push_tagged(buf, out);
        } else if !trie.is_truthy(buf) {
            self.cut_hmm_detail(buf, out);
        } else {
            for ch in buf.chars() {
                self.push_tagged(&ch.to_string(), out);
            }
        }
    }

    fn cut_no_hmm_block(&self, block: &str, out: &mut Vec<(String, String)>) {
        let chars: Vec<char> = block.chars().collect();
        let mut offs: Vec<usize> = block.char_indices().map(|(i, _)| i).collect();
        offs.push(block.len());
        let next = {
            let trie = self.dict.trie.read().unwrap();
            let log_total = (trie.total as f64).ln();
            trie.best_path(&chars, log_total)
        };
        let n = chars.len();
        let mut x = 0usize;
        let mut buf = String::new();
        while x < n {
            let y = next[x];
            let word = &block[offs[x]..offs[y]];
            if y - x == 1 && is_ascii_alnum(chars[x]) {
                buf.push(chars[x]);
            } else {
                if !buf.is_empty() {
                    out.push((buf.clone(), "eng".to_string()));
                    buf.clear();
                }
                self.push_tagged(word, out);
            }
            x = y;
        }
        if !buf.is_empty() {
            out.push((buf, "eng".to_string()));
        }
    }
}

#[pymethods]
impl PosCore {
    #[new]
    fn new(core: PyRef<'_, TokenizerCore>) -> Self {
        Self {
            dict: core.inner.clone(),
            tags: RwLock::new(FxHashMap::default()),
        }
    }

    fn load_default_tags(&self) {
        *self.tags.write().unwrap() = crate::model::load_default_tags();
    }

    fn load_tags_text(&self, data: &[u8], source: &str) -> PyResult<()> {
        let mut tags = FxHashMap::default();
        let raw_lines: Vec<&[u8]> = data.split(|&b| b == b'\n').collect();
        let last_idx = raw_lines.len().saturating_sub(1);
        for (idx, raw) in raw_lines.into_iter().enumerate() {
            if raw.is_empty() && idx == last_idx && data.ends_with(b"\n") {
                continue;
            }
            let stripped = raw.trim_ascii();
            let line = String::from_utf8_lossy(stripped).to_string();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(' ').collect();
            if parts.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "invalid POS dictionary entry in {} at Line {}: {}",
                    source,
                    idx + 1,
                    line
                )));
            }
            tags.insert(parts[0].to_string(), parts[2].to_string());
        }
        *self.tags.write().unwrap() = tags;
        Ok(())
    }

    fn add_tags(&self, items: Vec<(String, String)>) {
        let mut tags = self.tags.write().unwrap();
        for (w, t) in items {
            tags.insert(w, t);
        }
    }

    fn del_tag(&self, word: &str) -> bool {
        self.tags.write().unwrap().remove(word).is_some()
    }

    fn clear_tags(&self) {
        self.tags.write().unwrap().clear();
    }

    fn set_tags(&self, items: Vec<(String, String)>) {
        let mut tags = FxHashMap::default();
        tags.reserve(items.len());
        for (w, t) in items {
            tags.insert(w, t);
        }
        *self.tags.write().unwrap() = tags;
    }

    fn get_tag(&self, word: &str) -> Option<String> {
        self.tags.read().unwrap().get(word).cloned()
    }

    fn tag_len(&self) -> usize {
        self.tags.read().unwrap().len()
    }

    fn tag_items(&self) -> Vec<(String, String)> {
        self.tags
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    #[pyo3(signature = (sentence, hmm=true))]
    fn cut(&self, sentence: &str, hmm: bool) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for blk in split_han_blocks(sentence, is_han_internal) {
            let first = blk.chars().next().unwrap();
            if is_han_internal(first) {
                if hmm {
                    self.cut_accurate_block(blk, &mut out);
                } else {
                    self.cut_no_hmm_block(blk, &mut out);
                }
            } else {
                for x in split_skip_preserve(blk) {
                    if is_skip_piece(x) {
                        out.push((x.to_string(), "x".to_string()));
                    } else {
                        let x_starts_alnum = x.chars().next().map(is_ascii_alnum).unwrap_or(false);
                        for ch in x.chars() {
                            if ch == '.' || ch.is_ascii_digit() {
                                out.push((ch.to_string(), "m".to_string()));
                            } else if x_starts_alnum {
                                out.push((ch.to_string(), "eng".to_string()));
                            } else {
                                out.push((ch.to_string(), "x".to_string()));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

impl PosCore {
    pub(crate) fn cut_pairs(&self, sentence: &str, hmm: bool) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for blk in split_han_blocks(sentence, is_han_internal) {
            let first = blk.chars().next().unwrap();
            if is_han_internal(first) {
                if hmm {
                    self.cut_accurate_block(blk, &mut out);
                } else {
                    self.cut_no_hmm_block(blk, &mut out);
                }
            } else {
                for x in split_skip_preserve(blk) {
                    if is_skip_piece(x) {
                        out.push((x.to_string(), "x".to_string()));
                    } else {
                        let x_starts_alnum = x.chars().next().map(is_ascii_alnum).unwrap_or(false);
                        for ch in x.chars() {
                            if ch == '.' || ch.is_ascii_digit() {
                                out.push((ch.to_string(), "m".to_string()));
                            } else if x_starts_alnum {
                                out.push((ch.to_string(), "eng".to_string()));
                            } else {
                                out.push((ch.to_string(), "x".to_string()));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
