use crate::model::load_lexicon_entries;
use rustc_hash::FxHashMap;

#[derive(Clone)]
struct Node {
    first_edge: u32,
    edge_count: u32,
    freq: i64,
    log_freq: f64,
    present: bool,
    mask: u32,
}

#[inline]
fn mask_bit(ch: u32) -> u32 {
    1u32 << ((ch.wrapping_mul(0x9E37_79B1)) >> 27)
}

impl Node {
    fn empty() -> Self {
        Self {
            first_edge: 0,
            edge_count: 0,
            freq: 0,
            log_freq: 0.0,
            present: false,
            mask: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Edge {
    ch: u32,
    child: u32,
}

struct FastTransitions {
    table: Vec<u64>,
    mask: usize,
}

impl FastTransitions {
    #[inline]
    fn slot_of(key: u64, mask: usize) -> usize {
        let h = key.wrapping_mul(0x517c_c1b7_2722_0a95);
        ((h >> 32) as usize) & mask
    }

    fn build(nodes: &[Node], edges: &[Edge]) -> Option<Self> {
        let n = nodes.len();
        if n == 0 || n >= (1usize << 20) - 1 {
            return None;
        }
        let mut low_edges = 0usize;
        for node in nodes.iter().skip(1) {
            low_edges += node.edge_count as usize;
        }
        let cap = (low_edges.saturating_mul(2)).next_power_of_two().max(64);
        let mask = cap - 1;
        let mut table = vec![0u64; cap];
        for node_idx in 1..n {
            let node = &nodes[node_idx];
            let count = node.edge_count as usize;
            if count == 0 {
                continue;
            }
            let start = node.first_edge as usize;
            for e in &edges[start..start + count] {
                if e.ch > 0xFFFF {
                    continue;
                }
                let key = ((node_idx as u64) << 16) | e.ch as u64;
                let entry = ((key + 1) << 20) | (e.child as u64 + 1);
                let mut idx = Self::slot_of(key, mask);
                while table[idx] != 0 {
                    idx = (idx + 1) & mask;
                }
                table[idx] = entry;
            }
        }
        Some(FastTransitions { table, mask })
    }

    #[inline]
    fn get(&self, node: u32, ch: u32) -> Option<u32> {
        let key = ((node as u64) << 16) | ch as u64;
        let want = key + 1;
        let mut idx = Self::slot_of(key, self.mask);
        loop {
            let e = unsafe { *self.table.get_unchecked(idx) };
            if e == 0 {
                return None;
            }
            if (e >> 20) == want {
                return Some((e & 0xF_FFFF) as u32 - 1);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

const ROOT_SLOTS: usize = 65536;
const NO_CHILD: u32 = u32::MAX;

pub struct Trie {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    extra: FxHashMap<u64, u32>,
    root_map: Vec<u32>,
    fast: Option<FastTransitions>,
    pub total: i64,
    log_total: f64,
    present_count: u32,
}

fn extra_key(node: u32, ch: u32) -> u64 {
    ((node as u64) << 32) | ch as u64
}

fn log_weight(freq: i64) -> f64 {
    if freq == 0 {
        0.0
    } else {
        (freq as f64).ln()
    }
}

impl Trie {
    pub fn empty() -> Self {
        Self {
            nodes: vec![Node::empty()],
            edges: Vec::new(),
            extra: FxHashMap::default(),
            root_map: vec![NO_CHILD; ROOT_SLOTS],
            fast: None,
            total: 0,
            log_total: f64::NEG_INFINITY,
            present_count: 0,
        }
    }

    pub fn load_default() -> Self {
        let (entries, total) = load_lexicon_entries();
        let pairs: Vec<(String, i64)> = entries.into_iter().map(|e| (e.word, e.freq)).collect();
        Self::from_entries(pairs, total)
    }

    pub fn load_text(data: &[u8], source: &str) -> Result<Self, String> {
        if data.is_empty() {
            return Ok(Self::empty());
        }
        let mut entries: Vec<(String, i64)> = Vec::new();
        let mut total: i64 = 0;
        let raw_lines: Vec<&[u8]> = data.split(|&b| b == b'\n').collect();
        let last_idx = raw_lines.len().saturating_sub(1);
        for (idx, raw) in raw_lines.into_iter().enumerate() {
            if raw.is_empty() && idx == last_idx && data.ends_with(b"\n") {
                continue;
            }
            let stripped = raw.trim_ascii();
            let line = match std::str::from_utf8(stripped) {
                Ok(v) => v,
                Err(_) => return Err(format!("dictionary file {} must be utf-8", source)),
            };
            let mut parts = line.split(' ');
            let word = parts.next().unwrap_or("");
            let freq_text = parts.next();
            let freq = match freq_text {
                Some(v) => match v.parse::<i64>() {
                    Ok(n) => n,
                    Err(_) => {
                        return Err(format!(
                            "invalid dictionary entry in {} at Line {}: {}",
                            source,
                            idx + 1,
                            line
                        ))
                    }
                },
                None => {
                    return Err(format!(
                        "invalid dictionary entry in {} at Line {}: {}",
                        source,
                        idx + 1,
                        line
                    ))
                }
            };
            total += freq;
            entries.push((word.to_string(), freq));
        }
        Ok(Self::from_entries(entries, total))
    }

    fn from_entries(entries: Vec<(String, i64)>, total: i64) -> Self {
        let mut trie = Trie::empty();
        trie.total = total;
        trie.log_total = (total as f64).ln();
        let mut temp: FxHashMap<u64, u32> = FxHashMap::default();
        temp.reserve(entries.len() * 3);
        for (word, freq) in entries {
            let mut cur: u32 = 0;
            for ch in word.chars() {
                let key = extra_key(cur, ch as u32);
                let next = match temp.get(&key) {
                    Some(&n) => n,
                    None => {
                        let n = trie.nodes.len() as u32;
                        trie.nodes.push(Node::empty());
                        temp.insert(key, n);
                        n
                    }
                };
                let child_node = &mut trie.nodes[next as usize];
                if !child_node.present {
                    child_node.present = true;
                    trie.present_count += 1;
                }
                cur = next;
            }
            let node = &mut trie.nodes[cur as usize];
            if !node.present {
                node.present = true;
                trie.present_count += 1;
            }
            node.freq = freq;
            node.log_freq = log_weight(freq);
        }
        let mut edge_list: Vec<(u32, u32, u32)> = temp
            .into_iter()
            .map(|(key, child)| ((key >> 32) as u32, key as u32, child))
            .collect();
        edge_list.sort_unstable_by_key(|&(parent, ch, _)| (parent, ch));
        trie.edges.reserve(edge_list.len());
        for (parent, ch, child) in edge_list {
            let node = &mut trie.nodes[parent as usize];
            if node.edge_count == 0 {
                node.first_edge = trie.edges.len() as u32;
            }
            node.edge_count += 1;
            node.mask |= mask_bit(ch);
            trie.edges.push(Edge { ch, child });
            if parent == 0 && (ch as usize) < ROOT_SLOTS {
                trie.root_map[ch as usize] = child;
            }
        }
        trie.fast = FastTransitions::build(&trie.nodes, &trie.edges);
        trie
    }

    #[inline]
    fn base_child(&self, node: u32, ch: u32) -> Option<u32> {
        let n = &self.nodes[node as usize];
        let count = n.edge_count as usize;
        if count == 0 || (n.mask & mask_bit(ch)) == 0 {
            return None;
        }
        let start = n.first_edge as usize;
        let slice = &self.edges[start..start + count];
        if count <= 8 {
            for e in slice {
                if e.ch == ch {
                    return Some(e.child);
                }
                if e.ch > ch {
                    return None;
                }
            }
            return None;
        }
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let e = slice[mid];
            if e.ch < ch {
                lo = mid + 1;
            } else if e.ch > ch {
                hi = mid;
            } else {
                return Some(e.child);
            }
        }
        None
    }

    #[inline]
    fn child(&self, node: u32, ch: u32) -> Option<u32> {
        if node == 0 {
            if (ch as usize) < ROOT_SLOTS {
                let c = unsafe { *self.root_map.get_unchecked(ch as usize) };
                if c != NO_CHILD {
                    return Some(c);
                }
            }
            if self.extra.is_empty() {
                return None;
            }
            return self.extra.get(&extra_key(0, ch)).copied();
        }
        if ch <= 0xFFFF {
            if let Some(fast) = &self.fast {
                let n = unsafe { self.nodes.get_unchecked(node as usize) };
                if (n.mask & mask_bit(ch)) == 0 {
                    return None;
                }
                return fast.get(node, ch);
            }
        }
        let n = unsafe { self.nodes.get_unchecked(node as usize) };
        let count = n.edge_count as usize;
        if count == 0 || (n.mask & mask_bit(ch)) == 0 {
            if self.extra.is_empty() {
                return None;
            }
            return self.extra.get(&extra_key(node, ch)).copied();
        }
        let start = n.first_edge as usize;
        if count <= 8 {
            let slice = unsafe { self.edges.get_unchecked(start..start + count) };
            for e in slice {
                if e.ch == ch {
                    return Some(e.child);
                }
                if e.ch > ch {
                    break;
                }
            }
        } else {
            let slice = unsafe { self.edges.get_unchecked(start..start + count) };
            let mut lo = 0usize;
            let mut hi = count;
            while lo < hi {
                let mid = (lo + hi) / 2;
                let e = unsafe { *slice.get_unchecked(mid) };
                if e.ch < ch {
                    lo = mid + 1;
                } else if e.ch > ch {
                    hi = mid;
                } else {
                    return Some(e.child);
                }
            }
        }
        if self.extra.is_empty() {
            return None;
        }
        self.extra.get(&extra_key(node, ch)).copied()
    }

    fn ensure_child(&mut self, node: u32, ch: u32) -> (u32, bool) {
        if let Some(c) = self.base_child(node, ch) {
            return (c, false);
        }
        let key = extra_key(node, ch);
        if let Some(&c) = self.extra.get(&key) {
            return (c, false);
        }
        self.fast = None;
        let next = self.nodes.len() as u32;
        self.nodes.push(Node::empty());
        self.nodes[node as usize].mask |= mask_bit(ch);
        self.extra.insert(key, next);
        if node == 0 && (ch as usize) < ROOT_SLOTS {
            self.root_map[ch as usize] = next;
        }
        (next, true)
    }

    fn lookup_node(&self, key: &str) -> Option<u32> {
        let mut cur: u32 = 0;
        for ch in key.chars() {
            cur = self.child(cur, ch as u32)?;
        }
        Some(cur)
    }

    pub fn get_freq(&self, key: &str) -> Option<i64> {
        let node = self.lookup_node(key)?;
        let n = &self.nodes[node as usize];
        if n.present {
            Some(n.freq)
        } else {
            None
        }
    }

    pub fn is_truthy(&self, key: &str) -> bool {
        matches!(self.get_freq(key), Some(v) if v != 0)
    }

    #[inline]
    pub(crate) fn is_truthy_slice(&self, chars: &[char]) -> bool {
        let mut cur: u32 = 0;
        for &ch in chars {
            match self.child(cur, ch as u32) {
                Some(c) => cur = c,
                None => return false,
            }
        }
        let n = unsafe { self.nodes.get_unchecked(cur as usize) };
        n.present && n.freq != 0
    }

    #[inline]
    pub(crate) fn is_truthy_two(&self, a: u32, b: u32) -> bool {
        let mut cur: u32 = 0;
        match self.child(cur, a) {
            Some(c) => cur = c,
            None => return false,
        }
        match self.child(cur, b) {
            Some(c) => cur = c,
            None => return false,
        }
        let n = unsafe { self.nodes.get_unchecked(cur as usize) };
        n.present && n.freq != 0
    }

    pub fn len(&self) -> usize {
        self.present_count as usize
    }

    pub fn set_total(&mut self, total: i64) {
        self.total = total;
        self.log_total = (total as f64).ln();
    }

    #[inline]
    pub fn log_total(&self) -> f64 {
        self.log_total
    }

    pub fn add_word(&mut self, word: &str, freq: i64) {
        let mut cur: u32 = 0;
        for ch in word.chars() {
            let (next, _) = self.ensure_child(cur, ch as u32);
            let node = &mut self.nodes[next as usize];
            if !node.present {
                node.present = true;
                self.present_count += 1;
            }
            cur = next;
        }
        let node = &mut self.nodes[cur as usize];
        if !node.present {
            node.present = true;
            self.present_count += 1;
        }
        node.freq = freq;
        node.log_freq = log_weight(freq);
        self.total += freq;
        self.log_total = (self.total as f64).ln();
    }

    pub fn set_raw(&mut self, word: &str, freq: i64) {
        if word.is_empty() {
            let root = &mut self.nodes[0];
            if !root.present {
                root.present = true;
                self.present_count += 1;
            }
            root.freq = freq;
            root.log_freq = log_weight(freq);
            return;
        }
        let mut cur: u32 = 0;
        for ch in word.chars() {
            let (next, _) = self.ensure_child(cur, ch as u32);
            cur = next;
        }
        let node = &mut self.nodes[cur as usize];
        if !node.present {
            node.present = true;
            self.present_count += 1;
        }
        node.freq = freq;
        node.log_freq = log_weight(freq);
    }

    pub fn del_raw(&mut self, word: &str) -> bool {
        if let Some(node_idx) = self.lookup_node(word) {
            let node = &mut self.nodes[node_idx as usize];
            if node.present {
                node.present = false;
                node.freq = 0;
                node.log_freq = 0.0;
                self.present_count -= 1;
                return true;
            }
        }
        false
    }

    pub(crate) fn dag_ends_into(&self, chars: &[char], k: usize, ends: &mut Vec<usize>) {
        ends.clear();
        let n = chars.len();
        let mut cur: u32 = 0;
        for j in k..n {
            match self.child(cur, chars[j] as u32) {
                Some(c) => {
                    cur = c;
                    let node = unsafe { self.nodes.get_unchecked(c as usize) };
                    if !node.present {
                        break;
                    }
                    if node.freq != 0 {
                        ends.push(j);
                    }
                }
                None => break,
            }
        }
        if ends.is_empty() {
            ends.push(k);
        }
    }

    pub fn dag_lists(&self, chars: &[char]) -> Vec<Vec<usize>> {
        let n = chars.len();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let mut ends: Vec<usize> = Vec::new();
            let mut cur: u32 = 0;
            for j in k..n {
                match self.child(cur, chars[j] as u32) {
                    Some(c) => {
                        cur = c;
                        let node = &self.nodes[c as usize];
                        if !node.present {
                            break;
                        }
                        if node.freq != 0 {
                            ends.push(j);
                        }
                    }
                    None => break,
                }
            }
            if ends.is_empty() {
                ends.push(k);
            }
            out.push(ends);
        }
        out
    }

    pub fn best_path(&self, chars: &[char], log_total: f64) -> Vec<usize> {
        let mut next = Vec::new();
        let mut score = Vec::new();
        self.best_path_into(chars, log_total, &mut next, &mut score);
        next
    }

    pub fn best_path_into(
        &self,
        chars: &[char],
        log_total: f64,
        next: &mut Vec<usize>,
        score: &mut Vec<f64>,
    ) {
        let n = chars.len();
        next.clear();
        next.resize(n, 0usize);
        score.clear();
        score.resize(n + 1, 0.0f64);
        for k in (0..n).rev() {
            let mut cur: u32 = 0;
            let mut found = false;
            let mut best_score = f64::NEG_INFINITY;
            let mut best_end = k;
            for j in k..n {
                match self.child(cur, chars[j] as u32) {
                    Some(c) => {
                        cur = c;
                        let node = unsafe { self.nodes.get_unchecked(c as usize) };
                        if !node.present {
                            break;
                        }
                        if node.freq != 0 {
                            let cand =
                                node.log_freq - log_total + unsafe { *score.get_unchecked(j + 1) };
                            if !found || cand > best_score || (cand == best_score && j > best_end) {
                                found = true;
                                best_score = cand;
                                best_end = j;
                            }
                        }
                    }
                    None => break,
                }
            }
            if !found {
                best_score = -log_total + unsafe { *score.get_unchecked(k + 1) };
                best_end = k;
            }
            unsafe {
                *score.get_unchecked_mut(k) = best_score;
                *next.get_unchecked_mut(k) = best_end + 1;
            }
        }
    }

    pub fn iter_items(&self) -> Vec<(String, i64)> {
        let mut out = Vec::with_capacity(self.present_count as usize);
        let mut prefix = String::new();
        self.collect_items(0, &mut prefix, &mut out);
        out
    }

    fn collect_items(&self, node_idx: u32, prefix: &mut String, out: &mut Vec<(String, i64)>) {
        let node = &self.nodes[node_idx as usize];
        if node.present {
            out.push((prefix.clone(), node.freq));
        }
        let start = node.first_edge as usize;
        let end = start + node.edge_count as usize;
        for i in start..end {
            let e = self.edges[i];
            if let Some(ch) = char::from_u32(e.ch) {
                let mark = prefix.len();
                prefix.push(ch);
                self.collect_items(e.child, prefix, out);
                prefix.truncate(mark);
            }
        }
        for (&key, &child) in &self.extra {
            if (key >> 32) as u32 == node_idx {
                if let Some(ch) = char::from_u32((key & 0xffff_ffff) as u32) {
                    let mark = prefix.len();
                    prefix.push(ch);
                    self.collect_items(child, prefix, out);
                    prefix.truncate(mark);
                }
            }
        }
    }
}
