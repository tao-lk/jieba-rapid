use crate::model::finalseg_model;
use crate::trie::Trie;
use rustc_hash::FxHashSet;

pub const MIN_FLOAT: f64 = -3.14e100;

#[inline]
pub fn is_han(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FD5).contains(&u)
}

#[inline]
pub fn is_ascii_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

#[inline]
pub fn is_han_top(c: char) -> bool {
    is_han(c) || is_ascii_alnum(c) || matches!(c, '+' | '#' | '&' | '.' | '_' | '%' | '-')
}

#[inline]
pub fn is_han_internal(c: char) -> bool {
    is_han(c) || is_ascii_alnum(c) || matches!(c, '+' | '#' | '&' | '.' | '_')
}

#[inline]
pub fn is_py_space(c: char) -> bool {
    let u = c as u32;
    (0x09..=0x0D).contains(&u)
        || (0x1C..=0x1F).contains(&u)
        || u == 0x20
        || u == 0x85
        || u == 0xA0
        || u == 0x1680
        || (0x2000..=0x200A).contains(&u)
        || u == 0x2028
        || u == 0x2029
        || u == 0x202F
        || u == 0x205F
        || u == 0x3000
}

pub fn split_han_blocks<F: Fn(char) -> bool>(s: &str, pred: F) -> Vec<&str> {
    let mut blocks: Vec<&str> = Vec::new();
    let mut cur_kind: Option<bool> = None;
    let mut block_start = 0usize;
    for (i, ch) in s.char_indices() {
        let kind = pred(ch);
        match cur_kind {
            None => {
                cur_kind = Some(kind);
                block_start = i;
            }
            Some(prev) if prev != kind => {
                if block_start < i {
                    blocks.push(&s[block_start..i]);
                }
                block_start = i;
                cur_kind = Some(kind);
            }
            _ => {}
        }
    }
    if block_start < s.len() {
        blocks.push(&s[block_start..]);
    }
    blocks
}

pub fn split_skip_preserve(s: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let ch = s[i..].chars().next().unwrap();
        let mlen = if ch == '\r' && s[i + 1..].starts_with('\n') {
            2
        } else if is_py_space(ch) {
            ch.len_utf8()
        } else {
            0
        };
        if mlen > 0 {
            out.push(&s[seg_start..i]);
            out.push(&s[i..i + mlen]);
            i += mlen;
            seg_start = i;
        } else {
            i += ch.len_utf8();
        }
    }
    out.push(&s[seg_start..]);
    out
}

#[inline]
pub fn is_skip_piece(seg: &str) -> bool {
    if seg == "\r\n" {
        return true;
    }
    let mut it = seg.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => is_py_space(c),
        _ => false,
    }
}

pub fn split_finalseg_skip(blk: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let bytes = blk.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < n {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < n && bytes[i] == b'%' {
                i += 1;
            }
            if seg_start < start {
                out.push(&blk[seg_start..start]);
            }
            out.push(&blk[start..i]);
            seg_start = i;
        } else {
            let ch = blk[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    if seg_start < n {
        out.push(&blk[seg_start..]);
    }
    out
}

pub fn split_detail_skip(blk: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let bytes = blk.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < n {
        let b = bytes[i];
        if b.is_ascii_digit() || b == b'.' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if seg_start < start {
                out.push(&blk[seg_start..start]);
            }
            out.push(&blk[start..i]);
            seg_start = i;
        } else if b.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if seg_start < start {
                out.push(&blk[seg_start..start]);
            }
            out.push(&blk[start..i]);
            seg_start = i;
        } else {
            let ch = blk[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    if seg_start < n {
        out.push(&blk[seg_start..]);
    }
    out
}

const FINAL_RANK: [u8; 4] = [0, 2, 1, 3];
const PREV_STATES: [&[usize]; 4] = [&[2, 3], &[1, 0], &[0, 1], &[3, 2]];

fn finalseg_viterbi_into(chars: &[char], route: &mut [usize], back: &mut [[u8; 4]]) {
    let model = finalseg_model();
    let n = chars.len();
    let mut v = [0.0f64; 4];
    let first = chars[0] as u32;
    for y in 0..4 {
        v[y] = model.start[y] + model.emit_of(y, first);
    }
    back[0] = [0; 4];
    for t in 1..n {
        let ch = chars[t] as u32;
        let mut nv = [0.0f64; 4];
        let mut bk = [0u8; 4];
        let e0 = model.emit_of(0, ch);
        let e1 = model.emit_of(1, ch);
        let e2 = model.emit_of(2, ch);
        let e3 = model.emit_of(3, ch);
        let em = [e0, e1, e2, e3];
        for y in 0..4 {
            let em_y = em[y];
            let prev = PREV_STATES[y];
            let y0 = prev[0];
            let y1 = prev[1];
            let c0 = v[y0] + model.trans[y0][y].unwrap_or(MIN_FLOAT) + em_y;
            let c1 = v[y1] + model.trans[y1][y].unwrap_or(MIN_FLOAT) + em_y;
            let (best, best_y) = if c1 > c0 || (c1 == c0 && FINAL_RANK[y1] > FINAL_RANK[y0]) {
                (c1, y1)
            } else {
                (c0, y0)
            };
            nv[y] = best;
            bk[y] = best_y as u8;
        }
        v = nv;
        back[t] = bk;
    }
    let mut state = if v[3] > v[2] || (v[3] == v[2] && FINAL_RANK[3] > FINAL_RANK[2]) {
        3usize
    } else {
        2usize
    };
    route[n - 1] = state;
    for t in (1..n).rev() {
        state = back[t][state] as usize;
        route[t - 1] = state;
    }
}

fn emit_route_words(
    sentence: &str,
    offs: &[usize],
    route: &[usize],
    force: &FxHashSet<String>,
    out: &mut Vec<String>,
) {
    let n = route.len();
    let mut begin = 0usize;
    let mut nexti = 0usize;
    for (i, &state) in route.iter().enumerate() {
        if state == 0 {
            begin = i;
        } else if state == 2 {
            push_force_word(&sentence[offs[begin]..offs[i + 1]], force, out);
            nexti = i + 1;
        } else if state == 3 {
            push_force_word(&sentence[offs[i]..offs[i + 1]], force, out);
            nexti = i + 1;
        }
    }
    if nexti < n {
        push_force_word(&sentence[offs[nexti]..offs[n]], force, out);
    }
}

pub struct HmmScratch {
    chars: Vec<char>,
    offs: Vec<usize>,
    back: Vec<[u8; 4]>,
    route: Vec<usize>,
}

impl HmmScratch {
    pub fn new() -> Self {
        Self {
            chars: Vec::new(),
            offs: Vec::new(),
            back: Vec::new(),
            route: Vec::new(),
        }
    }
}

pub fn finalseg_cut_han_block(
    blk: &str,
    force: &FxHashSet<String>,
    out: &mut Vec<String>,
    sc: &mut HmmScratch,
) {
    sc.chars.clear();
    sc.offs.clear();
    for (b, ch) in blk.char_indices() {
        sc.chars.push(ch);
        sc.offs.push(b);
    }
    sc.offs.push(blk.len());
    let n = sc.chars.len();
    sc.back.resize(n, [0u8; 4]);
    sc.route.resize(n, 0);
    finalseg_viterbi_into(&sc.chars, &mut sc.route, &mut sc.back);
    emit_route_words(blk, &sc.offs, &sc.route, force, out);
}

pub fn finalseg_cut_into_with(
    sentence: &str,
    force: &FxHashSet<String>,
    out: &mut Vec<String>,
    sc: &mut HmmScratch,
) {
    if sentence.is_empty() {
        return;
    }
    for blk in split_han_blocks(sentence, is_han) {
        let first = blk.chars().next().unwrap();
        if is_han(first) {
            finalseg_cut_han_block(blk, force, out, sc);
        } else {
            for piece in split_finalseg_skip(blk) {
                if !piece.is_empty() {
                    out.push(piece.to_string());
                }
            }
        }
    }
}

pub fn finalseg_cut_into(sentence: &str, force: &FxHashSet<String>, out: &mut Vec<String>) {
    let mut sc = HmmScratch::new();
    finalseg_cut_into_with(sentence, force, out, &mut sc);
}

#[inline]
fn push_force_word(word: &str, force: &FxHashSet<String>, out: &mut Vec<String>) {
    if force.is_empty() || !force.contains(word) {
        out.push(word.to_string());
    } else {
        for ch in word.chars() {
            out.push(ch.to_string());
        }
    }
}

pub type TokenRange = (usize, usize);

fn emit_route_words_ranges(
    blk: &str,
    base: usize,
    offs: &[usize],
    route: &[usize],
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
) {
    let n = route.len();
    let mut begin = 0usize;
    let mut nexti = 0usize;
    for (i, &state) in route.iter().enumerate() {
        if state == 0 {
            begin = i;
        } else if state == 2 {
            push_force_range(blk, offs[begin], offs[i + 1], base, force, out);
            nexti = i + 1;
        } else if state == 3 {
            push_force_range(blk, offs[i], offs[i + 1], base, force, out);
            nexti = i + 1;
        }
    }
    if nexti < n {
        push_force_range(blk, offs[nexti], offs[n], base, force, out);
    }
}

#[inline]
fn push_force_range(
    blk: &str,
    rel_start: usize,
    rel_end: usize,
    base: usize,
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
) {
    let word = &blk[rel_start..rel_end];
    if force.is_empty() || !force.contains(word) {
        out.push((base + rel_start, base + rel_end));
    } else {
        let mut p = base + rel_start;
        for ch in word.chars() {
            let q = p + ch.len_utf8();
            out.push((p, q));
            p = q;
        }
    }
}

pub fn finalseg_cut_han_block_ranges(
    blk: &str,
    base: usize,
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
    sc: &mut HmmScratch,
) {
    sc.chars.clear();
    sc.offs.clear();
    for (b, ch) in blk.char_indices() {
        sc.chars.push(ch);
        sc.offs.push(b);
    }
    sc.offs.push(blk.len());
    let n = sc.chars.len();
    sc.back.resize(n, [0u8; 4]);
    sc.route.resize(n, 0);
    finalseg_viterbi_into(&sc.chars, &mut sc.route, &mut sc.back);
    emit_route_words_ranges(blk, base, &sc.offs, &sc.route, force, out);
}

pub fn finalseg_cut_range(
    blk: &str,
    base: usize,
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
    sc: &mut HmmScratch,
) {
    if blk.is_empty() {
        return;
    }
    let ptr = blk.as_ptr() as usize;
    for part in split_han_blocks(blk, is_han) {
        let part_base = base + (part.as_ptr() as usize - ptr);
        let first = part.chars().next().unwrap();
        if is_han(first) {
            finalseg_cut_han_block_ranges(part, part_base, force, out, sc);
        } else {
            for piece in split_finalseg_skip(part) {
                if !piece.is_empty() {
                    let pbase = base + (piece.as_ptr() as usize - ptr);
                    out.push((pbase, pbase + piece.len()));
                }
            }
        }
    }
}

fn block_offsets(block: &str) -> (Vec<char>, Vec<usize>) {
    let chars: Vec<char> = block.chars().collect();
    let mut offs: Vec<usize> = block.char_indices().map(|(i, _)| i).collect();
    offs.push(block.len());
    (chars, offs)
}

pub struct CutScratch {
    chars: Vec<char>,
    offs: Vec<usize>,
    next: Vec<usize>,
    score: Vec<f64>,
    buf: String,
    hmm: HmmScratch,
    ends: Vec<usize>,
}

impl CutScratch {
    pub fn new() -> Self {
        Self {
            chars: Vec::new(),
            offs: Vec::new(),
            next: Vec::new(),
            score: Vec::new(),
            buf: String::new(),
            hmm: HmmScratch::new(),
            ends: Vec::new(),
        }
    }
}

#[inline]
fn fill_block(block: &str, chars: &mut Vec<char>, offs: &mut Vec<usize>) {
    chars.clear();
    offs.clear();
    let n = block.len();
    if chars.capacity() < n {
        chars.reserve(n - chars.capacity());
    }
    if offs.capacity() < n + 1 {
        offs.reserve(n + 1 - offs.capacity());
    }
    for (b, ch) in block.char_indices() {
        chars.push(ch);
        offs.push(b);
    }
    offs.push(block.len());
}

impl Trie {
    pub fn cut(
        &self,
        sentence: &str,
        cut_all: bool,
        hmm: bool,
        force: &FxHashSet<String>,
    ) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut sc = CutScratch::new();
        for blk in split_han_blocks(sentence, is_han_top) {
            let first = blk.chars().next().unwrap();
            if is_han_top(first) {
                if cut_all {
                    self.cut_all_block(blk, &mut out);
                } else if hmm {
                    self.cut_accurate_block(blk, force, &mut out, &mut sc);
                } else {
                    self.cut_no_hmm_block(blk, &mut out, &mut sc);
                }
            } else {
                for seg in split_skip_preserve(blk) {
                    if is_skip_piece(seg) {
                        out.push(seg.to_string());
                    } else if !cut_all {
                        for ch in seg.chars() {
                            out.push(ch.to_string());
                        }
                    } else {
                        out.push(seg.to_string());
                    }
                }
            }
        }
        out
    }

    fn cut_accurate_block(
        &self,
        block: &str,
        force: &FxHashSet<String>,
        out: &mut Vec<String>,
        sc: &mut CutScratch,
    ) {
        fill_block(block, &mut sc.chars, &mut sc.offs);
        let log_total = (self.total as f64).ln();
        self.best_path_into(&sc.chars, log_total, &mut sc.next, &mut sc.score);
        let n = sc.chars.len();
        let mut x = 0usize;
        sc.buf.clear();
        while x < n {
            let y = sc.next[x];
            let word = &block[sc.offs[x]..sc.offs[y]];
            if y - x == 1 {
                sc.buf.push_str(word);
            } else {
                if !sc.buf.is_empty() {
                    let buf = std::mem::take(&mut sc.buf);
                    self.flush_hmm_buf(&buf, force, out, &mut sc.hmm);
                    sc.buf = buf;
                    sc.buf.clear();
                }
                out.push(word.to_string());
            }
            x = y;
        }
        if !sc.buf.is_empty() {
            let buf = std::mem::take(&mut sc.buf);
            self.flush_hmm_buf(&buf, force, out, &mut sc.hmm);
            sc.buf = buf;
            sc.buf.clear();
        }
    }

    fn flush_hmm_buf(
        &self,
        buf: &str,
        force: &FxHashSet<String>,
        out: &mut Vec<String>,
        hmm: &mut HmmScratch,
    ) {
        let mut it = buf.chars();
        let first = it.next();
        if first.is_some() && it.next().is_none() {
            out.push(buf.to_string());
        } else if !self.is_truthy(buf) {
            let mut all_han = true;
            for ch in buf.chars() {
                if !is_han(ch) {
                    all_han = false;
                    break;
                }
            }
            if all_han {
                finalseg_cut_han_block(buf, force, out, hmm);
            } else {
                finalseg_cut_into_with(buf, force, out, hmm);
            }
        } else {
            for ch in buf.chars() {
                out.push(ch.to_string());
            }
        }
    }

    fn cut_no_hmm_block(&self, block: &str, out: &mut Vec<String>, sc: &mut CutScratch) {
        fill_block(block, &mut sc.chars, &mut sc.offs);
        let log_total = (self.total as f64).ln();
        self.best_path_into(&sc.chars, log_total, &mut sc.next, &mut sc.score);
        let n = sc.chars.len();
        let mut x = 0usize;
        sc.buf.clear();
        while x < n {
            let y = sc.next[x];
            let word = &block[sc.offs[x]..sc.offs[y]];
            if y - x == 1 && is_ascii_alnum(sc.chars[x]) {
                sc.buf.push(sc.chars[x]);
            } else {
                if !sc.buf.is_empty() {
                    let buf = std::mem::take(&mut sc.buf);
                    out.push(buf);
                    sc.buf = String::new();
                }
                out.push(word.to_string());
            }
            x = y;
        }
        if !sc.buf.is_empty() {
            let buf = std::mem::take(&mut sc.buf);
            out.push(buf);
        }
    }

    fn cut_all_block(&self, block: &str, out: &mut Vec<String>) {
        let (chars, offs) = block_offsets(block);
        let dag = self.dag_lists(&chars);
        let mut old_j: isize = -1;
        let mut eng_scan = 0u8;
        let mut eng_buf = String::new();
        for (k, ends) in dag.iter().enumerate() {
            if eng_scan == 1 && !is_ascii_alnum(chars[k]) {
                eng_scan = 0;
                out.push(eng_buf.clone());
                eng_buf.clear();
            }
            if ends.len() == 1 && (k as isize) > old_j {
                let word = &block[offs[k]..offs[ends[0] + 1]];
                if is_ascii_alnum(chars[k]) {
                    if eng_scan == 0 {
                        eng_scan = 1;
                        eng_buf.clear();
                        eng_buf.push_str(word);
                    } else {
                        eng_buf.push_str(word);
                    }
                }
                if eng_scan == 0 {
                    out.push(word.to_string());
                }
                old_j = ends[0] as isize;
            } else {
                for &j in ends {
                    if j > k {
                        out.push(block[offs[k]..offs[j + 1]].to_string());
                        old_j = j as isize;
                    }
                }
            }
        }
        if eng_scan == 1 {
            out.push(eng_buf);
        }
    }

    pub fn cut_ranges(
        &self,
        sentence: &str,
        cut_all: bool,
        hmm: bool,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
    ) {
        let mut sc = CutScratch::new();
        self.cut_ranges_with_scratch(sentence, cut_all, hmm, force, out, &mut sc);
    }

    pub fn cut_ranges_with_scratch(
        &self,
        sentence: &str,
        cut_all: bool,
        hmm: bool,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
    ) {
        let sp = sentence.as_ptr() as usize;
        for blk in split_han_blocks(sentence, is_han_top) {
            let base = blk.as_ptr() as usize - sp;
            let first = blk.chars().next().unwrap();
            if is_han_top(first) {
                if cut_all {
                    self.cut_all_block_ranges(blk, base, out, sc);
                } else if hmm {
                    self.cut_accurate_block_ranges(sentence, blk, base, force, out, sc);
                } else {
                    self.cut_no_hmm_block_ranges(blk, base, out, sc);
                }
            } else {
                let bytes = blk.as_bytes();
                let blen = bytes.len();
                let mut i = 0usize;
                let mut seg_start = 0usize;
                while i < blen {
                    let ch = blk[i..].chars().next().unwrap();
                    let mlen = if ch == '\r' && blk[i + 1..].starts_with('\n') {
                        2
                    } else if is_py_space(ch) {
                        ch.len_utf8()
                    } else {
                        0
                    };
                    if mlen > 0 {
                        let a = base + seg_start;
                        let mid = base + i;
                        let e = base + i + mlen;
                        if cut_all {
                            out.push((a, mid));
                        } else {
                            let mut p = a;
                            for c in blk[seg_start..i].chars() {
                                let q = p + c.len_utf8();
                                out.push((p, q));
                                p = q;
                            }
                        }
                        out.push((mid, e));
                        i += mlen;
                        seg_start = i;
                    } else {
                        i += ch.len_utf8();
                    }
                }
                let a = base + seg_start;
                let e = base + blen;
                if cut_all {
                    out.push((a, e));
                } else {
                    let mut p = a;
                    for c in blk[seg_start..].chars() {
                        let q = p + c.len_utf8();
                        out.push((p, q));
                        p = q;
                    }
                }
            }
        }
    }

    fn cut_accurate_block_ranges(
        &self,
        sentence: &str,
        block: &str,
        base: usize,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
    ) {
        fill_block(block, &mut sc.chars, &mut sc.offs);
        let log_total = (self.total as f64).ln();
        self.best_path_into(&sc.chars, log_total, &mut sc.next, &mut sc.score);
        let n = sc.chars.len();
        let mut x = 0usize;
        let mut has_buf = false;
        let mut buf_start = 0usize;
        let mut buf_end = 0usize;
        while x < n {
            let y = sc.next[x];
            if y - x == 1 {
                if !has_buf {
                    buf_start = base + sc.offs[x];
                    has_buf = true;
                }
                buf_end = base + sc.offs[y];
            } else {
                if has_buf {
                    self.flush_hmm_buf_ranges(
                        sentence,
                        buf_start,
                        buf_end,
                        force,
                        out,
                        &mut sc.hmm,
                    );
                    has_buf = false;
                }
                out.push((base + sc.offs[x], base + sc.offs[y]));
            }
            x = y;
        }
        if has_buf {
            self.flush_hmm_buf_ranges(sentence, buf_start, buf_end, force, out, &mut sc.hmm);
        }
    }

    fn flush_hmm_buf_ranges(
        &self,
        sentence: &str,
        start: usize,
        end: usize,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        hmm: &mut HmmScratch,
    ) {
        let buf = &sentence[start..end];
        let mut it = buf.chars();
        let first = it.next();
        if first.is_some() && it.next().is_none() {
            out.push((start, end));
        } else if !self.is_truthy(buf) {
            let mut all_han = true;
            for ch in buf.chars() {
                if !is_han(ch) {
                    all_han = false;
                    break;
                }
            }
            if all_han {
                finalseg_cut_han_block_ranges(buf, start, force, out, hmm);
            } else {
                finalseg_cut_range(buf, start, force, out, hmm);
            }
        } else {
            let mut p = start;
            for ch in buf.chars() {
                let q = p + ch.len_utf8();
                out.push((p, q));
                p = q;
            }
        }
    }

    fn cut_no_hmm_block_ranges(
        &self,
        block: &str,
        base: usize,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
    ) {
        fill_block(block, &mut sc.chars, &mut sc.offs);
        let log_total = (self.total as f64).ln();
        self.best_path_into(&sc.chars, log_total, &mut sc.next, &mut sc.score);
        let n = sc.chars.len();
        let mut x = 0usize;
        let mut has_buf = false;
        let mut buf_start = 0usize;
        let mut buf_end = 0usize;
        while x < n {
            let y = sc.next[x];
            if y - x == 1 && is_ascii_alnum(sc.chars[x]) {
                if !has_buf {
                    buf_start = base + sc.offs[x];
                    has_buf = true;
                }
                buf_end = base + sc.offs[y];
            } else {
                if has_buf {
                    out.push((buf_start, buf_end));
                    has_buf = false;
                }
                out.push((base + sc.offs[x], base + sc.offs[y]));
            }
            x = y;
        }
        if has_buf {
            out.push((buf_start, buf_end));
        }
    }

    fn cut_all_block_ranges(
        &self,
        block: &str,
        base: usize,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
    ) {
        fill_block(block, &mut sc.chars, &mut sc.offs);
        let n = sc.chars.len();
        let mut old_j: isize = -1;
        let mut eng_scan = false;
        let mut eng_start = 0usize;
        let mut eng_end = 0usize;
        for k in 0..n {
            self.dag_ends_into(&sc.chars, k, &mut sc.ends);
            let ends_len = sc.ends.len();
            if eng_scan && !is_ascii_alnum(sc.chars[k]) {
                eng_scan = false;
                out.push((eng_start, eng_end));
            }
            if ends_len == 1 && (k as isize) > old_j {
                let end0 = sc.ends[0];
                let a = base + sc.offs[k];
                let b = base + sc.offs[end0 + 1];
                if is_ascii_alnum(sc.chars[k]) {
                    if !eng_scan {
                        eng_scan = true;
                        eng_start = a;
                    }
                    eng_end = b;
                }
                if !eng_scan {
                    out.push((a, b));
                }
                old_j = end0 as isize;
            } else {
                for idx in 0..ends_len {
                    let j = sc.ends[idx];
                    if j > k {
                        out.push((base + sc.offs[k], base + sc.offs[j + 1]));
                        old_j = j as isize;
                    }
                }
            }
        }
        if eng_scan {
            out.push((eng_start, eng_end));
        }
    }

    pub fn cut_for_search_ranges(
        &self,
        sentence: &str,
        hmm: bool,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
    ) {
        let mut words: Vec<TokenRange> = Vec::new();
        self.cut_ranges(sentence, false, hmm, force, &mut words);
        let mut offs: Vec<usize> = Vec::new();
        for &(a, b) in &words {
            let w = &sentence[a..b];
            let mut probe = w.chars();
            probe.next();
            probe.next();
            if probe.next().is_none() {
                out.push((a, b));
                continue;
            }
            offs.clear();
            for (i, _) in w.char_indices() {
                offs.push(i);
            }
            offs.push(w.len());
            let n = offs.len() - 1;
            if n > 2 {
                for i in 0..n - 1 {
                    let ga = a + offs[i];
                    let gb = a + offs[i + 2];
                    if self.is_truthy(&sentence[ga..gb]) {
                        out.push((ga, gb));
                    }
                }
            }
            if n > 3 {
                for i in 0..n - 2 {
                    let ga = a + offs[i];
                    let gb = a + offs[i + 3];
                    if self.is_truthy(&sentence[ga..gb]) {
                        out.push((ga, gb));
                    }
                }
            }
            out.push((a, b));
        }
    }

    pub fn cut_for_search(
        &self,
        sentence: &str,
        hmm: bool,
        force: &FxHashSet<String>,
    ) -> Vec<String> {
        let words = self.cut(sentence, false, hmm, force);
        let mut out: Vec<String> = Vec::new();
        let mut wchars: Vec<char> = Vec::new();
        for w in words {
            wchars.clear();
            wchars.extend(w.chars());
            let n = wchars.len();
            if n > 2 {
                for i in 0..n - 1 {
                    let gram: String = wchars[i..i + 2].iter().collect();
                    if self.is_truthy(&gram) {
                        out.push(gram);
                    }
                }
            }
            if n > 3 {
                for i in 0..n - 2 {
                    let gram: String = wchars[i..i + 3].iter().collect();
                    if self.is_truthy(&gram) {
                        out.push(gram);
                    }
                }
            }
            out.push(w);
        }
        out
    }

    pub fn tokenize(
        &self,
        sentence: &str,
        mode: &str,
        hmm: bool,
        force: &FxHashSet<String>,
    ) -> Vec<(String, usize, usize)> {
        let words = self.cut(sentence, false, hmm, force);
        let mut out: Vec<(String, usize, usize)> = Vec::new();
        let mut start = 0usize;
        let default_mode = mode == "default";
        let mut wchars: Vec<char> = Vec::new();
        for w in words {
            wchars.clear();
            wchars.extend(w.chars());
            let width = wchars.len();
            if !default_mode {
                if width > 2 {
                    for i in 0..width - 1 {
                        let gram: String = wchars[i..i + 2].iter().collect();
                        if self.is_truthy(&gram) {
                            out.push((gram, start + i, start + i + 2));
                        }
                    }
                }
                if width > 3 {
                    for i in 0..width - 2 {
                        let gram: String = wchars[i..i + 3].iter().collect();
                        if self.is_truthy(&gram) {
                            out.push((gram, start + i, start + i + 3));
                        }
                    }
                }
            }
            out.push((w, start, start + width));
            start += width;
        }
        out
    }
}

pub fn finalseg_cut(sentence: &str, force_words: Option<Vec<String>>) -> Vec<String> {
    let mut force = FxHashSet::default();
    if let Some(words) = force_words {
        force.reserve(words.len());
        for w in words {
            force.insert(w);
        }
    }
    let mut out = Vec::new();
    finalseg_cut_into(sentence, &force, &mut out);
    out
}
