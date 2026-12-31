use crate::model::finalseg_model;
use crate::trie::{D2CachePtr, Trie};
use rustc_hash::FxHashSet;
use std::cell::RefCell;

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
fn utf8_3_char(bytes: &[u8], i: usize) -> char {
    let u = (((bytes[i] & 0x0F) as u32) << 12)
        | (((bytes[i + 1] & 0x3F) as u32) << 6)
        | ((bytes[i + 2] & 0x3F) as u32);
    unsafe { char::from_u32_unchecked(u) }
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
const PREV_STATES: [[usize; 2]; 4] = [[2, 3], [1, 0], [0, 1], [3, 2]];

fn finalseg_viterbi_into(chars: &[char], route: &mut [usize], back: &mut [[u8; 4]]) {
    let model = finalseg_model();
    let n = chars.len();
    let mut v = [0.0f64; 4];
    let first = chars[0] as u32;
    let em0 = model.emit4(first);
    for y in 0..4 {
        v[y] = model.start[y] + em0[y];
    }
    back[0] = [0; 4];
    let tr = &model.trans_f;
    for t in 1..n {
        let ch = chars[t] as u32;
        let mut nv = [0.0f64; 4];
        let mut bk = [0u8; 4];
        let em = model.emit4(ch);
        for y in 0..4 {
            let em_y = em[y];
            let prev = PREV_STATES[y];
            let y0 = prev[0];
            let y1 = prev[1];
            let c0 = v[y0] + tr[y0][y] + em_y;
            let c1 = v[y1] + tr[y1][y] + em_y;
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
    let mut it = blk.chars();
    let first = match it.next() {
        Some(c) => c,
        None => return,
    };
    match it.next() {
        None => {
            out.push((base, base + first.len_utf8()));
            return;
        }
        Some(second) => {
            if it.next().is_none() && is_han(first) && is_han(second) {
                finalseg_cut_two_han_ranges(blk, &[first, second], base, force, out);
                return;
            }
        }
    }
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

#[inline]
fn finalseg_cut_two_han_ranges(
    buf: &str,
    chars: &[char],
    base: usize,
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
) {
    let ch0 = chars[0];
    let c0 = ch0 as u32;
    let c1 = chars[1] as u32;
    let b0 = ch0.len_utf8();
    let model = finalseg_model();
    let em0 = model.emit4(c0);
    let mut v = [0.0f64; 4];
    for y in 0..4 {
        v[y] = model.start[y] + em0[y];
    }
    let tr = &model.trans_f;
    let em = model.emit4(c1);
    let mut nv = [0.0f64; 4];
    let mut bk = [0u8; 4];
    for y in 0..4 {
        let em_y = em[y];
        let prev = PREV_STATES[y];
        let y0 = prev[0];
        let y1 = prev[1];
        let c0v = v[y0] + tr[y0][y] + em_y;
        let c1v = v[y1] + tr[y1][y] + em_y;
        let (best, best_y) = if c1v > c0v || (c1v == c0v && FINAL_RANK[y1] > FINAL_RANK[y0]) {
            (c1v, y1)
        } else {
            (c0v, y0)
        };
        nv[y] = best;
        bk[y] = best_y as u8;
    }
    let s1 = if nv[3] > nv[2] || (nv[3] == nv[2] && FINAL_RANK[3] > FINAL_RANK[2]) {
        3usize
    } else {
        2usize
    };
    let route = [bk[s1] as usize, s1];
    let offs = [0usize, b0, buf.len()];
    let mut begin = 0usize;
    let mut nexti = 0usize;
    for (i, &st) in route.iter().enumerate() {
        if st == 0 {
            begin = i;
        } else if st == 2 {
            push_force_range(buf, offs[begin], offs[i + 1], base, force, out);
            nexti = i + 1;
        } else if st == 3 {
            push_force_range(buf, offs[i], offs[i + 1], base, force, out);
            nexti = i + 1;
        }
    }
    if nexti < 2 {
        push_force_range(buf, offs[nexti], offs[2], base, force, out);
    }
}

fn emit_finalseg_skip_ranges(blk: &str, base: usize, out: &mut Vec<TokenRange>) {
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
                out.push((base + seg_start, base + start));
            }
            out.push((base + start, base + i));
            seg_start = i;
        } else {
            let b = bytes[i];
            let len = if b < 0x80 {
                1
            } else if b >> 5 == 0b110 {
                2
            } else if b >> 4 == 0b1110 {
                3
            } else {
                4
            };
            i += len;
        }
    }
    if seg_start < n {
        out.push((base + seg_start, base + n));
    }
}

pub fn finalseg_cut_range_into(
    blk: &str,
    base: usize,
    force: &FxHashSet<String>,
    out: &mut Vec<TokenRange>,
    sc: &mut HmmScratch,
) {
    if blk.is_empty() {
        return;
    }
    let n = blk.len();
    let mut cur_kind: Option<bool> = None;
    let mut part_start = 0usize;
    for (i, ch) in blk.char_indices() {
        let kind = is_han(ch);
        match cur_kind {
            None => {
                cur_kind = Some(kind);
                part_start = i;
            }
            Some(prev) if prev != kind => {
                if prev {
                    finalseg_cut_han_block_ranges(
                        &blk[part_start..i],
                        base + part_start,
                        force,
                        out,
                        sc,
                    );
                } else {
                    emit_finalseg_skip_ranges(&blk[part_start..i], base + part_start, out);
                }
                part_start = i;
                cur_kind = Some(kind);
            }
            _ => {}
        }
    }
    if part_start < n {
        if cur_kind == Some(true) {
            finalseg_cut_han_block_ranges(&blk[part_start..], base + part_start, force, out, sc);
        } else {
            emit_finalseg_skip_ranges(&blk[part_start..], base + part_start, out);
        }
    }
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
    search_words: Vec<TokenRange>,
    search_chars: Vec<char>,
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
            search_words: Vec::new(),
            search_chars: Vec::new(),
        }
    }
}

thread_local! {
    static CUT_SCRATCH: RefCell<CutScratch> = RefCell::new(CutScratch::new());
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

fn emit_skip_range(blk: &str, base: usize, cut_all: bool, out: &mut Vec<TokenRange>) {
    let blen = blk.len();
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

impl Trie {
    pub fn cut(
        &self,
        sentence: &str,
        cut_all: bool,
        hmm: bool,
        force: &FxHashSet<String>,
    ) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        CUT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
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
        });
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
        let log_total = self.log_total();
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
        let log_total = self.log_total();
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
        CUT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            self.cut_ranges_with_scratch(sentence, cut_all, hmm, force, out, &mut sc);
        });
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
        if !sentence.is_empty() {
            out.reserve(sentence.len() / 3 + 16);
        }
        let mut cur_kind: Option<bool> = None;
        let mut blk_start = 0usize;
        let d2_cache = self.acquire_d2_cache();
        sc.chars.clear();
        sc.offs.clear();
        for (i, ch) in sentence.char_indices() {
            let kind = is_han_top(ch);
            match cur_kind {
                None => {
                    cur_kind = Some(kind);
                    blk_start = i;
                    if kind {
                        sc.chars.clear();
                        sc.offs.clear();
                    }
                }
                Some(prev) if prev != kind => {
                    if blk_start < i {
                        if prev {
                            sc.offs.push(i);
                            self.process_top_ranges(
                                sentence, blk_start, i, cut_all, hmm, force, out, sc, d2_cache,
                            );
                        } else {
                            emit_skip_range(&sentence[blk_start..i], blk_start, cut_all, out);
                        }
                    }
                    blk_start = i;
                    cur_kind = Some(kind);
                    if kind {
                        sc.chars.clear();
                        sc.offs.clear();
                    }
                }
                _ => {}
            }
            if kind {
                sc.chars.push(ch);
                sc.offs.push(i);
            }
        }
        if blk_start < sentence.len() {
            if cur_kind == Some(true) {
                sc.offs.push(sentence.len());
                self.process_top_ranges(
                    sentence,
                    blk_start,
                    sentence.len(),
                    cut_all,
                    hmm,
                    force,
                    out,
                    sc,
                    d2_cache,
                );
            } else {
                emit_skip_range(&sentence[blk_start..], blk_start, cut_all, out);
            }
        }
    }

    #[inline]
    fn process_top_ranges(
        &self,
        sentence: &str,
        blk_start: usize,
        blk_end: usize,
        cut_all: bool,
        hmm: bool,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
        d2_cache: Option<D2CachePtr>,
    ) {
        if cut_all {
            self.cut_all_block_ranges(out, sc);
        } else if hmm {
            self.cut_accurate_block_ranges(sentence, force, out, sc, d2_cache);
        } else {
            self.cut_no_hmm_block_ranges(out, sc, d2_cache);
        }
    }

    fn cut_accurate_block_ranges(
        &self,
        sentence: &str,
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
        d2_cache: Option<D2CachePtr>,
    ) {
        let log_total = self.log_total();
        self.best_path_into_cached(
            &sc.chars,
            log_total,
            &mut sc.next,
            &mut sc.score,
            d2_cache,
        );
        let n = sc.chars.len();
        let chars = &sc.chars;
        let next = &sc.next;
        let offs = &sc.offs;
        let mut x = 0usize;
        let mut has_buf = false;
        let mut buf_start = 0usize;
        let mut buf_end = 0usize;
        let mut buf_cstart = 0usize;
        while x < n {
            let y = next[x];
            let pos = offs[x];
            let end_pos = offs[y];
            if y - x == 1 {
                if !has_buf {
                    buf_start = pos;
                    buf_cstart = x;
                    has_buf = true;
                }
                buf_end = end_pos;
            } else {
                if has_buf {
                    let buf_len = x - buf_cstart;
                    if buf_len == 1 {
                        out.push((buf_start, buf_end));
                    } else {
                        let sub_chars = &chars[buf_cstart..x];
                        let hmm = &mut sc.hmm;
                        self.flush_hmm_buf_ranges(
                            sentence,
                            buf_start,
                            buf_end,
                            sub_chars,
                            force,
                            out,
                            hmm,
                            d2_cache,
                        );
                    }
                    has_buf = false;
                }
                out.push((pos, end_pos));
            }
            x = y;
        }
        if has_buf {
            if n - buf_cstart == 1 {
                out.push((buf_start, buf_end));
            } else {
                let sub_chars = &chars[buf_cstart..n];
                let hmm = &mut sc.hmm;
                self.flush_hmm_buf_ranges(
                    sentence, buf_start, buf_end, sub_chars, force, out, hmm, d2_cache,
                );
            }
        }
    }

    fn flush_hmm_buf_ranges(
        &self,
        sentence: &str,
        start: usize,
        end: usize,
        chars: &[char],
        force: &FxHashSet<String>,
        out: &mut Vec<TokenRange>,
        hmm: &mut HmmScratch,
        d2_cache: Option<D2CachePtr>,
    ) {
        let buf = &sentence[start..end];
        if chars.len() == 1 {
            out.push((start, end));
        } else if !self.is_truthy_slice(chars, d2_cache) {
            if chars.len() == 2 {
                if is_han(chars[0]) && is_han(chars[1]) {
                    finalseg_cut_two_han_ranges(buf, chars, start, force, out);
                } else {
                    finalseg_cut_range_into(buf, start, force, out, hmm);
                }
            } else {
                let mut all_han = true;
                for &ch in chars {
                    if !is_han(ch) {
                        all_han = false;
                        break;
                    }
                }
                if all_han {
                    finalseg_cut_han_block_ranges(buf, start, force, out, hmm);
                } else {
                    finalseg_cut_range_into(buf, start, force, out, hmm);
                }
            }
        } else {
            let mut p = start;
            for &ch in chars {
                let q = p + ch.len_utf8();
                out.push((p, q));
                p = q;
            }
        }
    }

    fn cut_no_hmm_block_ranges(
        &self,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
        d2_cache: Option<D2CachePtr>,
    ) {
        let log_total = self.log_total();
        self.best_path_into_cached(
            &sc.chars,
            log_total,
            &mut sc.next,
            &mut sc.score,
            d2_cache,
        );
        let n = sc.chars.len();
        let chars = &sc.chars;
        let next = &sc.next;
        let offs = &sc.offs;
        let mut x = 0usize;
        let mut has_buf = false;
        let mut buf_start = 0usize;
        let mut buf_end = 0usize;
        while x < n {
            let y = next[x];
            let pos = offs[x];
            let end_pos = offs[y];
            if y - x == 1 && is_ascii_alnum(chars[x]) {
                if !has_buf {
                    buf_start = pos;
                    has_buf = true;
                }
                buf_end = end_pos;
            } else {
                if has_buf {
                    out.push((buf_start, buf_end));
                    has_buf = false;
                }
                out.push((pos, end_pos));
            }
            x = y;
        }
        if has_buf {
            out.push((buf_start, buf_end));
        }
    }

    fn cut_all_block_ranges(
        &self,
        out: &mut Vec<TokenRange>,
        sc: &mut CutScratch,
    ) {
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
                let a = sc.offs[k];
                let b = sc.offs[end0 + 1];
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
                        out.push((sc.offs[k], sc.offs[j + 1]));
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
        if !sentence.is_empty() {
            out.reserve(sentence.len() / 3 + 16);
        }
        CUT_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let mut words = std::mem::take(&mut sc.search_words);
            words.clear();
            self.cut_ranges_with_scratch(sentence, false, hmm, force, &mut words, &mut sc);
            let mut chars = std::mem::take(&mut sc.search_chars);
            let d2_cache = self.acquire_d2_cache();
            for &(a, b) in &words {
                let bytes = unsafe { sentence.as_bytes().get_unchecked(a..b) };
                let blen = bytes.len();
                if blen < 3
                    || (blen == 3 && bytes[0] >= 0xE0)
                    || (blen == 6 && bytes[0] >= 0xE0 && bytes[3] >= 0xE0)
                {
                    out.push((a, b));
                    continue;
                }
                if blen == 9
                    && bytes[0] >= 0xE0
                    && bytes[0] < 0xF0
                    && bytes[3] >= 0xE0
                    && bytes[3] < 0xF0
                    && bytes[6] >= 0xE0
                    && bytes[6] < 0xF0
                {
                    let c0 = utf8_3_char(bytes, 0);
                    let c1 = utf8_3_char(bytes, 3);
                    let c2 = utf8_3_char(bytes, 6);
                    let p1 = a + 3;
                    let p2 = a + 6;
                    if self.is_truthy_two(c0 as u32, c1 as u32, d2_cache) {
                        out.push((a, p2));
                    }
                    if self.is_truthy_two(c1 as u32, c2 as u32, d2_cache) {
                        out.push((p1, b));
                    }
                    out.push((a, b));
                    continue;
                }
                if blen == 12
                    && bytes[0] >= 0xE0
                    && bytes[0] < 0xF0
                    && bytes[3] >= 0xE0
                    && bytes[3] < 0xF0
                    && bytes[6] >= 0xE0
                    && bytes[6] < 0xF0
                    && bytes[9] >= 0xE0
                    && bytes[9] < 0xF0
                {
                    let c0 = utf8_3_char(bytes, 0);
                    let c1 = utf8_3_char(bytes, 3);
                    let c2 = utf8_3_char(bytes, 6);
                    let c3 = utf8_3_char(bytes, 9);
                    let p1 = a + 3;
                    let p2 = a + 6;
                    let p3 = a + 9;
                    if self.is_truthy_two(c0 as u32, c1 as u32, d2_cache) {
                        out.push((a, p2));
                    }
                    if self.is_truthy_two(c1 as u32, c2 as u32, d2_cache) {
                        out.push((p1, p3));
                    }
                    if self.is_truthy_two(c2 as u32, c3 as u32, d2_cache) {
                        out.push((p2, b));
                    }
                    if self.is_truthy_slice(&[c0, c1, c2], d2_cache) {
                        out.push((a, p3));
                    }
                    if self.is_truthy_slice(&[c1, c2, c3], d2_cache) {
                        out.push((p1, b));
                    }
                    out.push((a, b));
                    continue;
                }
                let w = unsafe { sentence.get_unchecked(a..b) };
                let mut it = w.chars();
                let c0 = match it.next() {
                    Some(c) => c,
                    None => continue,
                };
                let c1 = match it.next() {
                    Some(c) => c,
                    None => {
                        out.push((a, b));
                        continue;
                    }
                };
                let c2 = match it.next() {
                    Some(c) => c,
                    None => {
                        out.push((a, b));
                        continue;
                    }
                };
                let l0 = c0.len_utf8();
                let l1 = c1.len_utf8();
                let c3 = match it.next() {
                    Some(c) => c,
                    None => {
                        let p1 = a + l0;
                        let p2 = p1 + l1;
                        if self.is_truthy_two(c0 as u32, c1 as u32, d2_cache) {
                            out.push((a, p2));
                        }
                        if self.is_truthy_two(c1 as u32, c2 as u32, d2_cache) {
                            out.push((p1, b));
                        }
                        out.push((a, b));
                        continue;
                    }
                };
                let l2 = c2.len_utf8();
                let c4 = it.next();
                if c4.is_none() {
                    let p1 = a + l0;
                    let p2 = p1 + l1;
                    let p3 = p2 + l2;
                    if self.is_truthy_two(c0 as u32, c1 as u32, d2_cache) {
                        out.push((a, p2));
                    }
                    if self.is_truthy_two(c1 as u32, c2 as u32, d2_cache) {
                        out.push((p1, p3));
                    }
                    if self.is_truthy_two(c2 as u32, c3 as u32, d2_cache) {
                        out.push((p2, b));
                    }
                    if self.is_truthy_slice(&[c0, c1, c2], d2_cache) {
                        out.push((a, p3));
                    }
                    if self.is_truthy_slice(&[c1, c2, c3], d2_cache) {
                        out.push((p1, b));
                    }
                    out.push((a, b));
                    continue;
                }
                chars.clear();
                sc.offs.clear();
                chars.push(c0);
                chars.push(c1);
                chars.push(c2);
                chars.push(c3);
                sc.offs.push(a);
                sc.offs.push(a + l0);
                sc.offs.push(a + l0 + l1);
                sc.offs.push(a + l0 + l1 + l2);
                if c4.is_some() {
                    for (i, ch) in w.char_indices().skip(4) {
                        sc.offs.push(a + i);
                        chars.push(ch);
                    }
                }
                sc.offs.push(b);
                let n = chars.len();
                for i in 0..n - 1 {
                    if self.is_truthy_slice(&chars[i..i + 2], d2_cache) {
                        out.push((sc.offs[i], sc.offs[i + 2]));
                    }
                }
                if n > 3 {
                    for i in 0..n - 2 {
                        if self.is_truthy_slice(&chars[i..i + 3], d2_cache) {
                            out.push((sc.offs[i], sc.offs[i + 3]));
                        }
                    }
                }
                out.push((a, b));
            }
            sc.search_chars = chars;
            sc.search_words = words;
        });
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
