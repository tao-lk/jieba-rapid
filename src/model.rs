use rustc_hash::FxHashMap;
use std::sync::LazyLock;

const LEXICON_BYTES: &[u8] = include_bytes!("../jieba_rapid/assets/lexicon.bin");
const FINALSEG_BYTES: &[u8] = include_bytes!("../jieba_rapid/assets/finalseg.bin");
const POSSEG_BYTES: &[u8] = include_bytes!("../jieba_rapid/assets/posseg.bin");
const IDF_BYTES: &[u8] = include_bytes!("../jieba_rapid/assets/idf.bin");

pub const MIN_FLOAT: f64 = -3.14e100;

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = self.pos + n;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        slice
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn text(&mut self, n: usize) -> String {
        String::from_utf8(self.take(n).to_vec()).unwrap()
    }
    fn rest(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

pub struct LexiconEntry {
    pub word: String,
    pub freq: i64,
    pub tag: String,
}

pub fn load_lexicon_entries() -> (Vec<LexiconEntry>, i64) {
    let mut cur = Cursor::new(LEXICON_BYTES);
    assert_eq!(cur.take(8), b"JRB_LEX1");
    let total = cur.i64();
    let count = cur.u32() as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let wlen = cur.u16() as usize;
        let word = cur.text(wlen);
        let freq = cur.i64();
        let tlen = cur.u8() as usize;
        let tag = cur.text(tlen);
        out.push(LexiconEntry { word, freq, tag });
    }
    (out, total)
}

pub fn lexicon_text() -> String {
    let (entries, _) = load_lexicon_entries();
    let mut out = String::with_capacity(entries.len() * 16);
    for e in &entries {
        out.push_str(&e.word);
        out.push(' ');
        out.push_str(&e.freq.to_string());
        out.push(' ');
        out.push_str(&e.tag);
        out.push('\n');
    }
    out
}

pub fn load_default_tags() -> FxHashMap<String, String> {
    let (entries, _) = load_lexicon_entries();
    let mut tags = FxHashMap::default();
    tags.reserve(entries.len());
    for e in entries {
        tags.insert(e.word, e.tag);
    }
    tags
}

pub struct FinalSegModel {
    pub start: [f64; 4],
    pub trans: [[Option<f64>; 4]; 4],
    pub trans_f: [[f64; 4]; 4],
    pub emit: [FxHashMap<u32, f64>; 4],
    pub emit_idx: Vec<u32>,
    pub emit_rows: Vec<[f64; 4]>,
}

static FINALSEG_MODEL: LazyLock<FinalSegModel> = LazyLock::new(|| {
    let mut cur = Cursor::new(FINALSEG_BYTES);
    assert_eq!(cur.take(8), b"JRB_FIN1");
    let mut start = [0.0; 4];
    for v in start.iter_mut() {
        *v = cur.f64();
    }
    let mut trans = [[None; 4]; 4];
    for row in trans.iter_mut() {
        for cell in row.iter_mut() {
            let v = cur.f64();
            if !v.is_nan() {
                *cell = Some(v);
            }
        }
    }
    let mut emit = [
        FxHashMap::default(),
        FxHashMap::default(),
        FxHashMap::default(),
        FxHashMap::default(),
    ];
    for map in emit.iter_mut() {
        let n = cur.u32() as usize;
        map.reserve(n);
        for _ in 0..n {
            let ch = cur.u32();
            let p = cur.f64();
            map.insert(ch, p);
        }
    }
    let mut used = vec![false; 0x10000];
    for map in emit.iter() {
        for &ch in map.keys() {
            if (ch as usize) < 0x10000 {
                used[ch as usize] = true;
            }
        }
    }
    let mut emit_idx: Vec<u32> = vec![0; 0x10000];
    let mut emit_rows: Vec<[f64; 4]> = vec![[MIN_FLOAT; 4]];
    for (ch, &u) in used.iter().enumerate() {
        if !u {
            continue;
        }
        let id = emit_rows.len();
        emit_idx[ch] = id as u32;
        let mut row = [MIN_FLOAT; 4];
        for s in 0..4 {
            row[s] = emit[s].get(&(ch as u32)).copied().unwrap_or(MIN_FLOAT);
        }
        emit_rows.push(row);
    }
    let mut trans_f = [[MIN_FLOAT; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            trans_f[row][col] = trans[row][col].unwrap_or(MIN_FLOAT);
        }
    }
    FinalSegModel {
        start,
        trans,
        trans_f,
        emit,
        emit_idx,
        emit_rows,
    }
});

impl FinalSegModel {
    #[inline]
    pub fn emit_of(&self, state: usize, ch: u32) -> f64 {
        if (ch as usize) < 0x10000 {
            let id = unsafe { *self.emit_idx.get_unchecked(ch as usize) } as usize;
            let row = unsafe { self.emit_rows.get_unchecked(id) };
            unsafe { *row.get_unchecked(state) }
        } else {
            self.emit[state].get(&ch).copied().unwrap_or(MIN_FLOAT)
        }
    }

    #[inline]
    pub fn emit4(&self, ch: u32) -> [f64; 4] {
        if (ch as usize) < 0x10000 {
            let id = unsafe { *self.emit_idx.get_unchecked(ch as usize) } as usize;
            unsafe { *self.emit_rows.get_unchecked(id) }
        } else {
            [
                self.emit[0].get(&ch).copied().unwrap_or(MIN_FLOAT),
                self.emit[1].get(&ch).copied().unwrap_or(MIN_FLOAT),
                self.emit[2].get(&ch).copied().unwrap_or(MIN_FLOAT),
                self.emit[3].get(&ch).copied().unwrap_or(MIN_FLOAT),
            ]
        }
    }
}

pub fn finalseg_model() -> &'static FinalSegModel {
    &FINALSEG_MODEL
}

pub struct PosModel {
    pub state_count: usize,
    pub state_names: Vec<(String, String)>,
    pub state_rank: Vec<u16>,
    pub start: Vec<f64>,
    pub trans: Vec<f64>,
    pub has_trans: Vec<bool>,
    pub trans_mask: Vec<Vec<u64>>,
    pub mask_words: usize,
    pub emit: Vec<FxHashMap<u32, f64>>,
    pub char_states: FxHashMap<u32, Vec<u16>>,
}

static POS_MODEL: LazyLock<PosModel> = LazyLock::new(|| {
    let mut cur = Cursor::new(POSSEG_BYTES);
    assert_eq!(cur.take(8), b"JRB_POS1");
    let state_count = cur.u32() as usize;
    let mut state_names = Vec::with_capacity(state_count);
    for _ in 0..state_count {
        let blen = cur.u16() as usize;
        let b = cur.text(blen);
        let plen = cur.u16() as usize;
        let p = cur.text(plen);
        state_names.push((b, p));
    }
    let mut start = Vec::with_capacity(state_count);
    for _ in 0..state_count {
        start.push(cur.f64());
    }
    let mut trans = vec![f64::NEG_INFINITY; state_count * state_count];
    let mut has_trans = vec![false; state_count];
    let mask_words = (state_count + 63) / 64;
    let mut trans_mask = vec![vec![0u64; mask_words]; state_count];
    for i in 0..state_count {
        let n = cur.u32() as usize;
        has_trans[i] = n > 0;
        for _ in 0..n {
            let target = cur.u32() as usize;
            let p = cur.f64();
            trans[i * state_count + target] = p;
            trans_mask[i][target / 64] |= 1u64 << (target % 64);
        }
    }
    let mut emit = Vec::with_capacity(state_count);
    for _ in 0..state_count {
        let n = cur.u32() as usize;
        let mut map = FxHashMap::default();
        map.reserve(n);
        for _ in 0..n {
            let ch = cur.u32();
            let p = cur.f64();
            map.insert(ch, p);
        }
        emit.push(map);
    }
    let n_chars = cur.u32() as usize;
    let mut char_states: FxHashMap<u32, Vec<u16>> = FxHashMap::default();
    char_states.reserve(n_chars);
    for _ in 0..n_chars {
        let ch = cur.u32();
        let n = cur.u16() as usize;
        let mut states = Vec::with_capacity(n);
        for _ in 0..n {
            states.push(cur.u16());
        }
        char_states.insert(ch, states);
    }
    let mut order: Vec<usize> = (0..state_count).collect();
    order.sort_by(|&a, &b| state_names[a].cmp(&state_names[b]));
    let mut state_rank = vec![0u16; state_count];
    for (rank, &idx) in order.iter().enumerate() {
        state_rank[idx] = rank as u16;
    }
    let _ = cur.rest();
    PosModel {
        state_count,
        state_names,
        state_rank,
        start,
        trans,
        has_trans,
        trans_mask,
        mask_words,
        emit,
        char_states,
    }
});

pub fn pos_model() -> &'static PosModel {
    &POS_MODEL
}

pub struct IdfModel {
    pub values: FxHashMap<String, f64>,
    pub median: f64,
}

static DEFAULT_IDF: LazyLock<IdfModel> = LazyLock::new(|| load_idf_bytes(IDF_BYTES));

fn load_idf_bytes(data: &[u8]) -> IdfModel {
    let mut cur = Cursor::new(data);
    assert_eq!(cur.take(8), b"JRB_IDF1");
    let count = cur.u32() as usize;
    let median = cur.f64();
    let mut values = FxHashMap::default();
    values.reserve(count);
    for _ in 0..count {
        let wlen = cur.u16() as usize;
        let word = cur.text(wlen);
        let v = cur.f64();
        values.insert(word, v);
    }
    IdfModel { values, median }
}

pub fn default_idf_model() -> &'static IdfModel {
    &DEFAULT_IDF
}

pub fn load_idf_file(path: &str) -> std::io::Result<IdfModel> {
    let raw = std::fs::read(path)?;
    let content = String::from_utf8_lossy(&raw);
    let mut values = FxHashMap::default();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut it = trimmed.split(' ');
        let word = match it.next() {
            Some(w) => w,
            None => continue,
        };
        let val = match it.next() {
            Some(v) => v,
            None => continue,
        };
        if let Ok(v) = val.parse::<f64>() {
            values.insert(word.to_string(), v);
        }
    }
    let mut sorted: Vec<f64> = values.values().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if sorted.is_empty() {
        0.0
    } else {
        sorted[sorted.len() / 2]
    };
    Ok(IdfModel { values, median })
}
