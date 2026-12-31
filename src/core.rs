use crate::model::{default_idf_model, load_idf_file, IdfModel};
use crate::segment::{finalseg_cut, CutScratch, TokenRange};
use crate::trie::Trie;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

//262144个词条约覆盖300万字语料的高频词，同时限制常驻内存上限
const TOKEN_CACHE_LIMIT: usize = 262_144;

pub struct DictInner {
    pub trie: RwLock<Trie>,
}

#[pyclass(module = "jieba_rapid._core")]
pub struct TokenizerCore {
    pub inner: Arc<DictInner>,
    token_cache: RwLock<FxHashMap<Box<str>, Py<PyString>>>,
}

fn build_force(words: Option<Vec<String>>) -> FxHashSet<String> {
    let mut set = FxHashSet::default();
    if let Some(items) = words {
        set.reserve(items.len());
        for w in items {
            set.insert(w);
        }
    }
    set
}

struct ProgressState {
    total: usize,
    done: AtomicUsize,
    stop: AtomicBool,
}

fn render_progress(done: usize, total: usize, elapsed: Duration) -> String {
    let pct = if total == 0 {
        100
    } else {
        done.saturating_mul(100) / total
    };
    let width = 30usize;
    let filled = if total == 0 {
        width
    } else {
        done.saturating_mul(width) / total
    };
    let mut bar = String::with_capacity(width);
    for i in 0..width {
        bar.push(if i < filled { '#' } else { '-' });
    }
    let elapsed_s = elapsed.as_secs_f64();
    let eta = if done >= total {
        "0.0s".to_string()
    } else if done == 0 || elapsed_s <= 0.0 {
        "--".to_string()
    } else {
        let rate = done as f64 / elapsed_s;
        format!("{:.1}s", (total - done) as f64 / rate)
    };
    format!(
        "[{}] {:3}% {}/{} elapsed {:.1}s ETA {}",
        bar, pct, done, total, elapsed_s, eta
    )
}

fn run_progress(state: Arc<ProgressState>) {
    let total = state.total;
    let start = Instant::now();
    let mut last_pct = usize::MAX;
    let mut last_draw = start;
    loop {
        let done = state.done.load(Ordering::Relaxed).min(total);
        let pct = if total == 0 {
            100
        } else {
            done.saturating_mul(100) / total
        };
        let now = Instant::now();
        let stopped = state.stop.load(Ordering::Acquire);
        let finished = done >= total || stopped;
        if pct != last_pct
            && (finished || now.duration_since(last_draw) >= Duration::from_millis(50))
        {
            let mut err = std::io::stderr().lock();
            let _ = write!(
                err,
                "\r{}",
                render_progress(done, total, now.duration_since(start))
            );
            let _ = err.flush();
            last_pct = pct;
            last_draw = now;
        }
        if finished {
            let mut err = std::io::stderr().lock();
            if done >= total && last_pct != 100 {
                let _ = write!(
                    err,
                    "\r{}",
                    render_progress(done, total, now.duration_since(start))
                );
            }
            let _ = writeln!(err);
            let _ = err.flush();
            break;
        }
        thread::park_timeout(Duration::from_millis(20));
    }
}

fn parallel_cut_ranges(
    inner: &Arc<DictInner>,
    sentences: &[String],
    cut_all: bool,
    hmm: bool,
    force: &FxHashSet<String>,
    threads: usize,
    progress: bool,
) -> Result<Vec<Vec<TokenRange>>, String> {
    let total = sentences.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let requested = if threads == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    let worker_count = requested.max(1).min(total);
    let next = AtomicUsize::new(0);
    let progress_state = if progress {
        Some(Arc::new(ProgressState {
            total,
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        }))
    } else {
        None
    };
    let progress_handle = progress_state.as_ref().map(|state| {
        let state = Arc::clone(state);
        thread::spawn(move || run_progress(state))
    });

    let mut collected: Vec<Vec<(usize, Vec<TokenRange>)>> = Vec::new();
    let scope_result = thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let inner_ref = inner;
            let sentences_ref = sentences;
            let next_ref = &next;
            let force_ref = force;
            let state_ref = progress_state.as_ref();
            handles.push(
                scope.spawn(move || -> Result<Vec<(usize, Vec<TokenRange>)>, String> {
                    let trie = inner_ref
                        .trie
                        .read()
                        .map_err(|_| "dictionary lock poisoned".to_string())?;
                    let mut scratch = CutScratch::new();
                    let mut local: Vec<(usize, Vec<TokenRange>)> = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let mut ranges = Vec::new();
                        trie.cut_ranges_with_scratch(
                            &sentences_ref[idx],
                            cut_all,
                            hmm,
                            force_ref,
                            &mut ranges,
                            &mut scratch,
                        );
                        local.push((idx, ranges));
                        if let Some(state) = state_ref {
                            state.done.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Ok(local)
                }),
            );
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(local)) => collected.push(local),
                Ok(Err(err)) => return Err(err),
                Err(_) => return Err("segmentation worker panicked".to_string()),
            }
        }
        Ok(())
    });

    if let Some(state) = &progress_state {
        state.stop.store(true, Ordering::Release);
    }
    if let Some(handle) = progress_handle {
        handle.thread().unpark();
        let _ = handle.join();
    }
    scope_result?;

    let mut ordered: Vec<Option<Vec<TokenRange>>> = (0..total).map(|_| None).collect();
    for part in collected {
        for (idx, ranges) in part {
            ordered[idx] = Some(ranges);
        }
    }
    let mut out = Vec::with_capacity(total);
    for slot in ordered {
        out.push(slot.ok_or_else(|| "missing segmentation result".to_string())?);
    }
    Ok(out)
}

fn build_tokens_with_cache<'py>(
    py: Python<'py>,
    sentence: &str,
    ranges: &[(usize, usize)],
    cache: &mut FxHashMap<Box<str>, Py<PyString>>,
) -> Bound<'py, PyList> {
    PyList::new_bound(
        py,
        ranges.iter().map(|&(a, b)| {
            let token = &sentence[a..b];
            if let Some(cached) = cache.get(token) {
                return cached.bind(py).clone();
            }
            let item = PyString::new_bound(py, token);
            if cache.len() < TOKEN_CACHE_LIMIT {
                cache.insert(token.into(), item.clone().unbind());
            }
            item
        }),
    )
}

#[pymethods]
impl TokenizerCore {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(DictInner {
                trie: RwLock::new(Trie::empty()),
            }),
            token_cache: RwLock::new(FxHashMap::default()),
        }
    }

    fn load_default(&self) {
        let trie = Trie::load_default();
        *self.inner.trie.write().unwrap() = trie;
    }

    fn load_path(&self, path: &str) -> PyResult<()> {
        let data = std::fs::read(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                PyFileNotFoundError::new_err(format!(
                    "[Errno 2] No such file or directory: '{}'",
                    path
                ))
            } else {
                pyo3::exceptions::PyOSError::new_err(e.to_string())
            }
        })?;
        let trie = Trie::load_text(&data, path).map_err(PyValueError::new_err)?;
        *self.inner.trie.write().unwrap() = trie;
        Ok(())
    }

    fn get_freq(&self, key: &str) -> Option<i64> {
        self.inner.trie.read().unwrap().get_freq(key)
    }

    fn contains(&self, key: &str) -> bool {
        self.inner.trie.read().unwrap().get_freq(key).is_some()
    }

    fn set_freq(&self, key: &str, freq: i64) {
        self.inner.trie.write().unwrap().set_raw(key, freq);
    }

    fn del_freq(&self, key: &str) -> bool {
        self.inner.trie.write().unwrap().del_raw(key)
    }

    fn add_word(&self, word: &str, freq: i64) {
        self.inner.trie.write().unwrap().add_word(word, freq);
    }

    fn get_total(&self) -> i64 {
        self.inner.trie.read().unwrap().total
    }

    fn set_total(&self, total: i64) {
        self.inner.trie.write().unwrap().set_total(total);
    }

    fn len(&self) -> usize {
        self.inner.trie.read().unwrap().len()
    }

    fn iter_items(&self) -> Vec<(String, i64)> {
        self.inner.trie.read().unwrap().iter_items()
    }

    fn dag(&self, sentence: &str) -> Vec<Vec<usize>> {
        let chars: Vec<char> = sentence.chars().collect();
        self.inner.trie.read().unwrap().dag_lists(&chars)
    }

    #[pyo3(signature = (sentence, cut_all=false, hmm=true, force=None))]
    fn cut<'py>(
        &self,
        py: Python<'py>,
        sentence: &str,
        cut_all: bool,
        hmm: bool,
        force: Option<Vec<String>>,
    ) -> Bound<'py, PyList> {
        let ranges = py.allow_threads(|| {
            let force = build_force(force);
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let trie = self.inner.trie.read().unwrap();
            trie.cut_ranges(sentence, cut_all, hmm, &force, &mut ranges);
            ranges
        });
        self.build_tokens(py, sentence, &ranges)
    }

    #[pyo3(signature = (sentence, hmm=true, force=None))]
    fn cut_for_search<'py>(
        &self,
        py: Python<'py>,
        sentence: &str,
        hmm: bool,
        force: Option<Vec<String>>,
    ) -> Bound<'py, PyList> {
        let ranges = py.allow_threads(|| {
            let force = build_force(force);
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let trie = self.inner.trie.read().unwrap();
            trie.cut_for_search_ranges(sentence, hmm, &force, &mut ranges);
            ranges
        });
        self.build_tokens(py, sentence, &ranges)
    }

    #[pyo3(signature = (sentences, cut_all=false, hmm=true, force=None, threads=0, progress=true))]
    fn cut_batch<'py>(
        &self,
        py: Python<'py>,
        sentences: Vec<String>,
        cut_all: bool,
        hmm: bool,
        force: Option<Vec<String>>,
        threads: usize,
        progress: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let force = build_force(force);
        let inner = Arc::clone(&self.inner);
        let rows = py
            .allow_threads(|| {
                parallel_cut_ranges(&inner, &sentences, cut_all, hmm, &force, threads, progress)
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut cache = self.token_cache.write().unwrap();
        let result = PyList::empty_bound(py);
        for (sentence, ranges) in sentences.iter().zip(rows.iter()) {
            if cache.len() >= TOKEN_CACHE_LIMIT {
                cache.clear();
            }
            let row = build_tokens_with_cache(py, sentence, ranges, &mut cache);
            result.append(row)?;
        }
        Ok(result)
    }

    #[pyo3(signature = (sentence, mode="default", hmm=true, force=None))]
    fn tokenize(
        &self,
        sentence: &str,
        mode: &str,
        hmm: bool,
        force: Option<Vec<String>>,
    ) -> Vec<(String, usize, usize)> {
        let force = build_force(force);
        self.inner
            .trie
            .read()
            .unwrap()
            .tokenize(sentence, mode, hmm, &force)
    }
}

impl TokenizerCore {
    fn build_tokens<'py>(
        &self,
        py: Python<'py>,
        sentence: &str,
        ranges: &[(usize, usize)],
    ) -> Bound<'py, PyList> {
        let mut cache = self.token_cache.write().unwrap();
        if cache.len() >= TOKEN_CACHE_LIMIT {
            cache.clear();
        }
        build_tokens_with_cache(py, sentence, ranges, &mut cache)
    }

    pub(crate) fn cut_words(&self, sentence: &str, hmm: bool) -> Vec<String> {
        let force = FxHashSet::default();
        self.inner
            .trie
            .read()
            .unwrap()
            .cut(sentence, false, hmm, &force)
    }
}

#[pyfunction]
#[pyo3(name = "_finalseg_cut", signature = (sentence, force=None))]
pub fn finalseg_cut_py(sentence: &str, force: Option<Vec<String>>) -> Vec<String> {
    finalseg_cut(sentence, force)
}

#[pyclass(module = "jieba_rapid._core")]
pub struct IdfStore {
    pub inner: RwLock<IdfModel>,
}

#[pymethods]
impl IdfStore {
    #[new]
    fn new() -> Self {
        Self {
            inner: RwLock::new(IdfModel {
                values: Default::default(),
                median: 0.0,
            }),
        }
    }

    fn load_default(&self) {
        let model = default_idf_model();
        let mut values = rustc_hash::FxHashMap::default();
        values.reserve(model.values.len());
        for (k, v) in model.values.iter() {
            values.insert(k.clone(), *v);
        }
        *self.inner.write().unwrap() = IdfModel {
            values,
            median: model.median,
        };
    }

    fn load_path(&self, path: &str) -> PyResult<()> {
        let model = load_idf_file(path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                PyFileNotFoundError::new_err(format!(
                    "[Errno 2] No such file or directory: '{}'",
                    path
                ))
            } else {
                pyo3::exceptions::PyOSError::new_err(e.to_string())
            }
        })?;
        *self.inner.write().unwrap() = model;
        Ok(())
    }

    fn get(&self, word: &str) -> Option<f64> {
        self.inner.read().unwrap().values.get(word).copied()
    }

    fn get_or_median(&self, word: &str) -> f64 {
        let guard = self.inner.read().unwrap();
        guard.values.get(word).copied().unwrap_or(guard.median)
    }

    fn median(&self) -> f64 {
        self.inner.read().unwrap().median
    }

    fn len(&self) -> usize {
        self.inner.read().unwrap().values.len()
    }

    fn iter_items(&self) -> Vec<(String, f64)> {
        self.inner
            .read()
            .unwrap()
            .values
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }
}
