use crate::model::{default_idf_model, load_idf_file, IdfModel};
use crate::segment::finalseg_cut;
use crate::trie::Trie;
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::{Arc, RwLock};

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
