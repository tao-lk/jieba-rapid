mod analyse;
mod core;
mod model;
mod pos;
mod segment;
mod trie;

use pyo3::prelude::*;

#[pyfunction]
fn lexicon_text() -> String {
    model::lexicon_text()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<core::TokenizerCore>()?;
    m.add_class::<core::IdfStore>()?;
    m.add_class::<pos::PosCore>()?;
    m.add_function(wrap_pyfunction!(core::finalseg_cut_py, m)?)?;
    m.add_function(wrap_pyfunction!(lexicon_text, m)?)?;
    m.add_function(wrap_pyfunction!(analyse::tfidf_extract, m)?)?;
    m.add_function(wrap_pyfunction!(analyse::textrank_extract, m)?)?;
    Ok(())
}
