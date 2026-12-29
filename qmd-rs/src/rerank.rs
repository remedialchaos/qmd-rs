//! Reranking engine seam.
//!
//! [`RerankingEngine`] and [`Scored`] are always available. The concrete
//! fastembed-backed `Reranker` is compiled when a `fastembed-*` feature is
//! enabled, and the pure-Rust `BertReranker` is compiled when `pure-rerank`
//! (or `bundled-models`) is enabled.

#[cfg(feature = "pure-rerank")]
pub use crate::bert_rerank::BertReranker;

#[cfg(feature = "fastembed")]
use fastembed::{RerankInitOptions, RerankerModel, TextRerank};

#[cfg(feature = "fastembed")]
use crate::error::Error;
use crate::error::Result;

/// Scored rerank result.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct Scored {
    /// Document index in the input list.
    pub index: usize,
    /// Relevance score (higher is better).
    pub score: f32,
}

/// Narrow engine seam for reranking work.
///
/// Built-in implementations include the ONNX `fastembed` cross-encoder
/// (`fastembed-*` features) and the pure-Rust `BertReranker` (`pure-rerank`
/// / `bundled-models` features); the trait also lets downstream callers plug
/// in an API-based reranker or a deterministic test double without pulling in
/// ONNX models.
pub trait RerankingEngine: Send {
    /// Rerank documents by relevance to `query`, returning up to `limit`
    /// scored indices sorted by descending relevance.
    fn rerank(&mut self, query: &str, documents: &[&str], limit: usize) -> Result<Vec<Scored>>;

    /// Whether model weights are currently resident in memory.
    ///
    /// Engines that hold weights eagerly return `true` by default; lazy or
    /// reloadable engines (such as `BertReranker`) override this.
    fn is_loaded(&self) -> bool {
        true
    }

    /// Release resident model weights if the engine supports reloading them
    /// later.
    ///
    /// Returning `true` keeps the engine attached so the next rerank call
    /// reloads lazily; returning `false` tells [`crate::Qmd`] to drop the
    /// engine handle.
    fn unload(&mut self) -> bool {
        false
    }
}

/// Cross-encoder reranking engine.
#[cfg(feature = "fastembed")]
pub struct Reranker {
    /// Underlying fastembed model.
    model: TextRerank,
}

#[cfg(feature = "fastembed")]
impl std::fmt::Debug for Reranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reranker").finish_non_exhaustive()
    }
}

#[cfg(feature = "fastembed")]
impl RerankingEngine for Reranker {
    fn rerank(&mut self, query: &str, documents: &[&str], limit: usize) -> Result<Vec<Scored>> {
        Self::rerank(self, query, documents, limit)
    }
}

#[cfg(feature = "fastembed")]
impl Reranker {
    /// Create a reranker with the default model.
    pub fn new() -> Result<Self> {
        Self::with_model(RerankerModel::JINARerankerV2BaseMultiligual)
    }

    /// Create a reranker with a specific model.
    pub fn with_model(kind: RerankerModel) -> Result<Self> {
        let opts = RerankInitOptions::new(kind).with_show_download_progress(true);
        let model = TextRerank::try_new(opts).map_err(|e| Error::Rerank(e.to_string()))?;
        Ok(Self { model })
    }

    /// Rerank documents by relevance to the query.
    ///
    /// Returns scored indices sorted by descending relevance.
    pub fn rerank(&mut self, query: &str, documents: &[&str], limit: usize) -> Result<Vec<Scored>> {
        let results = self
            .model
            .rerank(query, documents, false, None)
            .map_err(|e| Error::Rerank(e.to_string()))?;

        let mut scored: Vec<Scored> = results
            .into_iter()
            .map(|r| Scored {
                index: r.index,
                score: r.score,
            })
            .collect();

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(limit);
        Ok(scored)
    }
}
