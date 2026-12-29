//! Compile-time bundled pure-Rust embedder and cross-encoder reranker.
//!
//! Enabled by the opt-in `bundled-models` feature, which embeds pre-prepared
//! `int8` Model2Vec embedder weights and per-row `int8` BERT cross-encoder
//! weights from `QMD_BUNDLED_MODELS_DIR` via `include_bytes!`.
//!
//! Both engines are lazy and reloadable: no weights are deserialized into heap
//! memory until first use, and [`crate::Qmd::unload_models`] releases resident
//! heap allocations cleanly.

use crate::bert_rerank::BertReranker;
use crate::error::Result;
use crate::model2vec::Model2VecEmbedder;

/// Stable model identifier for the compile-time bundled embedder.
pub const BUNDLED_EMBEDDER_MODEL_ID: &str = "potion-base-8M:int8";

/// Output vector width for the compile-time bundled embedder.
pub const BUNDLED_EMBEDDER_DIMS: usize = 256;

/// Generated `include_bytes!` constants from `build.rs`.
#[allow(clippy::missing_docs_in_private_items)]
mod assets {
    include!(concat!(env!("OUT_DIR"), "/bundled_models.rs"));
}

/// Construct a lazy, reloadable [`Model2VecEmbedder`] backed by the
/// compile-time bundled `int8` weights.
pub fn bundled_embedder() -> Result<Model2VecEmbedder> {
    Model2VecEmbedder::from_static_bytes(
        BUNDLED_EMBEDDER_MODEL_ID,
        assets::EMBEDDER_TOKENIZER,
        assets::EMBEDDER_MODEL,
        assets::EMBEDDER_CONFIG,
    )
}

/// Construct a lazy, reloadable [`BertReranker`] backed by the compile-time
/// bundled per-row `int8` BERT cross-encoder weights.
pub fn bundled_reranker() -> Result<BertReranker> {
    BertReranker::from_static_bytes(
        assets::RERANKER_CONFIG,
        assets::RERANKER_TOKENIZER,
        assets::RERANKER_MODEL,
    )
}
