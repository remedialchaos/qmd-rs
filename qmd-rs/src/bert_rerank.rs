//! Pure-Rust BERT cross-encoder reranker (`F32` and per-row `I8` safetensors).
//!
//! [`BertReranker`] runs standard BERT sequence-classification cross-encoders
//! (such as `cross-encoder/ms-marco-MiniLM-L-6-v2` and
//! `cross-encoder/ms-marco-TinyBERT-L-2-v2`) with zero ONNX Runtime, zero C++,
//! and zero network access.
//!
//! Both directory-backed ([`BertReranker::from_dir`]) and static-bytes-backed
//! ([`BertReranker::from_static_bytes`]) rerankers are lazy and reloadable:
//! weights stay unloaded until the first [`RerankingEngine::rerank`] call and
//! can be released via [`RerankingEngine::unload`].

#![allow(clippy::suboptimal_flops)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tokenizers::{PaddingParams, Tokenizer, TruncationParams, TruncationStrategy};

use crate::error::{Error, Result};
use crate::rerank::{RerankingEngine, Scored};

/// Upper bound on the safetensors JSON header length (16 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum sequence length for query + document pairs.
const DEFAULT_MAX_SEQ_LEN: usize = 512;

/// Subset of HuggingFace `config.json` fields required by BERT cross-encoders.
#[derive(Debug, Clone, Deserialize)]
struct BertConfig {
    /// Vocabulary size.
    vocab_size: usize,
    /// Hidden representation width.
    hidden_size: usize,
    /// Number of transformer encoder layers.
    num_hidden_layers: usize,
    /// Number of self-attention heads per layer.
    num_attention_heads: usize,
    /// Feed-forward intermediate width.
    intermediate_size: usize,
    /// Maximum position embedding length.
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: usize,
    /// Token-type (segment) vocabulary size.
    #[serde(default = "default_type_vocab_size")]
    type_vocab_size: usize,
    /// LayerNorm epsilon.
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f32,
}

/// Default `max_position_embeddings` when omitted from `config.json`.
const fn default_max_position_embeddings() -> usize {
    512
}

/// Default `type_vocab_size` when omitted from `config.json`.
const fn default_type_vocab_size() -> usize {
    2
}

/// Default `layer_norm_eps` when omitted from `config.json`.
const fn default_layer_norm_eps() -> f32 {
    1e-12
}

impl BertConfig {
    /// Validate configuration invariants before allocating buffers.
    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.intermediate_size == 0
            || self.max_position_embeddings == 0
            || self.type_vocab_size == 0
        {
            return Err(Error::Rerank(
                "invalid BERT config: dimensions must be non-zero".into(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Error::Rerank(format!(
                "invalid BERT config: hidden_size ({}) is not divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(Error::Rerank(format!(
                "invalid BERT config: layer_norm_eps ({}) must be finite and positive",
                self.layer_norm_eps
            )));
        }
        Ok(())
    }
}

/// Backing source for a [`BertReranker`].
enum RerankerSource {
    /// Local model directory containing `config.json`, `tokenizer.json`, and
    /// `model.safetensors`.
    Dir(PathBuf),
    /// Static embedded bytes (e.g. via `include_bytes!`), lazy and reloadable.
    StaticBytes {
        /// `config.json` bytes.
        config: &'static [u8],
        /// `tokenizer.json` bytes.
        tokenizer: &'static [u8],
        /// `model.safetensors` bytes.
        model: &'static [u8],
    },
    /// One-shot in-memory model (cannot reload once unloaded).
    InMemory,
}

/// Pure-Rust BERT cross-encoder reranking engine.
pub struct BertReranker {
    /// Backing source for lazy loading / reloading.
    source: RerankerSource,
    /// Loaded tokenizer + weights, or `None` when lazily deferred / unloaded.
    loaded: Option<LoadedBert>,
    /// Maximum combined token length for `(query, document)` pairs.
    max_seq_len: usize,
}

impl std::fmt::Debug for BertReranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BertReranker")
            .field("loaded", &self.loaded.is_some())
            .field("max_seq_len", &self.max_seq_len)
            .finish_non_exhaustive()
    }
}

impl BertReranker {
    /// Configure a lazy, reloadable reranker backed by a local model directory.
    ///
    /// Expects `config.json`, `tokenizer.json`, and `model.safetensors` inside
    /// `dir`. Only validates file presence and `config.json` at construction;
    /// weights load on first [`RerankingEngine::rerank`].
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir_path = dir.as_ref().to_path_buf();
        let config_path = dir_path.join("config.json");
        let tokenizer_path = dir_path.join("tokenizer.json");
        let model_path = dir_path.join("model.safetensors");
        for path in [&config_path, &tokenizer_path, &model_path] {
            if !path.is_file() {
                return Err(Error::Rerank(format!(
                    "missing required BERT reranker file: {}",
                    path.display()
                )));
            }
        }
        let cfg_bytes = fs::read(&config_path)?;
        let cfg: BertConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| Error::Rerank(format!("invalid BERT config.json: {e}")))?;
        cfg.validate()?;

        Ok(Self {
            source: RerankerSource::Dir(dir_path),
            loaded: None,
            max_seq_len: DEFAULT_MAX_SEQ_LEN.min(cfg.max_position_embeddings),
        })
    }

    /// Configure a lazy, reloadable reranker backed by static embedded bytes
    /// (for example, `include_bytes!`).
    ///
    /// Validates `config.json` immediately and defers weight deserialization
    /// until the first [`RerankingEngine::rerank`] call.
    pub fn from_static_bytes(
        config: &'static [u8],
        tokenizer: &'static [u8],
        model: &'static [u8],
    ) -> Result<Self> {
        let cfg: BertConfig = serde_json::from_slice(config)
            .map_err(|e| Error::Rerank(format!("invalid BERT config.json: {e}")))?;
        cfg.validate()?;

        Ok(Self {
            source: RerankerSource::StaticBytes {
                config,
                tokenizer,
                model,
            },
            loaded: None,
            max_seq_len: DEFAULT_MAX_SEQ_LEN.min(cfg.max_position_embeddings),
        })
    }

    /// Load a BERT reranker immediately from caller-supplied in-memory bytes.
    pub fn from_bytes(config: &[u8], tokenizer: &[u8], model: &[u8]) -> Result<Self> {
        let loaded = LoadedBert::from_bytes(config, tokenizer, model, DEFAULT_MAX_SEQ_LEN)?;
        let max_seq_len = DEFAULT_MAX_SEQ_LEN.min(loaded.config.max_position_embeddings);
        Ok(Self {
            source: RerankerSource::InMemory,
            loaded: Some(loaded),
            max_seq_len,
        })
    }

    /// Override the maximum token sequence length for `(query, document)` pairs.
    #[must_use]
    pub fn with_max_seq_len(mut self, max_seq_len: usize) -> Self {
        self.max_seq_len = max_seq_len.max(8);
        if let Some(loaded) = self.loaded.as_mut() {
            let cap = self.max_seq_len.min(loaded.config.max_position_embeddings);
            loaded.set_max_seq_len(cap);
        }
        self
    }

    /// Load model weights into memory now if not already resident.
    pub fn load(&mut self) -> Result<()> {
        let _ = self.ensure_loaded()?;
        Ok(())
    }

    /// Whether the reranker weights are currently resident in memory.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// Release resident model weights from memory.
    ///
    /// Returns `true` for directory-backed and static-bytes-backed rerankers
    /// (which stay attached and reload transparently on the next rerank call)
    /// and `false` for one-shot in-memory rerankers.
    pub fn unload(&mut self) -> bool {
        let _ = self.loaded.take();
        !matches!(self.source, RerankerSource::InMemory)
    }

    /// Ensure weights and tokenizer are loaded, returning a reference.
    fn ensure_loaded(&mut self) -> Result<&LoadedBert> {
        if self.loaded.is_none() {
            let loaded = match &self.source {
                RerankerSource::Dir(dir) => {
                    let cfg = fs::read(dir.join("config.json"))?;
                    let tok = fs::read(dir.join("tokenizer.json"))?;
                    let mdl = fs::read(dir.join("model.safetensors"))?;
                    LoadedBert::from_bytes(&cfg, &tok, &mdl, self.max_seq_len)?
                }
                RerankerSource::StaticBytes {
                    config,
                    tokenizer,
                    model,
                } => LoadedBert::from_bytes(config, tokenizer, model, self.max_seq_len)?,
                RerankerSource::InMemory => {
                    return Err(Error::Rerank(
                        "in-memory BERT reranker has been unloaded and cannot reload".into(),
                    ));
                }
            };
            self.loaded = Some(loaded);
        }
        self.loaded
            .as_ref()
            .ok_or_else(|| Error::Rerank("BERT reranker failed to initialize".into()))
    }
}

impl RerankingEngine for BertReranker {
    fn rerank(&mut self, query: &str, documents: &[&str], limit: usize) -> Result<Vec<Scored>> {
        if documents.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let model = self.ensure_loaded()?;
        let mut scored = Vec::with_capacity(documents.len());
        for (index, doc) in documents.iter().enumerate() {
            let score = model.score_pair(query, doc)?;
            scored.push(Scored { index, score });
        }
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.index.cmp(&b.index))
        });
        scored.truncate(limit);
        Ok(scored)
    }

    fn is_loaded(&self) -> bool {
        Self::is_loaded(self)
    }

    fn unload(&mut self) -> bool {
        Self::unload(self)
    }
}

// ── Loaded BERT weights & forward pass ──────────────────────────────────────

/// 2D weight matrix stored either as full `f32` or per-row symmetric `i8`.
enum WeightMatrix {
    /// Full-precision row-major `[out_features, in_features]`.
    F32 {
        /// Row-major weights.
        data: Vec<f32>,
        /// Number of output rows.
        rows: usize,
        /// Number of input columns.
        cols: usize,
    },
    /// Per-row symmetric `int8` `[out_features, in_features]` with `f32` scales.
    I8 {
        /// Row-major quantized weights.
        data: Vec<i8>,
        /// Per-row scale factors (`len == rows`).
        scales: Vec<f32>,
        /// Number of output rows.
        rows: usize,
        /// Number of input columns.
        cols: usize,
    },
}

impl WeightMatrix {
    /// Output feature dimension (number of rows).
    const fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::I8 { rows, .. } => *rows,
        }
    }

    /// Input feature dimension (number of columns).
    const fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::I8 { cols, .. } => *cols,
        }
    }

    /// Add row `row_idx` into `dst` (`dst.len() == self.cols()`).
    fn add_row_into(&self, row_idx: usize, dst: &mut [f32]) {
        match self {
            Self::F32 { data, cols, .. } => {
                let row = &data[row_idx * *cols..(row_idx + 1) * *cols];
                for (d, &w) in dst.iter_mut().zip(row.iter()) {
                    *d += w;
                }
            }
            Self::I8 {
                data, scales, cols, ..
            } => {
                let scale = scales[row_idx];
                let row = &data[row_idx * *cols..(row_idx + 1) * *cols];
                for (d, &w) in dst.iter_mut().zip(row.iter()) {
                    *d += f32::from(w) * scale;
                }
            }
        }
    }

    /// Compute `out[o] = bias[o] + dot(x, row[o])` for a single vector `x`.
    fn matvec_add(&self, x: &[f32], bias: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { data, rows, cols } => {
                for o in 0..*rows {
                    let row = &data[o * *cols..(o + 1) * *cols];
                    out[o] = bias[o] + dot_f32(x, row);
                }
            }
            Self::I8 {
                data,
                scales,
                rows,
                cols,
            } => {
                for o in 0..*rows {
                    let row = &data[o * *cols..(o + 1) * *cols];
                    out[o] = bias[o] + scales[o] * dot_f32_i8(x, row);
                }
            }
        }
    }
}

/// Linear layer (`y = x W^T + b`).
struct Linear {
    /// Weight matrix `[out_features, in_features]`.
    weight: WeightMatrix,
    /// Bias vector `[out_features]`.
    bias: Vec<f32>,
}

impl Linear {
    /// Apply this linear layer to a single vector `x`, writing into `out`.
    fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        self.weight.matvec_add(x, &self.bias, out);
    }

    /// Apply this linear layer to a sequence `[seq_len, in_dim]`, writing into
    /// `out` (`[seq_len, out_dim]`).
    fn forward_seq(&self, x: &[f32], seq_len: usize, out: &mut [f32]) {
        let in_dim = self.weight.cols();
        let out_dim = self.weight.rows();
        for t in 0..seq_len {
            let x_t = &x[t * in_dim..(t + 1) * in_dim];
            let out_t = &mut out[t * out_dim..(t + 1) * out_dim];
            self.forward_vec(x_t, out_t);
        }
    }
}

/// LayerNorm parameters (`weight` / gamma and `bias` / beta).
struct LayerNorm {
    /// Scale vector `[hidden]`.
    weight: Vec<f32>,
    /// Shift vector `[hidden]`.
    bias: Vec<f32>,
    /// Numerical stability epsilon.
    eps: f32,
}

impl LayerNorm {
    /// Normalize `x` in place (`x.len() == self.weight.len()`).
    fn forward_in_place(&self, x: &mut [f32]) {
        let n = x.len();
        if n == 0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0 / (n as f32);
        let mean = x.iter().copied().sum::<f32>() * inv_n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let inv_std = 1.0 / (var + self.eps).sqrt();
        for ((v, &w), &b) in x.iter_mut().zip(self.weight.iter()).zip(self.bias.iter()) {
            *v = (*v - mean) * inv_std * w + b;
        }
    }
}

/// One BERT transformer encoder layer.
struct BertLayer {
    /// Self-attention query projection.
    query: Linear,
    /// Self-attention key projection.
    key: Linear,
    /// Self-attention value projection.
    value: Linear,
    /// Self-attention output projection.
    attn_out: Linear,
    /// Post-attention LayerNorm.
    attn_ln: LayerNorm,
    /// Feed-forward intermediate projection (`hidden -> intermediate`).
    ffn_inter: Linear,
    /// Feed-forward output projection (`intermediate -> hidden`).
    ffn_out: Linear,
    /// Post-FFN LayerNorm.
    ffn_ln: LayerNorm,
}

/// Loaded BERT sequence-classification model.
struct LoadedBert {
    /// Parsed model hyperparameters.
    config: BertConfig,
    /// WordPiece tokenizer configured for pair truncation.
    tokenizer: Tokenizer,
    /// Token embeddings `[vocab_size, hidden]`.
    word_embeddings: WeightMatrix,
    /// Position embeddings `[max_pos, hidden]`.
    position_embeddings: Vec<f32>,
    /// Segment / token-type embeddings `[type_vocab, hidden]`.
    token_type_embeddings: Vec<f32>,
    /// Embedding LayerNorm.
    embed_ln: LayerNorm,
    /// Encoder layers.
    layers: Vec<BertLayer>,
    /// Optional `[CLS]` pooler (`tanh(W x[0] + b)`).
    pooler: Option<Linear>,
    /// Sequence classification head (`[1, hidden]` or `[2, hidden]`).
    classifier: Linear,
}

impl LoadedBert {
    /// Deserialize a BERT cross-encoder from `config.json`, `tokenizer.json`,
    /// and `model.safetensors` bytes.
    fn from_bytes(
        config_bytes: &[u8],
        tokenizer_bytes: &[u8],
        model_bytes: &[u8],
        max_seq_len: usize,
    ) -> Result<Self> {
        let config: BertConfig = serde_json::from_slice(config_bytes)
            .map_err(|e| Error::Rerank(format!("invalid BERT config.json: {e}")))?;
        config.validate()?;

        let mut tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| Error::Rerank(format!("failed to load BERT tokenizer: {e}")))?;
        let effective_max_len = max_seq_len.min(config.max_position_embeddings);
        configure_tokenizer(&mut tokenizer, effective_max_len)?;

        let tensors = SafetensorsView::parse(model_bytes)?;
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let eps = config.layer_norm_eps;

        let word_embeddings =
            tensors.load_matrix("embeddings.word_embeddings.weight", config.vocab_size, h)?;
        let position_embeddings = tensors.load_f32(
            "embeddings.position_embeddings.weight",
            &[config.max_position_embeddings, h],
        )?;
        let token_type_embeddings = tensors.load_f32(
            "embeddings.token_type_embeddings.weight",
            &[config.type_vocab_size, h],
        )?;
        let embed_ln = tensors.load_layer_norm("embeddings.LayerNorm", h, eps)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            let p = format!("encoder.layer.{idx}");
            layers.push(BertLayer {
                query: tensors.load_linear(&format!("{p}.attention.self.query"), h, h)?,
                key: tensors.load_linear(&format!("{p}.attention.self.key"), h, h)?,
                value: tensors.load_linear(&format!("{p}.attention.self.value"), h, h)?,
                attn_out: tensors.load_linear(&format!("{p}.attention.output.dense"), h, h)?,
                attn_ln: tensors.load_layer_norm(
                    &format!("{p}.attention.output.LayerNorm"),
                    h,
                    eps,
                )?,
                ffn_inter: tensors.load_linear(&format!("{p}.intermediate.dense"), inter, h)?,
                ffn_out: tensors.load_linear(&format!("{p}.output.dense"), h, inter)?,
                ffn_ln: tensors.load_layer_norm(&format!("{p}.output.LayerNorm"), h, eps)?,
            });
        }

        let pooler = if tensors.contains("pooler.dense.weight") {
            Some(tensors.load_linear("pooler.dense", h, h)?)
        } else {
            None
        };

        let cls_rows = tensors.matrix_rows("classifier.weight")?;
        if cls_rows != 1 && cls_rows != 2 {
            return Err(Error::Rerank(format!(
                "unsupported classifier output dimension {cls_rows} (expected 1 or 2)"
            )));
        }
        let classifier = tensors.load_linear("classifier", cls_rows, h)?;

        Ok(Self {
            config,
            tokenizer,
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            embed_ln,
            layers,
            pooler,
            classifier,
        })
    }

    /// Update tokenizer truncation limit.
    fn set_max_seq_len(&mut self, max_seq_len: usize) {
        let _ = configure_tokenizer(&mut self.tokenizer, max_seq_len);
    }

    /// Score a single `(query, document)` pair into `(0.0, 1.0)`.
    fn score_pair(&self, query: &str, document: &str) -> Result<f32> {
        let encoding = self
            .tokenizer
            .encode((query, document), true)
            .map_err(|e| Error::Rerank(format!("tokenization failed: {e}")))?;

        let ids = encoding.get_ids();
        let type_ids = encoding.get_type_ids();
        let seq_len = ids.len().min(self.config.max_position_embeddings);
        if seq_len == 0 {
            return Ok(0.0);
        }

        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let num_heads = self.config.num_attention_heads;
        let head_dim = h / num_heads;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        // 1. Embeddings + LayerNorm
        let mut hidden = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let tok_id = ids[t] as usize;
            let type_id = type_ids.get(t).copied().unwrap_or(0) as usize;
            if tok_id >= self.config.vocab_size {
                return Err(Error::Rerank(format!(
                    "token id {tok_id} exceeds vocab_size {}",
                    self.config.vocab_size
                )));
            }
            if type_id >= self.config.type_vocab_size {
                return Err(Error::Rerank(format!(
                    "token type id {type_id} exceeds type_vocab_size {}",
                    self.config.type_vocab_size
                )));
            }
            let dst = &mut hidden[t * h..(t + 1) * h];
            self.word_embeddings.add_row_into(tok_id, dst);
            let pos = &self.position_embeddings[t * h..(t + 1) * h];
            let seg = &self.token_type_embeddings[type_id * h..(type_id + 1) * h];
            for i in 0..h {
                dst[i] += pos[i] + seg[i];
            }
            self.embed_ln.forward_in_place(dst);
        }

        // Reusable scratch buffers across layers.
        let mut q_buf = vec![0.0f32; seq_len * h];
        let mut k_buf = vec![0.0f32; seq_len * h];
        let mut v_buf = vec![0.0f32; seq_len * h];
        let mut ctx_buf = vec![0.0f32; seq_len * h];
        let mut proj_buf = vec![0.0f32; seq_len * h];
        let mut inter_buf = vec![0.0f32; inter];
        let mut ffn_out_buf = vec![0.0f32; h];
        let mut attn_scores = vec![0.0f32; seq_len];

        let last_layer_idx = self.layers.len() - 1;

        // 2. Transformer encoder layers
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // In the final layer, only token 0 ([CLS]) is consumed by the
            // pooler/classifier, so we only need Q/output/FFN for token 0.
            let active_q_tokens = if layer_idx == last_layer_idx {
                1
            } else {
                seq_len
            };

            layer
                .query
                .forward_seq(&hidden, active_q_tokens, &mut q_buf);
            layer.key.forward_seq(&hidden, seq_len, &mut k_buf);
            layer.value.forward_seq(&hidden, seq_len, &mut v_buf);

            // Multi-head self-attention
            ctx_buf[..active_q_tokens * h].fill(0.0);
            for head in 0..num_heads {
                let h_off = head * head_dim;
                for i in 0..active_q_tokens {
                    let q_i = &q_buf[i * h + h_off..i * h + h_off + head_dim];
                    for j in 0..seq_len {
                        let k_j = &k_buf[j * h + h_off..j * h + h_off + head_dim];
                        attn_scores[j] = dot_f32(q_i, k_j) * attn_scale;
                    }
                    softmax_in_place(&mut attn_scores);

                    let out_i = &mut ctx_buf[i * h + h_off..i * h + h_off + head_dim];
                    for (j, &prob) in attn_scores.iter().enumerate() {
                        let v_j = &v_buf[j * h + h_off..j * h + h_off + head_dim];
                        axpy(out_i, prob, v_j);
                    }
                }
            }

            // Attention output projection + residual + LayerNorm
            layer
                .attn_out
                .forward_seq(&ctx_buf, active_q_tokens, &mut proj_buf);
            for t in 0..active_q_tokens {
                let dst = &mut hidden[t * h..(t + 1) * h];
                let proj = &proj_buf[t * h..(t + 1) * h];
                for i in 0..h {
                    dst[i] += proj[i];
                }
                layer.attn_ln.forward_in_place(dst);

                // FFN: intermediate -> GELU -> output + residual + LayerNorm
                layer.ffn_inter.forward_vec(dst, &mut inter_buf);
                for v in &mut inter_buf {
                    *v = gelu(*v);
                }
                layer.ffn_out.forward_vec(&inter_buf, &mut ffn_out_buf);
                for i in 0..h {
                    dst[i] += ffn_out_buf[i];
                }
                layer.ffn_ln.forward_in_place(dst);
            }
        }

        // 3. Pooler + Classifier on token 0 ([CLS])
        let cls_hidden = &hidden[..h];
        let mut pooled = vec![0.0f32; h];
        let cls_input: &[f32] = if let Some(pooler) = &self.pooler {
            pooler.forward_vec(cls_hidden, &mut pooled);
            for v in &mut pooled {
                *v = v.tanh();
            }
            &pooled
        } else {
            cls_hidden
        };

        let cls_out_dim = self.classifier.weight.rows();
        let mut logits = vec![0.0f32; cls_out_dim];
        self.classifier.forward_vec(cls_input, &mut logits);

        let score = if cls_out_dim == 1 {
            sigmoid(logits[0])
        } else {
            softmax_in_place(&mut logits);
            logits[1]
        };

        Ok(if score.is_finite() { score } else { 0.0 })
    }
}

/// Configure pair truncation and disable padding (single-pair scoring needs no
/// padding tokens).
fn configure_tokenizer(tokenizer: &mut Tokenizer, max_seq_len: usize) -> Result<()> {
    tokenizer.with_padding(None::<PaddingParams>);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: max_seq_len,
            strategy: TruncationStrategy::LongestFirst,
            stride: 0,
            ..TruncationParams::default()
        }))
        .map_err(|e| Error::Rerank(format!("failed to configure BERT truncation: {e}")))?;
    Ok(())
}

// ── Math kernels (pure safe Rust, LLVM auto-vectorizable) ───────────────────

/// Accumulate `dst[i] += alpha * src[i]`.
#[inline]
fn axpy(dst: &mut [f32], alpha: f32, src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

/// Dot product of two equal-length `f32` slices.
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// Dot product of an `f32` activation slice with an `i8` weight row.
#[inline]
fn dot_f32_i8(a: &[f32], b: &[i8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * f32::from(bc[0]);
        s1 += ac[1] * f32::from(bc[1]);
        s2 += ac[2] * f32::from(bc[2]);
        s3 += ac[3] * f32::from(bc[3]);
        s4 += ac[4] * f32::from(bc[4]);
        s5 += ac[5] * f32::from(bc[5]);
        s6 += ac[6] * f32::from(bc[6]);
        s7 += ac[7] * f32::from(bc[7]);
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * f32::from(y);
    }
    sum
}

/// Numerically stable in-place softmax.
#[inline]
fn softmax_in_place(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }
    let mut max_val = f32::NEG_INFINITY;
    for &x in xs.iter() {
        if x > max_val {
            max_val = x;
        }
    }
    let mut sum = 0.0f32;
    for x in xs.iter_mut() {
        *x = (*x - max_val).exp();
        sum += *x;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for x in xs.iter_mut() {
            *x *= inv;
        }
    }
}

/// Logistic sigmoid.
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact BERT GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
fn gelu(x: f32) -> f32 {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_approx(x * INV_SQRT_2))
}

/// Abramowitz & Stegun 7.1.26 error-function approximation (max error ~1.5e-7).
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

// ── Minimal safe Safetensors reader ─────────────────────────────────────────

/// Metadata for a single tensor in a safetensors header.
#[derive(Debug, Deserialize)]
struct TensorHeader {
    /// Element dtype (`"F32"` or `"I8"`).
    dtype: String,
    /// Tensor dimensions.
    shape: Vec<usize>,
    /// Byte offsets `[start, end)` relative to the payload start.
    data_offsets: [usize; 2],
}

/// Zero-copy view over a safetensors payload.
struct SafetensorsView<'a> {
    /// Tensor metadata keyed by tensor name.
    entries: HashMap<String, TensorHeader>,
    /// Raw tensor byte payload following the JSON header.
    payload: &'a [u8],
}

impl<'a> SafetensorsView<'a> {
    /// Parse a safetensors byte slice.
    fn parse(raw: &'a [u8]) -> Result<Self> {
        let len_bytes: [u8; 8] = raw
            .get(..8)
            .ok_or_else(|| Error::Rerank("safetensors payload shorter than 8-byte header".into()))?
            .try_into()
            .map_err(|_| Error::Rerank("failed to read safetensors header length".into()))?;
        let header_len_u64 = u64::from_le_bytes(len_bytes);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| Error::Rerank("safetensors header length overflows usize".into()))?;
        if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(Error::Rerank(format!(
                "invalid safetensors header length: {header_len}"
            )));
        }
        let header_end = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Rerank("safetensors header offset overflow".into()))?;
        if header_end > raw.len() {
            return Err(Error::Rerank("safetensors header truncated".into()));
        }

        let header_val: serde_json::Value = serde_json::from_slice(&raw[8..header_end])
            .map_err(|e| Error::Rerank(format!("invalid safetensors JSON header: {e}")))?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| Error::Rerank("safetensors header is not a JSON object".into()))?;

        let mut entries = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let entry: TensorHeader = serde_json::from_value(val.clone()).map_err(|e| {
                Error::Rerank(format!("invalid safetensors entry for `{name}`: {e}"))
            })?;
            entries.insert(name.clone(), entry);
        }

        Ok(Self {
            entries,
            payload: &raw[header_end..],
        })
    }

    /// Resolve a tensor name, checking both `bert.<name>` and `<name>`.
    fn lookup(&self, name: &str) -> Option<(&TensorHeader, &'a [u8])> {
        let bert_name = format!("bert.{name}");
        let entry = self
            .entries
            .get(&bert_name)
            .or_else(|| self.entries.get(name))?;
        let [start, end] = entry.data_offsets;
        let bytes = self.payload.get(start..end)?;
        Some((entry, bytes))
    }

    /// Whether a tensor exists under `bert.<name>` or `<name>`.
    fn contains(&self, name: &str) -> bool {
        self.lookup(name).is_some()
    }

    /// Inspect the row count of a 2D weight matrix.
    fn matrix_rows(&self, name: &str) -> Result<usize> {
        let (entry, _) = self
            .lookup(name)
            .ok_or_else(|| Error::Rerank(format!("missing tensor `{name}`")))?;
        if entry.shape.len() != 2 {
            return Err(Error::Rerank(format!(
                "tensor `{name}` expected 2D shape, got {:?}",
                entry.shape
            )));
        }
        Ok(entry.shape[0])
    }

    /// Load an `F32` tensor and validate its shape.
    fn load_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let (entry, bytes) = self
            .lookup(name)
            .ok_or_else(|| Error::Rerank(format!("missing tensor `{name}`")))?;
        if entry.shape != expected_shape {
            return Err(Error::Rerank(format!(
                "tensor `{name}` shape mismatch: expected {expected_shape:?}, got {:?}",
                entry.shape
            )));
        }
        if entry.dtype != "F32" {
            return Err(Error::Rerank(format!(
                "tensor `{name}` expected dtype F32, got {}",
                entry.dtype
            )));
        }
        let expected_elems = expected_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::Rerank(format!("tensor `{name}` element count overflow")))?;
        let expected_bytes = expected_elems
            .checked_mul(4)
            .ok_or_else(|| Error::Rerank(format!("tensor `{name}` byte length overflow")))?;
        if bytes.len() != expected_bytes {
            return Err(Error::Rerank(format!(
                "tensor `{name}` byte length mismatch: expected {expected_bytes}, got {}",
                bytes.len()
            )));
        }
        let mut out = Vec::with_capacity(expected_elems);
        for &chunk in bytes.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Load a 2D weight matrix (either `F32` or per-row `I8` + `<name>_scale`).
    fn load_matrix(&self, name: &str, rows: usize, cols: usize) -> Result<WeightMatrix> {
        let (entry, bytes) = self
            .lookup(name)
            .ok_or_else(|| Error::Rerank(format!("missing tensor `{name}`")))?;
        if entry.shape != [rows, cols] {
            return Err(Error::Rerank(format!(
                "matrix `{name}` shape mismatch: expected [{rows}, {cols}], got {:?}",
                entry.shape
            )));
        }
        let expected_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Rerank(format!("matrix `{name}` element count overflow")))?;
        match entry.dtype.as_str() {
            "F32" => {
                let expected_bytes = expected_elems.checked_mul(4).ok_or_else(|| {
                    Error::Rerank(format!("matrix `{name}` F32 byte length overflow"))
                })?;
                if bytes.len() != expected_bytes {
                    return Err(Error::Rerank(format!(
                        "matrix `{name}` F32 byte length mismatch"
                    )));
                }
                let mut data = Vec::with_capacity(expected_elems);
                for &chunk in bytes.as_chunks::<4>().0 {
                    data.push(f32::from_le_bytes(chunk));
                }
                Ok(WeightMatrix::F32 { data, rows, cols })
            }
            "I8" => {
                if bytes.len() != expected_elems {
                    return Err(Error::Rerank(format!(
                        "matrix `{name}` I8 byte length mismatch"
                    )));
                }
                let data: Vec<i8> = bytes.iter().map(|&b| i8::from_ne_bytes([b])).collect();
                let scales = self.load_f32(&format!("{name}_scale"), &[rows])?;
                Ok(WeightMatrix::I8 {
                    data,
                    scales,
                    rows,
                    cols,
                })
            }
            other => Err(Error::Rerank(format!(
                "matrix `{name}` unsupported dtype `{other}` (expected F32 or I8)"
            ))),
        }
    }

    /// Load a linear layer (`<prefix>.weight` + `<prefix>.bias`).
    fn load_linear(&self, prefix: &str, out_dim: usize, in_dim: usize) -> Result<Linear> {
        let weight = self.load_matrix(&format!("{prefix}.weight"), out_dim, in_dim)?;
        let bias = self.load_f32(&format!("{prefix}.bias"), &[out_dim])?;
        Ok(Linear { weight, bias })
    }

    /// Load a LayerNorm (`<prefix>.weight`/`.bias` or `.gamma`/`.beta`).
    fn load_layer_norm(&self, prefix: &str, hidden: usize, eps: f32) -> Result<LayerNorm> {
        let weight = self
            .load_f32(&format!("{prefix}.weight"), &[hidden])
            .or_else(|_| self.load_f32(&format!("{prefix}.gamma"), &[hidden]))?;
        let bias = self
            .load_f32(&format!("{prefix}.bias"), &[hidden])
            .or_else(|_| self.load_f32(&format!("{prefix}.beta"), &[hidden]))?;
        Ok(LayerNorm { weight, bias, eps })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Build a minimal valid safetensors byte buffer from `(name, dtype, shape, raw_bytes)`.
    fn build_safetensors(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in entries {
            let start = payload.len();
            payload.extend_from_slice(data);
            let end = payload.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i8_bytes(vals: &[i8]) -> Vec<u8> {
        vals.iter().map(|&v| v.to_ne_bytes()[0]).collect()
    }

    fn minimal_wordpiece_tokenizer_json() -> Vec<u8> {
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "post_processor": {
                "type": "BertProcessing",
                "sep": ["[SEP]", 3],
                "cls": ["[CLS]", 2]
            },
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "rust": 4,
                    "memory": 5,
                    "cooking": 6
                }
            }
        });
        serde_json::to_vec(&json).unwrap()
    }

    /// Construct a tiny 1-layer, hidden=4, heads=2 BERT model with both F32 and
    /// per-row I8 weights so tests can verify exact numerical parity and ranking.
    fn tiny_bert_bytes(use_i8: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let cfg = serde_json::json!({
            "vocab_size": 7,
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 8,
            "max_position_embeddings": 16,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12
        });
        let cfg_bytes = serde_json::to_vec(&cfg).unwrap();
        let tok_bytes = minimal_wordpiece_tokenizer_json();

        // Word embeddings: [CLS] aligns on dim 1 so attention mixes all tokens,
        // while dim 0 is strongly positive for "rust"/"memory" and negative for "cooking".
        let word_emb_f32: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, // [PAD]
            0.0, 0.0, 0.0, 0.0, // [UNK]
            0.0, 1.0, 0.0, 0.0, // [CLS]
            0.0, 0.0, 0.1, 0.0, // [SEP]
            1.0, 1.0, 0.0, 0.0, // rust
            1.0, 1.0, 0.0, 0.0, // memory
            -1.0, 1.0, 0.0, 0.0, // cooking
        ];
        let pos_emb = vec![0.0f32; 16 * 4];
        let type_emb = vec![0.0f32; 2 * 4];
        let ones4 = vec![1.0f32; 4];
        let zeros4 = vec![0.0f32; 4];
        let zeros8 = vec![0.0f32; 8];
        let eye4 = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let inter_w = vec![0.1f32; 8 * 4];
        let out_w = vec![0.1f32; 4 * 8];
        let cls_w = vec![2.0f32, 0.0, 0.0, 0.0];
        let cls_b = vec![0.0f32];

        let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_mat = |entries: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                        name: &str,
                        rows: usize,
                        cols: usize,
                        vals: &[f32]| {
            if use_i8 {
                let mut q = Vec::with_capacity(rows * cols);
                let mut scales = Vec::with_capacity(rows);
                for r in 0..rows {
                    let row = &vals[r * cols..(r + 1) * cols];
                    let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let (scale, inv) = if max_abs > 0.0 {
                        (max_abs / 127.0, 127.0 / max_abs)
                    } else {
                        (1.0, 0.0)
                    };
                    scales.push(scale);
                    for &v in row {
                        #[allow(clippy::cast_possible_truncation)]
                        let qi = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        q.push(qi);
                    }
                }
                entries.push((
                    name.to_owned(),
                    "I8".to_owned(),
                    vec![rows, cols],
                    i8_bytes(&q),
                ));
                entries.push((
                    format!("{name}_scale"),
                    "F32".to_owned(),
                    vec![rows],
                    f32_bytes(&scales),
                ));
            } else {
                entries.push((
                    name.to_owned(),
                    "F32".to_owned(),
                    vec![rows, cols],
                    f32_bytes(vals),
                ));
            }
        };

        push_mat(
            &mut owned,
            "bert.embeddings.word_embeddings.weight",
            7,
            4,
            &word_emb_f32,
        );
        owned.push((
            "bert.embeddings.position_embeddings.weight".into(),
            "F32".into(),
            vec![16, 4],
            f32_bytes(&pos_emb),
        ));
        owned.push((
            "bert.embeddings.token_type_embeddings.weight".into(),
            "F32".into(),
            vec![2, 4],
            f32_bytes(&type_emb),
        ));
        owned.push((
            "bert.embeddings.LayerNorm.weight".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&ones4),
        ));
        owned.push((
            "bert.embeddings.LayerNorm.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));

        for proj in ["query", "key", "value"] {
            push_mat(
                &mut owned,
                &format!("bert.encoder.layer.0.attention.self.{proj}.weight"),
                4,
                4,
                &eye4,
            );
            owned.push((
                format!("bert.encoder.layer.0.attention.self.{proj}.bias"),
                "F32".into(),
                vec![4],
                f32_bytes(&zeros4),
            ));
        }
        push_mat(
            &mut owned,
            "bert.encoder.layer.0.attention.output.dense.weight",
            4,
            4,
            &eye4,
        );
        owned.push((
            "bert.encoder.layer.0.attention.output.dense.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));
        owned.push((
            "bert.encoder.layer.0.attention.output.LayerNorm.weight".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&ones4),
        ));
        owned.push((
            "bert.encoder.layer.0.attention.output.LayerNorm.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));

        push_mat(
            &mut owned,
            "bert.encoder.layer.0.intermediate.dense.weight",
            8,
            4,
            &inter_w,
        );
        owned.push((
            "bert.encoder.layer.0.intermediate.dense.bias".into(),
            "F32".into(),
            vec![8],
            f32_bytes(&zeros8),
        ));
        push_mat(
            &mut owned,
            "bert.encoder.layer.0.output.dense.weight",
            4,
            8,
            &out_w,
        );
        owned.push((
            "bert.encoder.layer.0.output.dense.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));
        owned.push((
            "bert.encoder.layer.0.output.LayerNorm.weight".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&ones4),
        ));
        owned.push((
            "bert.encoder.layer.0.output.LayerNorm.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));

        push_mat(&mut owned, "bert.pooler.dense.weight", 4, 4, &eye4);
        owned.push((
            "bert.pooler.dense.bias".into(),
            "F32".into(),
            vec![4],
            f32_bytes(&zeros4),
        ));
        owned.push((
            "classifier.weight".into(),
            "F32".into(),
            vec![1, 4],
            f32_bytes(&cls_w),
        ));
        owned.push((
            "classifier.bias".into(),
            "F32".into(),
            vec![1],
            f32_bytes(&cls_b),
        ));

        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.as_slice(), b.as_slice()))
            .collect();
        (cfg_bytes, tok_bytes, build_safetensors(&refs))
    }

    #[test]
    fn f32_and_i8_reranker_rank_relevant_doc_first_and_agree() {
        let (cfg_f32, tok_f32, mdl_f32) = tiny_bert_bytes(false);
        let (cfg_i8, tok_i8, mdl_i8) = tiny_bert_bytes(true);

        let mut rr_f32 = BertReranker::from_bytes(&cfg_f32, &tok_f32, &mdl_f32).unwrap();
        let mut rr_i8 = BertReranker::from_bytes(&cfg_i8, &tok_i8, &mdl_i8).unwrap();

        let docs = ["cooking", "rust memory"];
        let res_f32 = rr_f32.rerank("rust", &docs, 2).unwrap();
        let res_i8 = rr_i8.rerank("rust", &docs, 2).unwrap();

        assert_eq!(res_f32[0].index, 1);
        assert_eq!(res_i8[0].index, 1);
        assert!(res_f32[0].score > res_f32[1].score);
        assert!(res_i8[0].score > res_i8[1].score);
        assert!(
            (res_f32[0].score - res_i8[0].score).abs() < 0.02,
            "f32={} vs i8={}",
            res_f32[0].score,
            res_i8[0].score
        );
    }

    #[test]
    fn gelu_matches_reference_points() {
        assert!((gelu(0.0) - 0.0).abs() < 1e-6);
        assert!((gelu(1.0) - 0.841_344_7).abs() < 1e-5);
        assert!((gelu(-1.0) - (-0.158_655_26)).abs() < 1e-5);
        assert!((gelu(3.0) - 2.995_950_2).abs() < 1e-5);
    }

    #[test]
    fn from_dir_loads_lazily_unloads_and_reloads() {
        let (cfg, tok, mdl) = tiny_bert_bytes(true);
        let dir = std::env::temp_dir().join(format!("qmd-bert-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), &cfg).unwrap();
        fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        fs::write(dir.join("model.safetensors"), &mdl).unwrap();

        let mut rr = BertReranker::from_dir(&dir).unwrap();
        assert!(!rr.is_loaded());

        let docs = ["cooking", "rust memory"];
        let first = rr.rerank("rust", &docs, 2).unwrap();
        assert!(rr.is_loaded());
        assert_eq!(first[0].index, 1);

        assert!(rr.unload());
        assert!(!rr.is_loaded());

        let second = rr.rerank("rust", &docs, 2).unwrap();
        assert!(rr.is_loaded());
        assert_eq!(second[0].index, 1);
        assert!((first[0].score - second[0].score).abs() < 1e-6);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_rejects_overflowing_shapes_and_invalid_eps() {
        let bad_cfg = serde_json::json!({
            "vocab_size": 7,
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 8,
            "max_position_embeddings": 16,
            "type_vocab_size": 2,
            "layer_norm_eps": 0.0
        });
        let tok = minimal_wordpiece_tokenizer_json();
        let err = BertReranker::from_bytes(&serde_json::to_vec(&bad_cfg).unwrap(), &tok, &[])
            .unwrap_err();
        assert!(err.to_string().contains("layer_norm_eps"));

        // Crafted shape whose product * 4 would overflow usize in unchecked code.
        let huge = usize::MAX / 2 + 1;
        let st = build_safetensors(&[("t", "F32", &[huge, 2], &[])]);
        let view = SafetensorsView::parse(&st).unwrap();
        assert!(view.load_f32("t", &[huge, 2]).is_err());
        assert!(view.load_matrix("t", huge, 2).is_err());
    }
}
