//! Pure-Rust local Model2Vec static embedding backend (int8 in memory).
//!
//! [`Model2VecEmbedder`] loads Model2Vec weights exclusively from local files
//! or caller-supplied buffers — it never accesses the network. Full-precision
//! (`f32`/`f16`) safetensors models are quantized to `int8` at load time and
//! their floating-point weights are dropped immediately; pre-quantized `int8`
//! models are kept as-is.
//!
//! Directory-backed embedders ([`Model2VecEmbedder::from_dir`]) are lazy and
//! reloadable: construction only inspects the small safetensors header to
//! validate the layout and determine vector width, deferring weight loading
//! until the first embed or vector query. Calling [`crate::Qmd::unload_models`]
//! releases the resident weights while keeping the directory metadata attached,
//! so a later vector query reloads transparently.

use std::fs::File;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use model2vec_rs::model::{SharedSlice, StaticModel};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::embed::EmbeddingEngine;
use crate::error::{Error, Result};

/// Quantization suffix appended to every [`Model2VecEmbedder`] model ID so
/// embedding-contract fingerprints reflect both model identity and int8
/// quantization.
const INT8_QUANTIZATION_SUFFIX: &str = ":int8";

/// Upper bound on the safetensors JSON header length read during lazy
/// metadata inspection (16 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Backing source for a [`Model2VecEmbedder`].
enum ModelSource {
    /// Local model directory that can be loaded lazily and reloaded after
    /// [`Model2VecEmbedder::unload`].
    Dir(PathBuf),
    /// Static embedded bytes (e.g. via `include_bytes!`) that load lazily and
    /// reload transparently after [`Model2VecEmbedder::unload`].
    StaticBytes {
        /// `tokenizer.json` bytes.
        tokenizer: &'static [u8],
        /// `model.safetensors` bytes.
        model: &'static [u8],
        /// `config.json` bytes.
        config: &'static [u8],
    },
    /// In-memory model constructed from bytes or slices (cannot reload once
    /// unloaded).
    InMemory,
}

/// Pure-Rust static embedding engine backed by `model2vec-rs` with `int8`
/// weights kept in memory.
pub struct Model2VecEmbedder {
    /// Source of model weights (local directory or in-memory).
    source: ModelSource,
    /// Loaded int8 model weights, or `None` when lazily deferred / unloaded.
    model: Option<StaticModel>,
    /// Stable model identifier including the `:int8` quantization tag.
    model_id: String,
    /// Output embedding width derived from the model's embedding tensor.
    dims: usize,
}

impl std::fmt::Debug for Model2VecEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model2VecEmbedder")
            .field("model_id", &self.model_id)
            .field("dims", &self.dims)
            .field("loaded", &self.model.is_some())
            .finish_non_exhaustive()
    }
}

impl Model2VecEmbedder {
    /// Configure a lazy, reloadable embedder backed by a local Model2Vec
    /// directory.
    ///
    /// No model weights are loaded into memory yet: only the local layout
    /// (`config.json` or `config_sentence_transformers.json`, `tokenizer.json`,
    /// and `model.safetensors`) and the small safetensors header are inspected
    /// to determine [`EmbeddingEngine::dimensions`]. Weights load on the first
    /// embed or vector query (or when [`load`](Self::load) is called) and are
    /// kept `int8`-quantized in memory.
    ///
    /// The model ID defaults to `<directory-name>:int8`; use
    /// [`from_dir_with_id`](Self::from_dir_with_id) or
    /// [`with_model_id`](Self::with_model_id) to pin an explicit identifier.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir_ref = dir.as_ref();
        let derived_name = derive_model_name_from_dir(dir_ref);
        Self::from_dir_with_id(dir_ref, &derived_name)
    }

    /// Configure a lazy, reloadable embedder backed by a local Model2Vec
    /// directory with an explicit model identifier.
    ///
    /// The `:int8` quantization suffix is appended automatically if not already
    /// present so fingerprints distinguish both model name and quantization.
    pub fn from_dir_with_id(dir: impl AsRef<Path>, model_id: impl AsRef<str>) -> Result<Self> {
        let dir_path = dir.as_ref().to_path_buf();
        let normalized_id = normalize_int8_model_id(model_id.as_ref())?;
        let safetensors_path = resolve_local_safetensors_path(&dir_path)?;
        let dims = inspect_safetensors_dims(&safetensors_path)?;

        Ok(Self {
            source: ModelSource::Dir(dir_path),
            model: None,
            model_id: normalized_id,
            dims,
        })
    }

    /// Override the model identifier used for embedding-contract
    /// fingerprinting.
    ///
    /// The `:int8` quantization suffix is appended automatically if not already
    /// present.
    pub fn with_model_id(mut self, model_id: impl AsRef<str>) -> Result<Self> {
        self.model_id = normalize_int8_model_id(model_id.as_ref())?;
        Ok(self)
    }

    /// Configure a lazy, reloadable embedder backed by static embedded bytes
    /// (for example, `include_bytes!`).
    ///
    /// Only inspects the small safetensors header at construction time to
    /// validate layout and discover [`EmbeddingEngine::dimensions`]; weights
    /// load on first embed or vector query and reload transparently after
    /// [`unload`](Self::unload).
    pub fn from_static_bytes(
        model_id: impl AsRef<str>,
        tokenizer_bytes: &'static [u8],
        model_bytes: &'static [u8],
        config_bytes: &'static [u8],
    ) -> Result<Self> {
        let normalized_id = normalize_int8_model_id(model_id.as_ref())?;
        let dims = inspect_safetensors_dims_from_slice(model_bytes, "<static-bytes>")?;
        Ok(Self {
            source: ModelSource::StaticBytes {
                tokenizer: tokenizer_bytes,
                model: model_bytes,
                config: config_bytes,
            },
            model: None,
            model_id: normalized_id,
            dims,
        })
    }

    /// Load a Model2Vec model directly from in-memory file bytes and keep its
    /// weights `int8`-quantized in memory.
    ///
    /// Full-precision (`f32`/`f16`) safetensors payloads are quantized to
    /// `int8` during load and the floating-point table is dropped immediately.
    pub fn from_bytes(
        model_id: impl AsRef<str>,
        tokenizer_bytes: impl AsRef<[u8]>,
        model_bytes: impl AsRef<[u8]>,
        config_bytes: impl AsRef<[u8]>,
    ) -> Result<Self> {
        let normalized_id = normalize_int8_model_id(model_id.as_ref())?;
        let loaded = StaticModel::from_bytes(tokenizer_bytes, model_bytes, config_bytes, None)
            .map_err(|e| Error::Embedding(format!("failed to load model2vec bytes: {e}")))?
            .quantize_int8();
        trim_allocator();
        let dims = loaded.dim();
        Ok(Self {
            source: ModelSource::InMemory,
            model: Some(loaded),
            model_id: normalized_id,
            dims,
        })
    }

    /// Construct an in-memory `int8` embedder from owned `i8` weights and
    /// `tokenizer.json` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn from_owned_i8(
        model_id: impl AsRef<str>,
        tokenizer_bytes: impl AsRef<[u8]>,
        embeddings: Vec<i8>,
        rows: usize,
        cols: usize,
        normalize: bool,
        weights: Option<Vec<f32>>,
        token_mapping: Option<Vec<usize>>,
    ) -> Result<Self> {
        let normalized_id = normalize_int8_model_id(model_id.as_ref())?;
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes.as_ref())
            .map_err(|e| Error::Embedding(format!("failed to load model2vec tokenizer: {e}")))?;
        let loaded = StaticModel::from_owned_i8(
            tokenizer,
            embeddings,
            rows,
            cols,
            normalize,
            weights,
            token_mapping,
        )
        .map_err(|e| Error::Embedding(format!("failed to build int8 model2vec model: {e}")))?;
        let dims = loaded.dim();
        Ok(Self {
            source: ModelSource::InMemory,
            model: Some(loaded),
            model_id: normalized_id,
            dims,
        })
    }

    /// Construct an in-memory `int8` embedder from shared `i8` weights without
    /// copying the table.
    #[allow(clippy::too_many_arguments)]
    pub fn from_shared_i8(
        model_id: impl AsRef<str>,
        tokenizer_bytes: impl AsRef<[u8]>,
        embeddings: SharedSlice<i8>,
        rows: usize,
        cols: usize,
        normalize: bool,
        weights: Option<SharedSlice<f32>>,
        token_mapping: Option<SharedSlice<usize>>,
    ) -> Result<Self> {
        let normalized_id = normalize_int8_model_id(model_id.as_ref())?;
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes.as_ref())
            .map_err(|e| Error::Embedding(format!("failed to load model2vec tokenizer: {e}")))?;
        let loaded = StaticModel::from_shared_i8(
            tokenizer,
            embeddings,
            rows,
            cols,
            normalize,
            weights,
            token_mapping,
        )
        .map_err(|e| {
            Error::Embedding(format!("failed to build shared int8 model2vec model: {e}"))
        })?;
        let dims = loaded.dim();
        Ok(Self {
            source: ModelSource::InMemory,
            model: Some(loaded),
            model_id: normalized_id,
            dims,
        })
    }

    /// Load model weights into memory now if not already resident.
    ///
    /// Directory-backed embedders load from disk and quantize `f32`/`f16`
    /// tensors to `int8` immediately. Calling `load` on an already-loaded
    /// embedder is a no-op.
    pub fn load(&mut self) -> Result<()> {
        let _ = self.ensure_loaded()?;
        Ok(())
    }

    /// Whether the model weights are currently resident in memory.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.model.is_some()
    }

    /// Release resident model weights from memory.
    ///
    /// Returns `true` for directory-backed embedders (which stay attached and
    /// reload lazily on the next embed or vector query) and `false` for
    /// in-memory embedders (which cannot reload after their weights are
    /// dropped).
    pub fn unload(&mut self) -> bool {
        let had_model = self.model.take().is_some();
        if had_model {
            trim_allocator();
        }
        matches!(
            self.source,
            ModelSource::Dir(_) | ModelSource::StaticBytes { .. }
        )
    }

    /// Local directory backing this embedder, if constructed via
    /// [`from_dir`](Self::from_dir) or
    /// [`from_dir_with_id`](Self::from_dir_with_id).
    #[must_use]
    pub fn model_dir(&self) -> Option<&Path> {
        match &self.source {
            ModelSource::Dir(path) => Some(path.as_path()),
            ModelSource::StaticBytes { .. } | ModelSource::InMemory => None,
        }
    }

    /// Ensure the underlying int8 [`StaticModel`] is loaded and return a
    /// reference to it.
    fn ensure_loaded(&mut self) -> Result<&StaticModel> {
        if self.model.is_none() {
            match &self.source {
                ModelSource::Dir(dir) => {
                    let loaded = StaticModel::from_pretrained(dir, None, None, None)
                        .map_err(|e| {
                            Error::Embedding(format!(
                                "failed to load model2vec model from {}: {e}",
                                dir.display()
                            ))
                        })?
                        .quantize_int8();
                    let loaded_dims = loaded.dim();
                    if loaded_dims != self.dims {
                        return Err(Error::Embedding(format!(
                            "model2vec dimension mismatch on reload from {}: expected {}, got {}",
                            dir.display(),
                            self.dims,
                            loaded_dims
                        )));
                    }
                    self.model = Some(loaded);
                    trim_allocator();
                }
                ModelSource::StaticBytes {
                    tokenizer,
                    model,
                    config,
                } => {
                    let loaded = StaticModel::from_bytes(tokenizer, model, config, None)
                        .map_err(|e| {
                            Error::Embedding(format!("failed to load static model2vec bytes: {e}"))
                        })?
                        .quantize_int8();
                    let loaded_dims = loaded.dim();
                    if loaded_dims != self.dims {
                        return Err(Error::Embedding(format!(
                            "model2vec dimension mismatch on static reload: expected {}, got {}",
                            self.dims, loaded_dims
                        )));
                    }
                    self.model = Some(loaded);
                    trim_allocator();
                }
                ModelSource::InMemory => {
                    return Err(Error::Embedding(
                        "in-memory model2vec model has been unloaded and cannot reload".into(),
                    ));
                }
            }
        }
        self.model.as_ref().ok_or_else(|| {
            Error::Embedding("model2vec model failed to initialize into resident state".into())
        })
    }

    /// Build a shared int8 slice helper (convenience wrapper over `Arc`).
    #[must_use]
    pub fn shared_i8(data: Vec<i8>) -> SharedSlice<i8> {
        Arc::new(data)
    }
}

impl EmbeddingEngine for Model2VecEmbedder {
    fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let model = self.ensure_loaded()?;
        Ok(model.encode_single(query))
    }

    fn embed_documents(&mut self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let model = self.ensure_loaded()?;
        Ok(docs.iter().map(|doc| model.encode_single(doc)).collect())
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn is_loaded(&self) -> bool {
        Self::is_loaded(self)
    }

    fn unload(&mut self) -> bool {
        Self::unload(self)
    }
}

/// Normalize a model identifier so it always includes the `:int8` quantization
/// suffix.
fn normalize_int8_model_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let base = trimmed
        .strip_suffix(INT8_QUANTIZATION_SUFFIX)
        .unwrap_or(trimmed)
        .trim();
    if base.is_empty() {
        return Err(Error::Config(
            "model2vec model identifier must not be empty".into(),
        ));
    }
    Ok(format!("{base}{INT8_QUANTIZATION_SUFFIX}"))
}

/// Derive a human-readable default model name from a local model directory path.
fn derive_model_name_from_dir(dir: &Path) -> String {
    let candidate = extract_dir_label(dir).or_else(|| {
        std::fs::canonicalize(dir)
            .ok()
            .and_then(|canon| extract_dir_label(&canon))
    });
    candidate.unwrap_or_else(|| "model2vec".to_owned())
}

/// Extract a non-empty directory basename, stepping above `0_StaticEmbedding`
/// when callers point directly at the sentence-transformers subfolder.
fn extract_dir_label(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    if name == "0_StaticEmbedding" {
        return path
            .parent()
            .and_then(Path::file_name)
            .and_then(std::ffi::OsStr::to_str)
            .filter(|parent| !parent.is_empty())
            .map(str::to_owned);
    }
    (!name.is_empty()).then(|| name.to_owned())
}

/// Locate `model.safetensors` inside a local Model2Vec directory using the
/// same four layout candidates supported by `model2vec-rs`.
fn resolve_local_safetensors_path(dir: &Path) -> Result<PathBuf> {
    if !dir.is_dir() {
        return Err(Error::Embedding(format!(
            "model2vec directory does not exist or is not a directory: {}",
            dir.display()
        )));
    }
    let subfolder = dir.join("0_StaticEmbedding");
    let candidates = [
        (Some(dir), Some(dir), "config.json"),
        (Some(dir), Some(dir), "config_sentence_transformers.json"),
        (
            Some(dir),
            Some(subfolder.as_path()),
            "config_sentence_transformers.json",
        ),
        (dir.parent(), Some(dir), "config_sentence_transformers.json"),
    ];
    for (config_base, model_base, config_name) in candidates {
        if let (Some(cfg_dir), Some(mdl_dir)) = (config_base, model_base) {
            let config_path = cfg_dir.join(config_name);
            let tokenizer_path = mdl_dir.join("tokenizer.json");
            let model_path = mdl_dir.join("model.safetensors");
            if config_path.is_file() && tokenizer_path.is_file() && model_path.is_file() {
                return Ok(model_path);
            }
        }
    }
    Err(Error::Embedding(format!(
        "no valid model2vec layout in {} (expected config.json or config_sentence_transformers.json, tokenizer.json, and model.safetensors)",
        dir.display()
    )))
}

/// Read only the JSON header of a `model.safetensors` file to validate the
/// embedding tensor and extract its vector width without loading weights.
fn inspect_safetensors_dims(safetensors_path: &Path) -> Result<usize> {
    let mut file = File::open(safetensors_path).map_err(|e| {
        Error::Embedding(format!(
            "failed to open {}: {e}",
            safetensors_path.display()
        ))
    })?;

    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| {
        Error::Embedding(format!(
            "failed to read safetensors header length from {}: {e}",
            safetensors_path.display()
        ))
    })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Error::Embedding(format!(
            "safetensors header length overflow in {}",
            safetensors_path.display()
        ))
    })?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(Error::Embedding(format!(
            "invalid safetensors header length ({header_len} bytes) in {}",
            safetensors_path.display()
        )));
    }

    let mut header_bytes = vec![0_u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        Error::Embedding(format!(
            "failed to read safetensors header from {}: {e}",
            safetensors_path.display()
        ))
    })?;

    parse_safetensors_dims_from_header(&header_bytes, &safetensors_path.display().to_string())
}

/// Inspect only the JSON header of an in-memory `model.safetensors` slice to
/// validate the embedding tensor and extract its vector width.
fn inspect_safetensors_dims_from_slice(raw: &[u8], source_label: &str) -> Result<usize> {
    let len_buf: [u8; 8] = raw
        .get(..8)
        .ok_or_else(|| {
            Error::Embedding(format!(
                "safetensors payload shorter than 8 bytes in {source_label}"
            ))
        })?
        .try_into()
        .map_err(|_| {
            Error::Embedding(format!(
                "failed to read safetensors header length from {source_label}"
            ))
        })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Error::Embedding(format!(
            "safetensors header length overflow in {source_label}"
        ))
    })?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(Error::Embedding(format!(
            "invalid safetensors header length ({header_len} bytes) in {source_label}"
        )));
    }
    let header_end = 8usize.checked_add(header_len).ok_or_else(|| {
        Error::Embedding(format!(
            "safetensors header offset overflow in {source_label}"
        ))
    })?;
    let header_bytes = raw.get(8..header_end).ok_or_else(|| {
        Error::Embedding(format!("truncated safetensors header in {source_label}"))
    })?;
    parse_safetensors_dims_from_header(header_bytes, source_label)
}

/// Parse a safetensors JSON header and return the embedding vector width.
fn parse_safetensors_dims_from_header(header_bytes: &[u8], source_label: &str) -> Result<usize> {
    let header: Value = serde_json::from_slice(header_bytes).map_err(|e| {
        Error::Embedding(format!(
            "failed to parse safetensors header JSON in {source_label}: {e}"
        ))
    })?;

    let tensor = header
        .get("embeddings")
        .or_else(|| header.get("0"))
        .or_else(|| header.get("embedding.weight"))
        .ok_or_else(|| {
            Error::Embedding(format!("embeddings tensor not found in {source_label}"))
        })?;

    let dtype = tensor.get("dtype").and_then(Value::as_str).ok_or_else(|| {
        Error::Embedding(format!("embeddings tensor missing dtype in {source_label}"))
    })?;
    if !matches!(dtype, "F32" | "F16" | "I8") {
        return Err(Error::Embedding(format!(
            "unsupported model2vec tensor dtype '{dtype}' in {source_label}"
        )));
    }

    let shape = tensor
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            Error::Embedding(format!("embeddings tensor missing shape in {source_label}"))
        })?;
    if shape.len() != 2 {
        return Err(Error::Embedding(format!(
            "embeddings tensor is not 2-D in {source_label}"
        )));
    }
    let rows = shape[0].as_u64().and_then(|v| usize::try_from(v).ok());
    let cols = shape[1].as_u64().and_then(|v| usize::try_from(v).ok());
    match (rows, cols) {
        (Some(r), Some(c)) if r > 0 && c > 0 => Ok(c),
        _ => Err(Error::Embedding(format!(
            "invalid embeddings tensor shape in {source_label}"
        ))),
    }
}

/// Ask GNU libc's allocator to return freed heap pages (such as temporary
/// tokenizer JSON parse trees or pre-quantization F32 buffers) to the OS.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[allow(unsafe_code)]
fn trim_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is a thread-safe GNU libc extension that only
    // releases unused top-of-heap/arena memory back to the kernel.
    let _ = unsafe { malloc_trim(0) };
}

/// No-op on non-glibc targets.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
const fn trim_allocator() {}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::missing_docs_in_private_items,
    clippy::unwrap_used
)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use crate::Qmd;
    use crate::db::EmbeddingCompatibility;

    /// Build a minimal WordLevel `tokenizer.json` and 4-D semantic int8 table
    /// with 4 disjoint concept clusters (no network or external files).
    fn tiny_vocab_and_i8_table() -> (Vec<u8>, Vec<i8>, usize, usize) {
        let vocab_entries: [(&str, [i8; 4]); 25] = [
            ("[UNK]", [0, 0, 0, 0]),
            ("authentication", [120, 0, 0, 0]),
            ("credential", [120, 0, 0, 0]),
            ("oauth", [120, 0, 0, 0]),
            ("signin", [120, 0, 0, 0]),
            ("login", [120, 0, 0, 0]),
            ("password", [120, 0, 0, 0]),
            ("deployment", [0, 120, 0, 0]),
            ("container", [0, 120, 0, 0]),
            ("kubernetes", [0, 120, 0, 0]),
            ("rollout", [0, 120, 0, 0]),
            ("release", [0, 120, 0, 0]),
            ("ship", [0, 120, 0, 0]),
            ("database", [0, 0, 120, 0]),
            ("sqlite", [0, 0, 120, 0]),
            ("migration", [0, 0, 120, 0]),
            ("storage", [0, 0, 120, 0]),
            ("schema", [0, 0, 120, 0]),
            ("sql", [0, 0, 120, 0]),
            ("network", [0, 0, 0, 120]),
            ("latency", [0, 0, 0, 120]),
            ("timeout", [0, 0, 0, 120]),
            ("packet", [0, 0, 0, 120]),
            ("socket", [0, 0, 0, 120]),
            ("retry", [0, 0, 0, 120]),
        ];

        let mut vocab = serde_json::Map::new();
        let mut table = Vec::with_capacity(vocab_entries.len() * 4);
        for (idx, (token, vec4)) in vocab_entries.iter().enumerate() {
            vocab.insert((*token).to_owned(), json!(idx));
            table.extend_from_slice(vec4);
        }

        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "[UNK]"
            }
        });

        let tok_bytes = serde_json::to_vec(&tokenizer_json).expect("serialize tokenizer");
        (tok_bytes, table, vocab_entries.len(), 4)
    }

    /// Encode a 2-D safetensors buffer for either `I8` or `F32` raw bytes.
    fn build_safetensors_bytes(dtype: &str, rows: usize, cols: usize, data: &[u8]) -> Vec<u8> {
        let header = json!({
            "embeddings": {
                "dtype": dtype,
                "shape": [rows, cols],
                "data_offsets": [0, data.len()]
            }
        });
        let header_bytes = serde_json::to_vec(&header).expect("serialize safetensors header");
        let header_len = u64::try_from(header_bytes.len()).expect("header len fits u64");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(data);
        out
    }

    fn unique_temp_model_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("qmd-m2v-{}-{seq}", std::process::id()))
            .join(label)
    }

    fn seed_paraphrase_corpus(qmd: &Qmd) {
        qmd.upsert_record(
            "docs",
            "auth.md",
            "Access Control",
            "authentication credential oauth",
        )
        .unwrap();
        qmd.upsert_record(
            "docs",
            "deploy.md",
            "Operations",
            "deployment container kubernetes",
        )
        .unwrap();
        qmd.upsert_record("docs", "db.md", "Persistence", "database sqlite migration")
            .unwrap();
        qmd.upsert_record("docs", "net.md", "Transport", "network latency timeout")
            .unwrap();
    }

    #[test]
    fn in_memory_constructors_keep_int8_and_report_dynamic_dimensions() {
        let (tok_bytes, i8_table, rows, cols) = tiny_vocab_and_i8_table();

        let mut owned = Model2VecEmbedder::from_owned_i8(
            "tiny-owned",
            &tok_bytes,
            i8_table.clone(),
            rows,
            cols,
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(owned.model_id(), "tiny-owned:int8");
        assert_eq!(owned.dimensions(), 4);
        assert!(owned.is_loaded());

        let mut shared = Model2VecEmbedder::from_shared_i8(
            "tiny-shared:int8",
            &tok_bytes,
            Model2VecEmbedder::shared_i8(i8_table.clone()),
            rows,
            cols,
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(shared.model_id(), "tiny-shared:int8");
        assert_eq!(shared.dimensions(), 4);

        let f32_raw: Vec<u8> = i8_table
            .iter()
            .flat_map(|&v| f32::from(v).to_le_bytes())
            .collect();
        let st_bytes = build_safetensors_bytes("F32", rows, cols, &f32_raw);
        let cfg_bytes = br#"{"normalize": true, "max_length": 64}"#;
        let mut from_f32 =
            Model2VecEmbedder::from_bytes("tiny-f32", &tok_bytes, &st_bytes, cfg_bytes).unwrap();
        assert_eq!(from_f32.model_id(), "tiny-f32:int8");
        assert_eq!(from_f32.dimensions(), 4);

        let v_owned = owned.embed_query("signin password").unwrap();
        let v_shared = shared.embed_query("signin password").unwrap();
        let v_f32 = from_f32.embed_query("signin password").unwrap();
        assert_eq!(v_owned, v_shared);
        assert_eq!(v_owned.len(), 4);
        assert!(
            v_owned[0] > 0.99,
            "expected axis-0 unit vector: {v_owned:?}"
        );
        assert!(
            v_f32[0] > 0.99,
            "expected quantized axis-0 vector: {v_f32:?}"
        );
    }

    #[test]
    fn hybrid_search_recalls_paraphrase_without_keyword_overlap() {
        let (tok_bytes, i8_table, rows, cols) = tiny_vocab_and_i8_table();
        let embedder = Model2VecEmbedder::from_owned_i8(
            "tiny-hybrid",
            &tok_bytes,
            i8_table,
            rows,
            cols,
            true,
            None,
            None,
        )
        .unwrap();

        let mut qmd = Qmd::open_memory()
            .unwrap()
            .with_embedder(Box::new(embedder));
        seed_paraphrase_corpus(&qmd);

        let embed_stats = qmd.embed().unwrap();
        assert_eq!(embed_stats.embedded, 4);
        assert_eq!(embed_stats.failures, 0);

        // Confirm zero lexical overlap: BM25 alone must miss this paraphrase.
        assert!(
            qmd.search_fts("signin password", 5).unwrap().is_empty(),
            "paraphrase query must have zero FTS overlap with the fixture corpus"
        );

        // Hybrid search (FTS + vector + RRF, no reranker) must surface auth.md first.
        let hits = qmd.search("signin password", 5).unwrap();
        assert!(
            !hits.is_empty(),
            "hybrid search must return vector-recalled results"
        );
        assert_eq!(hits[0].doc.path, "auth.md");
    }

    #[test]
    fn fingerprint_rejects_mismatched_model_id_and_reembed_recovers() {
        let (tok_bytes, i8_table, rows, cols) = tiny_vocab_and_i8_table();
        let model_a = Model2VecEmbedder::from_owned_i8(
            "tiny-alpha",
            &tok_bytes,
            i8_table.clone(),
            rows,
            cols,
            true,
            None,
            None,
        )
        .unwrap();

        let mut qmd = Qmd::open_memory().unwrap().with_embedder(Box::new(model_a));
        seed_paraphrase_corpus(&qmd);
        qmd.embed().unwrap();

        // Swap to a different model ID: vector search and incremental embed must reject.
        let model_b = Model2VecEmbedder::from_owned_i8(
            "tiny-beta",
            &tok_bytes,
            i8_table,
            rows,
            cols,
            true,
            None,
            None,
        )
        .unwrap();
        qmd.set_embedder(Box::new(model_b));

        assert_eq!(
            qmd.status().unwrap().embedding_compatibility,
            EmbeddingCompatibility::Mismatched
        );
        let vec_err = qmd.search_vec("signin password", 5).unwrap_err();
        assert!(
            matches!(vec_err, Error::Config(ref msg) if msg.contains("fingerprint mismatch")),
            "expected fingerprint mismatch error, got {vec_err:?}"
        );
        let embed_err = qmd.embed().unwrap_err();
        assert!(
            matches!(embed_err, Error::Config(ref msg) if msg.contains("fingerprint mismatch")),
            "expected fingerprint mismatch error, got {embed_err:?}"
        );

        // Clearing and re-embedding under the new model restores compatibility.
        qmd.clear_embeddings().unwrap();
        let reembedded = qmd.embed().unwrap();
        assert_eq!(reembedded.embedded, 4);
        assert_eq!(
            qmd.status().unwrap().embedding_compatibility,
            EmbeddingCompatibility::Compatible
        );
        let hits = qmd.search_vec("signin password", 5).unwrap();
        assert_eq!(hits[0].doc.path, "auth.md");
    }

    #[test]
    fn directory_embedder_loads_lazily_unloads_and_reloads_on_next_query() {
        let (tok_bytes, i8_table, rows, cols) = tiny_vocab_and_i8_table();
        let model_dir = unique_temp_model_dir("tiny-potion");
        let root_tmp = model_dir.parent().unwrap().to_path_buf();
        fs::create_dir_all(&model_dir).unwrap();

        // Store F32 weights on disk so reload exercises on-load `quantize_int8()`.
        let f32_raw: Vec<u8> = i8_table
            .iter()
            .flat_map(|&v| f32::from(v).to_le_bytes())
            .collect();
        let st_bytes = build_safetensors_bytes("F32", rows, cols, &f32_raw);
        fs::write(model_dir.join("tokenizer.json"), &tok_bytes).unwrap();
        fs::write(model_dir.join("model.safetensors"), &st_bytes).unwrap();
        fs::write(
            model_dir.join("config.json"),
            br#"{"normalize": true, "max_length": 64}"#,
        )
        .unwrap();

        let embedder = Model2VecEmbedder::from_dir(&model_dir).unwrap();
        assert_eq!(embedder.model_id(), "tiny-potion:int8");
        assert_eq!(embedder.dimensions(), 4);
        assert!(
            !embedder.is_loaded(),
            "from_dir must not load weights eagerly"
        );

        let mut qmd = Qmd::open_memory()
            .unwrap()
            .with_embedder(Box::new(embedder));
        seed_paraphrase_corpus(&qmd);
        assert!(!qmd.is_embedder_loaded());

        // First embed triggers lazy load.
        let stats = qmd.embed().unwrap();
        assert_eq!(stats.embedded, 4);
        assert!(qmd.is_embedder_loaded());

        let before = qmd.search_vec("rollout release", 4).unwrap();
        assert_eq!(before[0].doc.path, "deploy.md");

        // Unload drops weights in memory while keeping metadata attached.
        qmd.unload_models();
        assert!(!qmd.is_embedder_loaded());
        assert_eq!(
            qmd.status().unwrap().embedding_compatibility,
            EmbeddingCompatibility::Compatible
        );

        // Next vector query reloads transparently and yields identical results.
        let after = qmd.search_vec("rollout release", 4).unwrap();
        assert!(qmd.is_embedder_loaded());
        let before_pairs: Vec<(&str, f64)> = before
            .iter()
            .map(|r| (r.doc.path.as_str(), r.score))
            .collect();
        let after_pairs: Vec<(&str, f64)> = after
            .iter()
            .map(|r| (r.doc.path.as_str(), r.score))
            .collect();
        assert_eq!(before_pairs, after_pairs);

        let _ = fs::remove_dir_all(&root_tmp);
    }
}
