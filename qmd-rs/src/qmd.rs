//! Top-level facade: [`Qmd`] owns the database and ML engines.
//!
//! ```rust,no_run
//! use qmd_rs::{Qmd, Collection};
//!
//! let mut qmd = Qmd::open("./index.sqlite")?;
//! qmd.register_collection(&Collection::new("docs", "/path/to/docs"))?;
//! qmd.update(None)?;
//! qmd.embed()?;
//! let results = qmd.search("how does auth work?", 10)?;
//! # Ok::<(), qmd_rs::Error>(())
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use ignore::WalkBuilder;
use ignore::gitignore::GitignoreBuilder;

#[cfg(feature = "bundled-models")]
use crate::bundled;
use crate::chunk::Chunker;
use crate::db::{
    Collection, CollectionInfo, Db, DoctorReport, Document, DocumentSummary, IndexStatus,
    OpenOptions, SearchResult, extract_title, hash_content,
};
#[cfg(feature = "fastembed")]
use crate::embed::Embedder;
#[cfg(feature = "model2vec")]
use crate::embed::Model2VecEmbedder;
#[cfg(any(feature = "fastembed", not(feature = "bundled-models")))]
use crate::embed::{DEFAULT_EMBEDDING_DIMS, DEFAULT_MODEL_ID};
use crate::embed::{EmbeddingEngine, embedding_fingerprint_for};
use crate::error::{Error, Result};
#[cfg(feature = "pure-rerank")]
use crate::rerank::BertReranker;
#[cfg(feature = "fastembed")]
use crate::rerank::Reranker;
use crate::rerank::{RerankingEngine, Scored};
use crate::search::{self, Query, QueryType};

/// Writes available inside [`Qmd::write_batch`].
#[derive(Debug)]
pub struct WriteBatch<'a> {
    /// Connection holding the open write transaction.
    db: &'a Db,
}

impl WriteBatch<'_> {
    /// Upsert a document record, auto-registering a direct collection.
    /// See [`Qmd::upsert_record`].
    pub fn upsert_record(
        &self,
        collection: &str,
        path: &str,
        title: &str,
        body: &str,
    ) -> Result<()> {
        if self.db.get_collection(collection)?.is_none() {
            self.db.upsert_collection(&Collection::direct(collection))?;
        }
        let hash = hash_content(body);
        self.db.insert_content(&hash, body)?;
        self.db.upsert_document(collection, path, title, &hash)
    }

    /// Deactivate a document record. See [`Qmd::delete_record`].
    pub fn delete_record(&self, collection: &str, path: &str) -> Result<()> {
        self.db.deactivate(collection, path)
    }

    /// Read a `store_config` value.
    pub fn cfg_get(&self, key: &str) -> Result<Option<String>> {
        self.db.cfg_get(key)
    }

    /// Set a `store_config` value.
    pub fn cfg_set(&self, key: &str, value: &str) -> Result<()> {
        self.db.cfg_set(key, value)
    }
}

/// Maximum files written per transaction while indexing, bounding lock time.
const INDEX_WRITE_CHUNK: usize = 64;

/// The main qmd handle.
///
/// Owns the SQLite database, embedding model, and reranker — all lazily
/// initialized on first use.
pub struct Qmd {
    /// SQLite database handle.
    db: Db,
    /// Lazily-loaded embedding engine.
    embedder: Option<Box<dyn EmbeddingEngine>>,
    /// Lazily-loaded reranking engine.
    reranker: Option<Box<dyn RerankingEngine>>,
    /// Document chunker for embedding.
    chunker: Chunker,
}

impl std::fmt::Debug for Qmd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qmd")
            .field("embedder_loaded", &self.embedder.is_some())
            .field("reranker_loaded", &self.reranker.is_some())
            .finish_non_exhaustive()
    }
}

/// Default number of unique content hashes processed per embedding work group.
///
/// A default embedding run streams the unembedded corpus through groups of this
/// size, so it never retains a whole corpus of documents or all generated
/// vectors at once.
pub const DEFAULT_EMBED_GROUP_SIZE: usize = 32;

/// Result item for multi-get batch retrieval.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MultiGetItem {
    /// Document ID (first 6 hex chars of hash).
    pub docid: String,
    /// Collection name.
    pub collection: String,
    /// Collection-relative path.
    pub path: String,
    /// Document title.
    pub title: String,
    /// Document content body (if not skipped).
    pub body: Option<String>,
    /// Total byte length of document body.
    pub body_len: usize,
    /// Whether the document was skipped because it exceeded max_bytes.
    pub skipped: bool,
    /// Reason for skip, if skipped.
    pub skip_reason: Option<String>,
}

/// Parse path range such as "wiki/page.md:50:20" or "#abc123:100" into (clean_path, from_line, max_lines).
#[must_use]
pub fn parse_path_range(input: &str) -> (&str, Option<usize>, Option<usize>) {
    if let Some(idx) = input.rfind(':') {
        let suffix = &input[idx + 1..];
        if let Ok(count) = suffix.parse::<usize>() {
            let rest = &input[..idx];
            if let Some(first_idx) = rest.rfind(':') {
                let first_suffix = &rest[first_idx + 1..];
                if let Ok(from) = first_suffix.parse::<usize>() {
                    return (&rest[..first_idx], Some(from), Some(count));
                }
            }
            return (rest, Some(count), None);
        }
    }
    (input, None, None)
}

/// Slice a document's body lines and optionally format with line numbers.
#[must_use]
pub fn slice_body(
    body: &str,
    from_line: Option<usize>,
    max_lines: Option<usize>,
    line_numbers: bool,
) -> (String, usize, usize, usize) {
    let lines: Vec<&str> = body.lines().collect();
    let total = lines.len();
    let start = from_line.unwrap_or(1).saturating_sub(1);
    if start >= total {
        return (String::new(), start + 1, 0, total);
    }
    let end = match max_lines {
        Some(count) => (start + count).min(total),
        None => total,
    };
    let slice = &lines[start..end];
    let returned_count = slice.len();

    if line_numbers {
        let width = end.to_string().len().max(3);
        let mut formatted = String::new();
        for (i, line) in slice.iter().enumerate() {
            let line_num = start + 1 + i;
            let _ = writeln!(formatted, "{line_num:>width$} | {line}");
        }
        if formatted.ends_with('\n') {
            formatted.pop();
        }
        (formatted, start + 1, returned_count, total)
    } else {
        (slice.join("\n"), start + 1, returned_count, total)
    }
}

impl Qmd {
    /// Open (or create) a qmd index at the given SQLite path.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            db: Db::open(db_path.as_ref())?,
            embedder: None,
            reranker: None,
            chunker: Chunker::default(),
        })
    }

    /// Open (or create) a qmd index at the given SQLite path with explicit
    /// connection options.
    ///
    /// Use [`OpenOptions::busy_timeout`] to tune lock contention waits or
    /// [`OpenOptions::query_only`] to open an index that rejects writes after
    /// applying connection pragmas and migrations.
    pub fn open_with_options(db_path: impl AsRef<Path>, options: &OpenOptions) -> Result<Self> {
        Ok(Self {
            db: Db::open_with_options(db_path.as_ref(), options)?,
            embedder: None,
            reranker: None,
            chunker: Chunker::default(),
        })
    }

    /// Open an existing qmd index strictly read-only, without running
    /// migrations or creating the database file.
    ///
    /// Fails if `db_path` does not exist. Read APIs (`search_fts`, `get`,
    /// `status`, etc.) work normally; any write attempt returns a database
    /// error.
    pub fn open_read_only(db_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            db: Db::open_read_only(db_path.as_ref())?,
            embedder: None,
            reranker: None,
            chunker: Chunker::default(),
        })
    }

    /// Open an in-memory index (useful for tests).
    pub fn open_memory() -> Result<Self> {
        Ok(Self {
            db: Db::open_memory()?,
            embedder: None,
            reranker: None,
            chunker: Chunker::default(),
        })
    }

    /// Access the underlying database.
    #[must_use]
    pub const fn db(&self) -> &Db {
        &self.db
    }

    /// Set a custom chunker.
    pub const fn set_chunker(&mut self, chunker: Chunker) {
        self.chunker = chunker;
    }

    /// Default `(model_id, dims)` embedding contract for the active build.
    const fn default_build_embedding_contract() -> (&'static str, usize) {
        #[cfg(all(not(feature = "fastembed"), feature = "bundled-models"))]
        {
            (
                bundled::BUNDLED_EMBEDDER_MODEL_ID,
                bundled::BUNDLED_EMBEDDER_DIMS,
            )
        }
        #[cfg(any(feature = "fastembed", not(feature = "bundled-models")))]
        {
            (DEFAULT_MODEL_ID, DEFAULT_EMBEDDING_DIMS)
        }
    }

    /// Return the fingerprint for this Qmd handle's active embedding contract.
    ///
    /// Derived from the attached embedder's [`EmbeddingEngine::model_id`] and
    /// [`EmbeddingEngine::dimensions`] when one is set, falling back to the
    /// active build's default contract otherwise.
    fn current_embedding_fingerprint(&self) -> String {
        let (model_id, dims) = match self.embedder.as_deref() {
            Some(engine) => (engine.model_id(), engine.dimensions()),
            None => Self::default_build_embedding_contract(),
        };
        embedding_fingerprint_for(
            model_id,
            dims,
            self.chunker.max_chars,
            self.chunker.overlap_chars,
        )
    }

    /// Ensure the embedder is loaded, lazily initializing on first call.
    ///
    /// With `fastembed-*` enabled this initializes the built-in ONNX embedder;
    /// with `bundled-models` (and without `fastembed-*`) it initializes the
    /// compile-time bundled `int8` Model2Vec embedder; otherwise callers must
    /// attach one with [`Qmd::set_embedder`] (or [`Qmd::with_embedder`]).
    #[cfg_attr(
        all(not(feature = "fastembed"), not(feature = "bundled-models")),
        allow(clippy::needless_pass_by_ref_mut)
    )]
    fn ensure_embedder(&mut self) -> Result<()> {
        if self.embedder.is_some() {
            return Ok(());
        }
        #[cfg(feature = "fastembed")]
        {
            self.embedder = Some(Box::new(Embedder::new()?));
            Ok(())
        }
        #[cfg(all(not(feature = "fastembed"), feature = "bundled-models"))]
        {
            self.embedder = Some(Box::new(bundled::bundled_embedder()?));
            Ok(())
        }
        #[cfg(all(
            not(feature = "fastembed"),
            not(feature = "bundled-models"),
            feature = "model2vec"
        ))]
        {
            Err(Error::Embedding(
                "no embedder configured; attach a Model2VecEmbedder (e.g. via Qmd::with_model2vec_dir or Qmd::set_embedder), enable a fastembed-* feature, or provide a custom EmbeddingEngine"
                    .into(),
            ))
        }
        #[cfg(all(
            not(feature = "fastembed"),
            not(feature = "bundled-models"),
            not(feature = "model2vec")
        ))]
        {
            Err(Error::Embedding(
                "no embedder configured; enable a fastembed-* feature or provide a custom EmbeddingEngine"
                    .into(),
            ))
        }
    }

    // ── Pluggable engines & model lifecycle ─────────────────────────────

    /// Attach a custom embedding engine, returning the handle for chaining.
    ///
    /// The active embedding-contract fingerprint changes with the engine's
    /// [`EmbeddingEngine::model_id`] and [`EmbeddingEngine::dimensions`];
    /// indexes embedded under a different contract are rejected by embedding
    /// and vector search until a matching engine is (re-)attached.
    #[must_use]
    pub fn with_embedder(mut self, engine: Box<dyn EmbeddingEngine>) -> Self {
        self.embedder = Some(engine);
        self
    }

    /// Replace the embedding engine. See [`Qmd::with_embedder`].
    pub fn set_embedder(&mut self, engine: Box<dyn EmbeddingEngine>) {
        self.embedder = Some(engine);
    }

    /// Configure a lazy, reloadable [`Model2VecEmbedder`] backed by a local
    /// model directory, returning the handle for chaining.
    ///
    /// Model weights stay unloaded until the first embed or vector query and
    /// are released on [`Qmd::unload_models`] / [`Qmd::unload_embedder`], then
    /// reloaded automatically on the next vector query.
    #[cfg(feature = "model2vec")]
    pub fn with_model2vec_dir(self, dir: impl AsRef<Path>) -> Result<Self> {
        let embedder = Model2VecEmbedder::from_dir(dir)?;
        Ok(self.with_embedder(Box::new(embedder)))
    }

    /// Replace the embedding engine with a lazy, reloadable
    /// [`Model2VecEmbedder`] backed by a local model directory.
    #[cfg(feature = "model2vec")]
    pub fn set_model2vec_dir(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        let embedder = Model2VecEmbedder::from_dir(dir)?;
        self.set_embedder(Box::new(embedder));
        Ok(())
    }

    /// Attach a custom reranking engine, returning the handle for chaining.
    #[must_use]
    pub fn with_reranker(mut self, engine: Box<dyn RerankingEngine>) -> Self {
        self.reranker = Some(engine);
        self
    }

    /// Replace the reranking engine. See [`Qmd::with_reranker`].
    pub fn set_reranker(&mut self, engine: Box<dyn RerankingEngine>) {
        self.reranker = Some(engine);
    }

    /// Configure a lazy, reloadable pure-Rust [`BertReranker`] backed by a
    /// local model directory, returning the handle for chaining.
    #[cfg(feature = "pure-rerank")]
    pub fn with_bert_reranker_dir(self, dir: impl AsRef<Path>) -> Result<Self> {
        let reranker = BertReranker::from_dir(dir)?;
        Ok(self.with_reranker(Box::new(reranker)))
    }

    /// Replace the reranking engine with a lazy, reloadable pure-Rust
    /// [`BertReranker`] backed by a local model directory.
    #[cfg(feature = "pure-rerank")]
    pub fn set_bert_reranker_dir(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        let reranker = BertReranker::from_dir(dir)?;
        self.set_reranker(Box::new(reranker));
        Ok(())
    }

    /// Attach the compile-time bundled pure-Rust embedder and BERT
    /// cross-encoder reranker, returning the handle for chaining.
    #[cfg(feature = "bundled-models")]
    pub fn with_bundled_models(self) -> Result<Self> {
        let embedder = bundled::bundled_embedder()?;
        let reranker = bundled::bundled_reranker()?;
        Ok(self
            .with_embedder(Box::new(embedder))
            .with_reranker(Box::new(reranker)))
    }

    /// Whether an embedding engine currently has model weights loaded in memory.
    ///
    /// Returns `false` when no embedder is attached or when a lazy/reloadable
    /// embedder (such as `Model2VecEmbedder`) has not yet loaded or has been
    /// unloaded.
    #[must_use]
    pub fn is_embedder_loaded(&self) -> bool {
        self.embedder
            .as_ref()
            .is_some_and(|engine| engine.is_loaded())
    }

    /// Whether a reranking engine currently has model weights loaded in memory.
    #[must_use]
    pub fn is_reranker_loaded(&self) -> bool {
        self.reranker
            .as_ref()
            .is_some_and(|engine| engine.is_loaded())
    }

    /// Release the embedding engine's model memory.
    ///
    /// Reloadable engines (such as a directory- or static-bytes-backed
    /// `Model2VecEmbedder`) drop their resident weights while keeping their
    /// backing source attached, so the next embedding or vector query reloads
    /// them transparently. With `fastembed` or `bundled-models` the built-in
    /// model lazily re-initializes on the next embedding call. Non-reloadable
    /// custom engines are dropped and must be re-attached with
    /// [`Qmd::set_embedder`].
    pub fn unload_embedder(&mut self) {
        if let Some(engine) = self.embedder.as_mut()
            && !engine.unload()
        {
            self.embedder = None;
        }
    }

    /// Release the reranking engine's model memory.
    ///
    /// Reloadable engines (such as a directory- or static-bytes-backed
    /// `BertReranker`) drop their resident weights and reload transparently on
    /// the next reranking pass; non-reloadable engines are dropped.
    pub fn unload_reranker(&mut self) {
        if let Some(engine) = self.reranker.as_mut()
            && !engine.unload()
        {
            self.reranker = None;
        }
    }

    /// Release both model engines' memory while keeping the database handle and
    /// chunker.
    ///
    /// Intended for long-lived processes that want to release model memory
    /// after an idle window without closing the index. Reloadable engines
    /// (such as a directory-backed `Model2VecEmbedder`) drop their resident
    /// weights and reload lazily on the next embedding or vector query. With
    /// the default `fastembed` build the built-in models lazily re-initialize;
    /// non-reloadable custom engines are dropped and must be re-attached.
    pub fn unload_models(&mut self) {
        self.unload_embedder();
        self.unload_reranker();
    }

    // ── Collection management ───────────────────────────────────────────

    /// Register (or update) a collection. Does NOT index files.
    /// Call [`update`](Self::update) afterwards to scan the filesystem.
    pub fn register_collection(&self, coll: &Collection) -> Result<()> {
        if coll.is_dir_backed() {
            let path = Path::new(&coll.path);
            if !path.is_dir() {
                return Err(Error::Config(format!("not a directory: {}", coll.path)));
            }
        }
        self.db.upsert_collection(coll)
    }

    /// Register a direct/record-based collection that holds documents ingested via [`upsert_record`](Self::upsert_record).
    pub fn register_direct_collection(&self, name: &str) -> Result<()> {
        self.register_collection(&Collection::direct(name))
    }

    /// Ingest or update a document record directly into a collection without reading from disk.
    ///
    /// Inserts the body content into CAS, upserts the document record under
    /// `<collection>/<path>`, and triggers immediate FTS5 index synchronization.
    /// If the collection is not registered yet, it is automatically registered as a direct collection.
    pub fn upsert_record(
        &self,
        collection: &str,
        path: &str,
        title: &str,
        body: &str,
    ) -> Result<()> {
        self.write_batch(|batch| batch.upsert_record(collection, path, title, body))
    }

    /// Deactivate/remove a document record from a collection.
    ///
    /// Marks the document inactive and immediately removes it from the FTS5 index.
    pub fn delete_record(&self, collection: &str, path: &str) -> Result<()> {
        self.db.deactivate(collection, path)
    }

    /// Run several writes atomically in one `BEGIN IMMEDIATE` transaction.
    ///
    /// Commits when `f` returns `Ok`; any error rolls back every write made
    /// through the [`WriteBatch`].
    pub fn write_batch<T>(&self, f: impl FnOnce(&WriteBatch<'_>) -> Result<T>) -> Result<T> {
        self.db.write_tx(|db| f(&WriteBatch { db }))
    }

    /// Get a document record by collection and path.
    pub fn get_record(&self, collection: &str, path: &str) -> Result<Option<Document>> {
        self.db.get_document(collection, path)
    }

    /// Remove a collection and all its documents.
    pub fn remove_collection(&self, name: &str) -> Result<usize> {
        self.db.delete_collection(name)
    }

    /// Rename a collection.
    pub fn rename_collection(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.db.rename_collection(old_name, new_name)
    }

    /// List all registered collections with stats.
    pub fn list_collections(&self) -> Result<Vec<CollectionInfo>> {
        Ok(self.db.status()?.collections)
    }

    // ── Context management ──────────────────────────────────────────────

    /// Set a path-scoped context for a collection.
    pub fn set_context(&self, collection: &str, path_prefix: &str, text: &str) -> Result<bool> {
        self.db.set_context(collection, path_prefix, text)
    }

    /// Remove a path-scoped context.
    pub fn remove_context(&self, collection: &str, path_prefix: &str) -> Result<bool> {
        self.db.remove_context(collection, path_prefix)
    }

    /// Set the global context (applies to all collections).
    pub fn set_global_context(&self, text: Option<&str>) -> Result<()> {
        self.db.set_global_context(text)
    }

    /// Get the global context.
    pub fn global_context(&self) -> Result<Option<String>> {
        self.db.global_context()
    }

    // ── Indexing ────────────────────────────────────────────────────────

    /// Scan registered collections and incrementally index files.
    ///
    /// If `collections` is `None`, all registered collections are scanned.
    /// Pass a slice of names to limit to specific collections.
    pub fn update(&self, collections: Option<&[&str]>) -> Result<UpdateResult> {
        let all_colls = self.db.list_collections()?;
        let colls: Vec<&Collection> = if let Some(names) = collections {
            let set: HashSet<&str> = names.iter().copied().collect();
            all_colls
                .iter()
                .filter(|c| set.contains(c.name.as_str()))
                .collect()
        } else {
            all_colls.iter().collect()
        };

        let mut total = UpdateResult::default();

        for coll in colls {
            if !coll.is_dir_backed() {
                continue;
            }
            let r = self.index_collection(coll)?;
            total.indexed += r.indexed;
            total.updated += r.updated;
            total.unchanged += r.unchanged;
            total.removed += r.removed;
            total.failures.extend(r.failures);
            total.collections += 1;
        }

        Ok(total)
    }

    /// Write queued `(hash, content, path, title)` upserts in one transaction.
    fn flush_upserts(
        &self,
        collection: &str,
        pending: &mut Vec<(String, String, String, String)>,
    ) -> Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        self.db.write_tx(|db| {
            for (hash, content, rel, title) in pending.iter() {
                db.insert_content(hash, content)?;
                db.upsert_document(collection, rel, title, hash)?;
            }
            Ok(())
        })?;
        pending.clear();
        Ok(())
    }

    /// Index a single collection by scanning the filesystem.
    fn index_collection(&self, coll: &Collection) -> Result<IndexResult> {
        let base = Path::new(&coll.path);
        if !base.is_dir() {
            return Err(Error::Config(format!("not a directory: {}", coll.path)));
        }

        let files = walk_collection(base, &coll.pattern, &coll.ignore)?;

        let existing = self.db.active_paths(&coll.name)?;
        let existing_set: HashSet<&str> = existing.iter().map(String::as_str).collect();

        let mut indexed = 0usize;
        let mut updated = 0usize;
        let mut unchanged = 0usize;
        let mut failures = Vec::new();
        let mut pending: Vec<(String, String, String, String)> = Vec::new();

        // Paths still present on disk after this scan. A path whose source is
        // empty/whitespace-only is removed from this set so the trailing
        // deactivation pass can retire its previously active document.
        let mut new_paths: HashSet<String> = files
            .iter()
            .filter_map(|p| {
                p.strip_prefix(base)
                    .ok()
                    .map(|r| r.to_string_lossy().replace('\\', "/"))
            })
            .collect();

        for file_path in &files {
            let rel = file_path
                .strip_prefix(base)
                .unwrap_or(file_path)
                .to_string_lossy()
                .replace('\\', "/");

            let content = match std::fs::read_to_string(file_path) {
                Ok(content) => content,
                Err(error) => {
                    failures.push(IndexFailure {
                        path: file_path.display().to_string(),
                        reason: error.to_string(),
                    });
                    continue;
                }
            };
            if content.trim().is_empty() {
                new_paths.remove(&rel);
                continue;
            }

            let hash = hash_content(&content);
            let title = extract_title(&content, &rel);

            if let Some(existing_doc) = self.db.get_document(&coll.name, &rel)? {
                if existing_doc.hash == hash {
                    unchanged += 1;
                    continue;
                }
                updated += 1;
            } else {
                indexed += 1;
            }

            pending.push((hash, content, rel, title));
            if pending.len() >= INDEX_WRITE_CHUNK {
                self.flush_upserts(&coll.name, &mut pending)?;
            }
        }
        self.flush_upserts(&coll.name, &mut pending)?;

        let stale: Vec<&str> = existing_set
            .iter()
            .copied()
            .filter(|path| !new_paths.contains(*path))
            .collect();
        let removed = stale.len();
        for chunk in stale.chunks(INDEX_WRITE_CHUNK) {
            self.db.write_tx(|db| {
                chunk
                    .iter()
                    .try_for_each(|path| db.deactivate(&coll.name, path))
            })?;
        }

        Ok(IndexResult {
            indexed,
            updated,
            unchanged,
            removed,
            failures,
        })
    }

    // ── Embedding ───────────────────────────────────────────────────────

    /// Generate embeddings for all documents that need them.
    ///
    /// Work streams through bounded groups of [`DEFAULT_EMBED_GROUP_SIZE`]
    /// unique content hashes; each group is generated outside any write
    /// transaction and published only for the documents that completed.
    pub fn embed(&mut self) -> Result<EmbedResult> {
        self.embed_with_batch_in_collection(None, None)
    }

    /// Generate embeddings for unembedded documents, optionally scoped to a collection.
    ///
    /// A default run streams the unembedded corpus through bounded groups
    /// of [`DEFAULT_EMBED_GROUP_SIZE`] unique content hashes. `batch` caps the
    /// total number of documents embedded by this invocation while groups stay
    /// bounded. `collection` restricts embedding work to documents within that
    /// collection. Each group is fetched, generated, and published independently,
    /// so completed work survives an unrelated failure and no whole-corpus or
    /// whole-vector collection is retained in memory.
    pub fn embed_with_batch_in_collection(
        &mut self,
        batch: Option<usize>,
        collection: Option<&str>,
    ) -> Result<EmbedResult> {
        if let Some(col) = collection
            && self.db.get_collection(col)?.is_none()
        {
            return Err(Error::Config(format!("collection '{col}' not found")));
        }

        let fingerprint = self.current_embedding_fingerprint();
        self.db.validate_embedding_fingerprint(&fingerprint)?;

        let mut budget = batch;
        let mut cursor: i64 = 0;
        let mut embedded = 0usize;
        let mut total_chunks = 0usize;
        let mut failures = 0usize;
        let mut failure_messages: Vec<String> = Vec::new();
        let mut engine_ready = false;

        loop {
            let request = budget.map_or(DEFAULT_EMBED_GROUP_SIZE, |left| {
                left.min(DEFAULT_EMBED_GROUP_SIZE)
            });
            if request == 0 {
                break;
            }
            let group = self
                .db
                .unembedded_doc_group_in_collection(request, cursor, collection)?;
            let Some(last) = group.last() else {
                break;
            };
            cursor = last.3;
            if let Some(left) = budget.as_mut() {
                *left -= group.len();
            }
            if !engine_ready {
                self.ensure_embedder()?;
                engine_ready = true;
            }

            // Generate every document's vectors before touching the database.
            let mut pending: Vec<(&str, usize, usize, Vec<f32>)> = Vec::new();
            for (hash, alias, body, _) in &group {
                let chunks = self.chunker.split(body);
                let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
                let embed_result = self
                    .embedder
                    .as_mut()
                    .unwrap_or_else(|| unreachable!())
                    .embed_documents(&texts);
                match embed_result {
                    Ok(embeddings) if embeddings.len() == chunks.len() => {
                        for (seq, (chunk, emb)) in chunks.iter().zip(embeddings).enumerate() {
                            pending.push((hash.as_str(), seq, chunk.pos, emb));
                        }
                        embedded += 1;
                        total_chunks += chunks.len();
                    }
                    Ok(_) => {
                        failures += 1;
                        failure_messages.push(format!(
                            "failed: {alias} (hash {hash}): embedded chunk count mismatch"
                        ));
                    }
                    Err(error) => {
                        failures += 1;
                        failure_messages.push(format!("failed: {alias} (hash {hash}): {error}"));
                    }
                }
            }

            // Publish only this group's complete, successful documents.
            if !pending.is_empty() {
                self.db
                    .replace_embeddings_transactionally(&fingerprint, &pending)?;
            }
        }

        Ok(EmbedResult {
            embedded,
            chunks: total_chunks,
            remaining: self.db.needs_embedding_count_in_collection(collection)?,
            failures,
            failure_messages,
        })
    }

    /// Generate embeddings for unembedded documents.
    ///
    /// A default run streams the whole unembedded corpus through bounded groups
    /// of [`DEFAULT_EMBED_GROUP_SIZE`] unique content hashes. `batch` caps the
    /// total number of documents embedded by this invocation while groups stay
    /// bounded. Each group is fetched, generated, and published independently,
    /// so completed work survives an unrelated failure and no whole-corpus or
    /// whole-vector collection is retained in memory.
    pub fn embed_with_batch(&mut self, batch: Option<usize>) -> Result<EmbedResult> {
        self.embed_with_batch_in_collection(batch, None)
    }

    // ── Search ──────────────────────────────────────────────────────────

    /// Full-text search (BM25 only, no ML).
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        self.search_fts_with_offset(query, limit, 0)
    }

    /// Full-text search with offset pagination.
    pub fn search_fts_with_offset(
        &self,
        query: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_fts_with_offset_in_collection(query, limit, offset, None)
    }

    /// Full-text search with offset pagination restricted to one collection.
    pub fn search_fts_with_offset_in_collection(
        &self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let Some(fts_query) = search::build_fts5_query(query) else {
            return Ok(Vec::new());
        };
        self.db
            .search_fts_with_offset(&fts_query, limit, offset, collection)
    }

    /// Vector similarity search.
    pub fn search_vec(&mut self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        self.search_vec_with_offset_in_collection(query, limit, 0, None)
    }

    /// Vector similarity search with offset pagination and collection scope.
    pub fn search_vec_with_offset_in_collection(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let fingerprint = self.current_embedding_fingerprint();
        self.db.validate_embedding_fingerprint(&fingerprint)?;
        self.ensure_embedder()?;
        let embedder = self.embedder.as_mut().unwrap_or_else(|| unreachable!());
        let emb = embedder.embed_query(query)?;
        self.db.search_vec_with_offset_and_fingerprint(
            &emb,
            limit,
            offset,
            collection,
            &fingerprint,
        )
    }

    /// Hybrid search: FTS + vector + RRF + reranking (alias for `search`).
    pub fn query(&mut self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        self.query_with_offset(query, limit, 0)
    }

    /// Hybrid search with offset pagination.
    pub fn query_with_offset(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<SearchResult>> {
        self.query_with_offset_in_collection(query, limit, offset, None)
    }

    /// Hybrid search with offset pagination in collection.
    pub fn query_with_offset_in_collection(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let config = crate::llm::LlmConfig::from_env();
        self.query_with_config_with_offset_in_collection(
            query,
            limit,
            offset,
            collection,
            Some(&config),
        )
    }

    /// Hybrid search with explicit LLM configuration and offset pagination.
    pub fn query_with_config_with_offset_in_collection(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
        llm_config: Option<&crate::llm::LlmConfig>,
    ) -> Result<Vec<SearchResult>> {
        self.query_with_options_with_offset_in_collection(
            query, limit, offset, collection, llm_config, true,
        )
    }

    /// Hybrid search with explicit LLM configuration, optional reranking, and offset pagination.
    pub fn query_with_options_with_offset_in_collection(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
        llm_config: Option<&crate::llm::LlmConfig>,
        rerank: bool,
    ) -> Result<Vec<SearchResult>> {
        let queries = crate::llm::parse_or_expand_query(query, llm_config);
        self.search_with_queries_options(query, &queries, limit, offset, collection, rerank)
    }

    /// Hybrid search: FTS + vector + RRF fusion + optional reranking.
    ///
    /// This is the recommended search method for best quality.
    pub fn search(&mut self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        self.search_with_offset(query, limit, 0)
    }

    /// Hybrid search with offset pagination.
    pub fn search_with_offset(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<SearchResult>> {
        let queries = Query::expand_simple(query);
        self.search_with_queries_with_offset_in_collection(query, &queries, limit, offset, None)
    }

    /// Hybrid search with offset pagination restricted to one collection.
    pub fn search_with_offset_in_collection(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let queries = Query::expand_simple(query);
        self.search_with_queries_with_offset_in_collection(
            query, &queries, limit, offset, collection,
        )
    }

    /// Search with pre-expanded queries (for external LLM integration).
    pub fn search_with_queries(
        &mut self,
        query: &str,
        queries: &[Query],
        limit: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_queries_with_offset(query, queries, limit, 0)
    }

    /// Search with pre-expanded queries and offset pagination.
    pub fn search_with_queries_with_offset(
        &mut self,
        query: &str,
        queries: &[Query],
        limit: usize,
        offset: usize,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_queries_with_offset_in_collection(query, queries, limit, offset, None)
    }

    /// Search with pre-expanded queries and collection-scoped pagination.
    pub fn search_with_queries_with_offset_in_collection(
        &mut self,
        query: &str,
        queries: &[Query],
        limit: usize,
        offset: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        self.search_with_queries_options(query, queries, limit, offset, collection, true)
    }

    /// Search with pre-expanded queries, collection scope, and optional reranker pass.
    pub fn search_with_queries_options(
        &mut self,
        query: &str,
        queries: &[Query],
        limit: usize,
        offset: usize,
        collection: Option<&str>,
        rerank: bool,
    ) -> Result<Vec<SearchResult>> {
        let fingerprint = self.current_embedding_fingerprint();
        self.db.validate_embedding_fingerprint(&fingerprint)?;
        let requested = limit.saturating_add(offset);
        let fetch_limit = requested.saturating_mul(3);

        let mut all_lists: Vec<Vec<String>> = Vec::new();
        let mut all_weights: Vec<f64> = Vec::new();
        let mut result_map: HashMap<String, SearchResult> = HashMap::new();

        if let Some(fts_q) = search::build_fts5_query(query)
            && let Ok(hits) = self.db.search_fts(&fts_q, fetch_limit, collection)
        {
            collect_results(&mut all_lists, &mut all_weights, &mut result_map, hits, 1.0);
        }

        self.ensure_embedder()?;

        for q in queries {
            match q.kind {
                QueryType::Lex => {
                    if let Some(fts_q) = search::build_fts5_query(&q.text)
                        && let Ok(hits) = self.db.search_fts(&fts_q, fetch_limit, collection)
                    {
                        collect_results(
                            &mut all_lists,
                            &mut all_weights,
                            &mut result_map,
                            hits,
                            0.8,
                        );
                    }
                }
                QueryType::Vec | QueryType::Hyde => {
                    let embedder = self.embedder.as_mut().unwrap_or_else(|| unreachable!());
                    if let Ok(emb) = embedder.embed_query(&q.text)
                        && let Ok(hits) = self.db.search_vec_with_fingerprint(
                            &emb,
                            fetch_limit,
                            collection,
                            &fingerprint,
                        )
                    {
                        collect_results(
                            &mut all_lists,
                            &mut all_weights,
                            &mut result_map,
                            hits,
                            1.0,
                        );
                    }
                }
            }
        }

        let list_refs: Vec<&[String]> = all_lists.iter().map(Vec::as_slice).collect();
        let fused = search::rrf(&list_refs, Some(&all_weights), 60);

        let mut results: Vec<SearchResult> = fused
            .iter()
            .filter_map(|hit| {
                result_map.remove(&hit.key).map(|mut r| {
                    r.score = hit.score;
                    r
                })
            })
            .collect();

        if results.len() > 1 && rerank {
            self.apply_reranking(query, &mut results, requested);
        }

        if offset >= results.len() {
            return Ok(Vec::new());
        }
        results.drain(..offset);
        results.truncate(limit);
        Ok(results)
    }

    /// Apply cross-encoder reranking to top results.
    fn apply_reranking(&mut self, query: &str, results: &mut Vec<SearchResult>, limit: usize) {
        if self.reranker.is_none() {
            // Without a built-in reranker backend no default engine can be
            // constructed; keep the fused RRF order, matching the failure
            // fallback.
            #[cfg(feature = "fastembed")]
            match Reranker::new() {
                Ok(r) => self.reranker = Some(Box::new(r)),
                Err(_) => return,
            }
            #[cfg(all(not(feature = "fastembed"), feature = "bundled-models"))]
            match bundled::bundled_reranker() {
                Ok(r) => self.reranker = Some(Box::new(r)),
                Err(_) => return,
            }
            #[cfg(all(not(feature = "fastembed"), not(feature = "bundled-models")))]
            return;
        }

        let top_n = results.len().min(limit * 2);
        let mut snippets: Vec<String> = Vec::new();
        let mut snippet_sources: Vec<usize> = Vec::new();
        for (index, r) in results[..top_n].iter().enumerate() {
            if let Ok(Some(body)) = self.db.get_body(&r.doc.hash) {
                snippets.push(search::extract_snippet(&body, query, 4000));
                snippet_sources.push(index);
            }
        }

        if snippets.is_empty() {
            return;
        }

        let doc_refs: Vec<&str> = snippets.iter().map(String::as_str).collect();
        let reranker = self.reranker.as_mut().unwrap_or_else(|| unreachable!());
        let Ok(scored) = reranker.rerank(query, &doc_refs, top_n) else {
            return;
        };

        let ordered = reranked_results(results, &snippet_sources, &scored);
        *results = ordered;
    }

    // ── Document retrieval ──────────────────────────────────────────────

    /// Get a document by `collection/path` or by docid (`#abc123`).
    pub fn get(&self, path_or_docid: &str) -> Result<Document> {
        let clean = path_or_docid.trim_start_matches('#');
        if clean.len() == 6 && clean.chars().all(|c| c.is_ascii_hexdigit()) {
            if let Some((coll, path)) = self.db.find_by_docid(clean)? {
                return self
                    .db
                    .get_document(&coll, &path)?
                    .ok_or_else(|| Error::NotFound(path_or_docid.to_string()));
            }
        } else if let Some((coll, path)) = path_or_docid.split_once('/') {
            return self
                .db
                .get_document(coll, path)?
                .ok_or_else(|| Error::NotFound(path_or_docid.to_string()));
        }
        Err(Error::NotFound(path_or_docid.to_string()))
    }

    /// List active documents, optionally filtered by collection and subpath prefix.
    pub fn ls(
        &self,
        collection: Option<&str>,
        path_prefix: Option<&str>,
    ) -> Result<Vec<DocumentSummary>> {
        self.db.list_active_documents(collection, path_prefix)
    }

    /// Batch retrieve documents by glob pattern or comma-separated list.
    pub fn multi_get(&self, pattern: &str, max_bytes: usize) -> Result<Vec<MultiGetItem>> {
        let is_comma = pattern.contains(',')
            && !pattern.contains('*')
            && !pattern.contains('?')
            && !pattern.contains('[');
        let mut results = Vec::new();

        if is_comma {
            let names: Vec<&str> = pattern
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            for name in names {
                let (clean_path, _, _) = parse_path_range(name);
                let Ok(doc) = self.get(clean_path) else {
                    continue;
                };
                let body_len = doc.body_len;
                let docid = doc.docid().to_string();
                if body_len > max_bytes {
                    results.push(MultiGetItem {
                        docid,
                        collection: doc.collection,
                        path: doc.path,
                        title: doc.title,
                        body: None,
                        body_len,
                        skipped: true,
                        skip_reason: Some(format!("exceeds max-bytes ({body_len} > {max_bytes})")),
                    });
                } else {
                    results.push(MultiGetItem {
                        docid,
                        collection: doc.collection,
                        path: doc.path,
                        title: doc.title,
                        body: doc.body,
                        body_len,
                        skipped: false,
                        skip_reason: None,
                    });
                }
            }
        } else {
            let glob = globset::GlobBuilder::new(pattern)
                .literal_separator(true)
                .build()
                .map_err(|e| Error::Config(e.to_string()))?
                .compile_matcher();

            let all_docs = self.db.get_all_active_documents()?;
            for doc in all_docs {
                let full_virtual = format!("{}/{}", doc.collection, doc.path);
                if glob.is_match(&full_virtual) || glob.is_match(&doc.path) {
                    let body_len = doc.body_len;
                    let docid = doc.docid().to_string();
                    if body_len > max_bytes {
                        results.push(MultiGetItem {
                            docid,
                            collection: doc.collection,
                            path: doc.path,
                            title: doc.title,
                            body: None,
                            body_len,
                            skipped: true,
                            skip_reason: Some(format!(
                                "exceeds max-bytes ({body_len} > {max_bytes})"
                            )),
                        });
                    } else {
                        results.push(MultiGetItem {
                            docid,
                            collection: doc.collection,
                            path: doc.path,
                            title: doc.title,
                            body: doc.body,
                            body_len,
                            skipped: false,
                            skip_reason: None,
                        });
                    }
                }
            }
        }
        Ok(results)
    }

    // ── Index health ────────────────────────────────────────────────────

    /// Get full index status.
    pub fn status(&self) -> Result<IndexStatus> {
        self.db
            .status_with_expected_fingerprint(&self.current_embedding_fingerprint())
    }

    /// Diagnose an existing index through a strictly read-only connection.
    ///
    /// Validates against the active build's default embedding contract.
    pub fn doctor(db_path: impl AsRef<Path>) -> Result<DoctorReport> {
        let (model_id, dims) = Self::default_build_embedding_contract();
        let chunker = Chunker::default();
        let fingerprint =
            embedding_fingerprint_for(model_id, dims, chunker.max_chars, chunker.overlap_chars);
        Self::doctor_with_fingerprint(db_path, &fingerprint, dims)
    }

    /// Diagnose an existing index against a caller-supplied contract.
    ///
    /// For indexes embedded by a custom engine, pass the contract
    /// fingerprint (e.g. [`crate::embed::embedding_fingerprint_for`] with the
    /// engine's model id, dimensions, and chunker limits) and the engine's
    /// vector width, so compatibility checks do not report false mismatches.
    pub fn doctor_with_fingerprint(
        db_path: impl AsRef<Path>,
        expected_fingerprint: &str,
        expected_dims: usize,
    ) -> Result<DoctorReport> {
        let db = Db::open_read_only(db_path.as_ref())?;
        db.doctor(expected_fingerprint, expected_dims)
    }

    /// Count active documents.
    pub fn doc_count(&self) -> Result<usize> {
        self.db.doc_count()
    }

    /// Count documents needing embedding.
    pub fn needs_embedding(&self) -> Result<usize> {
        self.db.needs_embedding_count()
    }

    /// Count documents needing embedding in a collection.
    pub fn needs_embedding_in_collection(&self, collection: Option<&str>) -> Result<usize> {
        self.db.needs_embedding_count_in_collection(collection)
    }

    // ── Maintenance ─────────────────────────────────────────────────────

    /// Delete inactive documents and orphaned data.
    pub fn cleanup(&self) -> Result<usize> {
        self.db.cleanup()
    }

    /// Clear all embeddings (forces re-embedding).
    pub fn clear_embeddings(&mut self) -> Result<usize> {
        self.db.clear_embeddings()
    }

    /// Vacuum the database.
    pub fn vacuum(&self) -> Result<()> {
        self.db.vacuum()
    }
}

/// Order fusion results after cross-encoder reranking.
///
/// `snippet_sources[i]` records the position in `results` of the document whose
/// snippet was the `i`-th string handed to the reranker, so reranker indices can
/// be mapped back through stable document identity instead of snippet position.
fn reranked_results(
    results: &[SearchResult],
    snippet_sources: &[usize],
    scored: &[Scored],
) -> Vec<SearchResult> {
    let mut candidates: Vec<(usize, f32, usize)> = Vec::with_capacity(scored.len());
    let mut used: HashSet<usize> = HashSet::with_capacity(scored.len());
    for s in scored {
        // Map the reranker's snippet position back to the original document.
        let Some(&result_index) = snippet_sources.get(s.index) else {
            continue;
        };
        if result_index >= results.len() {
            continue;
        }
        if !used.insert(result_index) {
            continue;
        }
        candidates.push((result_index, s.score, s.index));
    }

    // Order only within the cross-encoder scale: score descending, then the
    // candidate's original fusion position. Untouched RRF scores are never
    // compared against cross-encoder scores.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut ordered: Vec<SearchResult> = Vec::with_capacity(results.len());
    for (result_index, score, _) in &candidates {
        let mut r = results[*result_index].clone();
        r.score = f64::from(*score);
        ordered.push(r);
    }
    // The unreranked tail keeps its prior fusion order.
    for (i, r) in results.iter().enumerate() {
        if !used.contains(&i) {
            ordered.push(r.clone());
        }
    }
    ordered
}

/// Walk a collection directory using the `ignore` crate (gitignore-aware).
fn walk_collection(
    base: &Path,
    pattern: &str,
    ignore_patterns: &[String],
) -> Result<Vec<std::path::PathBuf>> {
    let mut builder = ignore::overrides::OverrideBuilder::new(base);
    builder
        .add(pattern)
        .map_err(|e| Error::Config(e.to_string()))?;

    for dir in EXCLUDE_DIRS {
        let neg = format!("!{dir}/");
        builder
            .add(&neg)
            .map_err(|e| Error::Config(e.to_string()))?;
    }

    let overrides = builder.build().map_err(|e| Error::Config(e.to_string()))?;
    let mut ignore_builder = GitignoreBuilder::new(base);
    for ignore_pattern in ignore_patterns {
        ignore_builder
            .add_line(None, ignore_pattern)
            .map_err(|e| Error::Config(e.to_string()))?;
    }
    let custom_ignores = ignore_builder
        .build()
        .map_err(|e| Error::Config(e.to_string()))?;

    let mut files = Vec::new();
    let walker = WalkBuilder::new(base).hidden(true).git_ignore(true).build();

    for dir_entry in walker {
        let entry = dir_entry.map_err(|e| Error::Config(e.to_string()))?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }

        let path = entry.path();
        let relative = path
            .strip_prefix(base)
            .map_err(|e| Error::Config(e.to_string()))?;
        if relative.components().any(|component| {
            EXCLUDE_DIRS.contains(&component.as_os_str().to_string_lossy().as_ref())
        }) {
            continue;
        }
        if custom_ignores
            .matched_path_or_any_parents(path, false)
            .is_ignore()
        {
            continue;
        }
        if overrides.matched(relative, false).is_whitelist() {
            files.push(entry.into_path());
        }
    }

    Ok(files)
}

/// Collect search results into shared lists for RRF fusion.
fn collect_results(
    lists: &mut Vec<Vec<String>>,
    weights: &mut Vec<f64>,
    map: &mut HashMap<String, SearchResult>,
    results: Vec<SearchResult>,
    weight: f64,
) {
    let keys: Vec<String> = results.iter().map(|r| r.doc.display_path()).collect();
    for r in results {
        map.entry(r.doc.display_path()).or_insert(r);
    }
    if !keys.is_empty() {
        lists.push(keys);
        weights.push(weight);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{DEFAULT_EMBED_GROUP_SIZE, Qmd, reranked_results};
    use crate::chunk::{Chunker, DEFAULT_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS};
    use crate::db::Collection;
    use crate::db::hash_content;
    use crate::db::{
        DoctorCheck, DoctorCheckStatus, DoctorReport, Document, EmbeddingCompatibility,
        OpenOptions, SearchResult, SearchSource,
    };
    use crate::embed::{EmbeddingEngine, embedding_fingerprint_for};
    use crate::error::{Error, Result};
    use crate::rerank::{RerankingEngine, Scored};
    use crate::search::Query;
    use std::sync::{Arc, Mutex};

    #[test]
    fn direct_fts_punctuation_only_query_returns_no_hits() {
        let qmd = Qmd::open_memory().expect("open in-memory qmd");
        seed_embed_doc(&qmd, "punctuation.md", "ordinary searchable content");

        let results = qmd
            .search_fts("!!! --- ...", 10)
            .expect("punctuation-only FTS query should be safe");

        assert!(results.is_empty());
    }

    #[test]
    fn direct_collection_and_record_crud_lifecycle() {
        let qmd = Qmd::open_memory().expect("open in-memory qmd");

        // 1. Direct collection registration
        let coll = Collection::direct("episodic");
        assert!(!coll.is_dir_backed());
        qmd.register_collection(&coll)
            .expect("register direct collection");

        // 2. Direct record upsert
        qmd.upsert_record(
            "episodic",
            "obs_001",
            "Compiler Fix",
            "Fixed rusqlite links conflict with bundled features in workspace",
        )
        .expect("upsert record");

        // 3. FTS5 retrieval works immediately
        let results = qmd.search_fts("bundled conflict", 10).expect("fts search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].doc.collection, "episodic");
        assert_eq!(results[0].doc.path, "obs_001");
        assert_eq!(results[0].doc.title, "Compiler Fix");

        // 4. Record fetch
        let doc = qmd
            .get_record("episodic", "obs_001")
            .expect("get record")
            .expect("record exists");
        assert_eq!(
            doc.body.as_deref(),
            Some("Fixed rusqlite links conflict with bundled features in workspace")
        );

        // 5. Update does not attempt to walk directory for direct collections
        let update_res = qmd.update(None).expect("update should succeed");
        assert_eq!(update_res.indexed, 0);

        // 6. Delete record
        qmd.delete_record("episodic", "obs_001")
            .expect("delete record");
        let results_after = qmd
            .search_fts("bundled conflict", 10)
            .expect("fts search after delete");
        assert!(results_after.is_empty());
    }

    /// Deterministic test double for the embedding engine: records every
    /// document batch it is asked to embed and can fail any batch whose text
    /// contains a marker. No ONNX model or network access is involved.
    #[derive(Default)]
    struct FakeEngine {
        /// One entry per `embed_documents` call, holding the requested texts.
        calls: Arc<Mutex<Vec<Vec<String>>>>,
        /// When set, any batch containing this marker fails.
        fail_marker: Option<String>,
        /// Vector width returned for successful embeddings.
        dims: usize,
    }

    impl FakeEngine {
        fn new(fail_marker: Option<&str>) -> Self {
            Self {
                fail_marker: fail_marker.map(str::to_string),
                dims: 8,
                ..Self::default()
            }
        }
    }

    impl EmbeddingEngine for FakeEngine {
        fn embed_query(&mut self, _query: &str) -> Result<Vec<f32>> {
            Ok(vec![0.0; self.dims])
        }

        fn embed_documents(&mut self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
            let mut calls = self
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            calls.push(docs.iter().map(|d| (*d).to_string()).collect());
            drop(calls);
            if let Some(marker) = &self.fail_marker
                && docs.iter().any(|d| d.contains(marker))
            {
                return Err(Error::Embedding(format!(
                    "synthetic failure for marker {marker}"
                )));
            }
            Ok(vec![vec![0.0; self.dims]; docs.len()])
        }
    }

    /// Insert a document body into the CAS and register it under `docs/<path>`.
    fn seed_embed_doc(qmd: &Qmd, path: &str, body: &str) {
        seed_embed_doc_with_collection(qmd, "docs", path, body);
    }

    /// Insert a document body into the CAS and register it under `<collection>/<path>`.
    fn seed_embed_doc_with_collection(qmd: &Qmd, collection: &str, path: &str, body: &str) {
        let hash = hash_content(body);
        qmd.db().insert_content(&hash, body).unwrap();
        qmd.db()
            .upsert_document(collection, path, path, &hash)
            .unwrap();
    }

    /// Build a fusion result for a `docs/<path>` document with `score`.
    fn search_result(path: &str, score: f64) -> SearchResult {
        SearchResult {
            doc: Document {
                collection: "docs".into(),
                path: path.into(),
                title: path.into(),
                hash: format!("hash-{path}"),
                modified_at: String::new(),
                body_len: 0,
                body: None,
            },
            score,
            source: SearchSource::Fts,
        }
    }

    fn paths(results: &[SearchResult]) -> Vec<&str> {
        results.iter().map(|r| r.doc.path.as_str()).collect()
    }

    #[test]
    fn rerank_index_maps_through_original_identity_not_snippet_position() {
        // Fusion order is [a, b, c]; b has no readable body, so only a and c
        // were handed to the reranker (snippet positions 0 and 1).
        let results = vec![
            search_result("a.md", 1.0),
            search_result("b.md", 1.0),
            search_result("c.md", 1.0),
        ];
        let snippet_sources = [0usize, 2usize];
        // The reranker ranks its second snippet best, which is c.md.
        let scored = [Scored {
            index: 1,
            score: 0.9,
        }];

        let ordered = reranked_results(&results, &snippet_sources, &scored);

        // Exactly one document carries the cross-encoder score; it must be c.md.
        let winner = f64::from(0.9_f32);
        let reranked = ordered
            .iter()
            .find(|r| r.score.total_cmp(&winner).is_eq())
            .expect("reranked candidate should be present");
        assert_eq!(reranked.doc.path, "c.md");
        assert_ne!(reranked.doc.path, "b.md");
    }

    #[test]
    fn rerank_keeps_reranked_prefix_and_untouched_fusion_tail() {
        // RRF scores on the untouched tail intentionally dwarf the cross-encoder
        // scores, so any global score sort would reorder the tail ahead.
        let results = vec![
            search_result("a.md", 3.0),
            search_result("b.md", 2.0),
            search_result("c.md", 1.0),
            search_result("d.md", 0.5),
        ];
        let snippet_sources = [0usize, 1, 2, 3];
        // Reranker returns c then a; b and d fall outside the reranker limit.
        let scored = [
            Scored {
                index: 2,
                score: 0.9,
            },
            Scored {
                index: 0,
                score: 0.4,
            },
        ];

        let ordered = reranked_results(&results, &snippet_sources, &scored);

        assert_eq!(paths(&ordered), ["c.md", "a.md", "b.md", "d.md"]);
        // The tail keeps its fusion score and does not jump the prefix.
        assert_eq!(ordered[2].doc.path, "b.md");
        let b_fusion = results[1].score;
        assert!(ordered[2].score.total_cmp(&b_fusion).is_eq());
        assert!(ordered[2].score > ordered[1].score);
    }

    #[test]
    fn rerank_ties_keep_prior_fusion_order() {
        // Fusion order deliberately differs from lexical path order.
        let results = vec![
            search_result("b.md", 1.0),
            search_result("a.md", 1.0),
            search_result("c.md", 1.0),
        ];
        let snippet_sources = [0usize, 1, 2];
        // Equal cross-encoder scores, deliberately returned out of order.
        let scored = [
            Scored {
                index: 2,
                score: 0.5,
            },
            Scored {
                index: 0,
                score: 0.5,
            },
            Scored {
                index: 1,
                score: 0.5,
            },
        ];

        let ordered = reranked_results(&results, &snippet_sources, &scored);

        assert_eq!(paths(&ordered), ["b.md", "a.md", "c.md"]);
    }

    #[test]
    fn rerank_without_scores_keeps_prior_fusion_order() {
        let results = vec![
            search_result("a.md", 1.0),
            search_result("b.md", 3.0),
            search_result("c.md", 2.0),
        ];
        let snippet_sources = [0usize, 1, 2];

        let ordered = reranked_results(&results, &snippet_sources, &[]);

        assert_eq!(paths(&ordered), ["a.md", "b.md", "c.md"]);
    }

    #[test]
    fn default_collection_walk_excludes_hidden_and_gitignored_markdown() {
        use std::fs;
        use std::process::Command;

        let root = std::env::temp_dir().join(format!(
            "qmd-default-exclusions-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("visible/nested")).unwrap();
        fs::create_dir_all(root.join(".hidden-dir")).unwrap();
        fs::create_dir_all(root.join("ignored-dir")).unwrap();
        fs::create_dir_all(root.join("custom-dir/nested")).unwrap();
        fs::write(root.join("visible.md"), "visible searchable markdown").unwrap();
        fs::write(
            root.join("visible/nested/nested.md"),
            "nested searchable markdown",
        )
        .unwrap();
        fs::write(root.join(".hidden.md"), "hidden searchable markdown").unwrap();
        fs::write(
            root.join(".hidden-dir/hidden.md"),
            "hidden dir searchable markdown",
        )
        .unwrap();
        fs::write(root.join("ignored.md"), "ignored searchable markdown").unwrap();
        fs::write(
            root.join("ignored-dir/ignored.md"),
            "ignored dir searchable markdown",
        )
        .unwrap();
        fs::write(
            root.join("custom-dir/nested/custom.md"),
            "custom ignored searchable markdown",
        )
        .unwrap();
        fs::write(root.join("notes.txt"), "text searchable but not markdown").unwrap();
        fs::write(root.join(".gitignore"), "ignored.md\nignored-dir/\n").unwrap();
        assert!(
            Command::new("git")
                .args(["init", "--quiet"])
                .current_dir(&root)
                .status()
                .unwrap()
                .success()
        );

        let qmd = Qmd::open_memory().unwrap();
        qmd.register_collection(&Collection::new("docs", root.to_string_lossy()))
            .unwrap();
        qmd.update(None).unwrap();

        let hits = qmd.search_fts("searchable", 20).unwrap();
        let paths: Vec<_> = hits.iter().map(|hit| hit.doc.path.as_str()).collect();
        assert!(paths.iter().any(|path| path.ends_with("visible.md")));
        assert!(paths.iter().any(|path| path.ends_with("nested.md")));
        assert!(paths.iter().any(|path| path.ends_with("custom.md")));
        assert!(!paths.iter().any(|path| path.ends_with(".hidden.md")));
        assert!(!paths.iter().any(|path| path.ends_with("hidden.md")));
        assert!(!paths.iter().any(|path| path.ends_with("ignored.md")));
        assert!(!paths.iter().any(|path| path.ends_with("notes.txt")));

        qmd.register_collection(
            &Collection::new("docs", root.to_string_lossy())
                .with_ignore(vec!["custom-dir/".to_string()]),
        )
        .unwrap();
        qmd.update(None).unwrap();
        let filtered_hits = qmd.search_fts("searchable", 20).unwrap();
        let filtered_paths: Vec<_> = filtered_hits
            .iter()
            .map(|hit| hit.doc.path.as_str())
            .collect();
        assert!(
            !filtered_paths
                .iter()
                .any(|path| path.ends_with("custom.md"))
        );

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn custom_chunker_changes_active_embedding_fingerprint() {
        let mut qmd = Qmd::open_memory().expect("in-memory qmd should open");
        qmd.set_chunker(Chunker::new(100, 10));
        let (model_id, dims) = Qmd::default_build_embedding_contract();
        assert_eq!(
            qmd.current_embedding_fingerprint(),
            embedding_fingerprint_for(model_id, dims, 100, 10)
        );
    }

    #[test]
    fn update_keeps_successes_and_reports_file_failures() {
        use crate::db::Collection;
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "qmd-partial-update-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("good.md"), "# good\nsearchable text").unwrap();
        fs::write(root.join("bad.md"), [0xff, 0xfe]).unwrap();

        let qmd = Qmd::open_memory().unwrap();
        qmd.register_collection(&Collection::new("docs", root.to_string_lossy()))
            .unwrap();
        let result = qmd.update(None).unwrap();

        assert_eq!(result.indexed, 1);
        assert_eq!(result.failures.len(), 1);
        assert!(result.failures[0].path.ends_with("bad.md"));
        assert_ne!(result.failures[0].reason, "");
        assert_eq!(qmd.doc_count().unwrap(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn doctor_does_not_modify_the_index_file() {
        use std::fs;

        let path = std::env::temp_dir().join(format!(
            "qmd-doctor-read-only-{}.sqlite",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);
        {
            let _qmd = Qmd::open(&path).unwrap();
        }
        let before = fs::read(&path).unwrap();
        let report = Qmd::doctor(&path).unwrap();
        let after = fs::read(&path).unwrap();
        assert!(!report.has_errors());
        assert_eq!(before, after);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn emptied_source_deactivates_and_later_nonempty_update_reactivates() {
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "qmd-empty-source-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let file = root.join("note.md");
        fs::write(&file, "# note\nsearchable orange content").unwrap();

        let qmd = Qmd::open_memory().unwrap();
        qmd.register_collection(&Collection::new("docs", root.to_string_lossy()))
            .unwrap();
        let first = qmd.update(None).unwrap();
        assert_eq!(first.indexed, 1);
        assert_eq!(qmd.doc_count().unwrap(), 1);
        assert_eq!(qmd.search_fts("orange", 10).unwrap().len(), 1);

        // Emptied source: the previously active document must be deactivated
        // rather than left behind as a stale, still-searchable path.
        fs::write(&file, "").unwrap();
        let emptied = qmd.update(None).unwrap();
        assert_eq!(emptied.removed, 1);
        assert_eq!(qmd.doc_count().unwrap(), 0);
        assert!(qmd.search_fts("orange", 10).unwrap().is_empty());

        // Whitespace-only content is equivalent to empty for deactivation.
        fs::write(&file, "   \n\t\n").unwrap();
        let whitespace = qmd.update(None).unwrap();
        assert_eq!(whitespace.removed, 0);
        assert_eq!(qmd.doc_count().unwrap(), 0);

        // A later nonempty write reactivates the same path normally.
        fs::write(&file, "# note\nsearchable orange content again").unwrap();
        let restored = qmd.update(None).unwrap();
        assert_eq!(restored.indexed, 1);
        assert_eq!(qmd.doc_count().unwrap(), 1);
        assert_eq!(qmd.search_fts("orange", 10).unwrap().len(), 1);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn embed_schedules_one_job_per_content_hash_across_paths() {
        let mut qmd = Qmd::open_memory().unwrap();
        let shared = "# shared\nunique-token-alpha content body";
        seed_embed_doc(&qmd, "a.md", shared);
        seed_embed_doc(&qmd, "b.md", shared);
        seed_embed_doc(&qmd, "c.md", "# other\nunique-token-beta content body");

        let engine = FakeEngine::new(None);
        let calls = Arc::clone(&engine.calls);
        qmd.embedder = Some(Box::new(engine));

        let result = qmd.embed().unwrap();

        assert_eq!(result.failures, 0);
        assert_eq!(result.embedded, 2, "one job per unique content hash");
        assert_eq!(result.remaining, 0);
        let alpha_calls = calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| call.iter().any(|text| text.contains("unique-token-alpha")))
            .count();
        assert_eq!(alpha_calls, 1, "identical content must be embedded once");
    }

    #[test]
    fn embed_failure_alias_is_deterministic_and_preserves_hash_and_error() {
        let mut qmd = Qmd::open_memory().unwrap();
        let shared = "# shared\nconflict-token failure body";
        seed_embed_doc(&qmd, "b.md", shared);
        seed_embed_doc(&qmd, "a.md", shared);
        let hash = hash_content(shared);

        qmd.embedder = Some(Box::new(FakeEngine::new(Some("conflict-token"))));

        let result = qmd.embed().unwrap();

        assert_eq!(result.failures, 1);
        assert_eq!(result.embedded, 0);
        assert_eq!(result.remaining, 1);
        assert_eq!(qmd.db().vector_count().unwrap(), 0);
        let messages = result.failure_messages.join("\n");
        assert!(
            messages.contains("a.md"),
            "expected deterministic MIN(path) alias in: {messages}"
        );
        assert!(
            !messages.contains("b.md"),
            "non-deterministic alias leaked into: {messages}"
        );
        assert!(messages.contains(&hash), "hash missing from: {messages}");
        assert!(
            messages.contains("synthetic failure"),
            "underlying error missing from: {messages}"
        );
    }

    #[test]
    fn embed_preserves_completed_work_when_a_later_job_fails() {
        let mut qmd = Qmd::open_memory().unwrap();
        let total = DEFAULT_EMBED_GROUP_SIZE + 1;
        for i in 0..total - 1 {
            seed_embed_doc(
                &qmd,
                &format!("doc-{i:04}.md"),
                &format!("# doc {i}\ncontent number {i}"),
            );
        }
        seed_embed_doc(&qmd, "last.md", "# last\ntrigger-failure marker body");

        let engine = FakeEngine::new(Some("trigger-failure"));
        let calls = Arc::clone(&engine.calls);
        qmd.embedder = Some(Box::new(engine));

        let result = qmd.embed().unwrap();

        assert_eq!(result.failures, 1);
        assert_eq!(
            result.embedded,
            total - 1,
            "completed independent work must survive a later failure"
        );
        assert_eq!(result.remaining, 1);
        assert_eq!(qmd.db().vector_count().unwrap(), total - 1);
        let messages = result.failure_messages.join("\n");
        assert!(
            messages.contains("last.md"),
            "affected path missing from: {messages}"
        );
        assert!(
            messages.contains("synthetic failure"),
            "underlying error missing from: {messages}"
        );
        assert_eq!(calls.lock().unwrap().len(), total);
    }

    #[test]
    fn embed_batch_caps_the_total_documents_embedded() {
        let mut qmd = Qmd::open_memory().unwrap();
        for i in 0..5 {
            seed_embed_doc(&qmd, &format!("cap-{i}.md"), &format!("cap body {i}"));
        }
        qmd.embedder = Some(Box::new(FakeEngine::new(None)));

        let result = qmd.embed_with_batch(Some(2)).unwrap();

        assert_eq!(
            result.embedded, 2,
            "--batch caps total work, not the per-group bound"
        );
        assert_eq!(result.failures, 0);
        assert_eq!(result.remaining, 3);
        assert_eq!(qmd.db().vector_count().unwrap(), 2);
    }

    #[test]
    fn embed_with_collection_filter_restricts_work() {
        let temp = std::env::temp_dir().join(format!("qmd-test-embed-coll-{}", std::process::id()));
        let dir_a = temp.join("a");
        let dir_b = temp.join("b");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let mut qmd = Qmd::open_memory().unwrap();
        qmd.register_collection(&Collection::new("coll_a", dir_a.to_string_lossy()))
            .unwrap();
        qmd.register_collection(&Collection::new("coll_b", dir_b.to_string_lossy()))
            .unwrap();

        seed_embed_doc_with_collection(&qmd, "coll_a", "a1.md", "content a 1");
        seed_embed_doc_with_collection(&qmd, "coll_a", "a2.md", "content a 2");
        seed_embed_doc_with_collection(&qmd, "coll_b", "b1.md", "content b 1");

        qmd.embedder = Some(Box::new(FakeEngine::new(None)));

        // Nonexistent collection returns error
        assert!(
            qmd.embed_with_batch_in_collection(None, Some("missing"))
                .is_err()
        );

        // Embedding coll_a embeds only coll_a's 2 documents
        let result_a = qmd
            .embed_with_batch_in_collection(None, Some("coll_a"))
            .unwrap();
        assert_eq!(result_a.embedded, 2);
        assert_eq!(result_a.remaining, 0);
        assert_eq!(qmd.db().vector_count().unwrap(), 2);
        assert_eq!(qmd.needs_embedding().unwrap(), 1);
        assert_eq!(
            qmd.needs_embedding_in_collection(Some("coll_b")).unwrap(),
            1
        );

        // Embedding coll_b completes the rest
        let result_b = qmd
            .embed_with_batch_in_collection(None, Some("coll_b"))
            .unwrap();
        assert_eq!(result_b.embedded, 1);
        assert_eq!(result_b.remaining, 0);
        assert_eq!(qmd.needs_embedding().unwrap(), 0);

        let _ = std::fs::remove_dir_all(temp);
    }

    #[test]
    fn default_embed_group_is_declared_and_paged() {
        let qmd = Qmd::open_memory().unwrap();
        let total = DEFAULT_EMBED_GROUP_SIZE * 2 + 3;
        for i in 0..total {
            seed_embed_doc(&qmd, &format!("page-{i:04}.md"), &format!("page body {i}"));
        }

        let first = qmd
            .db()
            .unembedded_doc_group(DEFAULT_EMBED_GROUP_SIZE, 0)
            .unwrap();
        assert_eq!(first.len(), DEFAULT_EMBED_GROUP_SIZE);
        let second = qmd
            .db()
            .unembedded_doc_group(DEFAULT_EMBED_GROUP_SIZE, first.last().unwrap().3)
            .unwrap();
        assert_eq!(second.len(), DEFAULT_EMBED_GROUP_SIZE);
        let third = qmd
            .db()
            .unembedded_doc_group(DEFAULT_EMBED_GROUP_SIZE, second.last().unwrap().3)
            .unwrap();
        assert_eq!(third.len(), 3);

        let mut hashes: Vec<&str> = first
            .iter()
            .chain(&second)
            .chain(&third)
            .map(|row| row.0.as_str())
            .collect();
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), total, "pages must not re-select or skip work");
    }

    #[test]
    fn parse_path_range_parses_various_forms() {
        assert_eq!(
            super::parse_path_range("wiki/page.md"),
            ("wiki/page.md", None, None)
        );
        assert_eq!(
            super::parse_path_range("wiki/page.md:10"),
            ("wiki/page.md", Some(10), None)
        );
        assert_eq!(
            super::parse_path_range("wiki/page.md:10:20"),
            ("wiki/page.md", Some(10), Some(20))
        );
        assert_eq!(
            super::parse_path_range("#abc123:5:15"),
            ("#abc123", Some(5), Some(15))
        );
    }

    #[test]
    fn slice_body_handles_ranges_and_line_numbers() {
        let text = "line 1\nline 2\nline 3\nline 4\nline 5";
        let (sliced, from, returned, total) = super::slice_body(text, Some(2), Some(2), false);
        assert_eq!(sliced, "line 2\nline 3");
        assert_eq!(from, 2);
        assert_eq!(returned, 2);
        assert_eq!(total, 5);

        let (sliced_nums, _, _, _) = super::slice_body(text, Some(2), Some(2), true);
        assert!(sliced_nums.contains("2 | line 2"));
        assert!(sliced_nums.contains("3 | line 3"));
    }

    #[test]
    fn multi_get_and_ls_work() {
        let qmd = Qmd::open_memory().unwrap();
        seed_embed_doc(&qmd, "a.md", "# Doc A\nBody of doc a");
        seed_embed_doc(&qmd, "sub/b.md", "# Doc B\nBody of doc b");

        let ls_all = qmd.ls(Some("docs"), None).unwrap();
        assert_eq!(ls_all.len(), 2);

        let ls_sub = qmd.ls(Some("docs"), Some("sub")).unwrap();
        assert_eq!(ls_sub.len(), 1);
        assert_eq!(ls_sub[0].path, "sub/b.md");

        let multi = qmd.multi_get("docs/*.md", 100_000).unwrap();
        assert_eq!(multi.len(), 1);
        assert_eq!(multi[0].path, "a.md");

        let multi_csv = qmd.multi_get("docs/a.md, docs/sub/b.md", 100_000).unwrap();
        assert_eq!(multi_csv.len(), 2);
    }

    /// Deterministic reranking double: snippets containing `marker` rank first.
    struct MarkerReranker {
        marker: &'static str,
    }

    impl RerankingEngine for MarkerReranker {
        fn rerank(
            &mut self,
            _query: &str,
            documents: &[&str],
            limit: usize,
        ) -> Result<Vec<Scored>> {
            let mut scored: Vec<Scored> = documents
                .iter()
                .enumerate()
                .map(|(i, d)| Scored {
                    index: i,
                    score: if d.contains(self.marker) { 2.0 } else { 0.5 },
                })
                .collect();
            scored.sort_by(|a, b| b.score.total_cmp(&a.score));
            scored.truncate(limit);
            Ok(scored)
        }
    }

    /// Deterministic embedding double with an explicit, non-default contract.
    struct ContractEngine {
        model_id: String,
        dims: usize,
    }

    impl EmbeddingEngine for ContractEngine {
        fn embed_query(&mut self, _query: &str) -> Result<Vec<f32>> {
            Ok(vec![0.5; self.dims])
        }

        fn embed_documents(&mut self, docs: &[&str]) -> Result<Vec<Vec<f32>>> {
            Ok(vec![vec![0.5; self.dims]; docs.len()])
        }

        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn dimensions(&self) -> usize {
            self.dims
        }
    }

    #[test]
    fn custom_embedder_drives_contract_fingerprint_and_vector_width() {
        let mut qmd = Qmd::open_memory()
            .unwrap()
            .with_embedder(Box::new(ContractEngine {
                model_id: "custom-test-model".into(),
                dims: 16,
            }))
            .with_reranker(Box::new(MarkerReranker { marker: "PRIORITY" }));
        seed_embed_doc(&qmd, "a.md", "# A\nalpha keyword content");
        seed_embed_doc(&qmd, "b.md", "# B\nbeta keyword content");
        seed_embed_doc(&qmd, "c.md", "# C\ngamma keyword content");

        let result = qmd.embed().unwrap();
        assert_eq!(result.failures, 0);
        assert_eq!(result.embedded, 3);

        // The stored fingerprint must be derived from the attached engine's
        // model id and dimensions, not the historical defaults.
        let expected = embedding_fingerprint_for(
            "custom-test-model",
            16,
            DEFAULT_CHUNK_CHARS,
            DEFAULT_OVERLAP_CHARS,
        );
        assert_eq!(
            qmd.db()
                .cfg_get("embedding_fingerprint")
                .unwrap()
                .as_deref(),
            Some(expected.as_str())
        );
        let status = qmd.status().unwrap();
        assert_eq!(
            status.embedding_compatibility,
            EmbeddingCompatibility::Compatible
        );

        // Vector search runs end to end: a width mismatch between the engine
        // and the stored vec0 table would make this KNN call fail.
        let hits = qmd.search_vec("keyword", 10).unwrap();
        assert_eq!(hits.len(), 3);

        // Hybrid search still works through the attached engines.
        let results = qmd.search("keyword", 10).unwrap();
        assert_eq!(results.len(), 3);

        // Switching to a different model identity on the same index must be
        // rejected with the expected fingerprint mismatch, not silently mixed.
        qmd.set_embedder(Box::new(ContractEngine {
            model_id: "other-model".into(),
            dims: 16,
        }));
        let model_switch_err = qmd.search_vec("keyword", 10).unwrap_err();
        assert!(
            matches!(model_switch_err, Error::Config(ref m) if m.contains("fingerprint mismatch")),
            "{model_switch_err:?}"
        );
        assert_eq!(
            qmd.status().unwrap().embedding_compatibility,
            EmbeddingCompatibility::Mismatched
        );

        // Same model id but different dimensions is a different contract too.
        qmd.set_embedder(Box::new(ContractEngine {
            model_id: "custom-test-model".into(),
            dims: 32,
        }));
        let dims_switch_err = qmd.embed().unwrap_err();
        assert!(
            matches!(dims_switch_err, Error::Config(ref m) if m.contains("fingerprint mismatch")),
            "{dims_switch_err:?}"
        );
    }

    #[test]
    fn custom_reranker_reorders_hybrid_results() {
        let mut qmd = Qmd::open_memory()
            .unwrap()
            .with_embedder(Box::new(FakeEngine::new(None)))
            .with_reranker(Box::new(MarkerReranker { marker: "PRIORITY" }));
        // BM25 ranks a.md first (more query terms); the custom reranker must
        // be able to move b.md above it via its marker rule.
        seed_embed_doc(&qmd, "a.md", "alpha alpha alpha body of doc a");
        seed_embed_doc(&qmd, "b.md", "alpha PRIORITY body of doc b");
        seed_embed_doc(&qmd, "z.md", "completely unrelated body text");

        let rerank_off = qmd
            .search_with_queries_options(
                "alpha",
                &Query::expand_simple("alpha"),
                10,
                0,
                None,
                false,
            )
            .unwrap();
        assert_eq!(paths(&rerank_off).first().copied(), Some("a.md"));

        let results = qmd.search("alpha", 10).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].doc.path, "b.md");
        assert_eq!(results[1].doc.path, "a.md");
    }

    #[test]
    fn engine_lifecycle_unload_keeps_db_reads_working() {
        let mut qmd = Qmd::open_memory()
            .unwrap()
            .with_embedder(Box::new(FakeEngine::new(None)))
            .with_reranker(Box::new(MarkerReranker { marker: "PRIORITY" }));
        seed_embed_doc(&qmd, "a.md", "# A\nlifecycle keyword content");
        seed_embed_doc(&qmd, "b.md", "# B\nother keyword content");
        qmd.embed().unwrap();

        assert!(qmd.is_embedder_loaded());
        assert!(qmd.is_reranker_loaded());

        qmd.unload_embedder();
        assert!(!qmd.is_embedder_loaded());
        assert!(qmd.is_reranker_loaded());

        qmd.unload_reranker();
        assert!(!qmd.is_reranker_loaded());

        // Re-attach, then drop both engines in one call.
        qmd.set_embedder(Box::new(FakeEngine::new(None)));
        qmd.set_reranker(Box::new(MarkerReranker { marker: "PRIORITY" }));
        qmd.unload_models();
        assert!(!qmd.is_embedder_loaded());
        assert!(!qmd.is_reranker_loaded());

        // The database handle survives: reads keep working without engines.
        assert_eq!(qmd.search_fts("lifecycle", 10).unwrap().len(), 1);
        let doc = qmd.get("docs/a.md").unwrap();
        assert_eq!(doc.body.as_deref(), Some("# A\nlifecycle keyword content"));
    }

    fn doctor_check<'a>(report: &'a DoctorReport, name: &str) -> &'a DoctorCheck {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .expect("doctor report should include the check")
    }

    #[test]
    fn doctor_with_fingerprint_validates_custom_contract_indexes() {
        use std::fs;
        let path = std::env::temp_dir().join(format!(
            "qmd-doctor-custom-contract-{}.sqlite",
            std::process::id()
        ));
        let _ = fs::remove_file(&path);
        {
            let mut qmd = Qmd::open(&path)
                .unwrap()
                .with_embedder(Box::new(ContractEngine {
                    model_id: "custom-test-model".into(),
                    dims: 16,
                }));
            seed_embed_doc(&qmd, "a.md", "# A\ndoctor keyword content");
            qmd.embed().unwrap();
        }

        let expected = embedding_fingerprint_for(
            "custom-test-model",
            16,
            DEFAULT_CHUNK_CHARS,
            DEFAULT_OVERLAP_CHARS,
        );

        // The plain doctor assumes the default contract: for this index it
        // must report both a fingerprint and a dimension mismatch.
        let default_report = Qmd::doctor(&path).unwrap();
        assert_eq!(
            doctor_check(&default_report, "embedding_fingerprint").status,
            DoctorCheckStatus::Error
        );
        assert_eq!(
            doctor_check(&default_report, "vector_dimensions").status,
            DoctorCheckStatus::Error
        );

        // The overload accepts the custom contract: no false mismatches.
        let custom_report = Qmd::doctor_with_fingerprint(&path, &expected, 16).unwrap();
        assert_eq!(
            doctor_check(&custom_report, "embedding_fingerprint").status,
            DoctorCheckStatus::Ok
        );
        assert_eq!(
            doctor_check(&custom_report, "vector_dimensions").status,
            DoctorCheckStatus::Ok
        );

        fs::remove_file(path).unwrap();
    }

    #[test]
    fn open_read_only_reads_existing_index_and_rejects_writes() {
        use std::fs;
        let dir = std::env::temp_dir().join(format!("qmd-open-read-only-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("index.sqlite");

        // Opening a missing index strictly read-only fails and does not create it.
        assert!(Qmd::open_read_only(&path).is_err());
        assert!(!path.exists());

        {
            let writer = Qmd::open(&path).unwrap();
            writer
                .upsert_record("notes", "a.md", "Alpha", "# Alpha\nreadonly lookup term")
                .unwrap();
        }

        let ro = Qmd::open_read_only(&path).unwrap();
        let hits = ro.search_fts("readonly lookup", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc.path, "a.md");
        assert_eq!(
            ro.get("notes/a.md").unwrap().body.as_deref(),
            Some("# Alpha\nreadonly lookup term")
        );

        assert!(
            ro.upsert_record("notes", "b.md", "Beta", "# Beta\nblocked write")
                .is_err()
        );
        assert!(ro.get_record("notes", "b.md").unwrap().is_none());

        drop(ro);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn open_with_options_query_only_reads_without_writing() {
        use std::fs;
        use std::time::Duration;
        let dir =
            std::env::temp_dir().join(format!("qmd-open-with-options-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("index.sqlite");

        {
            let writer = Qmd::open(&path).unwrap();
            writer
                .upsert_record("notes", "a.md", "Alpha", "# Alpha\noptions lookup term")
                .unwrap();
        }

        let opts = OpenOptions::default()
            .busy_timeout(Duration::from_secs(2))
            .query_only(true);
        let qmd = Qmd::open_with_options(&path, &opts).unwrap();
        let hits = qmd.search_fts("options lookup", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc.path, "a.md");

        assert!(
            qmd.upsert_record("notes", "b.md", "Beta", "# Beta\nblocked write")
                .is_err()
        );
        assert!(qmd.get_record("notes", "b.md").unwrap().is_none());

        drop(qmd);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(all(not(feature = "fastembed"), not(feature = "bundled-models")))]
    #[test]
    fn vector_search_without_fastembed_or_custom_engine_errors_clearly() {
        let mut qmd = Qmd::open_memory().unwrap();

        let err = qmd.search_vec("anything", 10).unwrap_err();
        assert!(
            matches!(err, Error::Embedding(ref m) if m.contains("no embedder configured")),
            "{err:?}"
        );

        // Hybrid search hits the same guard on its embedding leg.
        let hybrid_err = qmd.search("anything", 10).unwrap_err();
        assert!(
            matches!(hybrid_err, Error::Embedding(ref m) if m.contains("no embedder configured")),
            "{hybrid_err:?}"
        );
    }

    #[cfg(not(feature = "fastembed"))]
    #[test]
    fn rerank_pass_is_skipped_cleanly_without_a_reranking_engine() {
        // A custom embedder is attached, but no reranking engine: the
        // rerank=true pass must degrade to fused RRF order, not error.
        let mut qmd = Qmd::open_memory().unwrap();
        qmd.set_embedder(Box::new(FakeEngine::new(None)));
        seed_embed_doc(&qmd, "a.md", "alpha alpha keyword");
        seed_embed_doc(&qmd, "b.md", "alpha keyword other");

        let results = qmd
            .search_with_queries_options("alpha", &Query::expand_simple("alpha"), 10, 0, None, true)
            .unwrap();

        assert_eq!(paths(&results), ["a.md", "b.md"]);
    }
}

/// Result of an [`update`](Qmd::update) operation across collections.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct UpdateResult {
    /// Number of collections processed.
    pub collections: usize,
    /// Newly indexed documents.
    pub indexed: usize,
    /// Updated documents (content changed).
    pub updated: usize,
    /// Unchanged documents.
    pub unchanged: usize,
    /// Removed (deactivated) documents.
    pub removed: usize,
    /// Files that failed while successful files remained indexed.
    pub failures: Vec<IndexFailure>,
}

/// Structured per-file indexing failure.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct IndexFailure {
    /// Actionable source path.
    pub path: String,
    /// Underlying failure reason.
    pub reason: String,
}

/// Result of indexing a single collection.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexResult {
    /// Newly indexed documents.
    pub indexed: usize,
    /// Updated documents (content changed).
    pub updated: usize,
    /// Unchanged documents.
    pub unchanged: usize,
    /// Removed (deactivated) documents.
    pub removed: usize,
    /// Files that failed while successful files remained indexed.
    pub failures: Vec<IndexFailure>,
}

/// Result of an embedding operation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EmbedResult {
    /// Documents embedded.
    pub embedded: usize,
    /// Total chunks processed.
    pub chunks: usize,
    /// Documents still needing embedding after this run.
    pub remaining: usize,
    /// Documents that failed while embedding.
    pub failures: usize,
    /// Failure diagnostics for the CLI to display.
    pub failure_messages: Vec<String>,
}

/// Directories excluded from indexing.
const EXCLUDE_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    ".cache",
    "vendor",
    "dist",
    "build",
    "target",
];
