# qmd

[![CI][ci-badge]][ci-url]
[![License][license-badge]][license-url]
[![Rust][rust-badge]][rust-url]

[ci-badge]: https://github.com/remedialchaos/qmd-rs/actions/workflows/rust.yml/badge.svg
[ci-url]: https://github.com/remedialchaos/qmd-rs/actions/workflows/rust.yml
[license-badge]: https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg
[license-url]: LICENSE-MIT
[rust-badge]: https://img.shields.io/badge/rust-edition%202024-orange.svg
[rust-url]: https://doc.rust-lang.org/edition-guide/

**qmd is a fast local search engine for markdown documents, written in Rust — BM25 full-text search, vector semantic search, and hybrid search with reranking, all indexed in a single local SQLite database.**

> qmd is a fork of [qntx-labs/qmd](https://github.com/qntx-labs/qmd), originally authored by pyroth.sol. This repository tracks the upstream implementation to keep it live and updated.

## Crates

| Crate | | Description |
| --- | --- | --- |
| **[`qmd-rs`](qmd-rs/)** | [![crates.io][qmd-rs-crate]][qmd-rs-crate-url] [![docs.rs][qmd-rs-doc]][qmd-rs-doc-url] | Core library — indexing, BM25, vector search, hybrid search, embeddings |
| **[`qmd-rs-cli`](qmd-rs-cli/)** | [![crates.io][qmd-rs-cli-crate]][qmd-rs-cli-crate-url] | CLI tool — collection management, indexing, and search |

[qmd-rs-crate]: https://img.shields.io/crates/v/qmd-rs.svg
[qmd-rs-crate-url]: https://crates.io/crates/qmd-rs
[qmd-rs-cli-crate]: https://img.shields.io/crates/v/qmd-rs-cli.svg
[qmd-rs-cli-crate-url]: https://crates.io/crates/qmd-rs-cli
[qmd-rs-doc]: https://img.shields.io/docsrs/qmd-rs.svg
[qmd-rs-doc-url]: https://docs.rs/qmd-rs

## Quick Start

### Install the CLI

**Shell** (macOS / Linux):

```sh
curl -fsSL https://raw.githubusercontent.com/remedialchaos/qmd-rs/main/install.sh | sh
```

**PowerShell** (Windows):

```powershell
irm https://raw.githubusercontent.com/remedialchaos/qmd-rs/main/install.ps1 | iex
```

Or via Cargo:

```bash
cargo install qmd-rs-cli
```

### CLI Usage

```bash
# Register a collection of markdown files
qmd collection add ~/notes --name my-docs --pattern "**/*.md"
# Alias: --mask is also supported
qmd collection add ~/work/docs --name docs --mask "**/*.md"

# List registered collections
qmd collection list

# Re-index all (or specific) collections
qmd update
qmd update -c my-docs

# Generate vector embeddings for unembedded documents
# (the first run downloads the default embedding model)
qmd embed
qmd embed -c notes         # scope embedding generation to a collection
qmd embed --batch 500      # cap documents per run
qmd embed --force          # clear existing embeddings and rebuild

# Fast keyword search (BM25 full-text search)
qmd search "query expansion" -n 5
qmd search "authentication" --files            # output matching paths only
qmd search "error handling" -a --min-score 0.3 # return all matches above threshold

# Semantic vector similarity search
qmd vsearch "how to deploy locally" -n 5

# Hybrid search (BM25 + vector + RRF + rerank)
qmd query "quarterly planning process"
qmd query "api reference" --no-rerank         # bypass cross-encoder reranking
qmd query "auth tokens" --provider ollama     # LLM query expansion

# Expand search queries into lexical, vector, and HyDE sub-queries
qmd expand "authentication mechanisms"
qmd expand "auth" --json

# List collections and documents
qmd ls
qmd ls my-docs
qmd ls my-docs/api

# Get a document by collection/path or by #docid
qmd get my-docs/meeting-notes.md
qmd get "#a1b2c3"
qmd get "my-docs/notes.md:10:30" --line-numbers  # slice lines 10-39 with line numbering

# Batch retrieve documents by glob or comma-separated list
qmd multi-get "my-docs/meeting*.md" -l 20        # retrieve first 20 lines of each match
qmd multi-get "my-docs/a.md, my-docs/b.md" --max-bytes 20480

# Show index status
qmd status

# Run read-only index diagnostics (also available as JSON)
qmd doctor
qmd doctor --json

# Attach context text to a collection path or globally
qmd context add my-docs /api "Internal API documentation"
qmd context list
qmd context rm my-docs /api
qmd context global "Team wiki conventions"

# Clean up inactive documents and orphaned data
qmd cleanup

# Vacuum the database to reclaim space
qmd vacuum
```

All commands operate on a SQLite index database (default: `$XDG_DATA_HOME/qmd/index.sqlite` or `~/.local/share/qmd/index.sqlite`). Use `--index <PATH>` or the `QMD_INDEX` environment variable to work against a specific index file (for example, for isolated agent or project indexes):

```bash
# Via command-line argument
qmd --index ~/indexes/docs.sqlite status

# Or via environment variable (ideal for per-agent or per-workspace routing)
export QMD_INDEX=~/.local/share/my-app/qmd.sqlite
qmd status
```

### Model Context Protocol (MCP) Server

`qmd` includes a built-in JSON-RPC 2.0 stdio MCP server for agentic workflows (compatible with Claude Desktop, Claude Code, and other MCP clients):

```bash
qmd mcp
```

**Claude Desktop Configuration** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "qmd": {
      "command": "qmd",
      "args": ["mcp"]
    }
  }
}
```

**Tools Exposed:**
- `query` — Hybrid search with sub-queries/pre-expansion, RRF fusion, and optional reranking
- `get` — Retrieve document content or sliced lines by path, docid, or `:from:count`
- `multi_get` — Batch retrieve documents by glob pattern or comma-separated list
- `search` — Fast BM25 keyword search
- `vsearch` — Semantic vector similarity search
- `status` — Index health, document counts, and collection statistics

## Library Usage & Cargo Features

`qmd-rs` can be embedded directly in Rust applications as a library without pulling in ONNX Runtime or an HTTP client.

### Cargo features

| Feature | Default | Description |
| --- | --- | --- |
| `fastembed-static` | Yes | Statically bundles ONNX Runtime (`fastembed`) for local embeddings and cross-encoder reranking. |
| `fastembed-dynamic` | No | Loads `libonnxruntime.so` dynamically at runtime instead of bundling it. Mutually exclusive with `fastembed-static` (enabling both is rejected at compile time). |
| `llm` | Yes | Built-in HTTP LLM query expansion (`ureq`) for Ollama, OpenAI-compatible, and Anthropic endpoints. |
| `model2vec` | No | Pure-Rust static embeddings via `model2vec-rs` (local files only, `int8`-quantized in memory, no ONNX Runtime or network dependencies). |
| `pure-rerank` | No | Pure-Rust BERT cross-encoder reranker (`BertReranker`, `F32` or per-row `I8` safetensors, zero ONNX Runtime or C++). |
| `bundled-models` | No | Opt-in compile-time bundling of `model2vec` (`potion-base-8M` `int8`) and `pure-rerank` (`ms-marco-MiniLM-L-6-v2` per-row `int8`) via `QMD_BUNDLED_MODELS_DIR` for a self-contained single binary with zero external model files at runtime. |

To embed the pure-Rust SQLite + FTS5 + `sqlite-vec` core with zero ONNX or HTTP dependencies:

```toml
[dependencies]
qmd-rs = { version = "0.6", default-features = false }
```

Without a `fastembed-*` feature, BM25 (`search_fts`), direct ingestion, RRF fusion, and typed/heuristic query expansion work out of the box. For local semantic search and reranking without ONNX Runtime, enable `model2vec` (static `int8` embeddings), `pure-rerank` (pure-Rust BERT cross-encoder), or `bundled-models` (both embedded at compile time), or attach a custom `EmbeddingEngine` / `RerankingEngine`. Hybrid search skips reranking cleanly when no `RerankingEngine` is attached, and without `llm`, `expand_query` falls back to heuristic expansion.

### Pure-Rust `model2vec` backend (small-footprint hosts)

Enable `model2vec` with `default-features = false` to get hybrid search (**BM25 + vector KNN + RRF fusion**, skipping cross-encoder reranking) with no ONNX Runtime, C regex library, or network client:

```toml
[dependencies]
qmd-rs = { version = "0.6", default-features = false, features = ["model2vec"] }
```

#### Preparing local model files (no network downloads in `qmd-rs`)

`qmd-rs` never downloads Model2Vec models. Place a local model directory on disk containing these three required files:

- `config.json` (or `config_sentence_transformers.json`)
- `tokenizer.json`
- `model.safetensors`

Recommended model: [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) (256 dimensions, MIT license). You can either download the repository files directly (`model.safetensors` is `f32` on Hugging Face; `qmd-rs` quantizes it to `int8` on load and drops the `f32` copy immediately) or export a pre-quantized `int8` copy once with Python `model2vec` (`quantize_to="int8"`), which keeps both disk size (~7.5 MB) and load-time peak memory minimal:

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("minishlab/potion-base-8M")
model.save_pretrained("./potion-base-8M-int8", quantize_to="int8")
```

#### Library lifecycle for long-running hosts

`Model2VecEmbedder::from_dir` inspects only the small safetensors header at construction time (to validate the directory and discover dimensions) and defers loading weights until the first `embed()` or vector/hybrid query. Calling `unload_models()` drops the resident `int8` weights while keeping the directory metadata attached so a later query reloads transparently:

```rust
use qmd_rs::{Model2VecEmbedder, Qmd};

let mut qmd = Qmd::open("./index.sqlite")?;
qmd.set_embedder(Box::new(Model2VecEmbedder::from_dir("/path/to/potion-base-8M")?));
assert!(!qmd.is_embedder_loaded()); // lazy until first embed or vector query

// Load on demand, embed changed docs or run hybrid search (FTS + vector + RRF, no reranker)
qmd.embed()?;
let hits = qmd.search("how do I protect my server login credentials?", 5)?;

// Release model RAM during idle windows; the next vector query reloads automatically
qmd.unload_models();
assert!(!qmd.is_embedder_loaded());
```

#### CLI usage & benchmark

When built with `--features model2vec` (or `--no-default-features --features model2vec` for a lightweight CLI without ONNX Runtime), pass the model directory via `--model2vec-path` or `QMD_MODEL2VEC_PATH`:

```bash
export QMD_MODEL2VEC_PATH=/path/to/potion-base-8M
qmd --index ./index.sqlite embed
qmd --index ./index.sqlite query "how to rotate ssh keys"
qmd --index ./index.sqlite doctor
```

To run the end-to-end `potion-base-8M` memory and latency benchmark (excluded from `cargo test`):

```bash
cargo run --release -p qmd-rs --no-default-features --features model2vec \
  --example model2vec_bench -- /path/to/potion-base-8M
```

#### Third-party licenses (`model2vec` feature)

- **`model2vec-rs` (0.5.1):** MIT License (`Copyright (c) 2025 The Minish Lab`). Crates.io displays "non-standard" solely because the crate's `Cargo.toml` uses `license-file = "LICENSE"` instead of an SPDX `license` string; the published `LICENSE` file is standard MIT.
- **`minishlab/potion-base-8M` weights:** MIT License.

### Self-contained single binary (`bundled-models`, pure-Rust embedder + cross-encoder reranker)

To build a single executable with **offline hybrid search + English cross-encoder reranking** and **zero ONNX Runtime, zero C++, and zero external model files at runtime**:

```bash
# 1. Download and quantize potion-base-8M (~7.9 MB) + ms-marco-MiniLM-L-6-v2 (~24 MB)
#    (uses Python stdlib only; no pip dependencies required)
python3 scripts/prepare_bundled_models.py --out /var/tmp/qmd-bundled-models

# 2. Build the self-contained single binary (~38 MB stripped LTO)
QMD_BUNDLED_MODELS_DIR=/var/tmp/qmd-bundled-models \
  cargo build --release -p qmd-rs-cli --no-default-features --features bundled-models

# Optional: fully static Linux binary (~39 MB static-pie, zero shared libraries;
# requires musl-tools + `rustup target add x86_64-unknown-linux-musl`)
QMD_BUNDLED_MODELS_DIR=/var/tmp/qmd-bundled-models \
CC_x86_64_unknown_linux_musl=musl-gcc \
CFLAGS_x86_64_unknown_linux_musl="-Du_int8_t=uint8_t -Du_int16_t=uint16_t -Du_int64_t=uint64_t" \
CXX_x86_64_unknown_linux_musl=g++ \
  cargo build --release -p qmd-rs-cli --no-default-features --features bundled-models \
  --target x86_64-unknown-linux-musl
```

When built with `bundled-models`, `qmd` runs `embed`, `vsearch`, `query`, `doctor`, and `mcp` with zero model flags or environment variables:

```rust
use qmd_rs::Qmd;

let mut qmd = Qmd::open("./index.sqlite")?.with_bundled_models()?;
assert!(!qmd.is_embedder_loaded()); // lazy until first embed or vector query
assert!(!qmd.is_reranker_loaded()); // lazy until first hybrid rerank

qmd.embed()?;
let hits = qmd.search("how does ownership work?", 5)?;

// Release resident weights during idle windows; subsequent queries reload automatically
qmd.unload_models();
```

You can also use the pure-Rust BERT cross-encoder (`pure-rerank`) without compile-time bundling by passing `--reranker-path <DIR>` / `QMD_RERANKER_PATH` to the CLI (or `Qmd::with_bert_reranker_dir` / `BertReranker::from_dir` in Rust). Both `F32` and per-row `I8` safetensors checkpoints are supported.

> **Switching from default ONNX embeddings:** The default `fastembed` build uses 384-dim `AllMiniLML6V2`, while `bundled-models` uses 256-dim `potion-base-8M:int8`. If you switch binaries on an existing index, `qmd doctor` will report the contract mismatch; run `qmd embed --force` to re-embed under the active contract.

#### Third-party model licenses (`bundled-models` / `pure-rerank`)

- **`minishlab/potion-base-8M` weights:** MIT License.
- **`cross-encoder/ms-marco-MiniLM-L-6-v2` weights:** Apache License 2.0.

### Opening indexes, direct records, and transactions

```rust
use std::time::Duration;
use qmd_rs::{OpenOptions, Qmd};

// Open with explicit busy timeout (WAL + BEGIN IMMEDIATE write transactions)
let qmd = Qmd::open_with_options(
    "./index.sqlite",
    &OpenOptions::default().busy_timeout(Duration::from_secs(10)),
)?;

// Ingest non-filesystem records atomically in one transaction
qmd.register_direct_collection("notes")?;
qmd.write_batch(|batch| {
    batch.upsert_record("notes", "a.md", "Alpha", "# Alpha\nsearchable body")?;
    Ok(())
})?;

// Open strictly read-only (fails if missing; never migrates or writes)
let ro = Qmd::open_read_only("./index.sqlite")?;
let hits = ro.search_fts("searchable", 10)?;
```

You can also open a query-only handle after migration with `OpenOptions::default().query_only(true)`.

### Pluggable engines and model lifecycle

- Implement [`EmbeddingEngine`](qmd-rs/src/embed.rs) and attach it via `Qmd::with_embedder` / `Qmd::set_embedder`. Override `model_id()` and `dimensions()` to bind the index to a custom embedding contract; mismatched indexes are rejected rather than silently mixed.
- Implement [`RerankingEngine`](qmd-rs/src/rerank.rs) and attach it via `Qmd::with_reranker` / `Qmd::set_reranker`.
- Validate custom-contract indexes read-only with `embedding_fingerprint_for(...)` and `Qmd::doctor_with_fingerprint(path, &fingerprint, dims)`.
- Long-lived processes can release model memory while keeping the SQLite handle open via `unload_embedder()`, `unload_reranker()`, or `unload_models()`, and inspect state with `is_embedder_loaded()` / `is_reranker_loaded()`.

## Retrieval-quality regression gate

The repository includes a small checked-in corpus and relevance judgments. The
gate exercises real FTS indexing, computes MRR, Recall@3, and nDCG@3, and checks
deterministic fusion without downloading a model:

```bash
cargo test -p qmd-rs --test retrieval_quality

# With bundled pure-Rust models, also validates end-to-end hybrid + rerank quality and lazy reload:
QMD_BUNDLED_MODELS_DIR=/var/tmp/qmd-bundled-models \
  cargo test -p qmd-rs --no-default-features --features bundled-models --test retrieval_quality
```

## Reliability improvements

Recent releases include safeguards that keep indexing and retrieval predictable:

- Search snippets are Unicode-safe and never exceed the requested character bound, including when a match is surrounded by multibyte text.
- Full-text queries preserve the tokenizer's punctuation boundaries, so identifiers and paths keep their searchable terms; punctuation-only queries produce no direct FTS hits.
- During `qmd update`, a tracked Markdown file that becomes empty or whitespace-only is deactivated rather than left searchable as stale content.
- Vector candidate selection returns each active document at most once, even when a document has multiple matching chunks, and reciprocal-rank fusion suppresses duplicate votes within each ranked list.
- Embedding work runs in bounded groups and supports collection scoping (`-c`/`--collection`) and a per-run `--batch` cap. Completed groups are published independently, while embedding failures are reported by the CLI and make the command fail instead of being treated as success.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project shall be dual-licensed as above, without any additional terms or conditions.

## Languages

<!-- languages-bar:start -->
![Rust 98.0%, PowerShell 0.8%, Shell 0.7%, Makefile 0.4%](languages.svg)
<!-- languages-bar:end -->
