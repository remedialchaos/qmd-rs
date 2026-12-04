//! End-to-end benchmark for the `model2vec` embedding backend.
//!
//! Usage:
//! ```bash
//! cargo run --release -p qmd-rs --no-default-features --features model2vec \
//!   --example model2vec_bench -- /path/to/potion-base-8M
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::missing_docs_in_private_items,
    clippy::print_stderr,
    clippy::print_stdout,
    missing_docs
)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use qmd_rs::{EmbeddingEngine, Model2VecEmbedder, Qmd};

const CORPUS: [(&str, &str, &str); 25] = [
    (
        "01-ssh-keys.md",
        "SSH Key Rotation",
        "Rotate Ed25519 SSH keys quarterly, revoke compromised public keys from authorized_keys, and store hardware-backed private keys on a YubiKey.",
    ),
    (
        "02-backups.md",
        "Offsite Encrypted Backups",
        "Nightly borgbackup snapshots replicate encrypted archives to a remote NAS with deduplication and weekly restore verification drills.",
    ),
    (
        "03-dns-pi-hole.md",
        "Local DNS Filtering",
        "Configure Unbound recursive DNS upstream of a local sinkhole resolver to block telemetry domains and keep DNSSEC validation strict.",
    ),
    (
        "04-rust-async.md",
        "Structured Concurrency Notes",
        "Prefer bounded channels and explicit cancellation tokens so background worker tasks shut down deterministically without leaking sockets.",
    ),
    (
        "05-sqlite-wal.md",
        "SQLite WAL Tuning",
        "Enable write-ahead logging with synchronous NORMAL, bounded journal size limits, and BEGIN IMMEDIATE transactions to avoid busy snapshots.",
    ),
    (
        "06-home-solar.md",
        "Rooftop Solar Monitoring",
        "Poll inverter telemetry over local Modbus TCP every thirty seconds and log daily kilowatt-hour generation alongside battery state of charge.",
    ),
    (
        "07-coffee-brew.md",
        "Pour Over Coffee Recipe",
        "Use eighteen grams of medium-fine washed Ethiopian beans with three hundred grams of ninety-three degree water across three pours.",
    ),
    (
        "08-sourdough.md",
        "Weekend Sourdough Loaf",
        "Mix seventy-five percent hydration bread flour with active levain, perform four stretch-and-folds, cold proof overnight, and bake in cast iron.",
    ),
    (
        "09-bike-maintenance.md",
        "Bicycle Drivetrain Care",
        "Degrease the chain after wet rides, measure stretch with a wear gauge at half a percent, and inspect brake pad thickness before descents.",
    ),
    (
        "10-garden-compost.md",
        "Backyard Compost Pile",
        "Balance carbon-rich dry leaves against nitrogen-rich kitchen scraps, turn the heap every two weeks, and keep moisture like a wrung sponge.",
    ),
    (
        "11-linux-systemd.md",
        "Systemd User Timers",
        "Replace fragile crontabs with user systemd timer units, persistent schedules, memory caps, and structured journald logs.",
    ),
    (
        "12-wireguard.md",
        "Mesh VPN Routing",
        "Assign deterministic WireGuard subnet addresses, enable persistent keepalives behind NAT gateways, and verify split-tunnel routes.",
    ),
    (
        "13-postgres-indexes.md",
        "Partial B-Tree Indexes",
        "Create partial indexes over active queue rows so vacuum stays fast and index scans skip archived historical records.",
    ),
    (
        "14-camera-raw.md",
        "RAW Photo Workflow",
        "Import SD cards into date-stamped folders, cull blurry frames, apply subtle tone curves, and archive lossless originals offline.",
    ),
    (
        "15-hiking-pack.md",
        "Ultralight Overnight Kit",
        "Keep base weight under ten pounds with a pyramid tarp, down quilt, titanium pot, water filter, and compact satellite messenger.",
    ),
    (
        "16-tax-receipts.md",
        "Annual Tax Checklist",
        "Collect brokerage statements, charitable donation letters, estimated quarterly payment confirmations, and deductible home office records.",
    ),
    (
        "17-sleep-hygiene.md",
        "Evening Wind-Down Routine",
        "Dim overhead lamps two hours before bed, avoid caffeine after noon, keep the bedroom cool, and wake at a consistent hour.",
    ),
    (
        "18-reading-notes.md",
        "Designing Data-Intensive Apps",
        "Key takeaways on replication lag, linearizability, write-ahead logs, and why consensus algorithms isolate split-brain failures.",
    ),
    (
        "19-guitar-practice.md",
        "Fretboard Practice Plan",
        "Spend ten minutes on metronome alternate picking, ten minutes on triads across string sets, and fifteen minutes learning songs by ear.",
    ),
    (
        "20-home-network.md",
        "VLAN Segmentation",
        "Isolate IoT sensors on a restricted VLAN with no RFC1918 egress while keeping workstations and NAS shares on the trusted subnet.",
    ),
    (
        "21-cooking-stocks.md",
        "Roasted Chicken Stock",
        "Simmer roasted bones with onions, carrots, celery, bay leaf, and peppercorns for four hours, skim fat, and freeze in one-cup portions.",
    ),
    (
        "22-git-hygiene.md",
        "Clean Git Commits",
        "Keep pull requests focused on one change, write imperative subject lines explaining intent, and verify diffs before pushing.",
    ),
    (
        "23-battery-storage.md",
        "Lithium Cell Storage",
        "Store spare LiFePO4 and Li-ion packs around fifty percent charge in a cool fire-resistant container and check resting voltage twice a year.",
    ),
    (
        "24-woodworking.md",
        "Hand Plane Tuning",
        "Flatten the sole on float glass, hone the iron to thirty degrees with a micro-bevel, and mate the chipbreaker tightly to prevent tearout.",
    ),
    (
        "25-travel-packing.md",
        "One-Bag Carry-On List",
        "Pack merino layers, a compact GaN USB-C charger, universal plug adapter, lightweight rain shell, and digital copies of passport pages.",
    ),
];

/// Read Linux `/proc/self/status` memory metric (`VmRSS:` or `VmHWM:`) in KiB.
fn read_proc_status_kib(key: &str) -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn format_mib(kib: Option<u64>) -> String {
    match kib {
        Some(v) => format!("{:.2} MiB ({v} KiB)", v as f64 / 1024.0),
        None => "n/a".to_owned(),
    }
}

fn format_delta_mib(after: Option<u64>, before: Option<u64>) -> String {
    match (after, before) {
        (Some(a), Some(b)) => {
            let diff = a as f64 - b as f64;
            format!("{:+.2} MiB ({:+.0} KiB)", diff / 1024.0, diff)
        }
        _ => "n/a".to_owned(),
    }
}

fn run() -> qmd_rs::Result<()> {
    let model_dir = env::args_os()
        .nth(1)
        .or_else(|| env::var_os("QMD_MODEL2VEC_PATH"))
        .map(PathBuf::from)
        .ok_or_else(|| {
            qmd_rs::Error::Config(
                "usage: model2vec_bench <MODEL_DIR> (or set QMD_MODEL2VEC_PATH)".into(),
            )
        })?;

    let tmp_dir = env::temp_dir().join(format!("qmd-m2v-bench-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)?;
    let index_path = tmp_dir.join("index.sqlite");

    let mut qmd = Qmd::open(&index_path)?;
    qmd.write_batch(|batch| {
        for (path, title, body) in CORPUS {
            let full_body = format!("# {title}\n\n{body}\n");
            batch.upsert_record("bench", path, title, &full_body)?;
        }
        Ok(())
    })?;

    let mut embedder = Model2VecEmbedder::from_dir(&model_dir)?;
    let model_id = embedder.model_id().to_owned();
    let dims = embedder.dimensions();

    let idle_rss = read_proc_status_kib("VmRSS:");
    let idle_anon = read_proc_status_kib("RssAnon:");

    let load_start = Instant::now();
    embedder.load()?;
    let load_elapsed = load_start.elapsed();
    let loaded_rss = read_proc_status_kib("VmRSS:");
    let loaded_anon = read_proc_status_kib("RssAnon:");

    // Measure standalone single-query embed latency (first call + median of 10).
    let query = "how do I protect my server login credentials";
    let q_first_start = Instant::now();
    let _ = std::hint::black_box(embedder.embed_query(query)?);
    let q_first_elapsed = q_first_start.elapsed();

    let mut query_latencies_ns = Vec::with_capacity(10);
    for _ in 0..10 {
        let t0 = Instant::now();
        let _ = std::hint::black_box(embedder.embed_query(query)?);
        query_latencies_ns.push(t0.elapsed().as_nanos());
    }
    query_latencies_ns.sort_unstable();
    let q_median_ns = query_latencies_ns[query_latencies_ns.len() / 2];

    qmd.set_embedder(Box::new(embedder));

    let embed_start = Instant::now();
    let embed_res = qmd.embed()?;
    let embed_elapsed = embed_start.elapsed();
    let post_embed_rss = read_proc_status_kib("VmRSS:");
    let peak_rss = read_proc_status_kib("VmHWM:");

    let search_start = Instant::now();
    let hits_before = qmd.search(query, 5)?;
    let search_elapsed = search_start.elapsed();

    qmd.unload_models();
    let unloaded_rss = read_proc_status_kib("VmRSS:");
    let unloaded_anon = read_proc_status_kib("RssAnon:");
    let reloaded_check_loaded_before = qmd.is_embedder_loaded();

    let reload_start = Instant::now();
    let hits_after = qmd.search(query, 5)?;
    let reload_search_elapsed = reload_start.elapsed();
    let reloaded_check_loaded_after = qmd.is_embedder_loaded();

    println!("=== qmd-rs model2vec benchmark ===");
    println!("model_dir:               {}", model_dir.display());
    println!("model_id:                {model_id}");
    println!("dimensions:              {dims}");
    println!(
        "corpus:                  {} docs ({} chunks embedded, {} failures)",
        CORPUS.len(),
        embed_res.chunks,
        embed_res.failures
    );
    println!("--- Memory (Linux /proc/self/status) ---");
    println!(
        "idle RSS (unloaded):     {} (anon {})",
        format_mib(idle_rss),
        format_mib(idle_anon)
    );
    println!(
        "loaded RSS (int8):       {} (delta {}; anon {})",
        format_mib(loaded_rss),
        format_delta_mib(loaded_rss, idle_rss),
        format_mib(loaded_anon)
    );
    println!("post-embed RSS:          {}", format_mib(post_embed_rss));
    println!("peak RSS (VmHWM):        {}", format_mib(peak_rss));
    println!(
        "after unload_models RSS: {} (delta from idle {}; anon {})",
        format_mib(unloaded_rss),
        format_delta_mib(unloaded_rss, idle_rss),
        format_mib(unloaded_anon)
    );
    println!("--- Latency ---");
    println!(
        "model load time:         {:.2} ms",
        load_elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "embed 25 docs:           {:.2} ms",
        embed_elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "single-query embed:      {:.3} ms (first), {:.3} ms (median of 10)",
        q_first_elapsed.as_secs_f64() * 1000.0,
        q_median_ns as f64 / 1_000_000.0
    );
    println!(
        "hybrid search (warm):    {:.3} ms",
        search_elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "hybrid search (reload):  {:.2} ms (loaded before={reloaded_check_loaded_before}, after={reloaded_check_loaded_after})",
        reload_search_elapsed.as_secs_f64() * 1000.0
    );
    println!("--- Hybrid query top-3 for \"{query}\" ---");
    for (idx, hit) in hits_before.iter().take(3).enumerate() {
        println!(
            "  {}. {} ({:.4}) — {}",
            idx + 1,
            hit.doc.path,
            hit.score,
            hit.doc.title
        );
    }

    let before_paths: Vec<&str> = hits_before.iter().map(|h| h.doc.path.as_str()).collect();
    let after_paths: Vec<&str> = hits_after.iter().map(|h| h.doc.path.as_str()).collect();
    if before_paths != after_paths {
        return Err(qmd_rs::Error::Embedding(format!(
            "reload search results diverged: before={before_paths:?}, after={after_paths:?}"
        )));
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
