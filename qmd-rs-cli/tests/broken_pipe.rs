//! A reader that closes stdout early must not crash the CLI.
//!
//! `println!` panics on EPIPE, and the release profile builds with
//! `panic = "abort"`, so a parent that stopped reading (`qmd ... | head`, or
//! a caller that timed out and went away) turned every later write into
//! SIGABRT plus a core dump. A Remnic deployment collected dozens of these.

#![allow(clippy::expect_used, missing_docs)]

use std::process::{Command, Stdio};

#[test]
fn closed_stdout_exits_quietly_instead_of_aborting() {
    let dir = std::env::temp_dir().join(format!("qmd-broken-pipe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let index = dir.join("index.sqlite");

    let (reader, writer) = std::io::pipe().expect("create pipe");
    drop(reader);

    let output = Command::new(env!("CARGO_BIN_EXE_qmd"))
        .arg("--index")
        .arg(&index)
        .args(["collection", "list"])
        .stdin(Stdio::null())
        .stdout(writer)
        .stderr(Stdio::piped())
        .output()
        .expect("run qmd");
    let _ = std::fs::remove_dir_all(&dir);

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        assert_eq!(
            output.status.signal(),
            None,
            "qmd was killed by a signal: {:?}",
            output.status
        );
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "status {:?}, stderr: {stderr}",
        output.status
    );
    assert!(!stderr.contains("panicked"), "qmd panicked: {stderr}");
}
