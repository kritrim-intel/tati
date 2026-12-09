//! Seam: the local sandbox runs programs and files, and nothing it starts outlives the call.
#![cfg(all(feature = "tools", unix))]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use tati::sandbox::{ExecRequest, Exit, LocalSandbox, OutputStream, Sandbox, SandboxError};
use tokio_util::sync::CancellationToken;

fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tati-sandbox-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Whether the process whose id is in `file` is still running.
fn alive(file: &std::path::Path) -> bool {
    let pid = std::fs::read_to_string(file).unwrap();
    let stat = std::fs::read_to_string(format!("/proc/{}/stat", pid.trim()));
    // A killed process may linger as a zombie until it is reaped.
    stat.is_ok_and(|s| {
        !s.rsplit(") ")
            .next()
            .is_some_and(|rest| rest.starts_with('Z'))
    })
}

async fn gone(file: &std::path::Path) -> bool {
    for _ in 0..100 {
        if !alive(file) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    false
}

#[tokio::test]
async fn a_command_reports_its_code_and_both_streams() {
    let sandbox = LocalSandbox::new(dir("streams"));
    let result = sandbox
        .execute(ExecRequest::shell("echo out; echo err >&2; exit 3"), None)
        .await
        .unwrap();

    assert_eq!(result.exit, Exit::Code(3));
    assert_eq!(
        (result.stdout.as_str(), result.stderr.as_str()),
        ("out\n", "err\n")
    );
}

#[tokio::test]
async fn output_arrives_while_the_program_runs() {
    let sandbox = LocalSandbox::new(dir("live"));
    let (sender, mut pieces) = tokio::sync::mpsc::channel(16);
    let run = sandbox.execute(
        ExecRequest::shell("echo first; sleep 2; echo second"),
        Some(sender),
    );
    tokio::pin!(run);

    let piece = tokio::select! {
        piece = pieces.recv() => piece.unwrap(),
        _ = &mut run => panic!("finished before any output arrived"),
    };

    assert_eq!(
        (piece.stream, piece.text.as_str()),
        (OutputStream::Stdout, "first\n")
    );
}

#[tokio::test]
async fn standard_input_reaches_the_program() {
    let sandbox = LocalSandbox::new(dir("stdin"));
    let request = ExecRequest::new("cat", Vec::<String>::new()).stdin("fed");

    assert_eq!(sandbox.execute(request, None).await.unwrap().stdout, "fed");
}

#[tokio::test]
async fn a_timeout_kills_the_children_too() {
    let dir = dir("timeout");
    let sandbox = LocalSandbox::new(&dir);
    let request = ExecRequest::shell("sleep 30 & echo $! > child; echo started; wait")
        .timeout(Duration::from_millis(500));
    let started = Instant::now();

    let result = sandbox.execute(request, None).await.unwrap();

    assert_eq!(result.exit, Exit::TimedOut);
    assert_eq!(result.stdout, "started\n");
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(gone(&dir.join("child")).await);
}

#[tokio::test]
async fn a_cancel_kills_the_children_too() {
    let dir = dir("cancel");
    let sandbox = LocalSandbox::new(&dir);
    let token = CancellationToken::new();
    let request =
        ExecRequest::shell("sleep 30 & echo $! > child; wait").cancellation(token.clone());
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(300)).await;
        token.cancel();
    });

    let result = sandbox.execute(request, None).await.unwrap();

    assert_eq!(result.exit, Exit::Cancelled);
    assert!(gone(&dir.join("child")).await);
}

#[tokio::test]
async fn dropping_the_call_kills_the_children_too() {
    let dir = dir("drop");
    let sandbox = LocalSandbox::new(&dir);
    let request = ExecRequest::shell("sleep 30 & echo $! > child; wait");

    let abandoned =
        tokio::time::timeout(Duration::from_millis(500), sandbox.execute(request, None)).await;

    assert!(abandoned.is_err());
    assert!(gone(&dir.join("child")).await);
}

#[tokio::test]
async fn a_process_left_in_the_background_neither_hangs_the_call_nor_survives_it() {
    let dir = dir("background");
    let sandbox = LocalSandbox::new(&dir);
    let started = Instant::now();

    let result = sandbox
        .execute(
            ExecRequest::shell("sleep 30 & echo $! > child; echo done"),
            None,
        )
        .await
        .unwrap();

    assert_eq!(
        (result.exit, result.stdout.as_str()),
        (Exit::Code(0), "done\n")
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(gone(&dir.join("child")).await);
}

#[tokio::test]
async fn secrets_in_the_environment_are_not_passed_on() {
    // Cargo sets this for the test process; it is not on the short list.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
    let command = "echo \"${CARGO_MANIFEST_DIR:-unset} ${GIVEN:-unset}\"";
    let sandbox = LocalSandbox::new(dir("env")).env("GIVEN", "yes");

    let clean = sandbox
        .execute(ExecRequest::shell(command), None)
        .await
        .unwrap();
    let all = sandbox
        .inherit_env()
        .execute(ExecRequest::shell(command), None)
        .await
        .unwrap();

    assert_eq!(clean.stdout, "unset yes\n");
    assert!(!all.stdout.starts_with("unset"));
}

#[tokio::test]
async fn files_round_trip_and_bad_paths_say_why() {
    let dir = dir("files");
    let sandbox = LocalSandbox::new(&dir);

    sandbox.write_file("a/b/note.txt", b"hello").await.unwrap();

    assert_eq!(
        sandbox.read_file("a/b/note.txt", 5).await.unwrap(),
        b"hello"
    );
    assert!(matches!(
        sandbox.read_file("a/b/note.txt", 4).await,
        Err(SandboxError::TooLarge { limit: 4, .. })
    ));
    assert!(matches!(
        sandbox.read_file("missing", 10).await,
        Err(SandboxError::NotFound(_))
    ));
    assert!(matches!(
        sandbox.read_file("a", 10).await,
        Err(SandboxError::IsDirectory(_))
    ));
    assert!(matches!(
        sandbox.read_file("/dev/zero", 10).await,
        Err(SandboxError::NotAFile(_))
    ));
    assert!(matches!(
        sandbox.write_file("a", b"x").await,
        Err(SandboxError::IsDirectory(_))
    ));
    let names: Vec<_> = sandbox
        .list_files(".", 100)
        .await
        .unwrap()
        .into_iter()
        .map(|e| (e.name, e.is_dir))
        .collect();
    assert_eq!(names, [("a".to_owned(), true)]);
}
