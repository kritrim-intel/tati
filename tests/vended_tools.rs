//! Seam: the ready-made file and code tools, called as an agent would call them.
#![cfg(all(feature = "tools", unix))]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::message::{ContentBlock, ToolCall};
use tati::sandbox::{LocalSandbox, Sandbox};
use tati::testing::{MockModel, Turn};
use tati::tool::{ToolContext, ToolOutput, ToolSet};
use tati::vended_tools::{Limits, bash, edit, python_repl, read, shell, write};

fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tati-tools-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tools(dir: &PathBuf, limits: Limits) -> ToolSet {
    let host = LocalSandbox::new(dir);
    let sandbox: Arc<dyn Sandbox> = Arc::new(host.clone());
    let mut tools = ToolSet::new();
    tools.add(read(sandbox.clone(), limits)).unwrap();
    tools.add(write(sandbox.clone())).unwrap();
    tools.add(edit(sandbox.clone(), limits)).unwrap();
    tools.add(shell(sandbox.clone(), limits)).unwrap();
    tools.add(python_repl(sandbox, limits)).unwrap();
    tools.add(bash(host, limits)).unwrap();
    tools
}

async fn call(tools: &ToolSet, name: &str, args: Value) -> ToolOutput {
    let call = ToolCall::new("c", name, args);
    tools.execute(&call, &ToolContext::default()).await
}

#[tokio::test]
async fn write_then_read_then_edit() {
    let dir = dir("files");
    let tools = tools(&dir, Limits::new());

    let wrote = call(
        &tools,
        "write",
        json!({"path": "src/a.txt", "content": "one\ntwo\n"}),
    )
    .await;
    assert_eq!(wrote.content, "Wrote 2 lines to src/a.txt");
    let shown = call(&tools, "read", json!({"path": "src/a.txt"})).await;
    assert_eq!(shown.content, "1\tone\n2\ttwo\n");

    let edited = call(
        &tools,
        "edit",
        json!({"path": "src/a.txt", "old_str": "two", "new_str": "2"}),
    )
    .await;
    assert!(!edited.is_error, "{edited:?}");
    assert_eq!(
        std::fs::read_to_string(dir.join("src/a.txt")).unwrap(),
        "one\n2\n"
    );
}

#[tokio::test]
async fn edit_refuses_text_that_is_missing_or_repeated_and_changes_nothing() {
    let dir = dir("edit");
    std::fs::write(dir.join("a"), "x x").unwrap();
    let tools = tools(&dir, Limits::new());

    for (old, why) in [("y", "is not in"), ("x", "2 times"), ("", "empty")] {
        let args = json!({"path": "a", "old_str": old, "new_str": "z"});
        let output = call(&tools, "edit", args).await;
        assert!(
            output.is_error && output.content.contains(why),
            "{output:?}"
        );
    }
    assert_eq!(std::fs::read_to_string(dir.join("a")).unwrap(), "x x");
}

#[tokio::test]
async fn a_long_file_comes_in_windows() {
    let dir = dir("window");
    let text: String = (1..=10).map(|i| format!("line {i}\n")).collect();
    std::fs::write(dir.join("a"), text).unwrap();
    let tools = tools(&dir, Limits::new().lines(3));

    let first = call(&tools, "read", json!({"path": "a", "limit": 100})).await;
    let later = call(&tools, "read", json!({"path": "a", "offset": 9})).await;
    let past = call(&tools, "read", json!({"path": "a", "offset": 50})).await;

    assert_eq!(
        first.content,
        "1\tline 1\n2\tline 2\n3\tline 3\n[lines 1-3 of 10]"
    );
    assert_eq!(later.content, "9\tline 9\n10\tline 10\n[lines 9-10 of 10]");
    assert!(past.content.contains("past the end"), "{past:?}");
}

#[tokio::test]
async fn one_enormous_line_is_cut_at_a_character() {
    let dir = dir("line");
    std::fs::write(dir.join("a"), "é".repeat(500)).unwrap();
    let tools = tools(&dir, Limits::new().output_bytes(101));

    let output = call(&tools, "read", json!({"path": "a"})).await;

    assert!(output.content.contains("[line cut]"), "{output:?}");
    assert!(output.content.len() < 160, "{}", output.content.len());
}

#[tokio::test]
async fn directories_images_documents_and_bad_files() {
    let dir = dir("kinds");
    std::fs::create_dir(dir.join("sub")).unwrap();
    std::fs::write(dir.join("a.png"), b"\x89PNG\r\n\x1a\nrest").unwrap();
    std::fs::write(dir.join("b.pdf"), b"%PDF-1.7 rest").unwrap();
    std::fs::write(dir.join("fake.png"), b"text").unwrap();
    std::fs::write(dir.join("blob"), [0xff, 0xfe, 0x00]).unwrap();
    let set = tools(&dir, Limits::new());

    let listing = call(&set, "read", json!({"path": "."})).await;
    assert_eq!(listing.content, "a.png\nb.pdf\nblob\nfake.png\nsub/\n");
    let image = call(&set, "read", json!({"path": "a.png"})).await;
    assert!(
        matches!(image.blocks[..], [ContentBlock::Image { .. }]),
        "{image:?}"
    );
    let document = call(&set, "read", json!({"path": "b.pdf"})).await;
    assert!(
        matches!(document.blocks[..], [ContentBlock::Document { .. }]),
        "{document:?}"
    );
    for bad in ["fake.png", "blob", "missing"] {
        let output = call(&set, "read", json!({"path": bad})).await;
        assert!(output.is_error, "{bad}: {output:?}");
    }

    let blind = tools(&dir, Limits::new().media(false));
    let said = call(&blind, "read", json!({"path": "a.png"})).await;
    assert!(
        said.blocks.is_empty() && said.content.contains("not shown"),
        "{said:?}"
    );
}

#[tokio::test]
async fn shell_and_python_report_output_and_failure() {
    let dir = dir("run");
    let tools = tools(&dir, Limits::new());

    let ok = call(&tools, "shell", json!({"command": "echo hi"})).await;
    assert_eq!((ok.is_error, ok.content.as_str()), (false, "hi"));
    let failed = call(&tools, "shell", json!({"command": "echo no >&2; exit 2"})).await;
    assert_eq!(
        (failed.is_error, failed.content.as_str()),
        (true, "exit code 2\nstderr:\nno")
    );
    let slow = call(
        &tools,
        "shell",
        json!({"command": "sleep 9", "timeout_seconds": 1}),
    )
    .await;
    assert!(
        slow.is_error && slow.content.contains("after 1 seconds"),
        "{slow:?}"
    );
    let python = call(
        &tools,
        "python_repl",
        json!({"code": "x = 6\nprint(x * 7)"}),
    )
    .await;
    assert_eq!((python.is_error, python.content.as_str()), (false, "42"));
}

#[tokio::test]
async fn bash_keeps_its_state_between_calls() {
    let dir = dir("bash");
    std::fs::create_dir(dir.join("sub")).unwrap();
    let tools = tools(&dir, Limits::new());
    let run = |command: &str| json!({"command": command});

    call(&tools, "bash", run("cd sub; export NAME=tati")).await;
    let kept = call(&tools, "bash", run("basename \"$PWD\"; echo $NAME")).await;
    assert_eq!(kept.content, "sub\ntati");

    let failed = call(&tools, "bash", run("printf partial; false")).await;
    assert_eq!(
        (failed.is_error, failed.content.as_str()),
        (true, "exit code 1\npartial")
    );
    // A broken command, and one that wants input, leave the session usable.
    assert!(call(&tools, "bash", run("echo 'open")).await.is_error);
    assert_eq!(
        call(&tools, "bash", run("cat; echo $NAME")).await.content,
        "tati"
    );

    let ended = call(&tools, "bash", run("exit 7")).await;
    assert!(ended.content.contains("exited with code 7"), "{ended:?}");
    let anew = call(&tools, "bash", run("echo ${NAME:-gone}")).await;
    assert_eq!(anew.content, "gone");

    call(&tools, "bash", run("export NAME=back")).await;
    let restarted = call(
        &tools,
        "bash",
        json!({"restart": true, "command": "echo ${NAME:-gone}"}),
    )
    .await;
    assert_eq!(restarted.content, "gone");
}

#[tokio::test]
async fn a_bash_timeout_ends_the_session_and_the_next_call_works() {
    let dir = dir("bash-timeout");
    let tools = tools(&dir, Limits::new());
    let started = Instant::now();

    let slow = call(
        &tools,
        "bash",
        json!({"command": "sleep 20", "timeout_seconds": 1}),
    )
    .await;

    assert!(
        slow.is_error && slow.content.contains("session was ended"),
        "{slow:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(8));
    let next = call(&tools, "bash", json!({"command": "echo ok"})).await;
    assert_eq!(next.content, "ok");
}

#[tokio::test]
async fn long_output_is_bounded() {
    let dir = dir("bounded");
    let tools = tools(&dir, Limits::new().output_bytes(200));

    for name in ["shell", "bash"] {
        let output = call(&tools, name, json!({"command": "seq 100000"})).await;
        assert!(output.content.starts_with("1\n2\n"), "{output:?}");
        assert!(output.content.ends_with("100000"), "{output:?}");
        assert!(
            output.content.len() < 300,
            "{name}: {}",
            output.content.len()
        );
    }
}

#[tokio::test]
async fn an_agent_uses_the_tools() {
    let dir = dir("agent");
    let sandbox: Arc<dyn Sandbox> = Arc::new(LocalSandbox::new(&dir));
    let turn =
        |id: &str, name: &str, args: Value| Turn::tool_calls(vec![ToolCall::new(id, name, args)]);
    let model = Arc::new(MockModel::new([
        turn(
            "1",
            "write",
            json!({"path": "n.py", "content": "print(2 + 3)\n"}),
        ),
        turn("2", "shell", json!({"command": "python3 n.py"})),
        Turn::text("five"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Use the tools.")
        .tool(write(sandbox.clone()))
        .tool(shell(sandbox, Limits::new()))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "five");
    let results: Vec<_> = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, tati::message::Message::Tool { .. }))
        .map(|m| m.content().to_owned())
        .collect();
    assert_eq!(results, ["Wrote 1 line to n.py", "5"]);
}

#[tokio::test]
async fn two_edits_of_one_file_at_once_both_land() {
    let dir = dir("race");
    let body: String = (0..200).map(|i| format!("line {i};\n")).collect();
    std::fs::write(dir.join("a"), body).unwrap();
    let tools = tools(&dir, Limits::new());
    let change = |old: &str| json!({"path": "a", "old_str": old, "new_str": "changed;"});

    for _ in 0..20 {
        std::fs::write(dir.join("a"), "one;\ntwo;\n").unwrap();
        let (a, b) = tokio::join!(
            call(&tools, "edit", change("one;")),
            call(&tools, "edit", change("two;"))
        );
        assert!(!a.is_error && !b.is_error, "{a:?} {b:?}");
        let text = std::fs::read_to_string(dir.join("a")).unwrap();
        assert_eq!(text, "changed;\nchanged;\n");
    }
}

#[tokio::test]
async fn tracing_in_bash_does_not_confuse_where_output_ends() {
    let dir = dir("trace");
    let tools = tools(&dir, Limits::new());
    let run = |command: &str| json!({"command": command});

    call(&tools, "bash", run("set -xv")).await;
    let first = call(&tools, "bash", run("echo first")).await;
    let second = call(&tools, "bash", run("echo second")).await;

    assert!(
        !first.is_error && first.content.starts_with("first"),
        "{first:?}"
    );
    assert!(
        !second.is_error && second.content.starts_with("second"),
        "{second:?}"
    );
    assert!(!second.content.contains("echo first"), "{second:?}");
}

#[tokio::test]
async fn a_shell_that_exits_leaving_a_job_is_noticed_at_once() {
    let dir = dir("orphan");
    let tools = tools(&dir, Limits::new());
    let started = Instant::now();

    let output = call(
        &tools,
        "bash",
        json!({"command": "sleep 30 & exit 4", "timeout_seconds": 20}),
    )
    .await;

    assert!(output.content.contains("exited with code 4"), "{output:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn a_huge_directory_is_listed_in_part() {
    let dir = dir("many");
    for i in 0..30 {
        std::fs::write(dir.join(format!("f{i:02}")), "").unwrap();
    }
    let sandbox = LocalSandbox::new(&dir);
    assert_eq!(sandbox.list_files(".", 5).await.unwrap().len(), 5);
    let tools = tools(&dir, Limits::new().lines(5));

    let output = call(&tools, "read", json!({"path": "."})).await;

    assert!(
        output.content.ends_with("[more entries not shown]\n"),
        "{output:?}"
    );
    assert_eq!(output.content.lines().count(), 6);
}
