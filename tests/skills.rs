//! Seam: `Agent::run` with the `Skills` plugin over real temporary directories.
#![cfg(feature = "skills")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, AgentBuildError, Context};
use tati::message::{Message, ToolCall};
use tati::session::{FileSessionStore, Session, SessionId};
use tati::skills::{Skill, SkillError, Skills};
use tati::testing::{MockModel, Turn};

fn dir(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("tati-skills-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn skill_file(root: &Path, folder: &str, text: &str) {
    fs::create_dir_all(root.join(folder)).unwrap();
    fs::write(root.join(folder).join("SKILL.md"), text).unwrap();
}

fn plain(name: &str, description: &str, body: &str) -> String {
    format!("---\nname: {name}\ndescription: {description}\n---\n{body}\n")
}

fn error(root: &Path) -> String {
    Skills::from_dir(root).expect_err("an error").to_string()
}

#[test]
fn skills_are_found_in_name_order_and_read_plainly() {
    let root = dir("discover");
    skill_file(&root, "b", &plain("beta", "Second one", "Do B."));
    skill_file(
        &root,
        "a",
        "---\nname: \"alpha\"\ndescription: 'First one'\nlicense: MIT\n---\n\nDo A.\n",
    );
    fs::write(root.join("notes.txt"), "not a skill").unwrap();
    fs::create_dir_all(root.join(".git")).unwrap();

    let skills = Skills::from_dir(&root).unwrap();
    let list: Vec<_> = skills
        .list()
        .iter()
        .map(|s| (s.name(), s.description(), s.body()))
        .collect();
    assert_eq!(
        list,
        [
            ("alpha", "First one", "Do A."),
            ("beta", "Second one", "Do B.")
        ]
    );
}

#[test]
fn problems_with_files_are_errors() {
    let root = dir("errors");
    assert!(Skills::from_dir(root.join("missing")).is_err());

    fs::create_dir_all(root.join("empty")).unwrap();
    assert!(error(&root).contains("no SKILL.md"));
    fs::remove_dir_all(root.join("empty")).unwrap();

    for (text, wanted) in [
        ("no header", "must start with"),
        ("---\nname: x\ndescription: y\n", "closing"),
        ("---\nname: x\n---\n", "missing `description`"),
        ("---\ndescription: y\n---\n", "missing `name`"),
        (
            "---\nname: x\ndescription: |\n  long\n---\n",
            "not plain text",
        ),
        (
            "---\nname: x\ndescription: y\ntags:\n  - a\n---\n",
            "no value on its line",
        ),
        (
            "---\nname: x\n  nested: 1\ndescription: y\n---\n",
            "plain `key: value`",
        ),
        ("---\nname: \"x\ndescription: y\n---\n", "quoted"),
        ("---\nname: Bad Name\ndescription: y\n---\n", "may only use"),
        (
            "---\nname: a\nname: b\ndescription: y\n---\n",
            "given twice",
        ),
        (
            "---\nname: a\ndescription: y\ndescription: z\n---\n",
            "given twice",
        ),
        (
            "---\nname: a\ndescription: y\n: v\n---\n",
            "not a plain key",
        ),
        (
            "---\nname: a\ndescription: y\ntwo words: v\n---\n",
            "not a plain key",
        ),
        (
            "---\nname: a\ndescription: tab\t\n---\n",
            "control characters",
        ),
        (
            "---\nname: a\ndescription: one\u{2028}two\n---\n",
            "one line",
        ),
    ] {
        let case = dir("errors-case");
        skill_file(&case, "s", text);
        let message = error(&case);
        assert!(message.contains(wanted), "{text:?} gave {message}");
    }
}

#[test]
fn crlf_bom_and_multibyte_text_keep_the_whole_body() {
    let root = dir("crlf");
    let text = "\u{feff}---\r\nname: caf\r\ndescription: Café ☕ notes\r\n---\r\nFirst line é\r\n---\r\nafter a rule\r\n";
    skill_file(&root, "s", text);
    let skills = Skills::from_dir(&root).unwrap();
    assert_eq!(skills.list()[0].description(), "Café ☕ notes");
    assert_eq!(
        skills.list()[0].body(),
        "First line é\r\n---\r\nafter a rule"
    );
}

#[cfg(unix)]
#[test]
fn a_special_file_named_skill_md_is_refused_not_waited_on() {
    let root = dir("fifo");
    fs::create_dir_all(root.join("s")).unwrap();
    let made = std::process::Command::new("mkfifo")
        .arg(root.join("s/SKILL.md"))
        .status();
    assert!(
        matches!(made, Ok(status) if status.success()),
        "mkfifo failed"
    );
    assert!(Skills::from_dir(&root).is_err());
}

#[test]
fn a_long_header_is_refused_and_body_indentation_is_kept() {
    let root = dir("header");
    let padding = "\n".repeat(9_000);
    skill_file(
        &root,
        "s",
        &format!("---\nname: s\ndescription: d\n{padding}---\nbody\n"),
    );
    assert!(error(&root).contains("header is longer"));

    let case = dir("indent");
    skill_file(&case, "s", &plain("s", "d", "\n    code first\nthen text"));
    let skills = Skills::from_dir(&case).unwrap();
    assert_eq!(skills.list()[0].body(), "    code first\nthen text");
}

#[test]
fn a_huge_body_limit_does_not_overflow() {
    let root = dir("huge");
    skill_file(&root, "s", &plain("s", "d", "body"));
    let skills = Skills::new()
        .with_max_body_bytes(usize::MAX)
        .load_dir(&root);
    assert!(skills.is_ok());
}

#[test]
fn duplicate_names_are_an_error() {
    let root = dir("dup");
    skill_file(&root, "a", &plain("same", "One", "A"));
    skill_file(&root, "b", &plain("same", "Two", "B"));
    assert!(matches!(
        Skills::from_dir(&root),
        Err(SkillError::Duplicate(name)) if name == "same"
    ));
    let built = Skills::new()
        .skill(Skill::new("x", "d", "b"))
        .unwrap()
        .skill(Skill::new("x", "d", "b"));
    assert!(matches!(built, Err(SkillError::Duplicate(_))));
}

#[test]
fn an_oversized_body_is_an_error() {
    let root = dir("big");
    skill_file(&root, "s", &plain("s", "d", &"x".repeat(2_000)));
    let result = Skills::new().with_max_body_bytes(1_000).load_dir(&root);
    assert!(
        matches!(result, Err(SkillError::TooLarge { .. })),
        "{result:?}"
    );
    // A file far above the limit is refused before it is read.
    skill_file(&root, "s", &plain("s", "d", &"x".repeat(200_000)));
    assert!(matches!(
        Skills::new().with_max_body_bytes(1_000).load_dir(&root),
        Err(SkillError::TooLarge { .. })
    ));
    assert!(
        Skills::new()
            .skill(Skill::new("s", "d", "x".repeat(40_000)))
            .is_err()
    );
}

#[cfg(unix)]
#[test]
fn a_link_out_of_the_directory_is_an_error() {
    let outside = dir("outside");
    fs::write(outside.join("secret.md"), plain("stolen", "d", "secret")).unwrap();
    let root = dir("escape");
    fs::create_dir_all(root.join("s")).unwrap();
    std::os::unix::fs::symlink(outside.join("secret.md"), root.join("s/SKILL.md")).unwrap();
    assert!(matches!(
        Skills::from_dir(&root),
        Err(SkillError::Escapes(_))
    ));
}

fn skills() -> Skills {
    Skills::new()
        .skill(Skill::new(
            "release",
            "How to write release notes",
            "Use past tense.",
        ))
        .unwrap()
        .skill(Skill::new(
            "triage",
            "How to triage a bug",
            "Ask for a reproduction.",
        ))
        .unwrap()
}

fn load(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, "skill", json!({ "name": name }))
}

#[tokio::test]
async fn the_prompt_lists_names_only_and_a_call_loads_one_body() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![load("c1", "release")]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .plugin(skills())
        .build()
        .unwrap();
    let response = agent.run("write notes", Context::new()).await.unwrap();

    let first = &model.requests()[0];
    let system = first.messages[0].content();
    assert!(system.starts_with("Be brief."), "{system}");
    assert!(system.contains("- release: How to write release notes"));
    assert!(system.contains("- triage: How to triage a bug"));
    assert!(!system.contains("past tense"), "a body is in the prompt");
    let tool = first.tools.iter().find(|t| t.name == "skill").unwrap();
    assert_eq!(
        tool.parameters["properties"]["name"]["enum"],
        json!(["release", "triage"])
    );

    let result = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert!(result.content().contains("Use past tense."));
    assert!(!result.content().contains("reproduction"));
    assert_eq!(Skills::loaded(&response.context), ["release"]);
}

#[tokio::test]
async fn loading_twice_answers_again_and_records_once() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![load("c1", "triage")]),
        Turn::tool_calls(vec![load("c2", "triage"), load("c3", "release")]),
        Turn::text("done"),
    ]));
    let response = Agent::builder("helper", model)
        .instructions("Be brief.")
        .plugin(skills())
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    let bodies = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }) && m.content().contains("reproduction"))
        .count();
    assert_eq!(bodies, 2);
    assert_eq!(Skills::loaded(&response.context), ["triage", "release"]);
}

#[tokio::test]
async fn an_unknown_name_is_an_error_result_listing_the_names() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![load("c1", "nope")]),
        Turn::text("done"),
    ]));
    // The schema's enum already refuses it; the answer still names what exists.
    let response = Agent::builder("helper", model)
        .instructions("Be brief.")
        .plugin(skills())
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    let result = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { is_error: true, .. }))
        .expect("an error result");
    assert!(result.content().contains("release") && result.content().contains("triage"));
    assert!(Skills::loaded(&response.context).is_empty());
}

#[tokio::test]
async fn loaded_skills_survive_a_saved_session() {
    let root = dir("session");
    let store = Arc::new(FileSessionStore::new(&root));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![load("c1", "release")]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("helper", model)
        .instructions("Be brief.")
        .plugin(skills())
        .build()
        .unwrap();
    let mut session = Session::fresh(store.clone(), SessionId::new("chat").unwrap());
    session.run(&agent, "go").await.unwrap();

    let resumed = Session::resume(store, SessionId::new("chat").unwrap())
        .await
        .unwrap();
    assert_eq!(Skills::loaded(resumed.context()), ["release"]);
}

#[tokio::test]
async fn no_skills_add_nothing_and_two_skill_plugins_clash() {
    let model = Arc::new(MockModel::from_texts(["x"]));
    Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .plugin(Skills::new())
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    let request = &model.requests()[0];
    assert!(request.tools.is_empty());
    assert_eq!(request.messages[0].content(), "Be brief.");

    let clash = Agent::builder("helper", Arc::new(MockModel::from_texts(["x"])))
        .instructions("Be brief.")
        .plugin(skills())
        .plugin(skills())
        .build();
    assert!(matches!(clash, Err(AgentBuildError::Plugin { .. })));
}
