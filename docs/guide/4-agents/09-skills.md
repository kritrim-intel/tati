# Skills

Feature `skills` (no dependencies). Run `examples/skills.rs` from the repository checkout. The sample skills are excluded from crates.io packages.

A skill is a directory with a `SKILL.md`: a name, a description and instructions. `Skills` is a
[plugin](08-extension-points.md). The system prompt lists only each skill's name and
description. A `skill` tool returns one body when the model asks for it, so a dozen procedures
cost a dozen lines until one is needed. That matters on a small context window.

```text
skills/
  release/SKILL.md
  triage/SKILL.md
```

```markdown
---
name: release
description: How to write release notes
---
Write release notes in the past tense. Start with the user-visible change.
```

```rust
let skills = Skills::from_dir("skills")?;
let agent = Agent::builder("writer", model)
    .instructions("You help with project chores.")
    .plugin(skills)
    .build()?;
```

You can also build skills in code, for tests or embedded text:
`Skills::new().skill(Skill::new("release", "How to write release notes", "..."))?`.

## The file format

Between the two `---` lines only plain `key: value` lines are accepted. `name` and `description`
are read; other plain lines (such as `license: MIT`) are ignored. Values may be in single or
double quotes. Anything that needs a real YAML parser is an error, not a guess: indented lines,
lists, `key:` with the value on the next lines, block scalars (`|`, `>`) and flow values (`[`, `{`).

- `name`: 1 to 64 characters of `a-z`, `0-9`, `-`, `_`. It is what the model loads by.
- `description`: one line, 1 to 1024 characters. Write it so the model can tell when to use it.

## Loading rules

Files are read once, when `Skills` is built, so the tool does no I/O and a change on disk needs
a new `Skills`. Each of these is an error naming the file or skill: a missing directory, a skill
directory without `SKILL.md`, a bad header, a duplicate name, a body over the limit (32 KiB by
default; `Skills::new().with_max_body_bytes(n).load_dir(path)` changes it), and a `SKILL.md` that
is a link leading outside the skills directory. A repeated `name` or `description`, a description with a line break or other control
character, and a `SKILL.md` that is not a regular file or not UTF-8 are errors too. Plain files
and hidden entries in the directory are skipped. The header may take up to 8 KiB besides the
body. A key is letters, digits, `-` and `_`. Blank lines after the header are dropped from the body; its first line keeps its indentation. The check that a file stays inside the directory is made when it is loaded: it does not
defend against someone changing the directory while it is read, so keep it writable only by
people you trust.

## What the model sees and what is kept

- The prompt gets a short paragraph and one line per skill, appended to your instructions and
  counted by a `ContextPolicy` like any plugin text.
- `skill {name}` has the names as an enum. It answers with the body, labelled with the name. An
  unknown name is an error result that lists the valid names. Asking again returns the body again,
  which is what you want once a long run has trimmed the first answer.
- The names loaded are kept in `Context::state["skills_loaded"]`, in load order without repeats,
  so a saved session or a resumed pause keeps them. Read them with `Skills::loaded(&context)`,
  for example to show them in a UI.

A skill's body is instructions you wrote, so it is returned as the tool result without being
fenced as data. Do not point `Skills` at a directory whose files others can write.

## Not here

Running a skill's scripts (use the sandbox tools), reading other files of a skill, reloading
from disk during a run, and nested skills.
