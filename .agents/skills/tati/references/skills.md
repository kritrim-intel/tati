# Skills

Feature `skills`. `tati::skills::{Skills, Skill, SkillError}`; `Skills` implements `Plugin`.

- `Skills::from_dir(path)` / `Skills::new().skill(Skill::new(name, description, body))?` /
  `.load_dir(path)` / `.with_max_body_bytes(n)` (default 32 KiB, set before adding).
- `SKILL.md`: `---`, plain `key: value` lines (`name`, `description` read, other plain keys
  ignored; lists, indents, block scalars, empty values rejected), `---`, body. Name 1-64 of
  `a-z0-9-_`; description one line, 1-1024.
- Errors: missing dir, directory without SKILL.md, bad header, duplicate, too large, link
  escaping the directory. Files read once at build time.
- Prompt: listing of names and descriptions only (plugin instructions). Tool `skill {name}`
  (names as enum) returns the body; unknown name is an error result listing names. Names loaded
  are in `Context::state["skills_loaded"]`; read with `Skills::loaded(&context)`.
- No skills: no tool, no prompt text. Two `Skills` plugins clash on the plugin name.
- Example `examples/skills.rs`; guide `docs/guide/4-agents/09-skills.md`.
