use tati::{
    Result,
    agent::Agent,
    model::EchoModel,
    workflow::{Step, Workflow},
};

struct Upper;

impl Step for Upper {
    fn name(&self) -> &str {
        "upper"
    }
    fn run(&self, input: &str) -> Result<String> {
        Ok(input.to_uppercase())
    }
}

#[test]
fn agent_runs_one_turn() {
    let agent = Agent::new("echo", EchoModel).with_instructions("be brief");
    assert_eq!(agent.run("hello").unwrap(), "hello");
}

#[test]
fn workflow_chains_steps() {
    let wf = Workflow::new().then(Upper).then(Upper);
    assert_eq!(wf.run("tati").unwrap(), "TATI");
}
