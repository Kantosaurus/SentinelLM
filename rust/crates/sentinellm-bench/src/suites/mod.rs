pub mod jailbreak;

use crate::harness::TestCase;

pub fn load_suite(name: &str) -> Result<Vec<TestCase>, String> {
    match name {
        "jailbreak" => Ok(jailbreak::load_suite()),
        _ => Err(format!("Unknown suite: {}", name)),
    }
}

pub fn list_suites() -> Vec<&'static str> {
    vec!["jailbreak"]
}
