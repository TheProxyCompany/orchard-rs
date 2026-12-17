use orchard::ChatFormatter;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

#[test]
fn replayed_reasoning_survives_later_turns() {
    let formatter =
        ChatFormatter::from_config(Path::new("."), json!({"model_type":"ergo"})).unwrap();
    let mut history =
        vec![serde_json::from_value(json!({"role":"user","content":"first"})).unwrap()];
    let mut previous = String::new();
    for (thinking, generated) in [
        (true, "notes<ctrl2>one"),
        (false, "two"),
        (true, "more<ctrl2>three"),
    ] {
        let prompt = formatter
            .apply_template_with_tools(&history, true, thinking, None, None, None)
            .unwrap();
        assert!(prompt.starts_with(&previous));
        previous = format!("{prompt}{generated}<ctrl100>");
        history.push(
            serde_json::from_value(
                json!({"role":"agent","generated":generated,"generated_thinking":thinking}),
            )
            .unwrap(),
        );
        history.push(serde_json::from_value(json!({"role":"user","content":"next"})).unwrap());
    }
    assert!(formatter
        .apply_template_with_tools(&history, true, false, None, None, None)
        .unwrap()
        .starts_with(&previous));
}

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Vec<HashMap<String, Value>>,
    tools: Option<Vec<Value>>,
    thinking: bool,
    continuation: bool,
    rendered: String,
    hub_ids: Vec<u32>,
    transformers_ids: Vec<u32>,
}

#[test]
fn released_prompts_and_replayed_tokens() {
    let formatter =
        ChatFormatter::from_config(Path::new("."), json!({"model_type":"ergo"})).unwrap();
    let cases: Vec<Case> =
        serde_json::from_str(include_str!("../profiles/ergo/tests/chat_format.json")).unwrap();
    assert_eq!(cases.len(), 13);
    for case in cases {
        let tools = case.tools.as_deref();
        let prompt = if case.continuation {
            formatter.continue_final_message(&case.messages, case.thinking, tools)
        } else {
            formatter.apply_template_with_tools(
                &case.messages,
                true,
                case.thinking,
                None,
                None,
                tools,
            )
        }
        .unwrap();
        assert_eq!(prompt, case.rendered, "{}", case.name);
        assert_eq!(
            case.hub_ids != case.transformers_ids,
            tools.is_some(),
            "{}",
            case.name
        );
        if !case.continuation {
            let mut history = case.messages;
            history.push(serde_json::from_value(json!({"role":"agent", "generated_thinking":case.thinking, "generated":"sampled", "content":"do not replay"})).unwrap());
            let next = formatter
                .apply_template_with_tools(&history, true, !case.thinking, None, None, tools)
                .unwrap();
            assert!(
                next.starts_with(&format!("{prompt}sampled<ctrl100>")),
                "{}",
                case.name
            );
        }
    }
}
