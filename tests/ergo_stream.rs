use orchard::{
    Client, InferenceEngine, ModelRegistry, ResponseEvent, ResponseOutputItem, ResponsesRequest,
    ResponsesResult,
};
use serde_json::{json, Value};
use std::sync::Arc;

#[tokio::test]
#[ignore = "requires ORCHARD_ERGO_STREAM_FIXTURE from generate_stream_fixture.py"]
async fn scripted_ergo_stream() {
    let path = std::env::var("ORCHARD_ERGO_STREAM_FIXTURE").unwrap();
    assert!(std::path::Path::new(&path).is_dir());
    let _engine = InferenceEngine::new().await.unwrap();
    let registry = Arc::new(ModelRegistry::new().unwrap());
    let client = Client::connect(registry.clone()).await.unwrap();
    registry.ensure_loaded(&path).await.unwrap();
    let mut request = ResponsesRequest::from_text("Hello");
    request.stream = true;
    request.stream_tokens = true;
    request.temperature = Some(0.0);
    request.prefix_cache = Some(false);
    request.reasoning_effort = Some("medium".into());
    request.max_output_tokens = Some(20);
    request.core_tools = vec![
        json!({"type":"function","name":"echo","description":"Return the given value.","parameters":{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}}),
    ];
    let ResponsesResult::Stream { mut events, .. } =
        client.aresponses(&path, request).await.unwrap()
    else {
        panic!("expected a stream")
    };
    let (mut reasoning, mut content, mut generated) = (String::new(), String::new(), String::new());
    let (mut tokens, mut calls) = (Vec::new(), Vec::new());
    let (mut completed, mut done) = (false, false);
    while let Some(event) = events.recv().await {
        match event {
            ResponseEvent::OutputToken(token) => {
                tokens.push(token.token_id);
                generated.push_str(&token.content.unwrap_or_default());
            }
            ResponseEvent::ReasoningDelta(delta) => reasoning.push_str(&delta.delta),
            ResponseEvent::OutputTextDelta(delta) => content.push_str(&delta.delta),
            ResponseEvent::OutputItemDone(item) => {
                if let ResponseOutputItem::FunctionCall(call) = item.item {
                    calls.push(json!({"name": call.name, "arguments":serde_json::from_str::<Value>(&call.arguments).unwrap()}));
                }
            }
            ResponseEvent::ResponseCompleted(_) => completed = true,
            ResponseEvent::Done => {
                done = true;
                break;
            }
            ResponseEvent::Error(err) => panic!("{}", err.error.message),
            _ => {}
        }
    }
    assert!(completed && done);
    let expected: Value =
        serde_json::from_str(include_str!("golden/data/ergo/scripted_stream.json")).unwrap();
    assert_eq!(
        json!({"reasoning":reasoning,"content":content,"generated":generated,"token_ids":tokens,"calls":calls}),
        expected
    );
}
