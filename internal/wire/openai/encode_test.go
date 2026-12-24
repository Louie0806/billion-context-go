package openai

import (
	"encoding/json"
	"testing"

	"billioncontext/internal/jsonkit"
)

func decodeEncodedBody(t *testing.T, body []byte) map[string]jsonkit.RawMessage {
	t.Helper()
	var parsed map[string]jsonkit.RawMessage
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatalf("encoded body is not valid JSON: %v", err)
	}
	return parsed
}

func TestEncodeRequestBodyNonStreamDropsStreamOptions(t *testing.T) {
	raw := map[string]jsonkit.RawMessage{
		"model":          jsonkit.RawMessage(`"deepseek-flash"`),
		"stream_options": jsonkit.RawMessage(`{"include_usage":true}`),
	}
	messages := []OpenAIMessage{{Role: "user", Content: stringContentValue("hi")}}
	body, err := EncodeRequestBody(raw, messages, nil, false)
	if err != nil {
		t.Fatal(err)
	}
	parsed := decodeEncodedBody(t, body)
	if _, ok := parsed["stream_options"]; ok {
		t.Fatalf("non-streaming body kept stream_options: %s", body)
	}
	if string(parsed["stream"]) != "false" {
		t.Fatalf("non-streaming body has stream=%s", parsed["stream"])
	}
	if _, ok := raw["stream_options"]; !ok {
		t.Fatal("encoding must not mutate the caller's raw body")
	}
}

func TestEncodeRequestBodyStreamOptions(t *testing.T) {
	messages := []OpenAIMessage{{Role: "user", Content: stringContentValue("hi")}}

	raw := map[string]jsonkit.RawMessage{"model": jsonkit.RawMessage(`"deepseek-flash"`)}
	body, err := EncodeRequestBody(raw, messages, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	parsed := decodeEncodedBody(t, body)
	if string(parsed["stream"]) != "true" {
		t.Fatalf("streaming body has stream=%s", parsed["stream"])
	}
	if string(parsed["stream_options"]) != `{"include_usage":true}` {
		t.Fatalf("streaming body did not default stream_options: %s", parsed["stream_options"])
	}

	rawWithOptions := map[string]jsonkit.RawMessage{
		"model":          jsonkit.RawMessage(`"deepseek-flash"`),
		"stream_options": jsonkit.RawMessage(`{"include_usage":false}`),
	}
	body, err = EncodeRequestBody(rawWithOptions, messages, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	parsed = decodeEncodedBody(t, body)
	if string(parsed["stream_options"]) != `{"include_usage":false}` {
		t.Fatalf("streaming body overwrote the client's stream_options: %s", parsed["stream_options"])
	}
}
