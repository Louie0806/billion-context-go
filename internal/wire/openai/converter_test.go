package openai

import (
	"reflect"
	"testing"
)

func TestCoreConverterIncrementalMatchesFull(t *testing.T) {
	reasoning := "thinking"
	assistant := OpenAIMessage{
		Role:             "assistant",
		Content:          stringContentValue("answer"),
		ReasoningContent: &reasoning,
		ToolCalls: []OpenAIToolCall{{
			ID:   "call_1",
			Type: "function",
			Function: OpenAIToolCallFunction{
				Name:      "bash",
				Arguments: `{"cmd":"ls"}`,
			},
		}},
	}
	prefix := []OpenAIMessage{
		{Role: "system", Content: stringContentValue("system prompt")},
		{Role: "user", Content: stringContentValue("first")},
		assistant,
		{Role: "tool", Content: stringContentValue("output"), ToolCallID: "call_1", Name: "bash"},
		{Role: "user", Content: stringContentValue("first")}, // duplicate content exercises cluster suffixes
	}
	tail := []OpenAIMessage{
		{Role: "assistant", Content: stringContentValue("answer")},
		{Role: "user", Content: partsContentValue([]OpenAIContentPart{
			textContentPart("look"),
			textContentPart("here"),
		})},
		{Role: "tool", Content: stringContentValue("output"), ToolCallID: "missing_name"},
	}
	fullBody := &OpenAIRequestBody{Model: "test", Messages: append(append([]OpenAIMessage(nil), prefix...), tail...)}
	full := OpenAIToCore(fullBody)

	prefixBody := &OpenAIRequestBody{Model: "test", Messages: prefix}
	converter := NewCoreConverter()
	prefixMsgs := converter.ConvertRange(prefixBody, 0)

	tailBody := &OpenAIRequestBody{Model: "test", Messages: fullBody.Messages}
	continued := converter.Clone()
	tailMsgs := continued.ConvertRange(tailBody, len(prefix))
	got := append(append([]BiliMessage(nil), prefixMsgs...), tailMsgs...)

	if !reflect.DeepEqual(got, full.Msgs) {
		t.Fatalf("incremental conversion differs from full conversion")
	}
	if continued.SystemText() != full.SystemText {
		t.Fatalf("system text = %q, want %q", continued.SystemText(), full.SystemText)
	}
}
