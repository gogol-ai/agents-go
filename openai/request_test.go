package openai

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func userItem(text string) items.Item { return items.Item{Kind: items.ItemUser, Text: text} }

func mustBuild(t *testing.T, req model.Request) []byte {
	t.Helper()
	b, _, err := buildRequest(req, false)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestBuildPlainRequest(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "gpt-x", Instructions: "Be brief.", Items: []items.Item{userItem("Hi")}})
	assertJSON(t, got, `{"model":"gpt-x","instructions":"Be brief.",
		"input":[{"type":"message","role":"user","content":"Hi"}]}`)
}

func TestBuildRequestOmitsEmptyInstructions(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("Hi")}})
	if field(t, got, "instructions") != nil || field(t, got, "tools") != nil || field(t, got, "tool_choice") != nil {
		t.Fatalf("unexpected fields: %s", got)
	}
}

func TestBuildStructuredRequest(t *testing.T) {
	got := mustBuild(t, model.Request{
		Model:  "m",
		Output: &model.OutputSchema{Name: "weather", Schema: json.RawMessage(`{"type":"object"}`), Strict: true},
	})
	assertJSON(t, field(t, got, "text"), `{"format":{"type":"json_schema","name":"weather","schema":{"type":"object"},"strict":true}}`)
}

func TestBuildToolRequest(t *testing.T) {
	s := model.Settings{
		Temperature:       model.Ptr(0.2),
		TopP:              model.Ptr(0.9),
		MaxOutputTokens:   model.Ptr(300),
		ParallelToolCalls: model.Ptr(false),
		ToolChoice:        model.ToolChoiceRequired,
	}
	got := mustBuild(t, model.Request{
		Model: "m",
		Tools: []model.ToolDefinition{
			{Name: "get_weather", Description: "Weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}}}`)},
			{Name: "transfer_to_b"},
		},
		Settings: s,
	})
	assertJSON(t, got, `{"model":"m","input":[],
		"tools":[
			{"type":"function","name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":false},
			{"type":"function","name":"transfer_to_b","parameters":{"type":"object","properties":{}},"strict":false}],
		"tool_choice":"required","parallel_tool_calls":false,"temperature":0.2,"top_p":0.9,"max_output_tokens":300}`)
}

func TestBuildToolChoices(t *testing.T) {
	cases := []struct {
		choice model.ToolChoice
		want   string
	}{
		{model.ToolChoiceAuto, `"auto"`},
		{model.ToolChoiceNone, `"none"`},
		{model.ToolChoiceTool("get_weather"), `{"type":"function","name":"get_weather"}`},
	}
	for _, c := range cases {
		got := mustBuild(t, model.Request{Model: "m", Tools: []model.ToolDefinition{{Name: "get_weather"}},
			Settings: model.Settings{ToolChoice: c.choice}})
		assertJSON(t, field(t, got, "tool_choice"), c.want)
	}
}

func TestBuildStreamRequest(t *testing.T) {
	b, _, err := buildRequest(model.Request{Model: "m"}, true)
	if err != nil {
		t.Fatal(err)
	}
	assertJSON(t, field(t, b, "stream"), `true`)
}

func TestBuildRequestRejections(t *testing.T) {
	cases := []struct {
		name string
		req  model.Request
		want error
	}{
		{"empty model", model.Request{Model: " "}, ErrInvalidRequest},
		{"frequency penalty", model.Request{Model: "m", Settings: model.Settings{FrequencyPenalty: model.Ptr(0.1)}}, ErrUnsupportedSetting},
		{"presence penalty", model.Request{Model: "m", Settings: model.Settings{PresencePenalty: model.Ptr(0.1)}}, ErrUnsupportedSetting},
		{"unknown item kind", model.Request{Model: "m", Items: []items.Item{{Kind: "image"}}}, ErrInvalidRequest},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, _, err := buildRequest(c.req, false); !errors.Is(err, c.want) {
				t.Fatalf("got %v, want %v", err, c.want)
			}
		})
	}
}

func TestPenaltyFailsBeforeHTTP(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	req := model.Request{Model: "m", Settings: model.Settings{PresencePenalty: model.Ptr(0.5)}}
	if _, err := p.Generate(context.Background(), req); !errors.Is(err, ErrUnsupportedSetting) {
		t.Fatalf("got %v", err)
	}
	for _, err := range p.GenerateStream(context.Background(), req) {
		if !errors.Is(err, ErrUnsupportedSetting) {
			t.Fatalf("stream got %v", err)
		}
	}
	if rec.calls() != 0 {
		t.Fatalf("%d HTTP requests made", rec.calls())
	}
}

func TestHistoryReplay(t *testing.T) {
	reasoning := json.RawMessage(`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"s"}],"encrypted_content":"enc"}`)
	search := json.RawMessage(`{"type":"web_search_call","id":"ws_1","status":"completed"}`)
	list := []items.Item{
		userItem("Weather?"),
		{Kind: items.ItemReasoning, ID: "rs_1", Reasoning: &items.Reasoning{Summary: []string{"s"}, Provider: "openai", Data: reasoning}},
		{Kind: items.ItemProvider, ID: "ws_1", Provider: &items.ProviderItem{Provider: "openai", Type: "web_search_call", Data: search}},
		{Kind: items.ItemToolCall, ID: "fc_1", ToolCall: &items.FunctionCall{ID: "call_1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "call_1", Output: `"sunny"`}},
		{Kind: items.ItemRefusal, ID: "msg_r", Text: "No."},
		{Kind: items.ItemAssistant, ID: "msg_a", Text: "Sunny."},
		{Kind: items.ItemAssistant, Text: "No ID."},
		// Dropped: other or no provider.
		{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Summary: []string{"x"}, Provider: "anthropic", Data: json.RawMessage(`{"sig":"x"}`)}},
		{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Summary: []string{"neutral"}}},
		{Kind: items.ItemProvider, Provider: &items.ProviderItem{Provider: "other", Type: "search", Data: json.RawMessage(`{}`)}},
	}
	got := mustBuild(t, model.Request{Model: "m", Items: list})
	assertJSON(t, field(t, got, "input"), `[
		{"type":"message","role":"user","content":"Weather?"},
		{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"s"}],"encrypted_content":"enc"},
		{"type":"web_search_call","id":"ws_1","status":"completed"},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Oslo\"}"},
		{"type":"function_call_output","call_id":"call_1","output":"\"sunny\""},
		{"type":"message","role":"assistant","id":"msg_r","status":"completed","content":[{"type":"refusal","refusal":"No."}]},
		{"type":"message","role":"assistant","id":"msg_a","status":"completed","content":[{"type":"output_text","text":"Sunny.","annotations":[]}]},
		{"type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"No ID.","annotations":[]}]}
	]`)
}
