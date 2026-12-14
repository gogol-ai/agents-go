package openai

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func chatBody(t *testing.T, req model.Request) []byte {
	t.Helper()
	b, err := buildChatRequest(req, false)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func user(text string) items.Item { return items.Item{Kind: items.ItemUser, Text: text} }

func assistant(text string) items.Item {
	return items.Item{Kind: items.ItemAssistant, Text: text}
}

func toolCall(id, name, args string) items.Item {
	return items.Item{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}}
}

func toolResult(id, out string) items.Item {
	return items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: id, Output: out}}
}

func TestChatRequestMessages(t *testing.T) {
	reasoning := items.Item{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Provider: "openai",
		Data: json.RawMessage(`{"type":"reasoning","id":"rs_1","summary":[]}`)}}
	webSearch := items.Item{Kind: items.ItemProvider, Provider: &items.ProviderItem{Provider: "openai",
		Type: "web_search_call", Data: json.RawMessage(`{"type":"web_search_call","id":"ws_1"}`)}}
	cases := []struct {
		name         string
		instructions string
		items        []items.Item
		want         string
	}{
		{"instructions and one user message", "Be brief", []items.Item{user("Hi")},
			`[{"role":"system","content":"Be brief"},{"role":"user","content":"Hi"}]`},
		{"no instructions", "", []items.Item{user("Hi")},
			`[{"role":"user","content":"Hi"}]`},
		{"two parallel calls", "", []items.Item{user("Hi"), toolCall("c1", "a", `{"x":1}`), toolCall("c2", "b", `{}`),
			toolResult("c1", "one"), toolResult("c2", "two")},
			`[{"role":"user","content":"Hi"},
			  {"role":"assistant","tool_calls":[
			    {"id":"c1","type":"function","function":{"name":"a","arguments":"{\"x\":1}"}},
			    {"id":"c2","type":"function","function":{"name":"b","arguments":"{}"}}]},
			  {"role":"tool","tool_call_id":"c1","content":"one"},
			  {"role":"tool","tool_call_id":"c2","content":"two"}]`},
		{"text before a call", "", []items.Item{assistant("Let me check."), toolCall("c1", "a", `{}`), toolResult("c1", "ok")},
			`[{"role":"assistant","content":"Let me check.","tool_calls":[{"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}}]},
			  {"role":"tool","tool_call_id":"c1","content":"ok"}]`},
		{"handoff in history", "", []items.Item{user("Hi"), toolCall("h1", "transfer_to_billing", `{}`),
			toolResult("h1", `{"assistant":"Billing"}`), assistant("Billing here.")},
			`[{"role":"user","content":"Hi"},
			  {"role":"assistant","tool_calls":[{"id":"h1","type":"function","function":{"name":"transfer_to_billing","arguments":"{}"}}]},
			  {"role":"tool","tool_call_id":"h1","content":"{\"assistant\":\"Billing\"}"},
			  {"role":"assistant","content":"Billing here."}]`},
		{"history from the Responses provider", "", []items.Item{user("Hi"), reasoning, webSearch, assistant("Found it.")},
			`[{"role":"user","content":"Hi"},{"role":"assistant","content":"Found it."}]`},
		{"dropped items do not break a group", "", []items.Item{toolCall("c1", "a", `{}`), reasoning, toolCall("c2", "a", `{}`)},
			`[{"role":"assistant","tool_calls":[
			    {"id":"c1","type":"function","function":{"name":"a","arguments":"{}"}},
			    {"id":"c2","type":"function","function":{"name":"a","arguments":"{}"}}]}]`},
		{"annotated answer with an ID", "", []items.Item{{Kind: items.ItemAssistant, ID: "msg_1", Text: "See [1].",
			Annotations: []items.Annotation{{Kind: items.AnnotationURLCitation, Provider: "openai", Start: 4, End: 7,
				URL: "https://example.com", Data: json.RawMessage(`{"type":"url_citation"}`)}}}},
			`[{"role":"assistant","content":"See [1]."}]`},
		{"refusal", "", []items.Item{user("Hi"), {Kind: items.ItemRefusal, ID: "msg_2", Text: "No."}},
			`[{"role":"user","content":"Hi"},{"role":"assistant","refusal":"No."}]`},
		{"two assistant texts stay apart", "", []items.Item{assistant("a"), assistant("b")},
			`[{"role":"assistant","content":"a"},{"role":"assistant","content":"b"}]`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			body := chatBody(t, model.Request{Model: "m", Instructions: c.instructions, Items: c.items})
			assertJSON(t, field(t, body, "messages"), c.want)
			if string(field(t, body, "model")) != `"m"` {
				t.Fatalf("model %s", field(t, body, "model"))
			}
		})
	}
}

func TestChatRequestRejections(t *testing.T) {
	cases := []struct {
		name string
		req  model.Request
	}{
		{"missing model", model.Request{Model: " "}},
		{"unknown item kind", model.Request{Model: "m", Items: []items.Item{{Kind: "audio"}}}},
		{"call without call", model.Request{Model: "m", Items: []items.Item{{Kind: items.ItemToolCall}}}},
		{"result without result", model.Request{Model: "m", Items: []items.Item{{Kind: items.ItemToolResult}}}},
		{"hosted tool", model.Request{Model: "m", HostedTools: []model.HostedTool{{Provider: "openai", Type: "web_search"}}}},
		{"previous response ID", model.Request{Model: "m", PreviousResponseID: "resp_1"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			srv, rec := serveJSON(t, "chat_text.json")
			p, _ := newChatTestProvider(t, srv)
			if _, err := p.Generate(context.Background(), c.req); !errors.Is(err, ErrInvalidRequest) {
				t.Fatalf("got %v, want ErrInvalidRequest", err)
			}
			for _, err := range p.GenerateStream(context.Background(), c.req) {
				if !errors.Is(err, ErrInvalidRequest) {
					t.Fatalf("stream got %v, want ErrInvalidRequest", err)
				}
			}
			if rec.calls() != 0 {
				t.Fatalf("%d HTTP requests", rec.calls())
			}
		})
	}
}

func TestChatRequestTools(t *testing.T) {
	tools := []model.ToolDefinition{
		{Name: "lookup", Description: "Look up", Parameters: json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}}}`)},
		{Name: "noargs"},
	}
	body := chatBody(t, model.Request{Model: "m", Tools: tools, Settings: model.Settings{
		ToolChoice: model.ToolChoiceTool("lookup"), ParallelToolCalls: model.Ptr(false)}})
	assertJSON(t, field(t, body, "tools"), `[
		{"type":"function","function":{"name":"lookup","description":"Look up","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}},
		{"type":"function","function":{"name":"noargs","parameters":{"type":"object","properties":{}}}}]`)
	assertJSON(t, field(t, body, "tool_choice"), `{"type":"function","function":{"name":"lookup"}}`)
	assertJSON(t, field(t, body, "parallel_tool_calls"), `false`)

	for choice, want := range map[model.ToolChoice]string{
		model.ToolChoiceAuto: `"auto"`, model.ToolChoiceRequired: `"required"`, model.ToolChoiceNone: `"none"`,
	} {
		b := chatBody(t, model.Request{Model: "m", Tools: tools, Settings: model.Settings{ToolChoice: choice}})
		assertJSON(t, field(t, b, "tool_choice"), want)
	}

	// Parallel calls disabled without tools: neither field is sent.
	b := chatBody(t, model.Request{Model: "m", Settings: model.Settings{ParallelToolCalls: model.Ptr(false)}})
	for _, k := range []string{"tools", "parallel_tool_calls", "tool_choice"} {
		if field(t, b, k) != nil {
			t.Fatalf("%s sent without tools: %s", k, b)
		}
	}
}

func TestChatRequestSettings(t *testing.T) {
	b := chatBody(t, model.Request{Model: "m"})
	assertJSON(t, b, `{"model":"m","messages":[]}`)

	b = chatBody(t, model.Request{Model: "m", Settings: model.Settings{
		Temperature: model.Ptr(0.2), TopP: model.Ptr(0.9), FrequencyPenalty: model.Ptr(0.5),
		PresencePenalty: model.Ptr(-0.5), MaxOutputTokens: model.Ptr(200)}})
	assertJSON(t, b, `{"model":"m","messages":[],"temperature":0.2,"top_p":0.9,"frequency_penalty":0.5,
		"presence_penalty":-0.5,"max_completion_tokens":200}`)

	b = chatBody(t, model.Request{Model: "m", Output: &model.OutputSchema{Name: "answer",
		Schema: json.RawMessage(`{"type":"object"}`), Strict: true}})
	assertJSON(t, field(t, b, "response_format"),
		`{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"},"strict":true}}`)

	s, err := buildChatRequest(model.Request{Model: "m"}, true)
	if err != nil {
		t.Fatal(err)
	}
	assertJSON(t, s, `{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":true}}`)
}

func TestChatRequestOpenAISettings(t *testing.T) {
	settings := Settings{ReasoningEffort: ReasoningEffortLow, Verbosity: VerbosityHigh, Store: model.Ptr(false),
		Metadata: map[string]string{"k": "v"}, PromptCacheKey: "pc", ServiceTier: ServiceTierFlex,
		SafetyIdentifier: "user-1"}.Apply(model.Settings{})
	b := chatBody(t, model.Request{Model: "m", Settings: settings})
	assertJSON(t, b, `{"model":"m","messages":[],"reasoning_effort":"low","verbosity":"high","store":false,
		"metadata":{"k":"v"},"prompt_cache_key":"pc","service_tier":"flex","safety_identifier":"user-1"}`)

	// Pass-through, the legacy limit field, and null unsetting.
	b = chatBody(t, model.Request{Model: "m", Settings: model.Settings{Extra: map[string]json.RawMessage{
		"top_k": json.RawMessage(`40`), "max_tokens": json.RawMessage(`100`),
		KeyInclude: json.RawMessage(`null`), KeyReasoningSummary: json.RawMessage(` null `), KeyStore: json.RawMessage(`null`)}}})
	assertJSON(t, b, `{"model":"m","messages":[],"top_k":40,"max_tokens":100}`)
}

func TestChatRequestUnsupportedSettings(t *testing.T) {
	cases := map[string]model.Settings{
		"reasoning summary": Settings{ReasoningSummary: ReasoningSummaryAuto}.Apply(model.Settings{}),
		"truncation":        Settings{Truncation: TruncationAuto}.Apply(model.Settings{}),
		"include":           Settings{Include: []string{IncludeReasoningEncryptedContent}}.Apply(model.Settings{}),
		"wrong type":        {Extra: map[string]json.RawMessage{KeyStore: json.RawMessage(`"no"`)}},
	}
	for _, k := range []string{"n", "messages", "stream", "stream_options", "functions", "function_call",
		"max_completion_tokens", "response_format", "model"} {
		cases["reserved "+k] = model.Settings{Extra: map[string]json.RawMessage{k: json.RawMessage(`1`)}}
	}
	for name, s := range cases {
		t.Run(name, func(t *testing.T) {
			srv, rec := serveJSON(t, "chat_text.json")
			p, _ := newChatTestProvider(t, srv)
			_, err := p.Generate(context.Background(), model.Request{Model: "m", Settings: s})
			if !errors.Is(err, ErrUnsupportedSetting) {
				t.Fatalf("got %v, want ErrUnsupportedSetting", err)
			}
			if rec.calls() != 0 {
				t.Fatalf("%d HTTP requests", rec.calls())
			}
		})
	}
}

func TestChatRequestContentParts(t *testing.T) {
	msg := func(text string, parts ...items.ContentPart) model.Request {
		return model.Request{Model: "m", Items: []items.Item{{Kind: items.ItemUser, Text: text,
			Content: &items.UserContent{Parts: parts}}}}
	}
	b := chatBody(t, msg("What is this?", items.ImageURL("https://example.com/cat.png")))
	assertJSON(t, field(t, b, "messages"), `[{"role":"user","content":[
		{"type":"text","text":"What is this?"},
		{"type":"image_url","image_url":{"url":"https://example.com/cat.png","detail":"auto"}}]}]`)

	high := items.ImageData("image/png", []byte{1, 2, 3})
	high.Detail = items.DetailHigh
	b = chatBody(t, msg("", high, items.FileData("report.pdf", "application/pdf", []byte("%PDF")), items.FileID("file_9")))
	assertJSON(t, field(t, b, "messages"), `[{"role":"user","content":[
		{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"high"}},
		{"type":"file","file":{"file_data":"data:application/pdf;base64,JVBERg==","filename":"report.pdf"}},
		{"type":"file","file":{"file_id":"file_9"}}]}]`)

	for name, part := range map[string]items.ContentPart{
		"image by file ID": items.ImageFileID("file_secret"),
		"file by URL":      items.FileURL("https://secret.example.com/a.pdf"),
		"unknown kind":     {Kind: "audio", URL: "https://secret.example.com/a.mp3"},
	} {
		t.Run(name, func(t *testing.T) {
			srv, rec := serveJSON(t, "chat_text.json")
			p, _ := newChatTestProvider(t, srv)
			req := msg("hi", items.ImageURL("https://example.com/ok.png"), part)
			_, err := p.Generate(context.Background(), req)
			if !errors.Is(err, ErrInvalidRequest) {
				t.Fatalf("got %v, want ErrInvalidRequest", err)
			}
			if !strings.Contains(err.Error(), "item 0 part 1") || strings.Contains(err.Error(), "secret") {
				t.Fatalf("error text %q", err)
			}
			if rec.calls() != 0 {
				t.Fatalf("%d HTTP requests", rec.calls())
			}
		})
	}
}
