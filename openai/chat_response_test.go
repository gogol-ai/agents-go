package openai

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func parseChatFixture(t *testing.T, name string) (model.Response, error) {
	t.Helper()
	return parseChat(fixture(t, name))
}

func TestChatResponseText(t *testing.T) {
	resp, err := parseChatFixture(t, "chat_text.json")
	if err != nil {
		t.Fatal(err)
	}
	if resp.ID != "chatcmpl-text" || len(resp.Output) != 1 || resp.Output[0].Kind != model.OutputText ||
		*resp.Output[0].Text != "Hello there." || resp.Output[0].ID != "" || resp.Output[0].Annotations != nil {
		t.Fatalf("response %+v", resp)
	}
	want := model.Usage{InputTokens: 100, OutputTokens: 30, TotalTokens: 130, CachedInputTokens: 40, ReasoningTokens: 10}
	if resp.Usage == nil || *resp.Usage != want {
		t.Fatalf("usage %+v", resp.Usage)
	}
}

func TestChatResponseToolCalls(t *testing.T) {
	resp, err := parseChatFixture(t, "chat_tool_calls.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Output) != 3 || *resp.Output[0].Text != "Checking both." {
		t.Fatalf("outputs %+v", resp.Output)
	}
	for i, want := range []struct{ id, args string }{{"call_1", `{"city":"Oslo"}`}, {"call_2", `{"city":"Rome"}`}} {
		o := resp.Output[i+1]
		if o.Kind != model.OutputFunctionCall || o.ToolCall.ID != want.id || o.ToolCall.Name != "get_weather" ||
			string(o.ToolCall.Arguments) != want.args {
			t.Fatalf("call %d: %+v", i, o.ToolCall)
		}
	}
}

func TestChatResponseRefusal(t *testing.T) {
	resp, err := parseChatFixture(t, "chat_refusal.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Output) != 1 || resp.Output[0].Kind != model.OutputRefusal || *resp.Output[0].Text != "I can't help with that." ||
		resp.Usage != nil {
		t.Fatalf("response %+v", resp)
	}
}

func TestChatResponseLength(t *testing.T) {
	_, err := parseChatFixture(t, "chat_length.json")
	var ie *IncompleteError
	if !errors.As(err, &ie) || ie.Reason != "length" || !errors.Is(err, ErrIncompleteResponse) {
		t.Fatalf("got %v", err)
	}
}

func TestChatResponseMapping(t *testing.T) {
	type check func(t *testing.T, resp model.Response)
	cases := []struct {
		name    string
		body    string
		invalid bool
		reason  string
		check   check
	}{
		{name: "no choices", body: `{"id":"x","choices":[]}`, invalid: true},
		{name: "not an object", body: `[1]`, invalid: true},
		{name: "content and refusal", body: `{"choices":[{"message":{"content":"a","refusal":"b"}}]}`, invalid: true},
		{name: "legacy function_call", body: `{"choices":[{"message":{"content":null,"function_call":{"name":"f","arguments":"{}"}}}]}`, invalid: true},
		{name: "null function_call is ignored", body: `{"choices":[{"message":{"content":"a","function_call":null}}]}`,
			check: func(t *testing.T, r model.Response) {
				if *r.Output[0].Text != "a" {
					t.Fatalf("%+v", r)
				}
			}},
		{name: "empty message", body: `{"choices":[{"message":{"content":""},"finish_reason":"stop"}]}`,
			check: func(t *testing.T, r model.Response) {
				if len(r.Output) != 1 || r.Output[0].Kind != model.OutputText || *r.Output[0].Text != "" {
					t.Fatalf("%+v", r)
				}
			}},
		{name: "empty content next to calls", body: `{"choices":[{"message":{"content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}`,
			check: func(t *testing.T, r model.Response) {
				if len(r.Output) != 1 || r.Output[0].Kind != model.OutputFunctionCall {
					t.Fatalf("%+v", r)
				}
			}},
		{name: "call without type and empty arguments", body: `{"choices":[{"message":{"tool_calls":[{"id":"c","function":{"name":"f","arguments":""}}]}}]}`,
			check: func(t *testing.T, r model.Response) {
				if r.Output[0].Kind != model.OutputFunctionCall || string(r.Output[0].ToolCall.Arguments) != "{}" {
					t.Fatalf("%+v", r.Output[0])
				}
			}},
		{name: "custom tool call", body: `{"choices":[{"message":{"tool_calls":[{"id":"c","type":"custom","custom":{"name":"f","input":"x"}}]}}]}`,
			check: func(t *testing.T, r model.Response) {
				o := r.Output[0]
				if o.Kind != "openai.chat.custom" || o.ToolCall != nil {
					t.Fatalf("%+v", o)
				}
				var payload map[string]any
				if json.Unmarshal(o.Payload, &payload) != nil || payload["type"] != "custom" {
					t.Fatalf("payload %s", o.Payload)
				}
			}},
		{name: "call without type or function", body: `{"choices":[{"message":{"tool_calls":[{"id":"c"}]}}]}`, invalid: true},
		{name: "function call without function", body: `{"choices":[{"message":{"tool_calls":[{"id":"c","type":"function"}]}}]}`, invalid: true},
		{name: "malformed call", body: `{"choices":[{"message":{"tool_calls":[7]}}]}`, invalid: true},
		{name: "content filter", body: `{"choices":[{"message":{"content":"x"},"finish_reason":"content_filter"}]}`, reason: "content_filter"},
		{name: "length with tool calls", body: `{"choices":[{"message":{"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a"}}]},"finish_reason":"length"}]}`, reason: "length"},
		{name: "unfamiliar finish reason", body: `{"choices":[{"message":{"content":"done"},"finish_reason":"eos"}]}`,
			check: func(t *testing.T, r model.Response) {
				if *r.Output[0].Text != "done" {
					t.Fatalf("%+v", r)
				}
			}},
		{name: "missing finish reason", body: `{"choices":[{"message":{"content":"done"}}]}`,
			check: func(t *testing.T, r model.Response) {
				if *r.Output[0].Text != "done" || r.Usage != nil {
					t.Fatalf("%+v", r)
				}
			}},
		{name: "usage without details", body: `{"choices":[{"message":{"content":"a"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,"prompt_tokens_details":null}}`,
			check: func(t *testing.T, r model.Response) {
				if *r.Usage != (model.Usage{InputTokens: 3, OutputTokens: 2, TotalTokens: 5}) {
					t.Fatalf("%+v", r.Usage)
				}
			}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			resp, err := parseChat([]byte(c.body))
			switch {
			case c.invalid:
				if !errors.Is(err, ErrInvalidResponse) || !errors.Is(err, model.ErrInvalidResponse) {
					t.Fatalf("got %v, want ErrInvalidResponse", err)
				}
			case c.reason != "":
				var ie *IncompleteError
				if !errors.As(err, &ie) || ie.Reason != c.reason {
					t.Fatalf("got %v, want incomplete %q", err, c.reason)
				}
			default:
				if err != nil {
					t.Fatal(err)
				}
				c.check(t, resp)
			}
		})
	}
}

func TestChatCitationAfterNonASCIIText(t *testing.T) {
	body := `{"choices":[{"message":{"content":"Привет, мир [1]","annotations":[
		{"type":"url_citation","url_citation":{"start_index":12,"end_index":15,"url":"https://example.com/a","title":"A"}},
		"not an object",
		{"url_citation":{}},
		{"type":"url_citation","url_citation":{"start_index":40,"end_index":50,"url":"https://example.com/b"}},
		{"type":"other_note","other_note":{"start_index":0,"end_index":6}}]}}]}`
	resp, err := parseChat([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	text := *resp.Output[0].Text
	as := resp.Output[0].Annotations
	if len(as) != 3 {
		t.Fatalf("annotations %+v", as)
	}
	a := as[0]
	if a.Kind != items.AnnotationURLCitation || a.URL != "https://example.com/a" || a.Title != "A" ||
		a.Provider != "openai.chat" || text[a.Start:a.End] != "[1]" {
		t.Fatalf("first %+v selects %q", a, text[a.Start:a.End])
	}
	var raw map[string]any
	if json.Unmarshal(a.Data, &raw) != nil || raw["type"] != "url_citation" || raw["url_citation"] == nil {
		t.Fatalf("raw %s", a.Data)
	}
	if b := as[1]; b.Start != 0 || b.End != len(text) || b.URL != "https://example.com/b" {
		t.Fatalf("unplaceable %+v", b)
	}
	if c := as[2]; c.Kind != "other_note" || text[c.Start:c.End] != "Привет" {
		t.Fatalf("unknown %+v", c)
	}
}

func TestChatAnnotationsAreNotReplayedByResponses(t *testing.T) {
	body := `{"choices":[{"message":{"content":"See [1]","annotations":[
		{"type":"url_citation","url_citation":{"start_index":4,"end_index":7,"url":"https://example.com"}}]}}]}`
	resp, err := parseChat([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	o := resp.Output[0]
	item := items.Item{Kind: items.ItemAssistant, Text: *o.Text, Annotations: o.Annotations}
	req, _, err := buildRequest(model.Request{Model: "m", Items: []items.Item{item}}, false)
	if err != nil {
		t.Fatal(err)
	}
	assertJSON(t, field(t, req, "input"),
		`[{"type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"See [1]","annotations":[]}]}]`)
}

func TestChatMalformedAnnotationsNeverFail(t *testing.T) {
	for _, ann := range []string{`"x"`, `{"a":1}`, `[{"type":7}]`, `null`} {
		resp, err := parseChat([]byte(`{"choices":[{"message":{"content":"ok","annotations":` + ann + `}}]}`))
		if err != nil || *resp.Output[0].Text != "ok" || len(resp.Output[0].Annotations) != 0 {
			t.Fatalf("%s: %+v, %v", ann, resp, err)
		}
	}
}
