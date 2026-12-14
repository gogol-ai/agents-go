package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/model"
)

func parseFixture(t *testing.T, name string) (model.Response, error) {
	t.Helper()
	return parseResponse(fixture(t, name), "", nil)
}

func TestParseTextResponse(t *testing.T) {
	r, err := parseFixture(t, "text.json")
	if err != nil {
		t.Fatal(err)
	}
	if r.ID != "resp_text" || len(r.Output) != 1 {
		t.Fatalf("got %+v", r)
	}
	o := r.Output[0]
	if o.Kind != model.OutputText || o.ID != "msg_1" || *o.Text != "Hello there." {
		t.Fatalf("output %+v", o)
	}
	want := model.Usage{InputTokens: 12, OutputTokens: 5, TotalTokens: 17, CachedInputTokens: 2}
	if r.Usage == nil || *r.Usage != want {
		t.Fatalf("usage %+v", r.Usage)
	}
}

func TestParseToolReasoningResponse(t *testing.T) {
	r, err := parseFixture(t, "tool_reasoning.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Output) != 2 {
		t.Fatalf("got %d outputs", len(r.Output))
	}
	rs := r.Output[0]
	if rs.Kind != model.OutputReasoning || rs.ID != "rs_1" || rs.Reasoning.Provider != "openai" ||
		len(rs.Reasoning.Summary) != 1 || rs.Reasoning.Summary[0] != "Need the weather tool." {
		t.Fatalf("reasoning %+v", rs)
	}
	if !bytes.Contains(rs.Reasoning.Data, []byte(`"encrypted_content":"gAAAA-opaque"`)) || bytes.ContainsAny(rs.Reasoning.Data, "\n") {
		t.Fatalf("reasoning data must be the compact raw item: %s", rs.Reasoning.Data)
	}
	fc := r.Output[1]
	if fc.Kind != model.OutputFunctionCall || fc.ID != "fc_1" || fc.ToolCall.ID != "call_1" ||
		fc.ToolCall.Name != "get_weather" || string(fc.ToolCall.Arguments) != `{"city":"Oslo"}` {
		t.Fatalf("call %+v", fc)
	}
	if r.Usage.ReasoningTokens != 64 {
		t.Fatalf("usage %+v", r.Usage)
	}
}

func TestParseOutputKinds(t *testing.T) {
	cases := []struct {
		fixture, kind, id string
	}{
		{"refusal.json", model.OutputRefusal, "msg_r"},
		{"computer_call.json", "computer_call", "cu_1"},
		{"mcp_approval.json", "mcp_approval_request", "mcpr_1"},
		{"web_search.json", model.OutputProviderItem, "ws_1"},
	}
	for _, c := range cases {
		t.Run(c.fixture, func(t *testing.T) {
			r, err := parseFixture(t, c.fixture)
			if err != nil {
				t.Fatal(err)
			}
			if o := r.Output[0]; o.Kind != c.kind || o.ID != c.id {
				t.Fatalf("got kind %q id %q", o.Kind, o.ID)
			}
		})
	}
	r, _ := parseFixture(t, "web_search.json")
	if p := r.Output[0].Provider; p.Provider != "openai" || p.Type != "web_search_call" || !json.Valid(p.Data) {
		t.Fatalf("provider item %+v", p)
	}
	if r.Output[1].Kind != model.OutputText || *r.Output[1].Text != "It is sunny." {
		t.Fatalf("message after search %+v", r.Output[1])
	}
	r, _ = parseFixture(t, "computer_call.json")
	if r.Output[0].Payload == nil {
		t.Fatal("unknown item must keep its raw payload")
	}
}

func TestServerSideAllowlist(t *testing.T) {
	for typ := range serverSideTypes {
		out, err := convertItem(json.RawMessage(`{"type":"`+typ+`","id":"x_1"}`), nil)
		if err != nil || out.Kind != model.OutputProviderItem || out.Provider.Type != typ {
			t.Fatalf("%s: %+v %v", typ, out, err)
		}
	}
	for _, typ := range []string{"local_shell_call", "shell_call", "apply_patch_call", "custom_tool_call", "compaction", "future_thing"} {
		out, err := convertItem(json.RawMessage(`{"type":"`+typ+`"}`), nil)
		if err != nil || out.Kind != typ || out.Provider != nil {
			t.Fatalf("%s: %+v %v", typ, out, err)
		}
	}
}

func TestParseInvalidResponses(t *testing.T) {
	cases := map[string]string{
		"not JSON":          `<html>`,
		"mixed message":     string(fixture(t, "mixed.json")),
		"empty message":     `{"status":"completed","output":[{"type":"message","content":[]}]}`,
		"unknown part":      `{"status":"completed","output":[{"type":"message","content":[{"type":"output_audio"}]}]}`,
		"item without type": `{"status":"completed","output":[{"id":"x"}]}`,
		"item not object":   `{"status":"completed","output":[1]}`,
		"queued":            `{"status":"queued","output":[]}`,
		"in progress":       `{"status":"in_progress","output":[]}`,
		"cancelled":         `{"status":"cancelled","output":[]}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := parseResponse([]byte(body), "", nil)
			if !errors.Is(err, ErrInvalidResponse) || !errors.Is(err, model.ErrInvalidResponse) {
				t.Fatalf("got %v", err)
			}
		})
	}
}

func TestParseIncompleteAndFailed(t *testing.T) {
	_, err := parseFixture(t, "incomplete.json")
	var ie *IncompleteError
	if !errors.As(err, &ie) || ie.Reason != "max_output_tokens" {
		t.Fatalf("got %v", err)
	}
	_, err = parseFixture(t, "failed.json")
	var ae *APIError
	if !errors.As(err, &ae) || ae.Code != "server_error" || strings.Contains(err.Error(), "processing your request") {
		t.Fatalf("got %v", err)
	}
}

func TestParseNoUsage(t *testing.T) {
	r, err := parseFixture(t, "refusal.json")
	if err != nil || r.Usage != nil {
		t.Fatalf("usage %+v, %v", r.Usage, err)
	}
}

func TestFailedResponseCarriesRequestID(t *testing.T) {
	failed := fixture(t, "failed.json")
	srv, _ := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("x-request-id", "req_123")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(failed)
	})
	p, _ := newTestProvider(t, srv)
	_, err := p.Generate(context.Background(), model.Request{Model: "m"})
	var ae *APIError
	if !errors.As(err, &ae) || ae.RequestID != "req_123" {
		t.Fatalf("got %v", err)
	}
}

func TestEmptyFunctionArgumentsBecomeAnObject(t *testing.T) {
	r, err := parseResponse([]byte(`{"id":"r","status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"c1","name":"f","arguments":""}]}`), "", nil)
	if err != nil || string(r.Output[0].ToolCall.Arguments) != "{}" {
		t.Fatalf("%+v %v", r.Output, err)
	}
}
