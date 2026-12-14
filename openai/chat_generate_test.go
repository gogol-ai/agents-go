package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"
)

func runChat(t *testing.T, p model.Provider, ag *agent.Agent, input string) (*agent.Result, error) {
	t.Helper()
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	return r.Run(context.Background(), ag, items.UserMessage(input))
}

func TestChatRunTextAnswer(t *testing.T) {
	srv, rec := serveJSON(t, "chat_text.json")
	p, _ := newChatTestProvider(t, srv)
	a, _ := weatherAgent(t, agent.WithInstructions("Be brief"))
	res, err := runChat(t, p, a, "hi")
	if err != nil {
		t.Fatal(err)
	}
	want := model.Usage{InputTokens: 100, OutputTokens: 30, TotalTokens: 130, CachedInputTokens: 40, ReasoningTokens: 10}
	if res.FinalOutput != "Hello there." || res.Usage != want {
		t.Fatalf("result %q usage %+v", res.FinalOutput, res.Usage)
	}
	if rec.paths[0] != "/v1/chat/completions" {
		t.Fatalf("path %q", rec.paths[0])
	}
	assertJSON(t, field(t, rec.body(0), "messages"), `[{"role":"system","content":"Be brief"},{"role":"user","content":"hi"}]`)
}

func TestChatRunToolRoundTrip(t *testing.T) {
	srv, rec := serveJSON(t, "chat_tool_calls.json", "chat_text.json")
	p, _ := newChatTestProvider(t, srv)
	a, calls := weatherAgent(t)
	res, err := runChat(t, p, a, "weather?")
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || res.FinalOutput != "Hello there." || rec.calls() != 2 {
		t.Fatalf("calls %d, output %q, requests %d", calls.Load(), res.FinalOutput, rec.calls())
	}
	assertJSON(t, field(t, rec.body(1), "messages"), `[
		{"role":"user","content":"weather?"},
		{"role":"assistant","content":"Checking both.","tool_calls":[
			{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}},
			{"id":"call_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},
		{"role":"tool","tool_call_id":"call_1","content":"\"sunny in Oslo\""},
		{"role":"tool","tool_call_id":"call_2","content":"\"sunny in Rome\""}]`)
}

func TestChatRunStructuredOutput(t *testing.T) {
	type answer struct {
		Temperature int `json:"temperature"`
	}
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","choices":[{"message":{"content":"{\"temperature\":4}"},"finish_reason":"stop"}]}`))
	})
	p, _ := newChatTestProvider(t, srv)
	ot, err := output.TypeOf[answer](json.RawMessage(
		`{"type":"object","properties":{"temperature":{"type":"integer"}},"required":["temperature"],"additionalProperties":false}`))
	if err != nil {
		t.Fatal(err)
	}
	a, err := agent.New("Typed", agent.WithModel("gpt-test"), agent.WithOutputType(ot))
	if err != nil {
		t.Fatal(err)
	}
	res, err := runChat(t, p, a, "temp?")
	if err != nil {
		t.Fatal(err)
	}
	got, err := agent.FinalOutputAs[answer](res)
	if err != nil || got.Temperature != 4 {
		t.Fatalf("got %+v, %v", got, err)
	}
	var rf struct {
		Type       string `json:"type"`
		JSONSchema struct {
			Name   string          `json:"name"`
			Schema json.RawMessage `json:"schema"`
		} `json:"json_schema"`
	}
	if err := json.Unmarshal(field(t, rec.body(0), "response_format"), &rf); err != nil || rf.Type != "json_schema" ||
		rf.JSONSchema.Name == "" || len(rf.JSONSchema.Schema) == 0 {
		t.Fatalf("response_format %s", field(t, rec.body(0), "response_format"))
	}
}

func TestChatRunRefusal(t *testing.T) {
	srv, _ := serveJSON(t, "chat_refusal.json")
	p, _ := newChatTestProvider(t, srv)
	a, _ := weatherAgent(t)
	_, err := runChat(t, p, a, "hi")
	var re *runner.RefusalError
	if !errors.Is(err, runner.ErrModelRefusal) || !errors.As(err, &re) || re.Refusal != "I can't help with that." {
		t.Fatalf("got %v", err)
	}
}

func TestChatRunCustomToolCallFails(t *testing.T) {
	srv, _ := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","choices":[{"message":{"tool_calls":[{"id":"c1","type":"custom","custom":{"name":"get_weather","input":"Oslo"}}]},"finish_reason":"tool_calls"}]}`))
	})
	p, _ := newChatTestProvider(t, srv)
	a, calls := weatherAgent(t)
	_, err := runChat(t, p, a, "hi")
	if !errors.Is(err, model.ErrUnsupportedAction) || calls.Load() != 0 {
		t.Fatalf("got %v, %d handler calls", err, calls.Load())
	}
}

func TestChatRateLimitIsOneRequest(t *testing.T) {
	ok := fixture(t, "chat_text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		if n == 0 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"type":"rate_limit_error","code":"rate_limit_exceeded","message":"slow down"}}`))
			return
		}
		_, _ = w.Write(ok)
	})
	p, s := newChatTestProvider(t, srv)
	_, err := p.Generate(context.Background(), model.Request{Model: "m"})
	var ae *APIError
	if !errors.As(err, &ae) || !ae.Retryable() || ae.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("got %v", err)
	}
	if rec.calls() != 1 || len(s.all()) != 0 {
		t.Fatalf("%d calls, waits %v", rec.calls(), s.all())
	}
}

func TestChatAuthenticationErrorIsNotRetried(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("x-request-id", "req_401")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":{"type":"invalid_request_error","code":"invalid_api_key","message":"Incorrect API key sk-secret"}}`))
	})
	p, _ := newChatTestProvider(t, srv)
	_, err := p.Generate(context.Background(), model.Request{Model: "m"})
	var ae *APIError
	if !errors.As(err, &ae) || ae.StatusCode != 401 || ae.Type != "invalid_request_error" || ae.Code != "invalid_api_key" ||
		ae.RequestID != "req_401" {
		t.Fatalf("got %v", err)
	}
	if rec.calls() != 1 {
		t.Fatalf("%d calls", rec.calls())
	}
}

func TestChatConcurrentRuns(t *testing.T) {
	var rec *recorder
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		var body struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(rec.body(n), &body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"c","choices":[{"message":{"content":%q},"finish_reason":"stop"}]}`,
			"echo "+body.Messages[0].Content)
	})
	p, _ := newChatTestProvider(t, srv)
	a, _ := weatherAgent(t)
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := fmt.Sprint("run ", i)
			res, err := r.Run(context.Background(), a, items.UserMessage(in))
			if err != nil || res.FinalOutput != "echo "+in {
				t.Errorf("run %d got %v, %v", i, res, err)
			}
		}()
	}
	wg.Wait()
}

func webSearchAgent(t *testing.T, name, modelName string) *agent.Agent {
	t.Helper()
	ws, err := WebSearchTool(WebSearch{})
	if err != nil {
		t.Fatal(err)
	}
	a, err := agent.New(name, agent.WithModel(modelName), agent.WithHostedTools(ws))
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestChatRunRejectsHostedTool(t *testing.T) {
	srv, rec := serveJSON(t, "chat_text.json")
	p, _ := newChatTestProvider(t, srv)
	_, err := runChat(t, p, webSearchAgent(t, "Searcher", "gpt-test"), "hi")
	if !errors.Is(err, runner.ErrUnsupportedHostedTool) || rec.calls() != 0 {
		t.Fatalf("got %v, %d calls", err, rec.calls())
	}
}

func TestChatRoutedNextToResponses(t *testing.T) {
	srvR, recR := serveJSON(t, "text.json")
	srvC, recC := serveJSON(t, "chat_text.json")
	r, _ := newTestProvider(t, srvR)
	c, _ := newChatTestProvider(t, srvC)
	mp, err := model.NewMultiProvider(model.WithRoute("chat", c), model.WithDefaultRoute(r))
	if err != nil {
		t.Fatal(err)
	}
	searcher := webSearchAgent(t, "Searcher", "gpt-test")
	triage, err := agent.New("Triage", agent.WithModel("chat/gpt-small"), agent.WithHandoffs(agent.HandoffTo(searcher)))
	if err != nil {
		t.Fatal(err)
	}
	res, err := runChat(t, mp, triage, "hi")
	if err != nil || res.FinalOutput != "Hello there." {
		t.Fatalf("got %v, %v", res, err)
	}
	if recC.calls() != 1 || recR.calls() != 0 || string(field(t, recC.body(0), "model")) != `"gpt-small"` {
		t.Fatalf("chat %d, responses %d, body %s", recC.calls(), recR.calls(), recC.body(0))
	}
	// The handoff tool is a function tool in the Chat request.
	var tools []struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(field(t, recC.body(0), "tools"), &tools); err != nil || len(tools) != 1 ||
		tools[0].Type != "function" || tools[0].Function.Name != "transfer_to_searcher" {
		t.Fatalf("tools %s", field(t, recC.body(0), "tools"))
	}
}

func TestChatRunnerRejectsResponseChaining(t *testing.T) {
	p, err := NewChatCompletionsProvider(WithBaseURL("http://localhost:1/v1"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runner.New(runner.WithProvider(p), runner.WithResponseChaining()); !errors.Is(err, runner.ErrInvalidConfig) {
		t.Fatalf("got %v", err)
	}
}
