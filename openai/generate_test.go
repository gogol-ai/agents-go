package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

type cityArgs struct {
	City string `json:"city"`
}

// weatherAgent has one tool that counts its calls.
func weatherAgent(t *testing.T, opts ...agent.Option) (*agent.Agent, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	fnTool, err := tool.FunctionOf("get_weather", "Weather for a city",
		json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
		func(_ context.Context, a cityArgs) (string, error) {
			calls.Add(1)
			return "sunny in " + a.City, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	a, err := agent.New("Forecaster", append([]agent.Option{agent.WithModel("gpt-test"), agent.WithTools(fnTool)}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	return a, &calls
}

func runWith(t *testing.T, p *ResponsesProvider, ag *agent.Agent, input string) (*agent.Result, error) {
	t.Helper()
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	return r.Run(context.Background(), ag, items.UserMessage(input))
}

func TestRunTextAnswer(t *testing.T) {
	srv, _ := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	a, _ := weatherAgent(t)
	res, err := runWith(t, p, a, "hi")
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "Hello there." || res.Usage.TotalTokens != 17 || res.Usage.CachedInputTokens != 2 {
		t.Fatalf("result %q usage %+v", res.FinalOutput, res.Usage)
	}
}

func TestRunReasoningRoundTrip(t *testing.T) {
	srv, rec := serveJSON(t, "tool_reasoning.json", "after_tool.json")
	p, _ := newTestProvider(t, srv)
	a, calls := weatherAgent(t)
	res, err := runWith(t, p, a, "Weather in Oslo?")
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "Sunny in Oslo." || calls.Load() != 1 {
		t.Fatalf("output %q, tool calls %d", res.FinalOutput, calls.Load())
	}
	if res.Usage.ReasoningTokens != 64 || res.Usage.TotalTokens != 186 {
		t.Fatalf("usage %+v", res.Usage)
	}
	var input []json.RawMessage
	if err := json.Unmarshal(field(t, rec.body(1), "input"), &input); err != nil || len(input) != 4 {
		t.Fatalf("second input %s", field(t, rec.body(1), "input"))
	}
	// The reasoning item is the response's item, byte for byte after
	// compaction.
	var want struct {
		Output []json.RawMessage `json:"output"`
	}
	if err := json.Unmarshal(fixture(t, "tool_reasoning.json"), &want); err != nil {
		t.Fatal(err)
	}
	var compact strings.Builder
	_ = json.NewEncoder(&compact).Encode(want.Output[0])
	if string(input[1]) != strings.TrimSpace(compact.String()) {
		t.Fatalf("reasoning replay\n got %s\nwant %s", input[1], compact.String())
	}
	assertJSON(t, input[2], `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}`)
	assertJSON(t, input[3], `{"type":"function_call_output","call_id":"call_1","output":"\"sunny in Oslo\""}`)
}

func TestRunStructuredOutput(t *testing.T) {
	type weather struct {
		City string `json:"city"`
		Temp int    `json:"temp"`
	}
	ot, err := output.TypeFor[weather]()
	if err != nil {
		t.Fatal(err)
	}
	srv, rec := serveJSON(t, "structured.json")
	p, _ := newTestProvider(t, srv)
	a, err := agent.New("W", agent.WithModel("m"), agent.WithOutputType(ot))
	if err != nil {
		t.Fatal(err)
	}
	res, err := runWith(t, p, a, "weather")
	if err != nil {
		t.Fatal(err)
	}
	w, err := agent.FinalOutputAs[weather](res)
	if err != nil || w.City != "Oslo" || w.Temp != 18 {
		t.Fatalf("got %+v, %v", w, err)
	}
	var text struct {
		Format struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"format"`
	}
	if err := json.Unmarshal(field(t, rec.body(0), "text"), &text); err != nil || text.Format.Type != "json_schema" || text.Format.Name == "" {
		t.Fatalf("text format %s", field(t, rec.body(0), "text"))
	}
}

func TestRunRefusal(t *testing.T) {
	srv, _ := serveJSON(t, "refusal.json")
	p, _ := newTestProvider(t, srv)
	a, _ := weatherAgent(t)
	_, err := runWith(t, p, a, "hi")
	var re *runner.RefusalError
	if !errors.Is(err, runner.ErrModelRefusal) || !errors.As(err, &re) || re.Refusal != "I can't help with that." {
		t.Fatalf("got %v", err)
	}
}

func TestRunRejectsActions(t *testing.T) {
	for _, f := range []string{"computer_call.json", "mcp_approval.json"} {
		t.Run(f, func(t *testing.T) {
			srv, _ := serveJSON(t, f)
			p, _ := newTestProvider(t, srv)
			a, calls := weatherAgent(t)
			_, err := runWith(t, p, a, "hi")
			if !errors.Is(err, model.ErrUnsupportedAction) || calls.Load() != 0 {
				t.Fatalf("got %v, %d tool calls", err, calls.Load())
			}
		})
	}
}

func TestRunWebSearchProviderItem(t *testing.T) {
	srv, _ := serveJSON(t, "web_search.json")
	p, _ := newTestProvider(t, srv)
	a, _ := weatherAgent(t)
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	sess := session.NewMemory()
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi"), runner.WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	h, err := sess.Load(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	list := h.Items
	last2 := list[len(list)-2:]
	if last2[0].Kind != items.ItemProvider || last2[0].Provider.Type != "web_search_call" || last2[1].Kind != items.ItemAssistant {
		t.Fatalf("items %+v", last2)
	}
}

func TestRunIncomplete(t *testing.T) {
	srv, _ := serveJSON(t, "incomplete.json")
	p, _ := newTestProvider(t, srv)
	a, _ := weatherAgent(t)
	_, err := runWith(t, p, a, "hi")
	var ie *IncompleteError
	if !errors.As(err, &ie) || ie.Reason != "max_output_tokens" {
		t.Fatalf("got %v", err)
	}
}

func TestRunAPIError(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("x-request-id", "req_9")
		w.WriteHeader(400)
		_, _ = w.Write([]byte(`{"error":{"message":"Bad SECRET input","type":"invalid_request_error","param":"input","code":"invalid_value"}}`))
	})
	p, _ := newTestProvider(t, srv)
	a, _ := weatherAgent(t)
	_, err := runWith(t, p, a, "hi")
	var ae *APIError
	if !errors.As(err, &ae) || ae.StatusCode != 400 || ae.Code != "invalid_value" || ae.Message != "Bad SECRET input" || ae.RequestID != "req_9" {
		t.Fatalf("got %v", err)
	}
	if strings.Contains(err.Error(), "SECRET") || rec.calls() != 1 {
		t.Fatalf("leak or retry: %v, %d calls", err, rec.calls())
	}
}

func TestConcurrentRuns(t *testing.T) {
	var rec *recorder
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		var body struct {
			Input []struct {
				Content string `json:"content"`
			} `json:"input"`
		}
		_ = json.Unmarshal(rec.body(n), &body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":%q}]}]}`,
			"echo "+body.Input[0].Content)
	})
	p, _ := newTestProvider(t, srv)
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
