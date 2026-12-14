package checks_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"

	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// scripted replies per model name, in order, and records the requests.
type scripted struct {
	mu       sync.Mutex
	steps    map[string][]model.Response
	requests []model.Request
}

func (p *scripted) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.requests = append(p.requests, req)
	q := p.steps[req.Model]
	if len(q) == 0 {
		return model.Response{}, errors.New("exhausted")
	}
	p.steps[req.Model] = q[1:]
	return q[0], nil
}

// toolResults returns the outputs of the tool results the model was sent.
func (p *scripted) toolResults() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []string
	if len(p.requests) == 0 {
		return nil
	}
	for _, it := range p.requests[len(p.requests)-1].Items {
		if it.Kind == items.ItemToolResult {
			out = append(out, it.ToolResult.Output)
		}
	}
	return out
}

func text(s string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}}}
}

func call(id, name, args string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}}}}
}

func run(t *testing.T, p *scripted, ag *agent.Agent, input string) (*agent.Result, error) {
	t.Helper()
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	return r.Run(context.Background(), ag, items.UserMessage(input))
}

func mustPII(t *testing.T) *checks.PII {
	t.Helper()
	c, err := checks.NewPII("pii")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func mustSecrets(t *testing.T) *checks.Secrets {
	t.Helper()
	c, err := checks.NewSecrets("secrets")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func tripReport(t *testing.T, err error, kind guardrail.Kind) *checks.Report {
	t.Helper()
	var trip *guardrail.TripwireError
	if !errors.As(err, &trip) || trip.Kind != kind {
		t.Fatalf("err = %v, want a %v tripwire", err, kind)
	}
	r, ok := trip.Info.(*checks.Report)
	if !ok {
		t.Fatalf("Info = %T, want *Report", trip.Info)
	}
	return r
}

func TestInputAdapter(t *testing.T) {
	for _, parallel := range []bool{false, true} {
		var opts []checks.InputOption
		if parallel {
			opts = append(opts, checks.Parallel())
		}
		g, err := checks.Input("no_pii", []checks.Check{mustPII(t), mustSecrets(t)}, opts...)
		if err != nil {
			t.Fatal(err)
		}
		if g.Parallel() != parallel {
			t.Fatalf("Parallel() = %v", g.Parallel())
		}
		ag, err := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
		if err != nil {
			t.Fatal(err)
		}
		input := "mail ann@example.com the key " + awsKey
		p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
		_, err = run(t, p, ag, input)
		r := tripReport(t, err, guardrail.KindInput)
		if r.Guardrail != "no_pii" || len(r.Findings) != 2 || r.Findings[0].Kind != "email" || r.Findings[1].Kind != checks.KindAWSAccessKey {
			t.Fatalf("report = %+v", r)
		}
		if got := input[r.Findings[0].Start:r.Findings[0].End]; got != "ann@example.com" {
			t.Fatalf("span = %q", got)
		}
		assertNoLeak(t, err, r, "ann@example.com", awsKey)

		p = &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
		res, err := run(t, p, ag, "hello there")
		if err != nil || res.FinalOutput != "ok" {
			t.Fatalf("clean input: %v, %v", res, err)
		}
	}
}

func TestOutputAdapter(t *testing.T) {
	g, err := checks.Output("no_secrets", mustSecrets(t))
	if err != nil {
		t.Fatal(err)
	}
	type answer struct {
		Note string `json:"note"`
	}
	ot, err := output.TypeOf[answer](json.RawMessage(`{"type":"object","properties":{"note":{"type":"string"}},"required":["note"],"additionalProperties":false}`))
	if err != nil {
		t.Fatal(err)
	}
	structured, err := agent.New("s", agent.WithModel("m"), agent.WithOutputType(ot), agent.WithOutputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	p := &scripted{steps: map[string][]model.Response{"m": {text(`{"note":"use ` + githubToken + `"}`)}}}
	res, err := run(t, p, structured, "hi")
	r := tripReport(t, err, guardrail.KindOutput)
	if len(r.Findings) != 1 || r.Findings[0].Kind != checks.KindGitHubToken {
		t.Fatalf("report = %+v", r)
	}
	if res != nil && res.FinalItem != nil {
		t.Fatal("the answer was recorded")
	}
	assertNoLeak(t, err, r, githubToken)

	plain, err := agent.New("p", agent.WithModel("m"), agent.WithOutputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	p = &scripted{steps: map[string][]model.Response{"m": {text("all clear")}}}
	if res, err := run(t, p, plain, "hi"); err != nil || res.FinalOutput != "all clear" {
		t.Fatalf("clean output: %v, %v", res, err)
	}
}

type lookupArgs struct {
	Query string `json:"query"`
	Tags  []any  `json:"tags,omitempty"`
}

const lookupSchema = `{"type":"object","properties":{"query":{"type":"string"},"tags":{"type":"array"}},"required":["query"]}`

func TestToolInputAdapter(t *testing.T) {
	for _, action := range []checks.Action{checks.Reject, checks.Tripwire} {
		g, err := checks.ToolInput("args", action, mustPII(t), mustSecrets(t))
		if err != nil {
			t.Fatal(err)
		}
		called := false
		fnTool, err := tool.FunctionOf("lookup", "Look up.", json.RawMessage(lookupSchema),
			func(context.Context, lookupArgs) (string, error) { called = true; return "found", nil },
			tool.WithInputGuardrails(g))
		if err != nil {
			t.Fatal(err)
		}
		ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
		if err != nil {
			t.Fatal(err)
		}
		// The email is written with JSON escapes and the card as a number.
		args := `{"query":"ann@example.com","tags":[{"a/b":4111111111111111}]}`
		p := &scripted{steps: map[string][]model.Response{"m": {call("c1", "lookup", args), text("done")}}}
		res, err := run(t, p, ag, "hi")
		if called {
			t.Fatalf("%v: handler ran", action)
		}
		if action == checks.Tripwire {
			r := tripReport(t, err, guardrail.KindToolInput)
			if len(r.Findings) != 2 || r.Findings[0].Path != "/query" || r.Findings[0].Kind != "email" ||
				r.Findings[1].Path != "/tags/0/a~1b" || r.Findings[1].Kind != "payment_card" {
				t.Fatalf("report = %+v", r)
			}
			assertNoLeak(t, err, r, "ann@example.com", "4111111111111111")
			continue
		}
		if err != nil || res.FinalOutput != "done" {
			t.Fatalf("reject: %v, %v", res, err)
		}
		out := p.toolResults()
		if len(out) != 1 || out[0] != `{"error":"guardrail \"args\" rejected the call: email, payment_card"}` {
			t.Fatalf("tool results = %q", out)
		}
	}
}

func TestToolOutputAdapter(t *testing.T) {
	g, err := checks.ToolOutput("results", checks.Reject, mustSecrets(t), mustPII(t))
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"error":"guardrail \"results\" rejected the result: private_key"}`

	// A typed handler: its string result is JSON-encoded, newlines escaped.
	fnTool, err := tool.FunctionOf("read_file", "Read.", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return privateKey, nil },
		tool.WithOutputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	p := &scripted{steps: map[string][]model.Response{"m": {call("c1", "read_file", `{}`), text("done")}}}
	if _, err := run(t, p, ag, "hi"); err != nil {
		t.Fatal(err)
	}
	if out := p.toolResults(); len(out) != 1 || out[0] != want {
		t.Fatalf("tool results = %q", out)
	}

	// An AgentTool whose nested Agent answers with the key as plain text.
	inner, err := agent.New("inner", agent.WithModel("m-inner"))
	if err != nil {
		t.Fatal(err)
	}
	at, err := agent.NewAgentTool(inner, agent.WithAgentToolName("ask_inner"), agent.WithAgentToolOutputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	outer, err := agent.New("outer", agent.WithModel("m"), agent.WithAgentTools(at))
	if err != nil {
		t.Fatal(err)
	}
	p = &scripted{steps: map[string][]model.Response{
		"m":       {call("c1", "ask_inner", `{"input":"key?"}`), text("done")},
		"m-inner": {text("here: " + privateKey)},
	}}
	if _, err := run(t, p, outer, "hi"); err != nil {
		t.Fatal(err)
	}
	if out := p.toolResults(); len(out) != 1 || out[0] != want {
		t.Fatalf("agent tool results = %q", out)
	}

	// A clean result passes unchanged.
	clean, err := tool.FunctionOf("echo", "Echo.", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (tool.PlainText, error) { return "nothing here", nil },
		tool.WithOutputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	ag, _ = agent.New("c", agent.WithModel("m"), agent.WithTools(clean))
	p = &scripted{steps: map[string][]model.Response{"m": {call("c1", "echo", `{}`), text("done")}}}
	if _, err := run(t, p, ag, "hi"); err != nil {
		t.Fatal(err)
	}
	if out := p.toolResults(); len(out) != 1 || out[0] != "nothing here" {
		t.Fatalf("clean results = %q", out)
	}
}

func TestAdapterConstruction(t *testing.T) {
	pii := mustPII(t)
	var typedNil *checks.PII
	if _, err := checks.Input("g", nil); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("no checks: %v", err)
	}
	if _, err := checks.Input("g", []checks.Check{pii}, nil); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("nil option: %v", err)
	}
	if _, err := checks.Input("bad name", []checks.Check{pii}); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("bad name: %v", err)
	}
	if _, err := checks.Output("g", pii, pii); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("duplicate: %v", err)
	}
	if _, err := checks.Output("g", typedNil); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("typed nil: %v", err)
	}
	if _, err := checks.ToolInput("g", checks.Action(0), pii); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("unknown action: %v", err)
	}
	if _, err := checks.ToolOutput("g", checks.Reject); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("no checks: %v", err)
	}
	if _, err := checks.ToolOutput("g", checks.Action(3), pii); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("unknown action: %v", err)
	}
}

type failing struct{}

func (failing) Name() string { return "failing" }
func (failing) Scan(context.Context, string) ([]checks.Finding, error) {
	return nil, errors.New("backend down")
}

func TestCheckErrorFailsGuardrail(t *testing.T) {
	g, err := checks.Input("g", []checks.Check{failing{}})
	if err != nil {
		t.Fatal(err)
	}
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
	_, err = run(t, p, ag, "hi")
	var gerr *guardrail.Error
	if !errors.As(err, &gerr) || errors.Is(err, guardrail.ErrTripwire) || !strings.Contains(err.Error(), "backend down") {
		t.Fatalf("err = %v", err)
	}
}

func assertNoLeak(t *testing.T, err error, r *checks.Report, values ...string) {
	t.Helper()
	for _, v := range values {
		if strings.Contains(err.Error(), v) || strings.Contains(r.String(), v) {
			t.Fatalf("value %q leaked: %v / %s", v, err, r)
		}
	}
}
