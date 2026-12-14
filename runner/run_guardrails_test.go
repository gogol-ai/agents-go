package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
)

// recordingIn returns a passing input guardrail that appends name to log.
func recordingIn(t *testing.T, name string, log *[]string, opts ...guardrail.InputOption) *guardrail.Input {
	t.Helper()
	return inputGuard(t, name, func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		*log = append(*log, name)
		return guardrail.Result{}, nil
	}, opts...)
}

// recordingOut returns an output guardrail for any value that appends name
// to log and trips when trip is set.
func recordingOut(t *testing.T, name string, log *[]string, trip bool) *guardrail.Output {
	t.Helper()
	return outputGuard(t, name, func(context.Context, guardrail.OutputData[any]) (guardrail.Result, error) {
		*log = append(*log, name)
		return guardrail.Result{TripwireTriggered: trip}, nil
	})
}

func TestRunGuardrailConfiguration(t *testing.T) {
	var log []string
	p := faketest.New()
	cases := map[string][]Option{
		"nil input":        {WithRunInputGuardrails(nil)},
		"zero input":       {WithRunInputGuardrails(&guardrail.Input{})},
		"nil output":       {WithRunOutputGuardrails(nil)},
		"zero output":      {WithRunOutputGuardrails(&guardrail.Output{})},
		"duplicate input":  {WithRunInputGuardrails(recordingIn(t, "g", &log)), WithRunInputGuardrails(recordingIn(t, "g", &log))},
		"duplicate output": {WithRunOutputGuardrails(recordingOut(t, "g", &log, false), recordingOut(t, "g", &log, false))},
	}
	for name, opts := range cases {
		if _, err := New(append([]Option{WithProvider(p)}, opts...)...); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// The same name in different kinds is fine.
	if _, err := New(WithProvider(p), WithRunInputGuardrails(recordingIn(t, "g", &log)),
		WithRunOutputGuardrails(recordingOut(t, "g", &log, false))); err != nil {
		t.Fatal(err)
	}
}

func TestRunGuardrailOrderAndReport(t *testing.T) {
	var log []string
	a := mustAgent(t, "A", agent.WithModel("m"),
		agent.WithInputGuardrails(recordingIn(t, "a_block", &log), recordingIn(t, "a_par", &log, guardrail.WithParallel())),
		agent.WithOutputGuardrails(recordingOut(t, "a_out", &log, false)))
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))),
		WithRunInputGuardrails(recordingIn(t, "r_par", &log, guardrail.WithParallel()), recordingIn(t, "r_block", &log)),
		WithRunOutputGuardrails(recordingOut(t, "r_out", &log, false)))
	res, err := r.Run(context.Background(), a, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log, ","); got != "a_block,r_block,a_par,r_par,a_out,r_out" {
		t.Fatalf("order = %s", got)
	}
	var in, out []string
	for _, o := range res.Guardrails.Input {
		in = append(in, o.Guardrail)
		if o.AgentID != a.ID() {
			t.Fatalf("outcome agent = %v", o.AgentID)
		}
	}
	for _, o := range res.Guardrails.Output {
		out = append(out, o.Guardrail)
	}
	if strings.Join(in, ",") != "a_block,r_block,a_par,r_par" || strings.Join(out, ",") != "a_out,r_out" {
		t.Fatalf("report = %v / %v", in, out)
	}
}

func TestRunGuardrailTripwires(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	var log []string
	for _, opt := range map[string]Option{
		"blocking": WithRunInputGuardrails(tripInput(t, "r_in", nil)),
		"parallel": WithRunInputGuardrails(tripInput(t, "r_in", nil, guardrail.WithParallel())),
	} {
		_, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), opt).Run(context.Background(), a, items.UserMessage("q"))
		_ = wantTripwire(t, err, guardrail.KindInput, "r_in", a.ID())
	}
	sess := session.NewMemory()
	r := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunOutputGuardrails(recordingOut(t, "r_out", &log, true)))
	_, err := r.Run(context.Background(), a, items.UserMessage("q"), WithSession(sess))
	_ = wantTripwire(t, err, guardrail.KindOutput, "r_out", a.ID())
	if h, _ := sess.Load(context.Background()); len(h.Items) != 0 {
		t.Fatalf("session = %+v", h.Items)
	}
}

func TestRunGuardrailsAcrossHandoff(t *testing.T) {
	var log []string
	b := mustAgent(t, "B", agent.WithModel("m-B"), agent.WithInputGuardrails(recordingIn(t, "GB", &log)), agent.WithOutputGuardrails(recordingOut(t, "OB", &log, false)))
	a := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithOutputGuardrails(recordingOut(t, "OA", &log, false)))
	fake := faketest.New(
		resp(faketest.CallsResponse(items.FunctionCall{ID: "h", Name: "transfer_to_b", Arguments: json.RawMessage(`{}`)})),
		resp(faketest.TextResponse("from B")),
	)
	r := mustRunner(t, WithProvider(fake), WithRunInputGuardrails(recordingIn(t, "R_in", &log)),
		WithRunOutputGuardrails(recordingOut(t, "R_out", &log, false)))
	if _, err := r.Run(context.Background(), a, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log, ","); got != "R_in,OB,R_out" {
		t.Fatalf("order = %s", got)
	}
}

func TestRunGuardrailsSkipNested(t *testing.T) {
	var log []string
	child := mustAgent(t, "C", agent.WithModel("m-C"))
	parent := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := faketest.New(agentToolCall("1", "child task"), resp(faketest.TextResponse("child answer")), resp(faketest.TextResponse("done")))
	r := mustRunner(t, WithProvider(fake), WithRunInputGuardrails(recordingIn(t, "R_in", &log)),
		WithRunOutputGuardrails(recordingOut(t, "R_out", &log, false)))
	if _, err := r.Run(context.Background(), parent, items.UserMessage("root")); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log, ","); got != "R_in,R_out" {
		t.Fatalf("calls = %s", got)
	}
}

func TestRunOutputGuardrailOnToolUseBehavior(t *testing.T) {
	var log []string
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	r := mustRunner(t, WithProvider(faketest.New(calls(hcall("c1", "noop")))),
		WithRunOutputGuardrails(recordingOut(t, "R_out", &log, true)))
	_, err := r.Run(context.Background(), a, items.UserMessage("q"))
	_ = wantTripwire(t, err, guardrail.KindOutput, "R_out", a.ID())
}

func TestRunGuardrailCompatibility(t *testing.T) {
	var log []string
	ot, err := output.TypeOf[map[string]any](json.RawMessage(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	textOnly := outputGuard(t, "text_only", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	})
	structured := mustAgent(t, "S", agent.WithModel("m-S"), agent.WithOutputType(ot))

	// A handoff target with an incompatible output type.
	start := mustAgent(t, "A", agent.WithModel("m-A"), agent.WithHandoffs(agent.HandoffTo(structured)))
	fake := faketest.New(text("never"))
	_, err = mustRunner(t, WithProvider(fake), WithRunOutputGuardrails(textOnly)).Run(context.Background(), start, items.UserMessage("q"))
	if !errors.Is(err, guardrail.ErrInvalid) || fake.Calls() != 0 {
		t.Fatalf("handoff target: err = %v, calls = %d", err, fake.Calls())
	}

	// An AgentTool-only Agent never finishes the Run.
	viaTool := mustAgent(t, "P", agent.WithModel("m-P"), agent.WithAgentTools(mustAgentTool(t, structured)))
	if _, err := mustRunner(t, WithProvider(faketest.New(text("ok"))), WithRunOutputGuardrails(textOnly)).Run(context.Background(), viaTool, items.UserMessage("q")); err != nil {
		t.Fatalf("agent tool: %v", err)
	}

	// Name clashes with a reachable Agent's guardrail of the same kind.
	clashIn := mustAgent(t, "C", agent.WithModel("m"), agent.WithInputGuardrails(recordingIn(t, "dup", &log)))
	clashOut := mustAgent(t, "C", agent.WithModel("m"), agent.WithOutputGuardrails(recordingOut(t, "dup", &log, false)))
	for name, c := range map[string]struct {
		agent *agent.Agent
		opt   Option
	}{
		"input":  {mustAgent(t, "P", agent.WithModel("m"), agent.WithAgentTools(mustAgentTool(t, clashIn))), WithRunInputGuardrails(recordingIn(t, "dup", &log))},
		"output": {mustAgent(t, "P", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(clashOut))), WithRunOutputGuardrails(recordingOut(t, "dup", &log, false))},
	} {
		fake := faketest.New(text("never"))
		if _, err := mustRunner(t, WithProvider(fake), c.opt).Run(context.Background(), c.agent, items.UserMessage("q")); !errors.Is(err, guardrail.ErrInvalid) || fake.Calls() != 0 {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if len(log) != 0 {
		t.Fatalf("guardrails ran: %v", log)
	}
}

func TestStreamRunOutputTripwire(t *testing.T) {
	var log []string
	f := faketest.NewStreaming(faketest.TextStream("a", "b"))
	r := mustRunner(t, WithProvider(f), WithRunOutputGuardrails(recordingOut(t, "R_out", &log, true)))
	st := mustStream(t, r, mustAgent(t, "A", agent.WithModel("m")), "q")
	assertOrder(t, collect(st), "agent:A", "raw:a", "raw:b", "finished:error")
	if _, err := st.Result(); !errors.Is(err, guardrail.ErrOutputTripwire) {
		t.Fatalf("err %v", err)
	}
}
