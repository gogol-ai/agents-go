package runner

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
)

// --- 3.1 / 3.2: model request ---

func TestModelRequestIncludesHandoffs(t *testing.T) {
	billing := mustAgent(t, "Billing", agent.WithModel("m"))
	support := mustAgent(t, "Support", agent.WithModel("m"))
	a := mustAgent(t, "Triage", agent.WithModel("m"),
		agent.WithHandoffs(agent.HandoffTo(billing)),
		agent.WithTools(mustTool(t, "lookup")),
		agent.WithHandoffs(agent.HandoffTo(support, agent.WithHandoffName("escalate"), agent.WithHandoffDescription("Escalate."))),
	)
	s := newRunState(a, "hi")
	req := s.modelRequest("")

	want := []struct{ name, desc string }{
		{"lookup", "d"},
		{"transfer_to_billing", "Handoff to the Billing agent to handle the request."},
		{"escalate", "Escalate."},
	}
	if len(req.Tools) != len(want) {
		t.Fatalf("tools = %+v", req.Tools)
	}
	for i, w := range want {
		if req.Tools[i].Name != w.name || req.Tools[i].Description != w.desc {
			t.Errorf("tool %d = %+v, want %+v", i, req.Tools[i], w)
		}
	}
	for _, d := range req.Tools[1:] {
		if string(d.Parameters) != handoffParams {
			t.Errorf("%s parameters = %s", d.Name, d.Parameters)
		}
	}

	// A provider mutating the request must not affect later requests.
	req.Tools[1].Parameters[0] = 'X'
	req.Tools[1].Name = "changed"
	again := s.modelRequest("")
	if string(again.Tools[1].Parameters) != handoffParams || again.Tools[1].Name != "transfer_to_billing" {
		t.Fatalf("request not isolated from provider mutation: %+v", again.Tools[1])
	}
}

func TestModelRequestWithoutHandoffsUnchanged(t *testing.T) {
	plain := newRunState(mustAgent(t, "a", agent.WithModel("m")), "hi").modelRequest("")
	if plain.Tools != nil {
		t.Fatalf("text-only agent has tools: %+v", plain.Tools)
	}
	withTool := newRunState(mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "x"))), "hi").modelRequest("")
	if len(withTool.Tools) != 1 || withTool.Tools[0].Name != "x" {
		t.Fatalf("tool-only agent tools = %+v", withTool.Tools)
	}
}

// --- 4.2: up-front graph validation ---

func TestValidateHandoffGraphCycleTerminates(t *testing.T) {
	bRef := agent.NewRef("B")
	selfRef := agent.NewRef("A")
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithRef(selfRef),
		agent.WithHandoffs(agent.HandoffToRef(bRef), agent.HandoffToRef(selfRef, agent.WithHandoffName("self"))))
	mustAgent(t, "B", agent.WithModel("m"), agent.WithRef(bRef), agent.WithHandoffs(agent.HandoffTo(a)))
	if err := validateAgentGraph(a, nil); err != nil {
		t.Fatal(err)
	}
}

func TestRunFailsOnUnboundRefBeforeModelCall(t *testing.T) {
	unbound := agent.NewRef("Ghost")
	c := mustAgent(t, "C", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(unbound)))
	bRef := agent.NewRef("B")
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffToRef(bRef)))
	mustAgent(t, "B", agent.WithModel("m"), agent.WithRef(bRef), agent.WithHandoffs(agent.HandoffTo(a), agent.HandoffTo(c)))

	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("never")})
	r := mustRunner(t, WithProvider(fake))
	res, err := r.Run(context.Background(), a, items.UserMessage("secret input"))
	if !errors.Is(err, agent.ErrInvalidHandoff) || res != nil {
		t.Fatalf("res = %v, err = %v", res, err)
	}
	if fake.Calls() != 0 {
		t.Fatalf("provider called %d times", fake.Calls())
	}
	assertNoLeak(t, err, "secret input")

	// Once the ref is bound, the same graph runs.
	mustAgent(t, "Ghost", agent.WithModel("m"), agent.WithRef(unbound))
	if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
}

// assertNoLeak fails if err's message contains any of secrets.
func assertNoLeak(t *testing.T, err error, secrets ...string) {
	t.Helper()
	for _, s := range secrets {
		if strings.Contains(err.Error(), s) {
			t.Fatalf("error %q leaks %q", err, s)
		}
	}
}
