package runner

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/tool"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
)

// --- 1.1 sentinels ---

// --- 1.2 / 1.3 construction, naming, options ---

// --- 1.4 schema and argument decoding ---

// --- 2.1 WithAgentTools ---

// --- 2.2 shared namespace ---

// --- 2.3 recursive graphs ---

// --- 3.1 / 3.2 model request ---

func TestModelRequestIncludesAgentTools(t *testing.T) {
	b := mustAgent(t, "Billing", agent.WithModel("m"))
	r := mustAgent(t, "Research", agent.WithModel("m"))
	h := mustAgent(t, "Human", agent.WithModel("m"))
	a := mustAgent(t, "Triage", agent.WithModel("m"),
		agent.WithHandoffs(agent.HandoffTo(h)),
		agent.WithAgentTools(mustAgentTool(t, r)),
		agent.WithTools(mustTool(t, "lookup")),
		agent.WithAgentTools(mustAgentTool(t, b, agent.WithAgentToolName("ask_billing"), agent.WithAgentToolDescription("Ask billing."))),
	)
	s := newRunState(a, "hi")
	req := s.modelRequest("")
	want := []struct{ name, desc, params string }{
		{"lookup", "d", `{"type":"object"}`},
		{"research", "Delegate a task to the Research agent and return its final answer.", agentToolParams},
		{"ask_billing", "Ask billing.", agentToolParams},
		{"transfer_to_human", "Handoff to the Human agent to handle the request.", handoffParams},
	}
	if len(req.Tools) != len(want) {
		t.Fatalf("tools = %v", toolNames(req.Tools))
	}
	for i, w := range want {
		d := req.Tools[i]
		if d.Name != w.name || d.Description != w.desc || string(d.Parameters) != w.params {
			t.Errorf("tool %d = %s / %q / %s", i, d.Name, d.Description, d.Parameters)
		}
	}
	// Mutation by a provider does not leak into later requests.
	req.Tools[1].Parameters[0] = 'X'
	req.Tools[1].Name = "changed"
	again := s.modelRequest("")
	if string(again.Tools[1].Parameters) != agentToolParams || again.Tools[1].Name != "research" {
		t.Fatalf("request not isolated: %+v", again.Tools[1])
	}
	// Stable order across requests.
	if fmt.Sprint(toolNames(again.Tools)) != fmt.Sprint(toolNames(s.modelRequest("").Tools)) {
		t.Fatal("order differs between requests")
	}
}

func TestModelRequestWithoutAgentToolsUnchanged(t *testing.T) {
	billing := mustAgent(t, "Billing", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(mustTool(t, "x")), agent.WithHandoffs(agent.HandoffTo(billing)))
	got := toolNames(newRunState(a, "hi").modelRequest("").Tools)
	if fmt.Sprint(got) != "[x transfer_to_billing]" {
		t.Fatalf("tools = %v", got)
	}
	if newRunState(mustAgent(t, "p", agent.WithModel("m")), "hi").modelRequest("").Tools != nil {
		t.Fatal("text-only agent has tool definitions")
	}
}

// --- 4.1 limits configuration ---

func TestRunnerLimitOptions(t *testing.T) {
	p := WithProvider(faketest.New())
	def := mustRunner(t, p)
	if def.config.MaxTotalTurns != DefaultMaxTurns || def.config.MaxToolCalls != DefaultMaxTurns*16 || def.config.MaxAgentToolDepth != 8 || DefaultMaxAgentToolDepth != 8 {
		t.Fatalf("defaults = %+v", def.config)
	}
	if r := mustRunner(t, p, WithMaxTurns(3)); r.config.MaxToolCalls != 48 {
		t.Fatalf("MaxToolCalls = %d, want 48", r.config.MaxToolCalls)
	}
	a := mustRunner(t, p, WithMaxToolCalls(5), WithMaxTurns(3), WithMaxAgentToolDepth(2))
	b := mustRunner(t, WithMaxAgentToolDepth(2), WithMaxTurns(3), p, WithMaxToolCalls(5))
	if a.config != b.config || a.config != (RunConfig{MaxTurns: 3, MaxTotalTurns: 3, MaxToolCalls: 5, MaxAgentToolDepth: 2}) {
		t.Fatalf("order-dependent config: %+v vs %+v", a.config, b.config)
	}
	if huge := mustRunner(t, p, WithMaxTurns(int(^uint(0)>>1))); huge.config.MaxToolCalls <= 0 {
		t.Fatalf("default overflowed: %d", huge.config.MaxToolCalls)
	}
	if got := mustRunner(t, p, WithMaxTurns(2), WithMaxTotalTurns(4)).config; got.MaxTotalTurns != 4 || got.MaxToolCalls != 64 {
		t.Fatalf("explicit total default calls: %+v", got)
	}
	if got := mustRunner(t, p, WithMaxTotalTurns(4), WithMaxTurns(2)).config; got.MaxTotalTurns != 4 || got.MaxToolCalls != 64 {
		t.Fatalf("option order: %+v", got)
	}
	if got := mustRunner(t, p, WithMaxTotalTurns(int(^uint(0)>>1))).config.MaxToolCalls; got != int(^uint(0)>>1) {
		t.Fatalf("saturation: %d", got)
	}
	for _, opt := range []Option{WithMaxTotalTurns(0), WithMaxTotalTurns(-1), WithMaxToolCalls(0), WithMaxToolCalls(-1), WithMaxAgentToolDepth(0), WithMaxAgentToolDepth(-3)} {
		if _, err := New(p, opt); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("err = %v", err)
		}
	}
}

// --- 4.2 budget ownership ---

func TestRootAndChildBudgets(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"))
	cfg := RunConfig{MaxTurns: 4, MaxToolCalls: 9, MaxAgentToolDepth: 2}
	s1, s2 := newRootRunState(a, "x", cfg), newRootRunState(a, "y", cfg)
	if s1.budget == nil || s1.budget == s2.budget {
		t.Fatal("root states must have distinct budgets")
	}
	if *s1.budget != (executionBudget{maxTotalTurns: 4, maxToolCalls: 9, maxDepth: 2}) || s1.maxTurns != 4 || s1.depth != 0 || s1.parentCallID != "" {
		t.Fatalf("root = %+v", s1)
	}
	s1.items = append(s1.items, items.Item{Kind: items.ItemAssistant, Text: "parent"})
	c := newChildRunState(s1, "call-1", a, "task", 2)
	if c.budget != s1.budget || c.depth != 1 || c.parentCallID != "call-1" {
		t.Fatalf("child = %+v", c)
	}
	if len(c.items) != 1 || !faketest.SameItem(c.items[0], items.Item{Kind: items.ItemUser, Text: "task"}) || c.invocations != nil || c.turn != 0 || c.maxTurns != 2 {
		t.Fatalf("child state not isolated: %+v", c)
	}
	gc := newChildRunState(c, "call-2", a, "sub", 3)
	if gc.depth != 2 || gc.budget != s1.budget {
		t.Fatal("grandchild scope")
	}
	if err := c.budget.admitModelTurn(c); err != nil {
		t.Fatal(err)
	}
	if s1.turn != 0 || gc.turn != 0 || c.turn != 1 || s2.budget.turns != 0 || c.budget.turns != 1 || gc.maxTurns != 3 {
		t.Fatalf("local state leaked: root=%+v child=%+v grandchild=%+v other=%+v", s1, c, gc, s2)
	}
}

func TestBudgetAdmission(t *testing.T) {
	b := &executionBudget{maxTotalTurns: 3}
	s := &runState{maxTurns: 2}
	for i := 0; i < 2; i++ {
		if err := b.admitModelTurn(s); err != nil {
			t.Fatal(err)
		}
	}
	if err := b.admitModelTurn(s); !errors.Is(err, ErrMaxTurnsExceeded) || b.turns != 2 || s.turn != 2 {
		t.Fatalf("local admission: %v, %+v, %+v", err, b, s)
	}
	c := &runState{depth: 1, maxTurns: 1}
	if err := b.admitModelTurn(c); err != nil {
		t.Fatal(err)
	}
	if err := b.admitModelTurn(c); !errors.Is(err, ErrTotalTurnsExceeded) || b.turns != 3 || c.turn != 1 {
		t.Fatalf("total precedence: %v, %+v, %+v", err, b, c)
	}
	tb := &executionBudget{maxToolCalls: 3}
	if err := tb.reserveToolCalls(3); err != nil || tb.toolCalls != 3 {
		t.Fatalf("exact fit: %v", err)
	}
	if err := tb.reserveToolCalls(1); !errors.Is(err, ErrToolCallBudgetExceeded) || tb.toolCalls != 3 {
		t.Fatalf("over: %v, toolCalls = %d", err, tb.toolCalls)
	}
}

func TestAgentToolSentinels(t *testing.T) {
	for _, e := range []error{agent.ErrInvalidAgentTool, ErrAgentToolFailed, ErrAgentToolDepthExceeded, ErrToolCallBudgetExceeded} {
		if e == nil || e.Error() == "" {
			t.Fatalf("sentinel %v is empty", e)
		}
	}
	wrapped := fmt.Errorf("agents: %w: detail", ErrToolCallBudgetExceeded)
	if !errors.Is(wrapped, ErrToolCallBudgetExceeded) || !errors.Is(wrapped, tool.ErrLimitExceeded) {
		t.Fatalf("budget error does not match both sentinels: %v", wrapped)
	}
	if errors.Is(tool.ErrLimitExceeded, ErrToolCallBudgetExceeded) { //nolint:staticcheck // the reverse direction is the point
		t.Fatal("ErrToolLimitExceeded must not match the more specific budget error")
	}
}

// TestAgentToolRecursiveGraphValidates checks that self and mutual AgentTool
// recursion passes graph validation.
func TestAgentToolRecursiveGraphValidates(t *testing.T) {
	selfRef := agent.NewRef("Self")
	selfTool, err := agent.NewAgentToolRef(selfRef)
	if err != nil {
		t.Fatal(err)
	}
	self := mustAgent(t, "Self", agent.WithModel("m"), agent.WithRef(selfRef), agent.WithAgentTools(selfTool))
	bRef := agent.NewRef("B")
	toB, err := agent.NewAgentToolRef(bRef)
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithAgentTools(toB))
	b, err := agent.NewAgentTool(a)
	if err != nil {
		t.Fatal(err)
	}
	mustAgent(t, "B", agent.WithModel("m"), agent.WithRef(bRef), agent.WithAgentTools(b))
	for _, start := range []*agent.Agent{self, a} {
		if err := validateAgentGraph(start, nil); err != nil {
			t.Fatal(err)
		}
	}
}
