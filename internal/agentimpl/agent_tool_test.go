package agentimpl

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/tool"
)

// mustAgentTool builds an AgentTool or fails the test.
func mustAgentTool(t *testing.T, target *Agent, opts ...AgentToolOption) *AgentTool {
	t.Helper()
	at, err := NewAgentTool(target, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return at
}

func TestNewAgentToolDefaults(t *testing.T) {
	target := mustAgent(t, "Research Assistant", WithModel("m"))
	at := mustAgentTool(t, target)
	if at.Name() != "research_assistant" {
		t.Errorf("name = %q", at.Name())
	}
	if at.Description() != "Delegate a task to the Research Assistant agent and return its final answer." {
		t.Errorf("description = %q", at.Description())
	}
	if at.resolve() != target {
		t.Error("target not resolved")
	}
	if AgentToolMaxTurns(at) != 0 {
		t.Fatalf("default max turns = %d, want 0 (the Runner's default)", AgentToolMaxTurns(at))
	}

	ref := NewRef("Later Agent")
	rt, err := NewAgentToolRef(ref)
	if err != nil || rt.Name() != "later_agent" || rt.resolve() != nil {
		t.Fatalf("ref tool = %+v, %v", rt, err)
	}
}

func TestNewAgentToolInvalid(t *testing.T) {
	ok := mustAgent(t, "A", WithModel("m"))
	tests := map[string]func() (*AgentTool, error){
		"nil target":        func() (*AgentTool, error) { return NewAgentTool(nil) },
		"zero-value target": func() (*AgentTool, error) { return NewAgentTool(&Agent{}) },
		"nil ref":           func() (*AgentTool, error) { return NewAgentToolRef(nil) },
		"empty ref name":    func() (*AgentTool, error) { return NewAgentToolRef(NewRef(" ")) },
		"nil option":        func() (*AgentTool, error) { return NewAgentTool(ok, nil) },
		"invalid name":      func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolName("bad name")) },
		"empty name":        func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolName("")) },
		"long name": func() (*AgentTool, error) {
			return NewAgentTool(ok, WithAgentToolName(strings.Repeat("a", 65)))
		},
		"empty description":  func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolDescription("")) },
		"blank description":  func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolDescription(" \t")) },
		"zero max turns":     func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolMaxTurns(0)) },
		"negative max turns": func() (*AgentTool, error) { return NewAgentTool(ok, WithAgentToolMaxTurns(-2)) },
		"underivable name": func() (*AgentTool, error) {
			return NewAgentTool(mustAgent(t, "日本語", WithModel("m")))
		},
		"over-long derived": func() (*AgentTool, error) {
			return NewAgentTool(mustAgent(t, strings.Repeat("a", 65), WithModel("m")))
		},
		"ref nil option": func() (*AgentTool, error) { return NewAgentToolRef(NewRef("R"), nil) },
	}
	for name, fn := range tests {
		at, err := fn()
		if at != nil || !errors.Is(err, ErrInvalidAgentTool) {
			t.Errorf("%s: at = %v, err = %v; want ErrInvalidAgentTool", name, at, err)
		}
	}
}

func TestAgentToolOptionsLaterWin(t *testing.T) {
	at := mustAgentTool(t, mustAgent(t, "A", WithModel("m")),
		WithAgentToolName("first"), WithAgentToolDescription("one"),
		WithAgentToolName("second"), WithAgentToolDescription("two"),
		WithAgentToolMaxTurns(2), WithAgentToolMaxTurns(3))
	if at.Name() != "second" || at.Description() != "two" || at.maxTurns != 3 {
		t.Fatalf("got %q / %q", at.Name(), at.Description())
	}
}

func TestDefaultAgentToolName(t *testing.T) {
	tests := []struct {
		in, want string
		ok       bool
	}{
		{"Research Assistant", "research_assistant", true},
		{"  --Refunds & Returns--  ", "refunds_returns", true},
		{"Tier 2", "tier_2", true},
		{strings.Repeat("a", 64), strings.Repeat("a", 64), true},
		{strings.Repeat("a", 65), "", false},
		{"日本語", "", false},
	}
	for _, tt := range tests {
		got, err := defaultAgentToolName(tt.in)
		if tt.ok {
			if err != nil || got != tt.want || validateToolName(got) != nil {
				t.Errorf("%q: got %q, %v; want %q", tt.in, got, err, tt.want)
			}
			continue
		}
		if !errors.Is(err, ErrInvalidAgentTool) || !strings.Contains(err.Error(), "WithAgentToolName") {
			t.Errorf("%q: err = %v", tt.in, err)
		}
	}
	// Shared transform: handoff names are the same base with a prefix.
	h, _ := defaultHandoffName("Research Assistant")
	if h != handoffNamePrefix+"research_assistant" {
		t.Errorf("handoff name = %q", h)
	}
}

func TestAgentToolArguments(t *testing.T) {
	for _, args := range []string{`{"input":"x"}`, `{"input":""}`, ` {"input":"multi\nline"} `} {
		if _, err := DecodeAgentToolArguments(json.RawMessage(args)); err != nil {
			t.Errorf("%s: %v", args, err)
		}
	}
	got, _ := DecodeAgentToolArguments(json.RawMessage(`{"input":"task"}`))
	if got != "task" {
		t.Errorf("input = %q", got)
	}
	bad := map[string]tool.ArgumentsReason{
		`{}`:                         tool.ArgumentsSchemaViolation,
		`{"input":1}`:                tool.ArgumentsSchemaViolation,
		`{"input":"x","y":1}`:        tool.ArgumentsSchemaViolation,
		`{"Input":"x"}`:              tool.ArgumentsSchemaViolation,
		`[]`:                         tool.ArgumentsInvalidJSON,
		`{"input":`:                  tool.ArgumentsInvalidJSON,
		`"x"`:                        tool.ArgumentsInvalidJSON,
		`{"input":null}`:             tool.ArgumentsSchemaViolation,
		`{"input":["a","b"]}`:        tool.ArgumentsSchemaViolation,
		`{"input":{"a":"b"}}`:        tool.ArgumentsSchemaViolation,
		`{"input":"x","input2":"y"}`: tool.ArgumentsSchemaViolation,
	}
	for args, reason := range bad {
		_, err := DecodeAgentToolArguments(json.RawMessage(args))
		var ae *tool.ArgumentsError
		if !errors.As(err, &ae) || !errors.Is(err, tool.ErrArguments) || ae.Reason != reason {
			t.Errorf("%s: err = %v, want reason %s", args, err, reason)
		}
	}
	if !json.Valid([]byte(agentToolParameters)) {
		t.Fatal("schema is not valid JSON")
	}
}

func TestWithAgentToolsRejectsInvalid(t *testing.T) {
	for name, at := range map[string]*AgentTool{"nil": nil, "zero value": {}} {
		_, err := New("a", WithModel("m"), WithAgentTools(at))
		if !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestWithAgentToolsAccumulatesAndCopies(t *testing.T) {
	b := mustAgentTool(t, mustAgent(t, "B", WithModel("m")))
	c := mustAgentTool(t, mustAgent(t, "C", WithModel("m")))
	d := mustAgentTool(t, mustAgent(t, "D", WithModel("m")))
	list := []*AgentTool{b, c}
	a := mustAgent(t, "A", WithModel("m"), WithAgentTools(list...), WithAgentTools(d))
	list[0] = d
	if len(a.agentTools) != 3 || a.agentTools[0].Name() != b.Name() || a.agentTools[1].Name() != c.Name() || a.agentTools[2].Name() != d.Name() {
		t.Fatalf("agent tools = %v", a.agentTools)
	}
	if a.agentToolIndex["b"] == nil || a.agentToolIndex["d"] == nil {
		t.Fatalf("index = %v", a.agentToolIndex)
	}
}

func TestAgentToolNameCollisions(t *testing.T) {
	x := mustAgent(t, "X", WithModel("m"))
	y := mustAgent(t, "Y", WithModel("m"))
	atX := func() *AgentTool { return mustAgentTool(t, x, WithAgentToolName("op")) }
	tests := map[string][]Option{
		"duplicate agent tools": {WithAgentTools(atX(), mustAgentTool(t, y, WithAgentToolName("op")))},
		"same tool twice":       {WithAgentTools(mustAgentTool(t, x)), WithAgentTools(mustAgentTool(t, x))},
		"vs function tool":      {WithTools(mustTool(t, "op")), WithAgentTools(atX())},
		"vs function tool rev":  {WithAgentTools(atX()), WithTools(mustTool(t, "op"))},
		"vs handoff":            {WithAgentTools(atX()), WithHandoffs(HandoffTo(y, WithHandoffName("op")))},
		"vs handoff rev":        {WithHandoffs(HandoffTo(y, WithHandoffName("op"))), WithAgentTools(atX())},
	}
	for name, opts := range tests {
		_, err := New("A", append([]Option{WithModel("m")}, opts...)...)
		if !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), `"op"`) && !strings.Contains(err.Error(), `"x"`) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// Distinct names coexist.
	a := mustAgent(t, "A", WithModel("m"), WithTools(mustTool(t, "f")),
		WithAgentTools(mustAgentTool(t, x)), WithHandoffs(HandoffTo(y)))
	if len(a.toolIndex)+len(a.agentToolIndex)+len(a.handoffIndex) != 3 {
		t.Fatal("expected three operations")
	}
}

func TestAgentToolRecursiveGraphsConstruct(t *testing.T) {
	selfRef := NewRef("Self")
	selfTool, err := NewAgentToolRef(selfRef)
	if err != nil {
		t.Fatal(err)
	}
	self := mustAgent(t, "Self", WithModel("m"), WithRef(selfRef), WithAgentTools(selfTool))
	if selfTool.resolve() != self || self.agentToolIndex["self"] == nil {
		t.Fatal("self-recursive tool not bound")
	}

	bRef := NewRef("B")
	toB, _ := NewAgentToolRef(bRef)
	a := mustAgent(t, "A", WithModel("m"), WithAgentTools(toB))
	b := mustAgent(t, "B", WithModel("m"), WithRef(bRef), WithAgentTools(mustAgentTool(t, a)))
	if toB.resolve() != b || b.agentTools[0].resolve() != a {
		t.Fatal("mutual recursion not bound")
	}
}
