package hooks_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/runinfo"
)

func TestErrorMatching(t *testing.T) {
	cause := errors.New("boom")
	err := fmt.Errorf("wrapped: %w", &hooks.Error{Hook: hooks.ToolStart, AgentID: "a1", Err: cause})
	if !errors.Is(err, hooks.ErrFailed) || !errors.Is(err, cause) {
		t.Fatalf("error %v must match ErrFailed and its cause", err)
	}
	var he *hooks.Error
	if !errors.As(err, &he) || he.Hook != hooks.ToolStart || he.AgentID != "a1" {
		t.Fatalf("errors.As = %+v", he)
	}
	if errors.Is(&hooks.Error{Hook: hooks.AgentEnd}, cause) {
		t.Fatal("an error without a cause matched an unrelated error")
	}
}

func TestErrorMessage(t *testing.T) {
	tests := []struct {
		name string
		err  *hooks.Error
		want string
	}{
		{"cause", &hooks.Error{Hook: hooks.LLMStart, AgentID: "a", Err: errors.New("denied")},
			`agents: hook failed: llm_start hook for agent "a": denied`},
		{"recovered panic", &hooks.Error{Hook: hooks.Handoff, AgentID: "a"},
			`agents: hook failed: handoff hook for agent "a": hook panicked`},
		{"long agent ID is truncated", &hooks.Error{Hook: hooks.Guardrail, AgentID: runinfo.AgentID(strings.Repeat("x", 40))},
			fmt.Sprintf(`agents: hook failed: guardrail hook for agent %q: hook panicked`, strings.Repeat("x", 32)+"...")},
	}
	for _, tt := range tests {
		if got := tt.err.Error(); got != tt.want {
			t.Errorf("%s: Error() = %q, want %q", tt.name, got, tt.want)
		}
	}
}

// TestNames pins the wire spelling of every hook name: they appear in error
// messages and are matched by applications.
func TestNames(t *testing.T) {
	want := map[hooks.Name]string{
		hooks.AgentStart: "agent_start", hooks.AgentEnd: "agent_end",
		hooks.LLMStart: "llm_start", hooks.LLMEnd: "llm_end",
		hooks.ToolStart: "tool_start", hooks.ToolEnd: "tool_end",
		hooks.Handoff: "handoff", hooks.Guardrail: "guardrail",
	}
	if len(want) != 8 {
		t.Fatal("hook names must be distinct")
	}
	for n, s := range want {
		if string(n) != s {
			t.Errorf("name %q, want %q", n, s)
		}
	}
}

func TestGuardrailVerdictString(t *testing.T) {
	tests := []struct {
		v    hooks.GuardrailVerdict
		want string
	}{
		{hooks.GuardrailPassed, "passed"}, {hooks.GuardrailTripped, "tripped"},
		{hooks.GuardrailRejected, "rejected"}, {hooks.GuardrailFailed, "failed"},
		{0, "GuardrailVerdict(0)"}, {9, "GuardrailVerdict(9)"},
	}
	for _, tt := range tests {
		if got := tt.v.String(); got != tt.want {
			t.Errorf("verdict %d = %q, want %q", uint8(tt.v), got, tt.want)
		}
	}
	if hooks.GuardrailPassed != 1 || hooks.GuardrailTripped != 2 || hooks.GuardrailRejected != 3 || hooks.GuardrailFailed != 4 {
		t.Error("verdict values changed")
	}
}

// TestGuardrailInfoUsesTheSingleKind compiles only while GuardrailInfo.Kind is
// the guardrail package's own type: there is one definition of a kind.
func TestGuardrailInfoUsesTheSingleKind(t *testing.T) {
	info := hooks.GuardrailInfo{Kind: guardrail.KindToolOutput}
	kindName := func(k guardrail.Kind) string { return k.String() }
	if got := kindName(info.Kind); got != "tool output" {
		t.Errorf("kind = %q", got)
	}
}

// TestZeroHooksObservesNothing: the zero value is usable, every callback field
// is nil, and a Hooks value copies by value without sharing its fields.
func TestZeroHooksObservesNothing(t *testing.T) {
	var h hooks.Hooks
	if h.OnAgentStart != nil || h.OnAgentEnd != nil || h.OnLLMStart != nil || h.OnLLMEnd != nil ||
		h.OnToolStart != nil || h.OnToolEnd != nil || h.OnHandoff != nil || h.OnGuardrail != nil {
		t.Fatal("zero Hooks has a callback")
	}
	calls := 0
	h.OnAgentStart = func(context.Context, hooks.AgentStartInfo) error { calls++; return nil }
	c := h
	c.OnAgentStart = nil
	if h.OnAgentStart == nil || c.OnAgentStart != nil {
		t.Fatal("copying Hooks shared its fields")
	}
	_ = h.OnAgentStart(context.Background(), hooks.AgentStartInfo{})
	if calls != 1 {
		t.Fatalf("calls = %d", calls)
	}
}
