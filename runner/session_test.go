package runner

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

func userItem(s string) items.Item      { return items.Item{Kind: items.ItemUser, Text: s} }
func assistantItem(s string) items.Item { return items.Item{Kind: items.ItemAssistant, Text: s} }
func callItem(id, name, args string) items.Item {
	c := call(id, name, args)
	return items.Item{Kind: items.ItemToolCall, ToolCall: &c}
}
func resultItem(id, out string) items.Item {
	return items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: id, Output: out}}
}

func TestSessionCommitErrorMatching(t *testing.T) {
	cause := errors.New("disk full")
	res := &agent.Result{FinalOutput: "done"}
	var err error = &SessionCommitError{Result: res, Items: []items.Item{userItem("hi")}, Err: cause}

	if !errors.Is(err, ErrSessionCommit) || !errors.Is(err, cause) {
		t.Fatalf("errors.Is failed: %v", err)
	}
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result != res || len(ce.Items) != 1 {
		t.Fatalf("errors.As: %+v", ce)
	}
	if got := err.Error(); got != "agents: session commit failed: disk full" {
		t.Fatalf("message = %q", got)
	}
	if !errors.Is(&SessionCommitError{}, ErrSessionCommit) {
		t.Fatal("nil cause must still match ErrSessionCommit")
	}
}

func TestSessionSentinelsDistinct(t *testing.T) {
	sess := []error{ErrSessionLoad, ErrSessionCommit, session.ErrConflict, session.ErrInvalidHistory}
	others := []error{agent.ErrInvalid, ErrInvalidConfig, model.ErrInvalidResponse, model.ErrUnsupportedAction,
		ErrMaxTurnsExceeded, ErrTotalTurnsExceeded, ErrAgentToolMaxTurnsExceeded, ErrInvalidStep, agent.ErrInvalidHandoff,
		agent.ErrAmbiguousHandoff, agent.ErrInvalidAgentTool, ErrAgentToolFailed, ErrAgentToolDepthExceeded,
		ErrToolCallBudgetExceeded, tool.ErrLimitExceeded, ErrDuplicateToolCall, context.Canceled, context.DeadlineExceeded}
	for _, s := range sess {
		for _, o := range others {
			if errors.Is(s, o) || errors.Is(o, s) {
				t.Errorf("%v and %v must not match", s, o)
			}
		}
		for _, s2 := range sess {
			if s != s2 && errors.Is(s, s2) {
				t.Errorf("%v matches %v", s, s2)
			}
		}
	}
	commit := &SessionCommitError{Err: errors.New("x")}
	for _, o := range others {
		if errors.Is(commit, o) {
			t.Errorf("commit error matches %v", o)
		}
	}
}

func TestValidateSessionHistory(t *testing.T) {
	valid := []items.Item{
		userItem("q1"), callItem("c1", "t", `{}`), callItem("c2", "t", `{}`),
		resultItem("c1", "1"), resultItem("c2", "2"), assistantItem("a1"),
		userItem("q2"), callItem("h1", "transfer_to_b", `{}`), resultItem("h1", `{"assistant":"B"}`), assistantItem("a2"),
	}
	reg, err := validateSessionHistory(valid)
	if err != nil {
		t.Fatal(err)
	}
	if len(reg) != 3 || !reg["c1"].completed || !reg["h1"].completed || reg["c2"].name != "t" {
		t.Fatalf("registry = %+v", reg)
	}
	if reg, err := validateSessionHistory(nil); err != nil || len(reg) != 0 {
		t.Fatalf("empty: %v %v", reg, err)
	}

	bad := map[string][]items.Item{
		"bad shape":          {{Kind: items.ItemUser, ToolCall: &items.FunctionCall{ID: "x", Name: "y"}}},
		"unknown kind":       {{Kind: "reasoning"}},
		"call without ID":    {{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{Name: "t"}}},
		"orphan result":      {userItem("q"), resultItem("c9", "x")},
		"double result":      {callItem("c1", "t", `{}`), resultItem("c1", "1"), resultItem("c1", "1")},
		"dangling call":      {userItem("q"), callItem("c1", "t", `{}`)},
		"repeated call ID":   {callItem("c1", "t", `{}`), resultItem("c1", "1"), callItem("c1", "t", `{}`), resultItem("c1", "1")},
		"result before call": {resultItem("c1", "1"), callItem("c1", "t", `{}`)},
	}
	for name, list := range bad {
		if _, err := validateSessionHistory(list); !errors.Is(err, session.ErrInvalidHistory) || errors.Is(err, ErrInvalidStep) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}
