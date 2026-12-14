package mcp_test

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/mcp"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

func TestToolApproval(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()

	onlyBig := func(_ context.Context, in tool.ApprovalInput) (bool, error) {
		return string(in.Arguments) == `{"big":true}`, nil
	}
	tests := []struct {
		name      string
		opts      []mcp.ToolOption
		call      items.FunctionCall
		wantPause bool
		pending   string
	}{
		{"all tools", []mcp.ToolOption{mcp.WithApproval(tool.RequireApproval())},
			items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{}`)}, true, "echo"},
		{"selected tool is gated", []mcp.ToolOption{mcp.WithApprovalFor(tool.RequireApproval(), "boom"), mcp.WithNamePrefix("p_")},
			items.FunctionCall{ID: "1", Name: "p_boom", Arguments: json.RawMessage(`{}`)}, true, "p_boom"},
		{"other tool is not", []mcp.ToolOption{mcp.WithApprovalFor(tool.RequireApproval(), "boom")},
			items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{}`)}, false, ""},
		{"policy decides: yes", []mcp.ToolOption{mcp.WithApproval(onlyBig)},
			items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{"big":true}`)}, true, "echo"},
		{"policy decides: no", []mcp.ToolOption{mcp.WithApproval(onlyBig)},
			items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{"big":false}`)}, false, ""},
		{"no option", nil, items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{}`)}, false, ""},
		{"last option wins", []mcp.ToolOption{mcp.WithApproval(tool.RequireApproval()), mcp.WithApprovalFor(tool.RequireApproval(), "boom")},
			items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{}`)}, false, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tools, err := mcp.Tools(ctx, c, tc.opts...)
			if err != nil {
				t.Fatal(err)
			}
			ag, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(tools...))
			r, _ := runner.New(runner.WithProvider(echoProvider{calls: []items.FunctionCall{tc.call}}))
			_, err = r.Run(ctx, ag, items.UserMessage("go"))
			var paused *runner.InterruptedError
			if tc.wantPause {
				if !errors.As(err, &paused) || len(paused.Pending) != 1 || paused.Pending[0].Tool != tc.pending {
					t.Fatalf("want a pause on %s, got %v", tc.pending, err)
				}
				// Approving lets the server call run.
				if err := paused.State.Approve(paused.Pending[0].CallID); err != nil {
					t.Fatal(err)
				}
				if res, err := r.Resume(ctx, ag, paused.State); err != nil || res.FinalOutput == "" {
					t.Fatalf("resume: %q %v", res.FinalOutput, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
		})
	}
	if _, err := mcp.Tools(ctx, c, mcp.WithApproval(nil)); err == nil {
		t.Error("nil policy must fail")
	}
	if _, err := mcp.Tools(ctx, c, mcp.WithApprovalFor(nil, "x")); err == nil {
		t.Error("nil policy must fail")
	}
}
