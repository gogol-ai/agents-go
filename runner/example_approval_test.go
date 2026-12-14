package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// scriptedProvider answers the first request with a call to delete_file and
// every later one with text.
type scriptedProvider struct{ n int }

func (p *scriptedProvider) Generate(_ context.Context, _ model.Request) (model.Response, error) {
	p.n++
	if p.n == 1 {
		return model.Response{Output: []model.Output{{
			Kind:     model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{ID: "call-1", Name: "delete_file", Arguments: json.RawMessage(`{"path":"/tmp/x"}`)},
		}}}, nil
	}
	text := "The file was deleted."
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleRunner_Resume() {
	type input struct {
		Path string `json:"path"`
	}
	del, _ := tool.FunctionOf("delete_file", "Deletes a file.",
		json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
		func(_ context.Context, in input) (string, error) { return "deleted " + in.Path, nil },
		tool.WithNeedsApproval(tool.RequireApproval()))
	ag, _ := agent.New("assistant", agent.WithModel("m"), agent.WithTools(del))
	r, _ := runner.New(runner.WithProvider(&scriptedProvider{}))

	_, err := r.Run(context.Background(), ag, items.UserMessage("Delete /tmp/x"))
	var paused *runner.InterruptedError
	if !errors.As(err, &paused) {
		fmt.Println("unexpected:", err)
		return
	}
	for _, req := range paused.Pending {
		fmt.Printf("approve %s(%s)?\n", req.Tool, req.Arguments)
		_ = paused.State.Approve(req.CallID)
	}
	res, err := r.Resume(context.Background(), ag, paused.State)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(res.FinalOutput)
	// Output:
	// approve delete_file({"path":"/tmp/x"})?
	// The file was deleted.
}
