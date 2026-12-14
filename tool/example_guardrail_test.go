package tool_test

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

type guardedProvider struct{ n int }

func (p *guardedProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.n++
	if p.n == 1 {
		return model.Response{Output: []model.Output{{
			Kind:     model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{ID: "call-1", Name: "run_query", Arguments: json.RawMessage(`{"sql":"DROP TABLE users"}`)},
		}}}, nil
	}
	// The model sees the guardrail's message as the tool result.
	last := req.Items[len(req.Items)-1]
	text := "tool said: " + last.ToolResult.Output
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleNewInputGuardrail() {
	type input struct {
		SQL string `json:"sql"`
	}
	readOnly, _ := tool.NewInputGuardrail("read_only", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		if strings.Contains(strings.ToUpper(string(in.Arguments)), "DROP ") {
			return tool.RejectContent("only read-only queries are allowed"), nil
		}
		return tool.Allow(), nil
	})
	query, _ := tool.FunctionOf("run_query", "Runs a SQL query.",
		json.RawMessage(`{"type":"object","properties":{"sql":{"type":"string"}},"required":["sql"]}`),
		func(_ context.Context, in input) (string, error) { return "ok", nil },
		tool.WithInputGuardrails(readOnly))
	ag, _ := agent.New("analyst", agent.WithModel("m"), agent.WithTools(query))
	r, _ := runner.New(runner.WithProvider(&guardedProvider{}))

	res, err := r.Run(context.Background(), ag, items.UserMessage("Clean up the users table"))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(res.FinalOutput)
	// Output:
	// tool said: {"error":"only read-only queries are allowed"}
}
