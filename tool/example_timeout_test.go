package tool_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// resultEchoProvider calls the "lookup" tool once and then answers with the
// output of the tool result it received.
type resultEchoProvider struct{}

func (resultEchoProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	for _, it := range req.Items {
		if it.Kind == items.ItemToolResult {
			text := "tool said " + it.ToolResult.Output
			return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
		}
	}
	return model.Response{Output: []model.Output{{
		Kind:     model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: "call-1", Name: "lookup", Arguments: json.RawMessage(`{}`)},
	}}}, nil
}

func ExampleWithTimeout() {
	// The handler waits on its context, so it stops when the deadline passes.
	lookup, err := tool.FunctionOf("lookup", "Looks something up slowly", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			select {
			case <-time.After(time.Minute):
				return "found", nil
			case <-ctx.Done():
				return "", ctx.Err()
			}
		},
		tool.WithTimeout(50*time.Millisecond))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithTools(lookup))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(resultEchoProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("Look it up"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput)
	// Output:
	// tool said {"error":"tool timed out"}
}
