package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// alwaysCallsProvider answers every request with a new call to "search".
type alwaysCallsProvider struct{ n int }

func (p *alwaysCallsProvider) Generate(context.Context, model.Request) (model.Response, error) {
	p.n++
	return model.Response{Output: []model.Output{{
		Kind:     model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: fmt.Sprintf("call-%d", p.n), Name: "search", Arguments: json.RawMessage(`{}`)},
	}}}, nil
}

func ExampleWithRecoveryHandler() {
	search, err := tool.FunctionOf("search", "Searches the catalog", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { return "nothing yet", nil })
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithTools(search))
	if err != nil {
		log.Fatal(err)
	}
	// Recover from turn exhaustion only; every other recoverable error
	// (a refusal, a rejected final answer) keeps failing the Run.
	apologize := func(_ context.Context, in runner.RecoveryInput) (runner.RecoveryDecision, error) {
		if !errors.Is(in.Cause, runner.ErrMaxTurnsExceeded) {
			return runner.RecoveryDecision{}, nil
		}
		return runner.RecoveryDecision{Recover: true, Output: "Sorry, I could not finish in 3 steps."}, nil
	}
	r, err := runner.New(runner.WithProvider(&alwaysCallsProvider{}),
		runner.WithMaxTurns(3), runner.WithRecoveryHandler(apologize))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("Find it"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput, errors.Is(res.Recovered, runner.ErrMaxTurnsExceeded))
	// Output:
	// Sorry, I could not finish in 3 steps. true
}
