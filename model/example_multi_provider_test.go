package model_test

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// namedProvider is a deterministic fake of one model service. It prints the
// model it was asked for. The "fast" service hands every question to the
// specialist; the "smart" one answers.
type namedProvider struct{ name string }

func (p namedProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	fmt.Printf("%s provider serves model %q\n", p.name, req.Model)
	if p.name == "fast" {
		return model.Response{Output: []model.Output{{
			Kind:     model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{ID: "call_1", Name: "transfer_to_specialist", Arguments: []byte(`{}`)},
		}}}, nil
	}
	text := "42."
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleMultiProvider() {
	router, err := model.NewMultiProvider(
		model.WithRoute("fast", namedProvider{"fast"}),
		model.WithRoute("smart", namedProvider{"smart"}))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(router))
	if err != nil {
		log.Fatal(err)
	}
	specialist, err := agent.New("Specialist", agent.WithModel("smart/model-x"))
	if err != nil {
		log.Fatal(err)
	}
	triage, err := agent.New("Triage", agent.WithModel("fast/model-a"),
		agent.WithHandoffs(agent.HandoffTo(specialist)))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), triage, items.UserMessage("What is six times seven?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.LastAgent.Name(), "answered:", result.FinalOutput)

	// A model without a route fails the Run before any provider is called.
	lost, err := agent.New("Lost", agent.WithModel("other/model-y"))
	if err != nil {
		log.Fatal(err)
	}
	_, err = r.Run(context.Background(), lost, items.UserMessage("Hello?"))
	fmt.Println(errors.Is(err, model.ErrNoRoute), err)
	// Output:
	// fast provider serves model "model-a"
	// smart provider serves model "model-x"
	// Specialist answered: 42.
	// true agents: no model route: agent "Lost" has model "other/model-y"
}
