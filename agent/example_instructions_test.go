package agent_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

type userNameKey struct{}

// echoInstructionsProvider is a deterministic fake model that answers with
// the instructions it received.
type echoInstructionsProvider struct{}

func (echoInstructionsProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	text := "instructions: " + req.Instructions
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithInstructionsFunc() {
	ag, err := agent.New("Assistant",
		agent.WithModel("example-model"),
		agent.WithInstructionsFunc(func(ctx context.Context, in agent.InstructionsInput) (string, error) {
			name, ok := ctx.Value(userNameKey{}).(string)
			if !ok {
				return "", fmt.Errorf("no user name in context")
			}
			return fmt.Sprintf("You are %s. Address the user as %s.", in.Agent.Name, name), nil
		}),
	)
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(echoInstructionsProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.WithValue(context.Background(), userNameKey{}, "Ada")
	res, err := r.Run(ctx, ag, items.UserMessage("Hello"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput)
	fmt.Println(ag.HasInstructionsFunc(), ag.Instructions() == "")
	// Output:
	// instructions: You are Assistant. Address the user as Ada.
	// true true
}
