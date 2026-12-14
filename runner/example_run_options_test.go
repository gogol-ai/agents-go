package runner_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// modelEchoProvider answers with the model name it was asked for.
type modelEchoProvider struct{}

func (modelEchoProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	text := "answered by " + req.Model
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleOverrideModel() {
	ag, err := agent.New("assistant", agent.WithModel("large-model"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(modelEchoProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	for _, opts := range [][]runner.RunOption{nil, {runner.OverrideModel("small-model")}} {
		res, err := r.Run(ctx, ag, items.UserMessage("Hello"), opts...)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(res.FinalOutput)
	}
	// Output:
	// answered by large-model
	// answered by small-model
}
