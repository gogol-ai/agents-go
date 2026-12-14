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

// settingsProvider reports the settings it was given and a fixed usage.
type settingsProvider struct{}

func (settingsProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	s := req.Settings
	fmt.Printf("temperature=%v max_output_tokens=%d\n", *s.Temperature, *s.MaxOutputTokens)
	text := "billing"
	return model.Response{
		Output: []model.Output{{Kind: model.OutputText, Text: &text}},
		Usage:  &model.Usage{InputTokens: 42, OutputTokens: 3},
	}, nil
}

func ExampleWithModelSettings() {
	// The Runner's settings are defaults for every Agent it executes.
	r, err := runner.New(runner.WithProvider(settingsProvider{}),
		runner.WithDefaultModelSettings(model.Settings{
			Temperature:     model.Ptr(0.7),
			MaxOutputTokens: model.Ptr(1000),
		}))
	if err != nil {
		log.Fatal(err)
	}
	// An Agent overrides only the fields it sets.
	classifier, err := agent.New("classifier", agent.WithModel("example-model"),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.0)}))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), classifier, items.UserMessage("Where is my invoice?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s: %d input + %d output = %d tokens\n", result.FinalOutput,
		result.Usage.InputTokens, result.Usage.OutputTokens, result.Usage.TotalTokens)
	// Output:
	// temperature=0 max_output_tokens=1000
	// billing: 42 input + 3 output = 45 tokens
}
