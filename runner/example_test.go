package runner_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// fakeProvider is a deterministic model.Provider that returns a fixed reply.
// It needs no network access or API key, which makes this pattern useful for
// tests. Applications supply a real model.Provider implementation in its place.
type fakeProvider struct{ reply string }

func (p fakeProvider) Generate(ctx context.Context, _ model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	text := p.reply
	return model.Response{
		Output: []model.Output{{Kind: model.OutputText, Text: &text}},
	}, nil
}

func ExampleRunner_Run() {
	ag, err := agent.New("greeter",
		agent.WithModel("example-model"),
		agent.WithInstructions("Reply with a short greeting."),
	)
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(fakeProvider{reply: "Hello, Gopher!"}))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), ag, items.UserMessage("Say hello."))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	fmt.Println("turns:", result.Turns)
	// Output:
	// Hello, Gopher!
	// turns: 1
}

// weatherProvider is a deterministic fake model: it calls get_weather once,
// then answers using the tool result it receives.
type weatherProvider struct{}

func (weatherProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	last := req.Items[len(req.Items)-1]
	if last.Kind == items.ItemToolResult {
		text := "Tool said " + last.ToolResult.Output
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
	}
	return model.Response{Output: []model.Output{{
		Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{
			ID:        "call_1",
			Name:      "get_weather",
			Arguments: json.RawMessage(`{"city":"Oslo"}`),
		},
	}}}, nil
}

func Example_functionOf() {
	type WeatherInput struct {
		City string `json:"city"`
	}
	type WeatherOutput struct {
		Temperature int `json:"temperature"`
	}

	weather, err := tool.FunctionOf(
		"get_weather",
		"Get the current temperature for a city",
		json.RawMessage(`{
			"type": "object",
			"properties": {"city": {"type": "string"}},
			"required": ["city"],
			"additionalProperties": false
		}`),
		func(ctx context.Context, in WeatherInput) (WeatherOutput, error) {
			return WeatherOutput{Temperature: 4}, nil
		},
	)
	if err != nil {
		log.Fatal(err)
	}

	ag, err := agent.New("weather",
		agent.WithModel("example-model"),
		agent.WithInstructions("Use get_weather to answer weather questions."),
		agent.WithTools(weather),
	)
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(weatherProvider{}))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), ag, items.UserMessage("How cold is Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	fmt.Println("turns:", result.Turns)
	// Output:
	// Tool said {"temperature":4}
	// turns: 2
}
