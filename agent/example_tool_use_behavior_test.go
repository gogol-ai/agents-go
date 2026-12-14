package agent_test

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

// lookupOnlyProvider is a deterministic fake model that always asks for the
// weather in Oslo and counts how often it is called.
type lookupOnlyProvider struct{ calls *int }

func (p lookupOnlyProvider) Generate(ctx context.Context, _ model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	*p.calls++
	return model.Response{Output: []model.Output{{
		Kind:     model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: "call_1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)},
	}}}, nil
}

func ExampleWithToolUseBehavior() {
	type weatherInput struct {
		City string `json:"city"`
	}
	weather, err := tool.FunctionFor("get_weather", "Returns the weather in a city.",
		func(_ context.Context, in weatherInput) (string, error) {
			return in.City + ": sunny, 21°C", nil
		})
	if err != nil {
		log.Fatal(err)
	}
	// The tool's answer is the Agent's answer: no second model call is
	// needed to repeat it.
	ag, err := agent.New("Weather",
		agent.WithModel("example-model"),
		agent.WithTools(weather),
		agent.WithToolUseBehavior(agent.StopAtTools("get_weather")),
	)
	if err != nil {
		log.Fatal(err)
	}
	var calls int
	r, err := runner.New(runner.WithProvider(lookupOnlyProvider{calls: &calls}))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	fmt.Println("model calls:", calls)
	// Output:
	// Oslo: sunny, 21°C
	// model calls: 1
}
