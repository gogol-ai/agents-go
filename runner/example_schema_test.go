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

// WeatherArgs are the arguments of the get_weather tool. The schema the
// model sees is generated from this type.
type WeatherArgs struct {
	City string  `json:"city" jsonschema:"description=City name"`
	Unit *string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
}

// scriptedToolProvider calls get_weather once, then answers with the tool's
// result.
type scriptedToolProvider struct{}

func (scriptedToolProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	last := req.Items[len(req.Items)-1]
	if last.Kind == items.ItemToolResult {
		text := "Tool said: " + last.ToolResult.Output
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
	}
	return model.Response{Output: []model.Output{{
		Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{
			ID:        "call_1",
			Name:      "get_weather",
			Arguments: json.RawMessage(`{"city":"Oslo","unit":null}`),
		},
	}}}, nil
}

func Example_functionFor() {
	fnTool, err := tool.FunctionFor("get_weather", "Get the current weather",
		func(ctx context.Context, in WeatherArgs) (string, error) {
			unit := "celsius"
			if in.Unit != nil {
				unit = *in.Unit
			}
			return fmt.Sprintf("4 degrees %s in %s", unit, in.City), nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("weather",
		agent.WithModel("example-model"),
		agent.WithTools(fnTool),
	)
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(scriptedToolProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	// Output:
	// Tool said: "4 degrees celsius in Oslo"
}
