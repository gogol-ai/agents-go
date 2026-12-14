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

// twoCityProvider is a deterministic fake model: it asks for the weather of
// two cities in one response, then answers from the results, which arrive in
// call order.
type twoCityProvider struct{}

func (twoCityProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	var results []string
	for _, it := range req.Items {
		if it.Kind == items.ItemToolResult {
			var s string
			if err := json.Unmarshal([]byte(it.ToolResult.Output), &s); err != nil {
				return model.Response{}, err
			}
			results = append(results, s)
		}
	}
	if len(results) == 0 {
		call := func(id, city string) model.Output {
			return model.Output{Kind: model.OutputFunctionCall, ToolCall: &items.FunctionCall{
				ID: id, Name: "get_weather", Arguments: json.RawMessage(fmt.Sprintf(`{"city":%q}`, city)),
			}}
		}
		return model.Response{Output: []model.Output{call("call_1", "Oslo"), call("call_2", "Lima")}}, nil
	}
	text := fmt.Sprintf("%s; %s.", results[0], results[1])
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithToolConcurrency() {
	type weatherInput struct {
		City string `json:"city"`
	}
	// Each handler waits until the other one has started, which can happen
	// only when the two calls of the response run at the same time. Handlers
	// used with tool concurrency must be safe for concurrent calls.
	started := map[string]chan struct{}{"Oslo": make(chan struct{}), "Lima": make(chan struct{})}
	other := map[string]string{"Oslo": "Lima", "Lima": "Oslo"}
	weather, err := tool.FunctionFor("get_weather", "Returns the weather in a city.",
		func(ctx context.Context, in weatherInput) (string, error) {
			close(started[in.City])
			select {
			case <-started[other[in.City]]:
			case <-ctx.Done():
				return "", ctx.Err()
			}
			return in.City + " is clear", nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Forecaster",
		agent.WithModel("forecast-model"),
		agent.WithTools(weather))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(
		runner.WithProvider(twoCityProvider{}),
		runner.WithToolConcurrency(4)) // at most four handlers of one response at a time
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Weather in Oslo and Lima?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	// Output: Oslo is clear; Lima is clear.
}
