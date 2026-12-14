package runner_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runner"

	"github.com/gogol-ai/agents-go/tool"
)

func ExampleWithRunHooks() {
	weather, err := tool.FunctionOf("get_weather", "Get the current temperature for a city",
		json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
		func(ctx context.Context, in struct {
			City string `json:"city"`
		}) (int, error) {
			return 4, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("weather", agent.WithModel("example-model"), agent.WithTools(weather))
	if err != nil {
		log.Fatal(err)
	}

	// hooks.Hooks observe the Run synchronously; returning an error would fail it.
	logger := hooks.Hooks{
		OnAgentStart: func(ctx context.Context, info hooks.AgentStartInfo) error {
			fmt.Printf("agent %s started at depth %d\n", info.Agent.Name, info.Depth)
			return nil
		},
		OnLLMStart: func(ctx context.Context, info hooks.LLMStartInfo) error {
			fmt.Printf("model call with %d items\n", len(info.Request.Items))
			return nil
		},
		OnToolEnd: func(ctx context.Context, info hooks.ToolEndInfo) error {
			fmt.Printf("tool %s returned %s\n", info.Call.Name, info.Result.Output)
			return nil
		},
		OnAgentEnd: func(ctx context.Context, info hooks.AgentEndInfo) error {
			fmt.Printf("agent %s answered %q\n", info.Agent.Name, info.Output)
			return nil
		},
	}

	r, err := runner.New(runner.WithProvider(weatherProvider{}), runner.WithRunHooks(logger))
	if err != nil {
		log.Fatal(err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("How cold is Oslo?")); err != nil {
		log.Fatal(err)
	}
	// Output:
	// agent weather started at depth 0
	// model call with 1 items
	// tool get_weather returned 4
	// model call with 3 items
	// agent weather answered "Tool said 4"
}
