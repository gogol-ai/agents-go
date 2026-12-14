package runner_test

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// weatherStreamer is a deterministic streaming fake: it first calls the
// weather tool, then streams an answer in two deltas.
type weatherStreamer struct{}

func (weatherStreamer) Generate(context.Context, model.Request) (model.Response, error) {
	return model.Response{}, fmt.Errorf("not used")
}

func (weatherStreamer) GenerateStream(_ context.Context, req model.Request) iter.Seq2[model.StreamEvent, error] {
	return func(yield func(model.StreamEvent, error) bool) {
		var resp model.Response
		if last := req.Items[len(req.Items)-1]; last.Kind == items.ItemUser {
			call := items.FunctionCall{ID: "call_1", Name: "get_weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)}
			resp.Output = []model.Output{{Kind: model.OutputFunctionCall, ToolCall: &call}}
		} else {
			for _, d := range []string{"Sunny, ", "18°C."} {
				if !yield(model.StreamEvent{Kind: model.StreamTextDelta, Delta: d}, nil) {
					return
				}
			}
			text := "Sunny, 18°C."
			resp.Output = []model.Output{{Kind: model.OutputText, Text: &text}}
		}
		yield(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}, nil)
	}
}

func ExampleRunner_RunStreamed() {
	type in struct {
		City string `json:"city"`
	}
	weather, err := tool.FunctionOf("get_weather", "Current weather for a city",
		json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
		func(_ context.Context, a in) (string, error) { return "sunny, 18°C in " + a.City, nil })
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Forecaster", agent.WithModel("example-model"), agent.WithTools(weather))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(weatherStreamer{}))
	if err != nil {
		log.Fatal(err)
	}

	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	for ev := range stream.Events() {
		switch e := ev.(type) {
		case runner.AgentUpdatedEvent:
			fmt.Println("agent:", e.Agent.Name())
		case runner.RawModelEvent:
			fmt.Printf("delta: %q\n", e.Event.Delta)
		case runner.ItemEvent:
			switch e.Name {
			case runner.ItemEventToolCalled:
				fmt.Println("tool called:", e.Item.ToolCall.Name, e.Item.ToolCall.ID)
			case runner.ItemEventToolOutput:
				fmt.Println("tool output:", e.Item.ToolResult.CallID, e.Item.ToolResult.Output)
			case runner.ItemEventMessageOutput:
				fmt.Println("message:", e.Item.Text)
			}
		}
	}
	result, err := stream.Result()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("final:", result.FinalOutput, "turns:", result.Turns)
	// Output:
	// agent: Forecaster
	// tool called: get_weather call_1
	// tool output: call_1 "sunny, 18°C in Oslo"
	// delta: "Sunny, "
	// delta: "18°C."
	// message: Sunny, 18°C.
	// final: Sunny, 18°C. turns: 2
}
