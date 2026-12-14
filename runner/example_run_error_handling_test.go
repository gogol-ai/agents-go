package runner_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// replayProvider is a deterministic fake model that replays its responses
// in order and then keeps repeating the last one.
type replayProvider struct {
	responses []model.Response
	calls     int
}

func (p *replayProvider) Generate(ctx context.Context, _ model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	i := min(p.calls, len(p.responses)-1)
	p.calls++
	return p.responses[i], nil
}

func textResponse(text string) model.Response {
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}
}

func ExampleWithToolErrorPolicy() {
	// The model first calls a tool the Agent does not have.
	provider := &replayProvider{responses: []model.Response{
		{Output: []model.Output{{Kind: model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{ID: "call_1", Name: "lookup_weather", Arguments: json.RawMessage(`{}`)}}}},
		textResponse("Sorry, I cannot look up the weather."),
	}}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider),
		runner.WithToolErrorPolicy(runner.ToolErrorPolicy{NotFound: runner.ReturnErrorToModel}))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult {
			fmt.Println("tool result:", it.ToolResult.Output)
		}
	}
	fmt.Println("final:", res.FinalOutput)
	// Output:
	// tool result: {"error":"tool not found","tool":"lookup_weather"}
	// final: Sorry, I cannot look up the weather.
}

func ExampleWithRecoveryHandler_refusal() {
	refusal := "I can't help with that."
	provider := &replayProvider{responses: []model.Response{
		{Output: []model.Output{{Kind: model.OutputRefusal, Text: &refusal}}},
	}}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	// Answer politely instead of failing with ErrModelRefusal.
	polite := func(_ context.Context, in runner.RecoveryInput) (runner.RecoveryDecision, error) {
		return runner.RecoveryDecision{Recover: true, Output: "I'm not able to answer that, but I can help with something else."}, nil
	}
	r, err := runner.New(runner.WithProvider(provider), runner.WithRecoveryHandler(polite))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("Tell me a secret"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput)
	fmt.Println("recovered:", errors.Is(res.Recovered, runner.ErrModelRefusal))
	// Output:
	// I'm not able to answer that, but I can help with something else.
	// recovered: true
}
