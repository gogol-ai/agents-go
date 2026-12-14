package checks_test

import (
	"context"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// This example stops a Run whose input contains personal data and keeps
// credentials out of the final answer.
func ExampleInput() {
	pii, err := checks.NewPII("pii")
	if err != nil {
		panic(err)
	}
	secrets, err := checks.NewSecrets("secrets")
	if err != nil {
		panic(err)
	}
	in, err := checks.Input("screen_input", []checks.Check{pii})
	if err != nil {
		panic(err)
	}
	out, err := checks.Output("no_credentials", secrets)
	if err != nil {
		panic(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"),
		agent.WithInputGuardrails(in), agent.WithOutputGuardrails(out))
	if err != nil {
		panic(err)
	}

	provider := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		panic(err)
	}
	_, err = r.Run(context.Background(), ag, items.UserMessage("Email ann@example.com"))
	var trip *guardrail.TripwireError
	if errors.As(err, &trip) {
		fmt.Println(trip.Info)
	}
	// Output:
	// guardrail "screen_input": 1 finding(s): pii/email=1
}

// This example rejects tool calls whose arguments carry credentials; the
// model gets an error result and the Run continues.
func ExampleToolInput() {
	secrets, err := checks.NewSecrets("secrets")
	if err != nil {
		panic(err)
	}
	guard, err := checks.ToolInput("no_credentials", checks.Reject, secrets)
	if err != nil {
		panic(err)
	}
	fnTool, err := tool.FunctionOf("search", "Search the web.", []byte(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`),
		func(_ context.Context, in struct {
			Q string `json:"q"`
		}) (tool.PlainText, error) {
			return tool.PlainText("results for " + in.Q), nil
		}, tool.WithInputGuardrails(guard))
	if err != nil {
		panic(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		panic(err)
	}
	provider := &scripted{steps: map[string][]model.Response{"m": {
		call("c1", "search", `{"q":"is `+awsKey+` valid?"}`),
		text("I can't search for credentials."),
	}}}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		panic(err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("check my key")); err != nil {
		panic(err)
	}
	fmt.Println(provider.toolResults()[0])
	// Output:
	// {"error":"guardrail \"no_credentials\" rejected the call: aws_access_key"}
}
