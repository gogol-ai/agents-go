package hooks_test

import (
	"context"
	"fmt"
	"log"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// echoProvider answers every request with a fixed text.
type echoProvider struct{}

func (echoProvider) Generate(context.Context, model.Request) (model.Response, error) {
	text := "ok"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleHooks_guardrail() {
	noSecrets, err := guardrail.NewInput("no_secrets",
		func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
			return guardrail.Result{TripwireTriggered: strings.Contains(in.Input, "password")}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("example-model"), agent.WithInputGuardrails(noSecrets))
	if err != nil {
		log.Fatal(err)
	}
	audit := hooks.Hooks{OnGuardrail: func(_ context.Context, info hooks.GuardrailInfo) error {
		fmt.Printf("%s guardrail %s: %s\n", info.Kind, info.Guardrail, info.Verdict)
		return nil
	}}
	r, err := runner.New(runner.WithProvider(echoProvider{}), runner.WithRunHooks(audit))
	if err != nil {
		log.Fatal(err)
	}
	for _, input := range []string{"Hello", "My password is hunter2"} {
		if _, err := r.Run(context.Background(), ag, items.UserMessage(input)); err != nil {
			fmt.Println("run failed:", err != nil)
		}
	}
	// Output:
	// input guardrail no_secrets: passed
	// input guardrail no_secrets: tripped
	// run failed: true
}
