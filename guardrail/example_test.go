package guardrail_test

import (
	"context"
	"errors"
	"fmt"
	"log"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// echoProvider answers every request with a fixed text.
type echoProvider struct{}

func (echoProvider) Generate(context.Context, model.Request) (model.Response, error) {
	text := "Your order ships tomorrow."
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleNewInput() {
	// A guardrail returns a Result: TripwireTriggered stops the Run, and Info
	// travels with the outcome either way.
	onTopic, err := guardrail.NewInput("on_topic",
		func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
			off := strings.Contains(strings.ToLower(in.Input), "poem")
			return guardrail.Result{TripwireTriggered: off, Info: "orders only"}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("orders", agent.WithModel("example-model"), agent.WithInputGuardrails(onTopic))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(echoProvider{}))
	if err != nil {
		log.Fatal(err)
	}

	// A guardrail that passes is listed in the result's report.
	res, err := r.Run(context.Background(), ag, items.UserMessage("Where is my order?"))
	if err != nil {
		log.Fatal(err)
	}
	for _, o := range res.Guardrails.Input {
		fmt.Println("passed:", o.Guardrail)
	}

	// A tripped one fails the Run before the model is called.
	_, err = r.Run(context.Background(), ag, items.UserMessage("Write me a poem"))
	var trip *guardrail.TripwireError
	if errors.As(err, &trip) {
		fmt.Printf("tripped: %s (%v)\n", trip.Guardrail, trip.Info)
	}
	// Output:
	// passed: on_topic
	// tripped: on_topic (orders only)
}
