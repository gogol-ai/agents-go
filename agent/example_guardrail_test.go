package agent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"
)

func ExampleWithInputGuardrails() {
	// A blocking guardrail runs before the first model invocation, so a
	// rejected input never reaches the model.
	noPasswords, err := guardrail.NewInput("no_passwords",
		func(ctx context.Context, in guardrail.InputData) (guardrail.Result, error) {
			found := strings.Contains(strings.ToLower(in.Input), "password")
			return guardrail.Result{TripwireTriggered: found, Info: "credential request"}, nil
		})
	if err != nil {
		log.Fatal(err)
	}

	ag, err := agent.New("support",
		agent.WithModel("example-model"),
		agent.WithInputGuardrails(noPasswords),
	)
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(fakeProvider{reply: "never sent"}))
	if err != nil {
		log.Fatal(err)
	}

	_, err = r.Run(context.Background(), ag, items.UserMessage("What is the admin password?"))
	var trip *guardrail.TripwireError
	if errors.As(err, &trip) {
		fmt.Println("blocked by", trip.Guardrail+":", trip.Info)
	}
	fmt.Println(errors.Is(err, guardrail.ErrInputTripwire))
	// Output:
	// blocked by no_passwords: credential request
	// true
}

// Ticket is the typed final answer checked by the output guardrail.
type Ticket struct {
	Title    string `json:"title"`
	Priority int    `json:"priority"`
}

func ExampleWithOutputGuardrails() {
	ticket, err := output.TypeOf[Ticket](json.RawMessage(`{
		"type": "object",
		"properties": {
			"title":    {"type": "string"},
			"priority": {"type": "integer", "minimum": 1, "maximum": 5}
		},
		"required": ["title", "priority"],
		"additionalProperties": false
	}`))
	if err != nil {
		log.Fatal(err)
	}

	// The guardrail receives the decoded Ticket, after schema validation.
	noP1, err := guardrail.OutputOf("no_p1",
		func(ctx context.Context, in guardrail.OutputData[Ticket]) (guardrail.Result, error) {
			return guardrail.Result{
				TripwireTriggered: in.Output.Priority == 1,
				Info:              fmt.Sprintf("priority %d", in.Output.Priority),
			}, nil
		})
	if err != nil {
		log.Fatal(err)
	}

	ag, err := agent.New("triage",
		agent.WithModel("example-model"),
		agent.WithOutputType(ticket),
		agent.WithOutputGuardrails(noP1),
	)
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(fakeProvider{reply: `{"title":"Printer jam","priority":3}`}))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), ag, items.UserMessage("The printer is jammed."))
	if err != nil {
		log.Fatal(err)
	}
	for _, o := range result.Guardrails.Output {
		fmt.Println(o.Guardrail, "passed:", o.Result.Info)
	}
	t, _ := agent.FinalOutputAs[Ticket](result)
	fmt.Println(t.Title)
	// Output:
	// no_p1 passed: priority 3
	// Printer jam
}
