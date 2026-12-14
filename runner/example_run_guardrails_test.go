package runner_test

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// fixedAnswerProvider answers every request with its text.
type fixedAnswerProvider string

func (p fixedAnswerProvider) Generate(context.Context, model.Request) (model.Response, error) {
	text := string(p)
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithRunOutputGuardrails() {
	pii, err := checks.NewPII("pii", checks.PIIEmail)
	if err != nil {
		log.Fatal(err)
	}
	// One guardrail for every Run of the Runner, whichever Agent answers.
	noEmails, err := checks.Output("no_emails", pii)
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("support", agent.WithModel("m"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(
		runner.WithProvider(fixedAnswerProvider("Write to jane@example.com")),
		runner.WithRunOutputGuardrails(noEmails))
	if err != nil {
		log.Fatal(err)
	}
	_, err = r.Run(context.Background(), ag, items.UserMessage("Who can help me?"))
	var trip *guardrail.TripwireError
	if errors.As(err, &trip) {
		report := trip.Info.(*checks.Report)
		fmt.Println("blocked by", trip.Guardrail+":", report.Findings[0].Kind)
	}
	// Output:
	// blocked by no_emails: email
}
