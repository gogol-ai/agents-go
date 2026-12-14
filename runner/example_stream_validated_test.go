package runner_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// streamedAnswerProvider streams its text in two deltas, then completes.
type streamedAnswerProvider string

func (p streamedAnswerProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	return fixedAnswerProvider(p).Generate(ctx, req)
}

func (p streamedAnswerProvider) GenerateStream(ctx context.Context, req model.Request) iter.Seq2[model.StreamEvent, error] {
	return func(yield func(model.StreamEvent, error) bool) {
		text := string(p)
		for _, d := range []string{text[:len(text)/2], text[len(text)/2:]} {
			if !yield(model.StreamEvent{Kind: model.StreamTextDelta, Delta: d}, nil) {
				return
			}
		}
		resp, _ := fixedAnswerProvider(p).Generate(ctx, req)
		yield(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}, nil)
	}
}

// Example_validatedStreaming contrasts the two ways to stream an answer to
// an end user. Text deltas are provisional: they arrive before the output
// guardrail has seen the answer, so forwarding them leaks what the
// guardrail then blocks. Message output item events arrive only for an
// answer that passed, so forwarding only them sends nothing here.
func Example_validatedStreaming() {
	pii, err := checks.NewPII("pii", checks.PIIEmail)
	if err != nil {
		log.Fatal(err)
	}
	noEmails, err := checks.Output("no_emails", pii)
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("support", agent.WithModel("m"), agent.WithOutputGuardrails(noEmails))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(streamedAnswerProvider("Write to jane@example.com")))
	if err != nil {
		log.Fatal(err)
	}

	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("Who can help me?"))
	if err != nil {
		log.Fatal(err)
	}
	var provisional, validated strings.Builder
	for ev := range stream.Events() {
		switch e := ev.(type) {
		case runner.RawModelEvent: // provisional: not checked by guardrails
			if e.Event.Kind == model.StreamTextDelta {
				provisional.WriteString(e.Event.Delta)
			}
		case runner.ItemEvent: // validated: accepted into history
			if e.Name == runner.ItemEventMessageOutput {
				validated.WriteString(e.Item.Text)
			}
		}
	}
	_, err = stream.Result()
	fmt.Printf("provisional: %q\n", provisional.String())
	fmt.Printf("validated: %q\n", validated.String())
	fmt.Println("blocked:", errors.Is(err, guardrail.ErrOutputTripwire))
	// Output:
	// provisional: "Write to jane@example.com"
	// validated: ""
	// blocked: true
}
