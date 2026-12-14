package tracing_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tracing"
)

// echoProvider answers every request with a fixed text.
type echoProvider struct{}

func (echoProvider) Generate(context.Context, model.Request) (model.Response, error) {
	text := "Hello!"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleStart() {
	ag, err := agent.New("greeter", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	// The hooks are registered once; they trace only the Runs whose context
	// carries a trace.
	r, err := runner.New(runner.WithProvider(echoProvider{}), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		log.Fatal(err)
	}

	// Recorder keeps spans in memory; a backend adapter such as tracing/otel
	// is a Tracer too.
	rec := tracing.NewRecorder()
	ctx, trace := tracing.Start(context.Background(), rec, "greeting-workflow")
	_, err = r.Run(ctx, ag, items.UserMessage("Hi"))
	trace.End(err)

	for _, span := range rec.Spans() {
		parent := "-"
		if span.Parent != nil {
			parent = span.Parent.Name
		}
		fmt.Printf("%s %q under %q\n", span.Kind, span.Name, parent)
	}
	// Output:
	// trace "greeting-workflow" under "-"
	// agent "greeter" under "greeting-workflow"
	// llm "llm example-model" under "greeter"
}
