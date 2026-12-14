package otel_test

import (
	"context"
	"fmt"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tracing"
	tracingotel "github.com/gogol-ai/agents-go/tracing/otel"
)

type echoModel struct{}

func (echoModel) Generate(context.Context, model.Request) (model.Response, error) {
	text := "hello"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

// A Run traced into an OpenTelemetry provider. A real application builds the
// provider with its exporter and shuts it down itself; here an in-memory
// exporter stands in.
func ExampleNew() {
	exporter := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	defer func() { _ = provider.Shutdown(context.Background()) }()

	tracer, err := tracingotel.New(provider)
	if err != nil {
		panic(err)
	}
	r, err := runner.New(runner.WithProvider(echoModel{}), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		panic(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"))
	if err != nil {
		panic(err)
	}

	ctx, trace := tracing.Start(context.Background(), tracer, "workflow")
	if _, err := r.Run(ctx, ag, items.UserMessage("hi")); err != nil {
		panic(err)
	}
	trace.End(nil)

	for _, s := range exporter.GetSpans() {
		fmt.Println(s.Name)
	}
	// Output:
	// llm m
	// assistant
	// workflow
}
