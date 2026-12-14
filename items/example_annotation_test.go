package items_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// citingProvider is a deterministic fake of a service that answers with a
// cited source. A real provider converts its service's positions to byte
// offsets of the text.
type citingProvider struct{}

func (citingProvider) Generate(ctx context.Context, _ model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	text := "Go 1.24 est sorti en février 2025 (go.dev)."
	return model.Response{Output: []model.Output{{
		Kind: model.OutputText, ID: "msg_1", Text: &text,
		Annotations: []items.Annotation{{
			Kind:  items.AnnotationURLCitation,
			Start: len("Go 1.24 est sorti en février 2025 "),
			End:   len("Go 1.24 est sorti en février 2025 (go.dev)"),
			URL:   "https://go.dev/doc/go1.24",
			Title: "Go 1.24 Release Notes",
		}},
	}}}, nil
}

func ExampleAnnotation() {
	r, err := runner.New(runner.WithProvider(citingProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Researcher", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Quand Go 1.24 est-il sorti ?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)

	// Spans are in bytes, so slicing the text is safe even after "é".
	for _, a := range result.FinalItem.Annotations {
		if a.Kind == items.AnnotationURLCitation {
			fmt.Printf("%s cites %s (%s)\n", result.FinalOutput[a.Start:a.End], a.URL, a.Title)
		}
	}
	// Output:
	// Go 1.24 est sorti en février 2025 (go.dev).
	// (go.dev) cites https://go.dev/doc/go1.24 (Go 1.24 Release Notes)
}
