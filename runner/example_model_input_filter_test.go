package runner_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// itemCountProvider answers with the number of items it received.
type itemCountProvider struct{}

func (itemCountProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	text := fmt.Sprintf("I saw %d item(s); instructions: %q", len(req.Items), req.Instructions)
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithModelInputFilter() {
	// Send only the latest user message and what follows it.
	latestOnly := func(_ context.Context, _ runinfo.ExecutionInfo, in runner.ModelInput) (runner.ModelInput, error) {
		last := 0
		for i, it := range in.Items {
			if it.Kind == items.ItemUser {
				last = i
			}
		}
		return runner.ModelInput{Instructions: in.Instructions + " Answer briefly.", Items: in.Items[last:]}, nil
	}
	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithInstructions("Be helpful."))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(itemCountProvider{}), runner.WithModelInputFilter(latestOnly))
	if err != nil {
		log.Fatal(err)
	}
	sess := session.NewMemory()
	ctx := context.Background()
	for _, input := range []string{"Hello", "What did I say?"} {
		res, err := r.Run(ctx, ag, items.UserMessage(input), runner.WithSession(sess))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(res.FinalOutput)
	}
	history, err := sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("stored items:", len(history.Items))
	// Output:
	// I saw 1 item(s); instructions: "Be helpful. Answer briefly."
	// I saw 1 item(s); instructions: "Be helpful. Answer briefly."
	// stored items: 4
}
