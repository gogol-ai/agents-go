package agent_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// countingProvider is a deterministic fake model that answers with the
// number of items it received.
type countingProvider struct{}

func (countingProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	text := fmt.Sprintf("I see %d item(s)", len(req.Items))
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleResult_History() {
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(countingProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	first, err := r.Run(ctx, ag, items.UserMessage("Hello"))
	if err != nil {
		log.Fatal(err)
	}
	// Continue the conversation without a Session: the second Run starts
	// from the first one's complete history.
	msg := items.UserMessage("And now?")
	msg.History = first.History()
	second, err := r.Run(ctx, ag, msg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(first.FinalOutput)
	fmt.Println(second.FinalOutput)
	fmt.Println("new items:", len(second.NewItems()), "history:", len(second.History()))
	// Output:
	// I see 1 item(s)
	// I see 3 item(s)
	// new items: 1 history: 4
}
