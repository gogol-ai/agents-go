package runner_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// chainingProvider is a deterministic fake that supports response
// chaining. It prints what each request carries and numbers its responses.
type chainingProvider struct{ n *int }

func (p chainingProvider) SupportsResponseChaining() bool { return true }

func (p chainingProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	*p.n++
	fmt.Printf("request %d: previous=%q items=%d\n", *p.n, req.PreviousResponseID, len(req.Items))
	text := fmt.Sprintf("answer %d", *p.n)
	return model.Response{
		ID:     fmt.Sprintf("resp_%d", *p.n),
		Output: []model.Output{{Kind: model.OutputText, Text: &text}},
	}, nil
}

func ExampleWithResponseChaining() {
	provider := chainingProvider{n: new(int)}
	r, err := runner.New(runner.WithProvider(provider), runner.WithResponseChaining())
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()

	first, err := r.Run(ctx, ag, items.UserMessage("What is the capital of Norway?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(first.FinalOutput, first.LastResponseID)

	// Continue on the provider's side: only the new message is sent.
	msg := items.UserMessage("And its population?")
	msg.PreviousResponseID = first.LastResponseID
	second, err := r.Run(ctx, ag, msg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(second.FinalOutput, second.LastResponseID)
	// Output:
	// request 1: previous="" items=1
	// answer 1 resp_1
	// request 2: previous="resp_1" items=1
	// answer 2 resp_2
}
