package items_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// reasoningProvider answers with reasoning, a completed hosted search, and
// the final text, as a Responses API adapter would. It refuses when asked
// to "refuse".
type reasoningProvider struct{}

func (reasoningProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	last := req.Items[len(req.Items)-1]
	if last.Text == "refuse" {
		no := "I can't help with that."
		return model.Response{Output: []model.Output{{Kind: model.OutputRefusal, ID: "msg_2", Text: &no}}}, nil
	}
	answer := "Go 1.24 is the latest release."
	return model.Response{Output: []model.Output{
		{Kind: model.OutputReasoning, ID: "rs_1", Reasoning: &items.Reasoning{
			Summary:  []string{"Look up the latest Go release."},
			Provider: "example",
			Data:     json.RawMessage(`{"encrypted_content":"..."}`),
		}},
		{Kind: model.OutputProviderItem, ID: "ws_1", Provider: &items.ProviderItem{
			Provider: "example",
			Type:     "web_search_call",
			Data:     json.RawMessage(`{"status":"completed","query":"latest Go release"}`),
		}},
		{Kind: model.OutputText, ID: "msg_1", Text: &answer},
	}}, nil
}

func ExampleReasoning() {
	ag, err := agent.New("researcher", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(reasoningProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	sess := session.NewMemory()
	ctx := context.Background()

	result, err := r.Run(ctx, ag, items.UserMessage("What is the latest Go release?"), runner.WithSession(sess))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)

	// The reasoning and the hosted search are stored with the answer, and
	// replayed to the provider on the next Run.
	history, err := sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	for _, it := range history.Items {
		if it.ID == "" {
			fmt.Println(it.Kind)
		} else {
			fmt.Println(it.Kind, it.ID)
		}
	}

	// A refusal ends the Run; its text is on the error, not in its message.
	_, err = r.Run(ctx, ag, items.UserMessage("refuse"), runner.WithSession(sess))
	var refusal *runner.RefusalError
	if errors.As(err, &refusal) {
		fmt.Println(err)
		fmt.Println(refusal.Refusal)
	}

	// Output:
	// Go 1.24 is the latest release.
	// user
	// reasoning rs_1
	// provider ws_1
	// assistant msg_1
	// agents: model refused to answer
	// I can't help with that.
}
