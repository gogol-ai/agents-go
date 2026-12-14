package tool_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"strings"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

type roleKey struct{}

// toolListProvider is a deterministic fake model that answers with the
// names of the tools it was offered.
type toolListProvider struct{}

func (toolListProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	names := make([]string, len(req.Tools))
	for i, t := range req.Tools {
		names[i] = t.Name
	}
	text := "tools: " + strings.Join(names, ", ")
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithIsEnabled() {
	adminOnly := func(ctx context.Context, _ tool.IsEnabledInput) (bool, error) {
		return ctx.Value(roleKey{}) == "admin", nil
	}
	noArgs := json.RawMessage(`{"type":"object"}`)
	search, err := tool.FunctionOf("search", "Search the catalog", noArgs,
		func(context.Context, map[string]any) (string, error) { return "results", nil })
	if err != nil {
		log.Fatal(err)
	}
	refund, err := tool.FunctionOf("refund", "Refund an order", noArgs,
		func(context.Context, map[string]any) (string, error) { return "refunded", nil },
		tool.WithIsEnabled(adminOnly))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Support", agent.WithModel("example-model"), agent.WithTools(search, refund))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(toolListProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	for _, role := range []string{"admin", "customer"} {
		ctx := context.WithValue(context.Background(), roleKey{}, role)
		res, err := r.Run(ctx, ag, items.UserMessage("Help me"))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: %s\n", role, res.FinalOutput)
	}
	// Output:
	// admin: tools: search, refund
	// customer: tools: search
}
