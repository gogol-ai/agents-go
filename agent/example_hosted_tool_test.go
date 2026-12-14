package agent_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// searchProvider is a deterministic fake of a service that runs a search
// tool itself. It prints the hosted tools of each request and answers with
// the search it "ran" as a provider item, followed by the final text.
type searchProvider struct{}

func (searchProvider) SupportsHostedTool(fnTool model.HostedTool) bool {
	return fnTool.Provider == "example" && fnTool.Type == "search"
}

func (searchProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	for _, fnTool := range req.HostedTools {
		fmt.Printf("request offers hosted tool %s/%s %s\n", fnTool.Provider, fnTool.Type, fnTool.Config)
	}
	text := "Go 1.24 was released in February 2025."
	return model.Response{Output: []model.Output{
		{Kind: model.OutputProviderItem, ID: "search_1", Provider: &items.ProviderItem{
			Provider: "example", Type: "search_call", Data: []byte(`{"query":"Go 1.24 release date"}`),
		}},
		{Kind: model.OutputText, Text: &text},
	}}, nil
}

func ExampleWithHostedTools() {
	r, err := runner.New(runner.WithProvider(searchProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	// Provider packages offer constructors; a hosted tool is plain data.
	search := model.HostedTool{Provider: "example", Type: "search", Config: []byte(`{"depth":"low"}`)}
	ag, err := agent.New("Researcher",
		agent.WithModel("example-model"), agent.WithHostedTools(search))
	if err != nil {
		log.Fatal(err)
	}
	sess := session.NewMemory()
	result, err := r.Run(context.Background(), ag, items.UserMessage("When was Go 1.24 released?"), runner.WithSession(sess))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)

	// The service's own work is recorded as a provider item; the SDK ran
	// nothing.
	history, err := sess.Load(context.Background())
	if err != nil {
		log.Fatal(err)
	}
	for _, item := range history.Items {
		if item.Kind == items.ItemProvider {
			fmt.Printf("recorded %s %s\n", item.Provider.Type, item.Provider.Data)
		}
	}

	// A provider that does not support the tool fails the Run before any
	// model call.
	other := model.HostedTool{Provider: "example", Type: "code"}
	coder, err := agent.New("Coder", agent.WithModel("example-model"), agent.WithHostedTools(other))
	if err != nil {
		log.Fatal(err)
	}
	_, err = r.Run(context.Background(), coder, items.UserMessage("Run it"))
	fmt.Println(err)

	// Output:
	// request offers hosted tool example/search {"depth":"low"}
	// Go 1.24 was released in February 2025.
	// recorded search_call {"query":"Go 1.24 release date"}
	// agents: unsupported hosted tool: agent "Coder" declares hosted tool "code" of provider "example"
}
