package agent_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// escalationProvider is a deterministic fake model: the Support Agent looks
// up an order, then escalates with a reason; the Escalations Agent reports
// how many items it received and answers.
type escalationProvider struct{}

func (escalationProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	call := func(id, name, args string) model.Response {
		return model.Response{Output: []model.Output{{
			Kind:     model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)},
		}}}
	}
	switch {
	case req.Model == "support-model" && len(req.Items) == 1:
		return call("call_1", "lookup_order", `{"id":"A-17"}`), nil
	case req.Model == "support-model":
		return call("call_2", "transfer_to_escalations", `{"reason":"refund over limit"}`), nil
	}
	text := fmt.Sprintf("Escalations here (saw %d item).", len(req.Items))
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

type escalationArgs struct {
	Reason string `json:"reason" jsonschema:"description=Why the request needs a specialist"`
}

type orderArgs struct {
	ID string `json:"id"`
}

func ExampleWithHandoffInputFor() {
	lookup, err := tool.FunctionFor("lookup_order", "Look up an order",
		func(_ context.Context, in orderArgs) (string, error) { return "order " + in.ID + ": 900 EUR", nil })
	if err != nil {
		log.Fatal(err)
	}
	escalations, err := agent.New("Escalations", agent.WithModel("escalations-model"))
	if err != nil {
		log.Fatal(err)
	}
	support, err := agent.New("Support",
		agent.WithModel("support-model"),
		agent.WithTools(lookup),
		agent.WithHandoffs(agent.HandoffTo(escalations,
			// The model must give a reason, validated and decoded into
			// escalationArgs before the handoff happens.
			agent.WithHandoffInputFor(func(_ context.Context, in agent.HandoffCallbackInput, args escalationArgs) error {
				fmt.Printf("%s -> %s: %s\n", in.Agent.Name, in.To.Name, args.Reason)
				return nil
			}),
			// Escalations sees the conversation without the tool traffic.
			agent.WithHandoffInputFilter(agent.RemoveAllTools),
		)))
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(escalationProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), support, items.UserMessage("I want my money back"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput)
	// The result keeps the full record.
	fmt.Println(len(res.History()), "items in the history")
	// Output:
	// Support -> Escalations: refund over limit
	// Escalations here (saw 1 item).
	// 6 items in the history
}

func ExampleRemoveAllTools() {
	in := agent.HandoffInputData{History: []items.Item{
		{Kind: items.ItemUser, Text: "Where is my order?"},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "lookup_order", Arguments: json.RawMessage(`{"id":"A-17"}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: `"shipped"`}},
		{Kind: items.ItemAssistant, Text: "It has shipped."},
	}}
	out, err := agent.RemoveAllTools(context.Background(), in)
	if err != nil {
		log.Fatal(err)
	}
	for _, it := range out.History {
		fmt.Println(it.Kind, it.Text)
	}
	// Output:
	// user Where is my order?
	// assistant It has shipped.
}
