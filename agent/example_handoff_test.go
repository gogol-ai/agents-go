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
)

// triageProvider is a deterministic fake model: the Triage Agent hands off
// to Billing, and the Billing Agent answers.
type triageProvider struct{}

func (triageProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	if req.Model == "triage-model" {
		return model.Response{Output: []model.Output{{
			Kind: model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{
				ID:        "call_1",
				Name:      "transfer_to_billing",
				Arguments: json.RawMessage(`{}`),
			},
		}}}, nil
	}
	text := "Billing here: your invoice is paid."
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleHandoffToRef() {
	// Billing is constructed after Triage, so Triage refers to it by ref.
	billingRef := agent.NewRef("Billing")

	triage, err := agent.New("Triage",
		agent.WithModel("triage-model"),
		agent.WithInstructions("Route the user to the right specialist."),
		agent.WithHandoffs(agent.HandoffToRef(billingRef)),
	)
	if err != nil {
		log.Fatal(err)
	}
	// Billing binds the ref and may hand back to Triage, forming a cycle.
	_, err = agent.New("Billing",
		agent.WithModel("billing-model"),
		agent.WithInstructions("Answer billing questions."),
		agent.WithRef(billingRef),
		agent.WithHandoffs(agent.HandoffTo(triage)),
	)
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(triageProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), triage, items.UserMessage("Was my invoice paid?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	fmt.Println("answered by:", result.LastAgent.Name())
	fmt.Println("turns:", result.Turns)
	// Output:
	// Billing here: your invoice is paid.
	// answered by: Billing
	// turns: 2
}
