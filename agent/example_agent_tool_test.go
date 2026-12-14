package agent_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"
)

// writerProvider is a deterministic fake model: the Writer asks the
// Researcher AgentTool once, then answers with the result; the Researcher
// answers its task directly.
type writerProvider struct{}

func (writerProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	last := req.Items[len(req.Items)-1]
	var text string
	switch {
	case req.Model == "researcher-model":
		text = "Go 1.0 was released in March 2012."
	case last.Kind == items.ItemToolResult:
		var fact string
		if err := json.Unmarshal([]byte(last.ToolResult.Output), &fact); err != nil {
			return model.Response{}, err
		}
		text = "According to research: " + fact
	default:
		return model.Response{Output: []model.Output{{
			Kind: model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{
				ID:        "call_1",
				Name:      "researcher",
				Arguments: json.RawMessage(`{"input":"When was Go 1.0 released?"}`),
			},
		}}}, nil
	}
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleNewAgentTool() {
	researcher, err := agent.New("Researcher",
		agent.WithModel("researcher-model"),
		agent.WithInstructions("Answer factual questions briefly."))
	if err != nil {
		log.Fatal(err)
	}
	research, err := agent.NewAgentTool(researcher,
		agent.WithAgentToolDescription("Ask the researcher a factual question."))
	if err != nil {
		log.Fatal(err)
	}
	writer, err := agent.New("Writer",
		agent.WithModel("writer-model"),
		agent.WithAgentTools(research))
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(writerProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), writer, items.UserMessage("Write one sentence about Go's history."))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(research.Name())
	fmt.Println(res.FinalOutput)
	fmt.Println(res.LastAgent.Name(), res.Turns)
	// Output:
	// researcher
	// According to research: Go 1.0 was released in March 2012.
	// Writer 3
}

// Invoice is the structured answer of the Billing agent.
type Invoice struct {
	Status string  `json:"status"`
	Amount float64 `json:"amount"`
}

// supportProvider is a deterministic fake model: Support asks the Billing
// AgentTool once, then repeats the tool result; Billing answers with an
// Invoice.
type supportProvider struct{}

func (supportProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	last := req.Items[len(req.Items)-1]
	var text string
	switch {
	case req.Model == "billing-model":
		text = `{"status":"paid","amount":12}`
	case last.Kind == items.ItemToolResult:
		text = "Your invoice is " + last.ToolResult.Output + "."
	default:
		return model.Response{Output: []model.Output{{
			Kind: model.OutputFunctionCall,
			ToolCall: &items.FunctionCall{
				ID:        "call_1",
				Name:      "billing",
				Arguments: json.RawMessage(`{"input":"What is the state of invoice 42?"}`),
			},
		}}}, nil
	}
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

// An output extractor computes the tool result from the nested execution's
// result. Here it returns one field of a structured answer, as plain text,
// instead of the whole JSON object.
func ExampleWithAgentToolOutputExtractor() {
	invoice, err := output.TypeOf[Invoice](json.RawMessage(`{
		"type": "object",
		"properties": {"status": {"type": "string"}, "amount": {"type": "number"}},
		"required": ["status", "amount"],
		"additionalProperties": false
	}`))
	if err != nil {
		log.Fatal(err)
	}
	billing, err := agent.New("Billing",
		agent.WithModel("billing-model"),
		agent.WithOutputType(invoice))
	if err != nil {
		log.Fatal(err)
	}
	status, err := agent.NewAgentTool(billing,
		agent.WithAgentToolOutputExtractor(func(_ context.Context, in agent.AgentToolOutputInput) (string, error) {
			inv, err := agent.FinalOutputAs[Invoice](in.Result)
			if err != nil {
				return "", err
			}
			return inv.Status, nil
		}))
	if err != nil {
		log.Fatal(err)
	}
	support, err := agent.New("Support",
		agent.WithModel("support-model"),
		agent.WithAgentTools(status))
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(supportProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), support, items.UserMessage("Is invoice 42 paid?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.History()[2].ToolResult.Output)
	fmt.Println(res.FinalOutput)
	// Output:
	// paid
	// Your invoice is paid.
}
