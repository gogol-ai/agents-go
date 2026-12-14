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

// Forecast is the typed final answer of the weather Agent. Its JSON field
// names must match the schema exactly.
type Forecast struct {
	City    string  `json:"city"`
	TempC   float64 `json:"temp_c"`
	Summary string  `json:"summary"`
}

// schemaEchoProvider answers with a fixed JSON object and reports whether
// the request carried an output schema. A real provider would map
// request.Output to its native structured-output feature.
type schemaEchoProvider struct{ reply string }

func (p schemaEchoProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	if req.Output != nil {
		fmt.Printf("schema %q, strict=%v\n", req.Output.Name, req.Output.Strict)
	}
	text := p.reply
	return model.Response{
		Output: []model.Output{{Kind: model.OutputText, Text: &text}},
	}, nil
}

func ExampleWithOutputType() {
	forecast, err := output.TypeOf[Forecast](json.RawMessage(`{
		"type": "object",
		"properties": {
			"city":    {"type": "string"},
			"temp_c":  {"type": "number"},
			"summary": {"type": "string"}
		},
		"required": ["city", "temp_c", "summary"],
		"additionalProperties": false
	}`))
	if err != nil {
		log.Fatal(err)
	}

	ag, err := agent.New("weather",
		agent.WithModel("example-model"),
		agent.WithInstructions("Report the weather as JSON."),
		agent.WithOutputType(forecast),
	)
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.WithProvider(schemaEchoProvider{
		reply: `{"city":"Oslo","temp_c":3.5,"summary":"light snow"}`,
	}))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), ag, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	f, err := agent.FinalOutputAs[Forecast](result)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s: %.1f°C, %s\n", f.City, f.TempC, f.Summary)
	// Output:
	// schema "final_output", strict=true
	// Oslo: 3.5°C, light snow
}
