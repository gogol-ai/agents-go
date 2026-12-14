package runner

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/gogol-ai/agents-go/tool"
)

type weatherIn struct {
	City  string `json:"city"`
	Units string `json:"units,omitempty"`
}

type weatherOut struct {
	Temperature int `json:"temperature"`
}

const weatherSchema = `{
	"type": "object",
	"properties": {
		"city":  {"type": "string", "minLength": 1},
		"units": {"type": "string", "enum": ["c", "f"]}
	},
	"required": ["city"],
	"additionalProperties": false
}`

func weatherTool(t *testing.T, calls *int) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf("get_weather", "Get the weather", json.RawMessage(weatherSchema),
		func(_ context.Context, in weatherIn) (weatherOut, error) {
			if calls != nil {
				*calls++
			}
			return weatherOut{Temperature: len(in.City)}, nil
		})
	if err != nil {
		t.Fatalf("FunctionToolOf: %v", err)
	}
	return fnTool
}

func noopHandler(context.Context, map[string]any) (string, error) { return "ok", nil }
