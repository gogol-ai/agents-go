package tool_test

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/tool"
)

func TestWithNativeFormValidation(t *testing.T) {
	for name, opts := range map[string][]tool.Option{
		"empty provider": {tool.WithNativeForm("", "x")},
		"empty type":     {tool.WithNativeForm("p", "")},
		"twice":          {tool.WithNativeForm("p", "x"), tool.WithNativeForm("p", "y")},
		"invalid config": {tool.WithNativeFormConfig("p", "x", []byte(`{`))},
	} {
		_, err := tool.FunctionOf("t", "t", json.RawMessage(`{"type":"object"}`),
			func(context.Context, struct{}) (string, error) { return "", nil }, opts...)
		if !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("%s: err = %v, want ErrInvalidTool", name, err)
		}
	}
}

func TestToolGuardrailDefinitionIsValidated(t *testing.T) {
	allow := func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	}
	if _, err := tool.NewInputGuardrail("bad name", allow); !errors.Is(err, tool.ErrInvalidGuardrail) {
		t.Errorf("bad name: %v", err)
	}
	if _, err := tool.NewOutputGuardrail("ok", nil); !errors.Is(err, tool.ErrInvalidGuardrail) {
		t.Errorf("nil fn: %v", err)
	}
	schema := []byte(`{"type":"object"}`)
	g, err := tool.NewInputGuardrail("g", allow)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tool.FunctionOf("t", "d", schema, noopHandler, tool.WithInputGuardrails(g, g)); !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("duplicate: %v", err)
	}
	if _, err := tool.FunctionOf("t", "d", schema, noopHandler, tool.WithInputGuardrails(nil)); !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("nil guardrail: %v", err)
	}
	if _, err := tool.FunctionOf("t", "d", schema, noopHandler, tool.WithOutputGuardrails(), tool.WithOutputGuardrails()); !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("twice: %v", err)
	}
}
