package tool_test

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/tool"
)

func guardedFunction(t *testing.T) *tool.Function {
	t.Helper()
	in, err := tool.NewInputGuardrail("in", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := tool.NewOutputGuardrail("out", func(context.Context, tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fn, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler,
		tool.WithInputGuardrails(in),
		tool.WithOutputGuardrails(out),
		tool.WithNativeFormConfig("p", "kind", []byte(`{"a":1}`)),
		tool.WithTimeout(time.Second),
	)
	if err != nil {
		t.Fatal(err)
	}
	return fn
}

// A built tool is immutable: what its accessors return is independent of it.
func TestFunctionAccessorsReturnIndependentCopies(t *testing.T) {
	fn := guardedFunction(t)

	g := fn.Guards()
	g.In[0] = nil
	g.Out[0] = nil
	g.In = append(g.In, nil)
	// Overwriting the guardrail objects themselves must not reach the tool.
	g = fn.Guards()
	*g.In[0] = tool.InputGuardrail{}
	*g.Out[0] = tool.OutputGuardrail{}
	if got := fn.Guards(); got.In[0].Name() != "in" || got.Out[0].Name() != "out" {
		t.Fatalf("overwriting returned guardrail objects changed the tool: %q, %q", got.In[0].Name(), got.Out[0].Name())
	}
	g = fn.Guards()
	g.In, g.Out = g.In[:0], g.Out[:0]
	if got := fn.Guards(); len(got.In) != 1 || got.In[0] == nil || len(got.Out) != 1 || got.Out[0] == nil {
		t.Fatalf("mutating returned guards changed the tool: %+v", got)
	}

	n := fn.NativeForm()
	n.Provider, n.Type = "other", "other"
	n.Config[0] = 'x'
	if got := fn.NativeForm(); got.Provider != "p" || got.Type != "kind" || string(got.Config) != `{"a":1}` {
		t.Fatalf("mutating returned native form changed the tool: %+v", got)
	}

	s := fn.Schema()
	s[0] = 'x'
	if string(fn.Schema()) != `{"type":"object"}` {
		t.Fatalf("mutating returned schema changed the tool: %s", fn.Schema())
	}
}

func TestFunctionAccessorsWithoutConfig(t *testing.T) {
	fn, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler)
	if err != nil {
		t.Fatal(err)
	}
	if g := fn.Guards(); g.In != nil || g.Out != nil {
		t.Errorf("guards = %+v, want empty", g)
	}
	if fn.NativeForm() != nil || fn.IsEnabled() != nil || fn.Approval() != nil ||
		fn.Timeout() != 0 {
		t.Error("unconfigured tool must report no configuration")
	}
}

func TestPrepareOnInvalidFunction(t *testing.T) {
	var nilFn *tool.Function
	for name, fn := range map[string]*tool.Function{"nil": nilFn, "zero": {}} {
		if _, err := fn.Prepare(json.RawMessage(`{}`)); !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("%s: Prepare error = %v, want ErrInvalidTool", name, err)
		}
	}
}

// Registering a guardrail copies it: overwriting the caller's object
// afterwards does not change the tool.
func TestFunctionIsolatedFromRegisteredGuardrails(t *testing.T) {
	in, err := tool.NewInputGuardrail("in", func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fn, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler, tool.WithInputGuardrails(in))
	if err != nil {
		t.Fatal(err)
	}
	*in = tool.InputGuardrail{}
	got := fn.Guards().In
	if len(got) != 1 || got[0].Name() != "in" {
		t.Fatalf("overwriting the registered guardrail changed the tool: %+v", got)
	}
	if _, err := got[0].Check(context.Background(), tool.InputGuardrailInput{}); err != nil {
		t.Fatalf("copied guardrail lost its function: %v", err)
	}
}
