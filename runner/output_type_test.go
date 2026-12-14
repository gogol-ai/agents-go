package runner

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/output"
)

type forecast struct {
	City  string            `json:"city"`
	TempC float64           `json:"temp_c"`
	Tags  map[string]string `json:"tags,omitempty"`
}

const weatherOutSchema = `{
	"type": "object",
	"properties": {
		"city":   {"type": "string"},
		"temp_c": {"type": "number"},
		"tags":   {"type": "object", "additionalProperties": {"type": "string"}}
	},
	"required": ["city", "temp_c"]
}`

func mustWeatherOut(t *testing.T, opts ...output.Option) *output.Type {
	t.Helper()
	ot, err := output.TypeOf[forecast](json.RawMessage(weatherOutSchema), opts...)
	if err != nil {
		t.Fatalf("output.TypeOf: %v", err)
	}
	return ot
}

func TestNilOutputTypeAcceptsText(t *testing.T) {
	var ot *output.Type
	v, err := acceptOutput(ot, "plain words", "a")
	if err != nil || v != "plain words" {
		t.Fatalf("got %#v, %v", v, err)
	}
	if ot.ModelSchema() != nil {
		t.Fatal("nil output type has a model schema")
	}
}

type stringer interface{ String() string }

type named struct {
	Name string `json:"name"`
}

func (n named) String() string { return n.Name }

func TestFinalOutputAs(t *testing.T) {
	w := forecast{City: "Oslo"}
	pw := &w
	if got, err := agent.FinalOutputAs[forecast](&agent.Result{FinalOutputValue: w}); err != nil || got.City != "Oslo" {
		t.Fatalf("struct: %v %v", got, err)
	}
	if got, err := agent.FinalOutputAs[*forecast](&agent.Result{FinalOutputValue: pw}); err != nil || got != pw {
		t.Fatalf("pointer: %v %v", got, err)
	}
	if got, err := agent.FinalOutputAs[stringer](&agent.Result{FinalOutputValue: named{Name: "n"}}); err != nil || got.String() != "n" {
		t.Fatalf("interface: %v %v", got, err)
	}
	if got, err := agent.FinalOutputAs[string](&agent.Result{FinalOutput: "hi", FinalOutputValue: "hi"}); err != nil || got != "hi" {
		t.Fatalf("text: %v %v", got, err)
	}

	mismatch := []func() error{
		func() error { _, err := agent.FinalOutputAs[forecast](&agent.Result{FinalOutputValue: pw}); return err },
		func() error { _, err := agent.FinalOutputAs[forecast](nil); return err },
		func() error {
			_, err := agent.FinalOutputAs[forecast](&agent.Result{FinalOutputValue: "text"})
			return err
		},
		func() error { _, err := agent.FinalOutputAs[string](&agent.Result{FinalOutputValue: w}); return err },
	}
	for i, f := range mismatch {
		if err := f(); !errors.Is(err, agent.ErrFinalOutputType) {
			t.Fatalf("case %d: want ErrFinalOutputType, got %v", i, err)
		}
	}
	got, err := agent.FinalOutputAs[forecast](&agent.Result{FinalOutputValue: forecast{City: "SECRET"}, FinalOutput: "SECRET"})
	if err != nil || got.City != "SECRET" {
		t.Fatal("unexpected")
	}
	_, err = agent.FinalOutputAs[*forecast](&agent.Result{FinalOutputValue: forecast{City: "SECRET"}})
	if err == nil || strings.Contains(err.Error(), "SECRET") ||
		!strings.Contains(err.Error(), "runner.forecast") || !strings.Contains(err.Error(), "*runner.forecast") {
		t.Fatalf("message: %v", err)
	}
}
