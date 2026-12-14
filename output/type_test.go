package output_test

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/model"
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
		t.Fatalf("TypeOf: %v", err)
	}
	return ot
}

func TestTypeOfConstruction(t *testing.T) {
	obj := json.RawMessage(`{"type":"object"}`)
	cases := []struct {
		name string
		make func() (*output.Type, error)
		ok   bool
	}{
		{"struct", func() (*output.Type, error) { return output.TypeOf[forecast](obj) }, true},
		{"pointer to struct", func() (*output.Type, error) { return output.TypeOf[*forecast](obj) }, true},
		{"map", func() (*output.Type, error) { return output.TypeOf[map[string]any](obj) }, true},
		{"interface", func() (*output.Type, error) { return output.TypeOf[any](obj) }, true},
		{"int", func() (*output.Type, error) { return output.TypeOf[int](obj) }, false},
		{"slice", func() (*output.Type, error) { return output.TypeOf[[]forecast](obj) }, false},
		{"map with int keys", func() (*output.Type, error) { return output.TypeOf[map[int]string](obj) }, false},
		{"invalid JSON", func() (*output.Type, error) { return output.TypeOf[forecast](json.RawMessage(`{`)) }, false},
		{"empty schema", func() (*output.Type, error) { return output.TypeOf[forecast](nil) }, false},
		{"array root", func() (*output.Type, error) { return output.TypeOf[forecast](json.RawMessage(`{"type":"array"}`)) }, false},
		{"invalid schema", func() (*output.Type, error) {
			return output.TypeOf[forecast](json.RawMessage(`{"type":"object","properties":{"a":{"type":12}}}`))
		}, false},
		{"remote ref", func() (*output.Type, error) {
			return output.TypeOf[forecast](json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"https://example.com/s.json"}}}`))
		}, false},
		{"relative ref", func() (*output.Type, error) {
			return output.TypeOf[forecast](json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"other.json"}}}`))
		}, false},
		{"local ref", func() (*output.Type, error) {
			return output.TypeOf[forecast](json.RawMessage(`{"type":"object","$defs":{"s":{"type":"string"}},"properties":{"city":{"$ref":"#/$defs/s"}}}`))
		}, true},
		{"empty name", func() (*output.Type, error) { return output.TypeOf[forecast](obj, output.WithSchemaName("")) }, false},
		{"bad name", func() (*output.Type, error) { return output.TypeOf[forecast](obj, output.WithSchemaName("a b")) }, false},
		{"65-char name", func() (*output.Type, error) {
			return output.TypeOf[forecast](obj, output.WithSchemaName(strings.Repeat("a", 65)))
		}, false},
		{"64-char name", func() (*output.Type, error) {
			return output.TypeOf[forecast](obj, output.WithSchemaName(strings.Repeat("a", 64)))
		}, true},
		{"nil option", func() (*output.Type, error) { return output.TypeOf[forecast](obj, nil) }, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ot, err := c.make()
			if c.ok {
				if err != nil || ot == nil {
					t.Fatalf("want success, got %v", err)
				}
				return
			}
			if !errors.Is(err, output.ErrInvalidType) || ot != nil {
				t.Fatalf("want output.ErrInvalidType, got %v (%v)", err, ot)
			}
		})
	}
}

func TestTypeDefaultsAndAccessors(t *testing.T) {
	ot := mustWeatherOut(t)
	if ot.Name() != "final_output" || !ot.Strict() {
		t.Fatalf("defaults: name %q strict %v", ot.Name(), ot.Strict())
	}
	if ot.GoType() != reflect.TypeFor[forecast]() {
		t.Fatalf("GoType = %v", ot.GoType())
	}
	named := mustWeatherOut(t, output.WithSchemaName("weather_report"), output.WithStrict(false))
	if named.Name() != "weather_report" || named.Strict() {
		t.Fatalf("options: name %q strict %v", named.Name(), named.Strict())
	}
}

func TestTypeSchemaIsolation(t *testing.T) {
	src := []byte(weatherOutSchema)
	ot, err := output.TypeOf[forecast](src)
	if err != nil {
		t.Fatal(err)
	}
	for i := range src {
		src[i] = ' '
	}
	got := ot.Schema()
	if string(got) != weatherOutSchema {
		t.Fatalf("schema changed after caller mutation")
	}
	got[0] = 'X'
	if string(ot.Schema()) != weatherOutSchema {
		t.Fatalf("Schema() returned shared bytes")
	}
	if _, err := ot.Decode(`{"city":"Oslo","temp_c":3}`, "a"); err != nil {
		t.Fatalf("validator affected by mutation: %v", err)
	}
	ms := ot.ModelSchema()
	ms.Schema[0] = 'X'
	if string(ot.ModelSchema().Schema) != weatherOutSchema {
		t.Fatalf("ModelSchema returned shared bytes")
	}
}

func TestTypeDecode(t *testing.T) {
	ot := mustWeatherOut(t)
	cases := []struct {
		name   string
		text   string
		reason output.Reason
	}{
		{"valid", `{"city":"Oslo","temp_c":3.5}`, 0},
		{"valid with whitespace", " \n{ \"city\" : \"Oslo\", \"temp_c\": 1 }\n", 0},
		{"empty", ``, output.ReasonInvalidJSON},
		{"not JSON", `It is sunny in Oslo`, output.ReasonInvalidJSON},
		{"truncated", `{"city":"Oslo"`, output.ReasonInvalidJSON},
		{"array", `[{"city":"Oslo","temp_c":3}]`, output.ReasonInvalidJSON},
		{"string", `"Oslo"`, output.ReasonInvalidJSON},
		{"missing required", `{"city":"Oslo"}`, output.ReasonSchemaViolation},
		{"wrong type", `{"city":"Oslo","temp_c":"warm"}`, output.ReasonSchemaViolation},
		{"case-mismatched key", `{"city":"Oslo","temp_c":3,"City":"Bergen"}`, output.ReasonDecodeFailure},
		{"unknown field", `{"city":"Oslo","temp_c":3,"wind":"strong"}`, output.ReasonDecodeFailure},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v, err := ot.Decode(c.text, "agent_x")
			if c.reason == 0 {
				if err != nil {
					t.Fatalf("accept: %v", err)
				}
				w, ok := v.(forecast)
				if !ok || w.City != "Oslo" {
					t.Fatalf("value = %#v", v)
				}
				return
			}
			var fe *output.Error
			if !errors.As(err, &fe) || fe.Reason != c.reason || fe.AgentID != "agent_x" {
				t.Fatalf("want reason %v, got %v", c.reason, err)
			}
			if v != nil {
				t.Fatalf("value on error = %#v", v)
			}
		})
	}
}

func TestTypeDecodeFreshValues(t *testing.T) {
	ot, err := output.TypeOf[*forecast](json.RawMessage(weatherOutSchema))
	if err != nil {
		t.Fatal(err)
	}
	text := `{"city":"Oslo","temp_c":3,"tags":{"k":"v"}}`
	a, err := ot.Decode(text, "a")
	if err != nil {
		t.Fatal(err)
	}
	b, err := ot.Decode(text, "a")
	if err != nil {
		t.Fatal(err)
	}
	wa, wb := a.(*forecast), b.(*forecast)
	if wa == wb {
		t.Fatal("values share a pointer")
	}
	wa.Tags["k"] = "changed"
	if wb.Tags["k"] != "v" {
		t.Fatal("values share a map")
	}
}

func TestErrorInspection(t *testing.T) {
	ot := mustWeatherOut(t)
	_, err := ot.Decode(`{"city":"SECRET-CITY","temp_c":"SECRET-TEMP"}`, "agent_42")
	var fe *output.Error
	if !errors.As(err, &fe) {
		t.Fatalf("want *output.Error, got %T", err)
	}
	if !errors.Is(err, output.ErrInvalidFinal) || !errors.Is(err, model.ErrInvalidResponse) {
		t.Fatalf("sentinels not matched: %v", err)
	}
	if fe.Err == nil || !errors.Is(err, fe.Err) {
		t.Fatalf("cause not reachable: %v", err)
	}
	msg := err.Error()
	if !strings.Contains(msg, "schema violation") || !strings.Contains(msg, "agent_42") {
		t.Fatalf("message lacks reason or agent: %q", msg)
	}
	if strings.Contains(msg, "SECRET") {
		t.Fatalf("message leaks output: %q", msg)
	}
	if output.Reason(9).String() != "FinalOutputReason(9)" {
		t.Fatal("unknown reason string")
	}
	if (&output.Error{Reason: output.ReasonInvalidJSON}).Unwrap()[0] != output.ErrInvalidFinal {
		t.Fatal("unwrap without cause")
	}
}

func TestErrorNoLeakOnSyntaxOrDecode(t *testing.T) {
	ot := mustWeatherOut(t)
	for _, text := range []string{`SECRET text`, `{"city":"SECRET","temp_c":1,"SECRETKEY":1}`} {
		_, err := ot.Decode(text, "a")
		if err == nil || strings.Contains(err.Error(), "SECRET") {
			t.Fatalf("leak or no error for %q: %v", text, err)
		}
	}
}
