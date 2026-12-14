package tool_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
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

// --- error contracts ---

func TestToolArgumentsErrorContract(t *testing.T) {
	cause := errors.New("cause")
	var err error = &tool.ArgumentsError{CallID: "c1", Tool: "t", Reason: tool.ArgumentsSchemaViolation, Err: cause}
	if !errors.Is(err, tool.ErrArguments) || !errors.Is(err, cause) {
		t.Fatalf("errors.Is failed: %v", err)
	}
	var ae *tool.ArgumentsError
	if !errors.As(err, &ae) || ae.Reason != tool.ArgumentsSchemaViolation || ae.CallID != "c1" {
		t.Fatalf("errors.As failed: %+v", ae)
	}
	if errors.Is(err, tool.ErrExecution) {
		t.Fatal("argument error matches execution error")
	}
	for _, r := range []tool.ArgumentsReason{tool.ArgumentsInvalidJSON, tool.ArgumentsSchemaViolation, tool.ArgumentsDecodeFailure} {
		if strings.HasPrefix(r.String(), "ToolArgumentsReason(") {
			t.Errorf("reason %d has no name", r)
		}
	}
}

// --- construction ---

func TestFunctionToolOfValid(t *testing.T) {
	calls := 0
	fnTool := weatherTool(t, &calls)
	if fnTool.Name() != "get_weather" || fnTool.Description() != "Get the weather" {
		t.Fatalf("tool = %+v", fnTool)
	}
	if calls != 0 {
		t.Fatal("construction invoked handler")
	}
}

func TestFunctionToolOfInvalid(t *testing.T) {
	obj := json.RawMessage(`{"type":"object"}`)
	tests := []struct {
		name, tname, desc string
		schema            json.RawMessage
		nilHandler        bool
	}{
		{"empty name", "", "d", obj, false},
		{"name with space", "get weather", "d", obj, false},
		{"name with dot", "a.b", "d", obj, false},
		{"name too long", strings.Repeat("a", 65), "d", obj, false},
		{"empty description", "t", " ", obj, false},
		{"nil handler", "t", "d", obj, true},
		{"empty schema", "t", "d", nil, false},
		{"malformed schema", "t", "d", json.RawMessage(`{"type":`), false},
		{"non-object root", "t", "d", json.RawMessage(`{"type":"string"}`), false},
		{"missing type", "t", "d", json.RawMessage(`{"properties":{}}`), false},
		{"array schema", "t", "d", json.RawMessage(`[]`), false},
		{"bad keyword value", "t", "d", json.RawMessage(`{"type":"object","minProperties":"x"}`), false},
		{"http ref", "t", "d", json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"http://example.invalid/s.json"}}}`), false},
		{"file ref", "t", "d", json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"file:///etc/passwd"}}}`), false},
		{"relative ref", "t", "d", json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"other.json"}}}`), false},
		{"unknown dialect", "t", "d", json.RawMessage(`{"$schema":"http://example.invalid/meta","type":"object"}`), false},
		{"dangling local ref", "t", "d", json.RawMessage(`{"type":"object","properties":{"a":{"$ref":"#/$defs/missing"}}}`), false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := noopHandler
			if tt.nilHandler {
				h = nil
			}
			fnTool, err := tool.FunctionOf(tt.tname, tt.desc, tt.schema, h)
			if !errors.Is(err, tool.ErrInvalidTool) || fnTool != nil {
				t.Fatalf("tool = %v, err = %v; want ErrInvalidTool", fnTool, err)
			}
		})
	}
}

func TestFunctionToolOfLocalRefsAndDialects(t *testing.T) {
	schemas := []string{
		`{"type":"object","$defs":{"c":{"type":"string"}},"properties":{"city":{"$ref":"#/$defs/c"}}}`,
		`{"$schema":"http://json-schema.org/draft-07/schema#","type":"object"}`,
		`{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object"}`,
	}
	for _, s := range schemas {
		if _, err := tool.FunctionOf("t", "d", json.RawMessage(s), noopHandler); err != nil {
			t.Errorf("schema %s rejected: %v", s, err)
		}
	}
}

func TestFunctionToolSchemaIsCopied(t *testing.T) {
	schema := []byte(`{"type":"object","required":["a"]}`)
	fnTool, err := tool.FunctionOf("t", "d", schema, noopHandler)
	if err != nil {
		t.Fatal(err)
	}
	copy(schema, `{"type":"object","required":["b"]}`)
	if !strings.Contains(string(fnTool.Schema()), `"a"`) {
		t.Fatalf("stored schema changed: %s", fnTool.Schema())
	}
	if _, err := fnTool.Prepare(json.RawMessage(`{"a":1}`)); err != nil {
		t.Fatalf("validation changed after caller mutation: %v", err)
	}
}

// --- argument pipeline ---

func argsReason(t *testing.T, err error) tool.ArgumentsReason {
	t.Helper()
	var ae *tool.ArgumentsError
	if !errors.As(err, &ae) {
		t.Fatalf("err = %v, want *ToolArgumentsError", err)
	}
	return ae.Reason
}

func TestPrepareArgumentCategories(t *testing.T) {
	tests := []struct {
		name string
		args string
		want tool.ArgumentsReason
	}{
		{"empty", ``, tool.ArgumentsInvalidJSON},
		{"malformed", `{"city":`, tool.ArgumentsInvalidJSON},
		{"trailing value", `{"city":"x"} {}`, tool.ArgumentsInvalidJSON},
		{"array", `["x"]`, tool.ArgumentsInvalidJSON},
		{"string", `"x"`, tool.ArgumentsInvalidJSON},
		{"null", `null`, tool.ArgumentsInvalidJSON},
		{"missing required", `{}`, tool.ArgumentsSchemaViolation},
		{"wrong type", `{"city":5}`, tool.ArgumentsSchemaViolation},
		{"enum violation", `{"city":"x","units":"kelvin"}`, tool.ArgumentsSchemaViolation},
		{"extra field", `{"city":"x","zip":1}`, tool.ArgumentsSchemaViolation},
	}
	calls := 0
	fnTool := weatherTool(t, &calls)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inv, err := fnTool.Prepare(json.RawMessage(tt.args))
			if inv != nil || !errors.Is(err, tool.ErrArguments) {
				t.Fatalf("inv = %v, err = %v", inv != nil, err)
			}
			if got := argsReason(t, err); got != tt.want {
				t.Fatalf("reason = %s, want %s", got, tt.want)
			}
		})
	}
	if calls != 0 {
		t.Fatalf("handler invoked %d times for rejected arguments", calls)
	}
}

func TestPrepareDecodeFailure(t *testing.T) {
	// Schema permits fields the Go type does not have or types it cannot hold.
	called := false
	fnTool, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
		func(_ context.Context, in weatherIn) (string, error) { called = true; return "", nil })
	if err != nil {
		t.Fatal(err)
	}
	for _, args := range []string{`{"city":"x","unknown":1}`, `{"city":12}`} {
		_, err := fnTool.Prepare(json.RawMessage(args))
		if got := argsReason(t, err); got != tool.ArgumentsDecodeFailure {
			t.Errorf("%s: reason = %s", args, got)
		}
	}
	if called {
		t.Fatal("handler invoked on decode failure")
	}
}

func TestPrepareArgumentLimit(t *testing.T) {
	fnTool, _ := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`), noopHandler)
	big := `{"a":"` + strings.Repeat("x", tool.MaxArgumentsBytes) + `"}`
	if _, err := fnTool.Prepare(json.RawMessage(big)); !errors.Is(err, tool.ErrLimitExceeded) {
		t.Fatalf("err = %v, want ErrToolLimitExceeded", err)
	}
}

func TestPrepareErrorsDoNotLeakValues(t *testing.T) {
	const secret = "SECRET-VALUE-42"
	fnTool := weatherTool(t, nil)
	strict, _ := tool.FunctionOf("strict", "d", json.RawMessage(`{"type":"object","properties":{"p":{"type":"string","pattern":"^a$"},"n":{"const":1}}}`), noopHandler)
	typed, _ := tool.FunctionOf("typed", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{ N int }) (int, error) { return 0, nil })
	cases := []struct {
		tool *tool.Function
		args string
	}{
		{fnTool, `{"city":"x","units":"` + secret + `"}`},
		{fnTool, `{"city":"` + secret + `"`},
		{strict, `{"p":"` + secret + `"}`},
		{strict, `{"n":"` + secret + `"}`},
		{typed, `{"N":"` + secret + `"}`},
		{typed, `{"N":4242424242424242424242}`},
	}
	for i, c := range cases {
		_, err := c.tool.Prepare(json.RawMessage(c.args))
		if err == nil {
			t.Fatalf("case %d: expected error", i)
		}
		if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), "4242424242") {
			t.Fatalf("case %d: error leaks argument value: %v", i, err)
		}
	}
}

func TestPrepareDecodesTypedInput(t *testing.T) {
	var got weatherIn
	fnTool, err := tool.FunctionOf("t", "d", json.RawMessage(weatherSchema),
		func(_ context.Context, in weatherIn) (weatherOut, error) { got = in; return weatherOut{}, nil })
	if err != nil {
		t.Fatal(err)
	}
	inv, err := fnTool.Prepare(json.RawMessage(` {"city":"Oslo","units":"c"} `))
	if err != nil {
		t.Fatal(err)
	}
	if got != (weatherIn{}) {
		t.Fatal("handler ran during prepare")
	}
	if o, fatal := inv(context.Background()); o.HandlerErr != nil || fatal != nil {
		t.Fatal(o.HandlerErr, fatal)
	}
	if got != (weatherIn{City: "Oslo", Units: "c"}) {
		t.Fatalf("decoded input = %+v", got)
	}
}

// --- output serialization and handler errors ---

func TestInvocationOutputs(t *testing.T) {
	obj := json.RawMessage(`{"type":"object"}`)
	structTool, _ := tool.FunctionOf("s", "d", obj, func(context.Context, map[string]any) (weatherOut, error) {
		return weatherOut{Temperature: 21}, nil
	})
	stringTool, _ := tool.FunctionOf("str", "d", obj, func(context.Context, map[string]any) (string, error) {
		return `say "hi"`, nil
	})
	chanTool, _ := tool.FunctionOf("ch", "d", obj, func(context.Context, map[string]any) (chan int, error) {
		return make(chan int), nil
	})
	bigTool, _ := tool.FunctionOf("big", "d", obj, func(context.Context, map[string]any) (string, error) {
		return strings.Repeat("x", tool.MaxOutputBytes), nil
	})

	run := func(fnTool *tool.Function) (string, error, error) {
		inv, err := fnTool.Prepare(json.RawMessage(`{}`))
		if err != nil {
			t.Fatal(err)
		}
		o, fatal := inv(context.Background())
		return o.Output, o.HandlerErr, fatal
	}
	if out, h, f := run(structTool); h != nil || f != nil || out != `{"temperature":21}` {
		t.Errorf("struct output = %q, %v, %v", out, h, f)
	}
	if out, h, f := run(stringTool); h != nil || f != nil || out != `"say \"hi\""` {
		t.Errorf("string output = %q, %v, %v", out, h, f)
	}
	if _, h, f := run(chanTool); h != nil || !errors.Is(f, tool.ErrResult) {
		t.Errorf("chan output: handlerErr = %v, fatal = %v; want ErrToolResult", h, f)
	}
	if _, h, f := run(bigTool); h != nil || !errors.Is(f, tool.ErrLimitExceeded) {
		t.Errorf("big output: handlerErr = %v, fatal = %v; want ErrToolLimitExceeded", h, f)
	}
}

func TestInvocationReturnsHandlerError(t *testing.T) {
	want := &providerError{Code: 7}
	fnTool, _ := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (int, error) { return 0, want })
	inv, _ := fnTool.Prepare(json.RawMessage(`{}`))
	o, fatal := inv(context.Background())
	if o.Output != "" || fatal != nil || o.HandlerErr != want {
		t.Fatalf("outcome = %+v, fatal = %v", o, fatal)
	}
}

// --- review fixes ---

type keyInner struct {
	Name string `json:"name"`
}

type keyBase struct {
	Y int `json:"y"`
}

type keyNode struct {
	Kids []keyNode `json:"kids"`
}

type keyIn struct {
	keyBase
	City  string              `json:"city"`
	Inner keyInner            `json:"inner"`
	List  []keyInner          `json:"list"`
	ByKey map[string]keyInner `json:"by_key"`
	Raw   json.RawMessage     `json:"raw"`
	Free  map[string]any      `json:"free"`
	Tree  *keyNode            `json:"tree"`
	Plain int
	//lint:ignore U1000 an unexported field must not be accepted as a key
	skip int //nolint:unused // see above
	Gone int `json:"-"`
}

func TestPrepareRequiresExactKeys(t *testing.T) {
	called := false
	fnTool, err := tool.FunctionOf("t", "d",
		json.RawMessage(`{"type":"object","properties":{"city":{"type":"string","maxLength":3}}}`),
		func(context.Context, keyIn) (int, error) { called = true; return 0, nil })
	if err != nil {
		t.Fatal(err)
	}
	accepted := []string{
		`{"city":"ok"}`,
		`{"y":1,"Plain":2}`,
		`{"inner":{"name":"x"},"list":[{"name":"a"}],"by_key":{"Anything":{"name":"b"}}}`,
		`{"raw":{"ANY":"thing"},"free":{"Mixed":{"Case":1}}}`,
		`{"tree":{"kids":[{"kids":[]}]}}`,
	}
	for _, a := range accepted {
		if _, err := fnTool.Prepare(json.RawMessage(a)); err != nil {
			t.Errorf("%s rejected: %v", a, err)
		}
	}
	rejected := []string{
		`{"city":"ok","City":"far too long"}`, // bypass of maxLength via case folding
		`{"CITY":"x"}`,
		`{"inner":{"NAME":"x"}}`,
		`{"list":[{"name":"a"},{"Name":"b"}]}`,
		`{"by_key":{"k":{"NAME":"b"}}}`,
		`{"tree":{"kids":[{"Kids":[]}]}}`,
		`{"plain":1}`,
		`{"Gone":1}`,
		`{"skip":1}`,
	}
	for _, a := range rejected {
		_, err := fnTool.Prepare(json.RawMessage(a))
		if got := argsReason(t, err); got != tool.ArgumentsDecodeFailure {
			t.Errorf("%s: reason = %s", a, got)
		}
	}
	if called {
		t.Fatal("handler invoked during preparation")
	}
}

func TestFunctionToolOfRejectsNonObjectInput(t *testing.T) {
	obj := json.RawMessage(`{"type":"object"}`)
	bad := []error{
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, int) (int, error) { return 0, nil })
			return err
		}(),
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, string) (int, error) { return 0, nil })
			return err
		}(),
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, []int) (int, error) { return 0, nil })
			return err
		}(),
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, map[int]string) (int, error) { return 0, nil })
			return err
		}(),
	}
	for i, err := range bad {
		if !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("case %d: err = %v, want ErrInvalidTool", i, err)
		}
	}
	good := []error{
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, *weatherIn) (int, error) { return 0, nil })
			return err
		}(),
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, map[string]int) (int, error) { return 0, nil })
			return err
		}(),
		func() error {
			_, err := tool.FunctionOf("t", "d", obj, func(context.Context, any) (int, error) { return 0, nil })
			return err
		}(),
	}
	for i, err := range good {
		if err != nil {
			t.Errorf("case %d: %v", i, err)
		}
	}
}

func TestInvocationRecoversPanic(t *testing.T) {
	fnTool, _ := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (int, error) { panic("boom") })
	inv, _ := fnTool.Prepare(json.RawMessage(`{}`))
	o, fatal := inv(context.Background())
	if fatal != nil || o.HandlerErr == nil || !strings.Contains(o.HandlerErr.Error(), "panicked") {
		t.Fatalf("outcome = %+v, fatal = %v", o, fatal)
	}
}

// providerError is a distinct error type for identity checks.
type providerError struct{ Code int }

func (e *providerError) Error() string { return "provider error" }
