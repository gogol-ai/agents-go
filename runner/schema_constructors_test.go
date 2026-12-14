package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/tool"
)

type genWeatherArgs struct {
	City string `json:"city" jsonschema:"description=City name"`
	Unit string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
}

type genWeather struct {
	City  string  `json:"city"`
	TempC float64 `json:"temp_c"`
}

func genWeatherHandler(calls *int) func(context.Context, genWeatherArgs) (genWeather, error) {
	return func(_ context.Context, in genWeatherArgs) (genWeather, error) {
		*calls++
		return genWeather{City: in.City, TempC: 3.5}, nil
	}
}

func TestFunctionToolForSchemaAndRun(t *testing.T) {
	calls := 0
	fnTool, err := tool.FunctionFor("get_weather", "Get the weather", genWeatherHandler(&calls))
	if err != nil {
		t.Fatal(err)
	}
	want, _ := schema.For[genWeatherArgs]()
	if string(fnTool.Schema()) != string(want) {
		t.Fatalf("tool schema = %s, want %s", fnTool.Schema(), want)
	}

	fake := faketest.New(
		resp(faketest.CallsResponse(call("c1", "get_weather", `{"city":"Oslo","unit":"celsius"}`))),
		resp(faketest.TextResponse("done")),
	)
	ag := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fnTool))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done" || calls != 1 {
		t.Fatalf("res = %+v, calls = %d", res, calls)
	}
	reqs := fake.Requests()
	if got := string(reqs[0].Tools[0].Parameters); got != string(want) {
		t.Fatalf("request parameters = %s", got)
	}
	if out := reqs[1].Items[2].ToolResult.Output; out != `{"city":"Oslo","temp_c":3.5}` {
		t.Fatalf("tool output = %s", out)
	}
}

func TestFunctionToolForRejectsBadArguments(t *testing.T) {
	calls := 0
	fnTool, err := tool.FunctionFor("get_weather", "Get the weather", genWeatherHandler(&calls))
	if err != nil {
		t.Fatal(err)
	}
	for name, args := range map[string]string{
		"unknown key":   `{"city":"Oslo","unit":"celsius","extra":1}`,
		"wrong type":    `{"city":7,"unit":"celsius"}`,
		"missing key":   `{"city":"Oslo"}`,
		"outside enum":  `{"city":"Oslo","unit":"kelvin"}`,
		"case mismatch": `{"City":"Oslo","unit":"celsius"}`,
	} {
		_, err := fnTool.Prepare(json.RawMessage(args))
		var ae *tool.ArgumentsError
		if !errors.As(err, &ae) || ae.Reason != tool.ArgumentsSchemaViolation {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if calls != 0 {
		t.Fatalf("handler called %d times", calls)
	}
}

func TestFunctionToolForConstructionErrors(t *testing.T) {
	h := genWeatherHandler(new(int))
	for name, c := range map[string]struct {
		name, desc string
		handler    func(context.Context, genWeatherArgs) (genWeather, error)
	}{
		"bad name":    {"bad name!", "d", h},
		"empty desc":  {"t", "  ", h},
		"nil handler": {"t", "d", nil},
	} {
		_, errFor := tool.FunctionFor(c.name, c.desc, c.handler)
		_, errOf := tool.FunctionOf(c.name, c.desc, json.RawMessage(`{"type":"object"}`), c.handler)
		if !errors.Is(errFor, tool.ErrInvalidTool) || errors.Is(errFor, schema.ErrGeneration) {
			t.Errorf("%s: FunctionToolFor err = %v", name, errFor)
		}
		if errFor == nil || errOf == nil || errFor.Error() != errOf.Error() {
			t.Errorf("%s: errors differ: %v vs %v", name, errFor, errOf)
		}
	}

	_, err := tool.FunctionFor("cb_tool", "d", func(context.Context, badFunc) (string, error) { return "", nil })
	if !errors.Is(err, tool.ErrInvalidTool) || !errors.Is(err, schema.ErrGeneration) {
		t.Fatalf("err = %v", err)
	}
	if !strings.Contains(err.Error(), `tool "cb_tool"`) || !strings.Contains(err.Error(), "badFunc.Cb") {
		t.Fatalf("err %q does not name the tool and field", err)
	}
	_, err = tool.FunctionFor("map_tool", "d", func(context.Context, map[string]any) (string, error) { return "", nil })
	if !errors.Is(err, tool.ErrInvalidTool) || !errors.Is(err, schema.ErrGeneration) {
		t.Fatalf("map input: err = %v", err)
	}
}

func TestOutputTypeForDefaultsAndRun(t *testing.T) {
	ot, err := output.TypeFor[genWeather]()
	if err != nil {
		t.Fatal(err)
	}
	want, _ := schema.For[genWeather]()
	if ot.Name() != "final_output" || !ot.Strict() || string(ot.Schema()) != string(want) {
		t.Fatalf("output type = %s %v %s", ot.Name(), ot.Strict(), ot.Schema())
	}

	fake := faketest.New(resp(faketest.TextResponse(`{"city":"Oslo","temp_c":3.5}`)))
	ag := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("q"))
	if err != nil {
		t.Fatal(err)
	}
	got, err := agent.FinalOutputAs[genWeather](res)
	if err != nil || got != (genWeather{City: "Oslo", TempC: 3.5}) {
		t.Fatalf("FinalOutputAs = %+v, %v", got, err)
	}
	if o := fake.Requests()[0].Output; o == nil || string(o.Schema) != string(want) || o.Name != "final_output" {
		t.Fatalf("request output = %+v", o)
	}
}

func TestOutputTypeForOptions(t *testing.T) {
	ot, err := output.TypeFor[genWeather](output.WithSchemaName("weather"), output.WithStrict(false))
	if err != nil {
		t.Fatal(err)
	}
	fake := faketest.New(resp(faketest.TextResponse(`{"city":"Oslo","temp_c":1}`)))
	ag := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("q")); err != nil {
		t.Fatal(err)
	}
	if o := fake.Requests()[0].Output; o == nil || o.Name != "weather" || o.Strict {
		t.Fatalf("request output = %+v", o)
	}
	if _, err := output.TypeFor[genWeather](nil); !errors.Is(err, output.ErrInvalidType) || errors.Is(err, schema.ErrGeneration) {
		t.Fatalf("nil option: err = %v", err)
	}
	if _, err := output.TypeFor[genWeather](output.WithSchemaName("")); !errors.Is(err, output.ErrInvalidType) {
		t.Fatalf("bad name: err = %v", err)
	}
}

func TestOutputTypeForUnsupportedType(t *testing.T) {
	_, err := output.TypeFor[badChan](output.WithSchemaName("chan_out"))
	if !errors.Is(err, output.ErrInvalidType) || !errors.Is(err, schema.ErrGeneration) {
		t.Fatalf("err = %v", err)
	}
	if !strings.Contains(err.Error(), `output type "chan_out"`) {
		t.Fatalf("err %q does not name the output type", err)
	}
}

type badChan struct {
	C chan int `json:"c"`
}
type badFunc struct {
	Cb func() `json:"cb"`
}
