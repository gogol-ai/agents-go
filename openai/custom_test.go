package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

func customDef(t *testing.T, name string, opts ...CustomOption) model.ToolDefinition {
	t.Helper()
	fnTool, err := CustomTool(name, "runs "+name, func(context.Context, string) (string, error) { return "", nil }, opts...)
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	fake := &captureProvider{}
	r, _ := runner.New(runner.WithProvider(fake))
	_, _ = r.Run(context.Background(), ag, items.UserMessage("x"))
	if len(fake.req.Tools) != 1 {
		t.Fatalf("tools = %+v", fake.req.Tools)
	}
	return fake.req.Tools[0]
}

// captureProvider records the first request and answers with text.
type captureProvider struct{ req model.Request }

func (p *captureProvider) Generate(_ context.Context, r model.Request) (model.Response, error) {
	p.req = r
	text := "ok"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func TestCustomToolDeclaration(t *testing.T) {
	text := customDef(t, "notes")
	re := customDef(t, "sql", CustomRegex(`^SELECT .*;$`))
	lark := customDef(t, "calc", CustomGrammar("lark", "start: INT"))
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("x")}, Tools: []model.ToolDefinition{text, re, lark}})
	assertJSON(t, got, `{"model":"m","input":[{"type":"message","role":"user","content":"x"}],"tools":[
		{"type":"custom","name":"notes","description":"runs notes","format":{"type":"text"}},
		{"type":"custom","name":"sql","description":"runs sql","format":{"type":"grammar","syntax":"regex","definition":"^SELECT .*;$"}},
		{"type":"custom","name":"calc","description":"runs calc","format":{"type":"grammar","syntax":"lark","definition":"start: INT"}}]}`)
	// The function form states the grammar in the description.
	if !strings.Contains(lark.Description, "start: INT") || strings.Contains(text.Description, "grammar") {
		t.Errorf("descriptions: %q, %q", lark.Description, text.Description)
	}
	assertJSON(t, lark.Parameters, `{"type":"object","properties":{"input":{"type":"string","description":"The input text."}},"required":["input"],"additionalProperties":false}`)
}

func TestCustomToolMixedWithOtherNativeTools(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("x")},
		Tools: []model.ToolDefinition{customDef(t, "sql"), patchTool("sh", nativeShell), customDef(t, "notes")}})
	s := string(got)
	if strings.Count(s, `"type":"custom"`) != 2 || !strings.Contains(s, `"type":"shell"`) {
		t.Errorf("tools: %s", s)
	}
	one := []model.ToolDefinition{customDef(t, "sql")}
	for name, req := range map[string]model.Request{
		"two shells":     {Model: "m", Tools: []model.ToolDefinition{patchTool("a", nativeShell), patchTool("b", nativeShell)}},
		"chaining":       {Model: "m", Tools: one, PreviousResponseID: "r"},
		"choice by name": {Model: "m", Tools: one, Settings: model.Settings{ToolChoice: model.ToolChoiceTool("sql")}},
	} {
		if _, _, err := buildRequest(req, false); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// A hint without a configuration cannot be declared.
	bare := patchTool("c", &model.NativeForm{Provider: "openai", Type: "custom"})
	if _, _, err := buildRequest(model.Request{Model: "m", Tools: []model.ToolDefinition{bare}}, false); !errors.Is(err, ErrInvalidRequest) {
		t.Errorf("bare hint: err = %v", err)
	}
}

func TestCustomToolConstruction(t *testing.T) {
	fn := func(context.Context, string) (string, error) { return "", nil }
	for name, build := range map[string]func() error{
		"nil fn":        func() error { _, err := CustomTool("t", "d", nil); return err },
		"no desc":       func() error { _, err := CustomTool("t", "", fn); return err },
		"bad syntax":    func() error { _, err := CustomTool("t", "d", fn, CustomGrammar("ebnf", "x")); return err },
		"empty grammar": func() error { _, err := CustomTool("t", "d", fn, CustomGrammar("lark", "")); return err },
		"empty regex":   func() error { _, err := CustomTool("t", "d", fn, CustomRegex("")); return err },
		"nil option":    func() error { _, err := CustomTool("t", "d", fn, nil); return err },
		"bad name":      func() error { _, err := CustomTool("bad name!", "d", fn); return err },
	} {
		if build() == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestCustomCallBecomesAFunctionCallByName(t *testing.T) {
	natives := map[string]string{"custom/sql": "sql", "custom/notes": "notes"}
	resp, err := parseResponse(fixture(t, "custom_tool_call.json"), "", natives)
	if err != nil {
		t.Fatal(err)
	}
	c := resp.Output[0].ToolCall
	if resp.Output[0].ID != "ctc_1" || c.ID != "call_u" || c.Name != "sql" || c.Native == nil || c.Native.Type != "custom" {
		t.Fatalf("%+v", resp.Output[0])
	}
	assertJSON(t, c.Arguments, `{"input":"SELECT 1;"}`)
}

func TestCustomCallWithoutDeclarationStaysRejected(t *testing.T) {
	for _, natives := range []map[string]string{nil, {"custom/notes": "notes"}, {"shell": "sh"}} {
		resp, err := parseResponse(fixture(t, "custom_tool_call.json"), "", natives)
		if err != nil || resp.Output[0].Kind != "custom_tool_call" {
			t.Errorf("natives %v: %+v, %v", natives, resp.Output, err)
		}
	}
}

func TestMalformedCustomCall(t *testing.T) {
	for name, item := range map[string]string{
		"no call id": `{"type":"custom_tool_call","name":"sql","input":"SECRET-INPUT"}`,
		"bad input":  `{"type":"custom_tool_call","call_id":"c","name":"sql","input":5}`,
	} {
		_, err := parseResponse([]byte(`{"status":"completed","output":[`+item+`]}`), "", map[string]string{"custom/sql": "sql"})
		if !errors.Is(err, ErrInvalidResponse) || strings.Contains(err.Error(), "SECRET") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestCustomOutputCarriesTheTextIncludingErrors(t *testing.T) {
	def := customDef(t, "sql")
	call := items.FunctionCall{ID: "call_u", Name: "sql", Arguments: json.RawMessage(`{"input":"SELECT 1;"}`),
		Native: &items.NativeCall{Provider: "openai", Type: "custom",
			Data: []byte(`{"type":"custom_tool_call","call_id":"call_u","name":"sql","input":"SELECT 1;"}`)}}
	for name, r := range map[string]items.FunctionResult{
		"success": {CallID: "call_u", Output: "line \"1\"\nline 2"},
		"error":   {CallID: "call_u", Output: "The tool failed.", IsError: true},
	} {
		body := mustBuild(t, model.Request{Model: "m", Tools: []model.ToolDefinition{def},
			Items: []items.Item{userItem("go"), {Kind: items.ItemToolCall, ToolCall: &call}, {Kind: items.ItemToolResult, ToolResult: &r}}})
		var req struct {
			Input []json.RawMessage `json:"input"`
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Fatal(err)
		}
		if string(req.Input[1]) != string(call.Native.Data) {
			t.Errorf("%s: the original item was not replayed: %s", name, req.Input[1])
		}
		want, _ := json.Marshal(map[string]string{"type": "custom_tool_call_output", "call_id": "call_u", "output": r.Output})
		assertJSON(t, req.Input[2], string(want))
	}
}

func TestCustomCallInAStream(t *testing.T) {
	item := strings.ReplaceAll(strings.TrimSpace(string(fixture(t, "custom_tool_call.json"))), "\n", "")
	body := "event: response.custom_tool_call_input.delta\ndata: {\"type\":\"response.custom_tool_call_input.delta\",\"delta\":\"SEL\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + item + "}\n\n"
	var got *model.Response
	streamEvents(strings.NewReader(body), "req", map[string]string{"custom/sql": "sql"}, func(ev model.StreamEvent, err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == model.StreamCompleted {
			got = ev.Response
		}
		return true
	})
	if got == nil || got.Output[0].ToolCall == nil || got.Output[0].ToolCall.Name != "sql" {
		t.Fatalf("%+v", got)
	}
}

func TestCustomToolEndToEnd(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		if n == 0 {
			_, _ = w.Write(fixture(t, "custom_tool_call.json"))
			return
		}
		_, _ = w.Write([]byte(`{"id":"resp_2","status":"completed","output":[{"type":"message","id":"m","role":"assistant","content":[{"type":"output_text","text":"done"}]}]}`))
	})
	var got string
	fnTool, err := CustomTool("sql", "runs queries", func(_ context.Context, in string) (string, error) {
		got = in
		return "rows: 1", nil
	}, CustomRegex(`^SELECT .*;$`))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := newTestProvider(t, srv)
	rn, _ := runner.New(runner.WithProvider(p))
	res, err := rn.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil || res.FinalOutput != "done" || got != "SELECT 1;" {
		t.Fatalf("%v %v input=%q", res, err, got)
	}
	if !strings.Contains(string(rec.body(0)), `"tools":[{"type":"custom","name":"sql"`) {
		t.Errorf("first request: %s", rec.body(0))
	}
	if !strings.Contains(string(rec.body(1)), `{"type":"custom_tool_call_output","call_id":"call_u","output":"rows: 1"}`) {
		t.Errorf("second request: %s", rec.body(1))
	}
}

func TestCustomToolApprovalAndFunctionForm(t *testing.T) {
	// Through a provider that does not know the hint, the tool is a function.
	fnTool, _ := CustomTool("echo", "echoes", func(_ context.Context, in string) (string, error) { return strings.ToUpper(in), nil },
		CustomToolOptions(tool.WithNeedsApproval(tool.RequireApproval())))
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	s := &callOnce{args: `{"input":"hi"}`}
	r, _ := runner.New(runner.WithProvider(s))
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	var ie *runner.InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v", err)
	}
	_ = ie.State.Approve("c1")
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil || s.seen != "HI" {
		t.Fatalf("err=%v seen=%q", err, s.seen)
	}
}

type callOnce struct {
	args string
	seen string
}

func (s *callOnce) Generate(_ context.Context, req model.Request) (model.Response, error) {
	last := req.Items[len(req.Items)-1]
	if last.Kind == items.ItemToolResult {
		s.seen = last.ToolResult.Output
		text := "done"
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
	}
	return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: "c1", Name: "echo", Arguments: json.RawMessage(s.args)}}}}, nil
}
