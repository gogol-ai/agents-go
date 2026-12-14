package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/applypatch"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

func patchTool(name string, native *model.NativeForm) model.ToolDefinition {
	return model.ToolDefinition{Name: name, Description: "d", Parameters: json.RawMessage(`{"type":"object"}`), Native: native}
}

var nativePatch = &model.NativeForm{Provider: "openai", Type: "apply_patch"}

func TestNativeToolDeclaration(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("x")},
		Tools: []model.ToolDefinition{patchTool("edit", nativePatch), patchTool("other", nil)}})
	assertJSON(t, got, `{"model":"m","input":[{"type":"message","role":"user","content":"x"}],
		"tools":[{"type":"apply_patch"},{"type":"function","name":"other","description":"d","parameters":{"type":"object"},"strict":false}]}`)
}

func TestUnknownHintStaysAFunction(t *testing.T) {
	for _, n := range []*model.NativeForm{{Provider: "openai", Type: "something_else"}, {Provider: "other", Type: "apply_patch"}} {
		got := mustBuild(t, model.Request{Model: "m", Tools: []model.ToolDefinition{patchTool("edit", n)}})
		if !strings.Contains(string(got), `"type":"function","name":"edit"`) {
			t.Errorf("hint %+v: %s", n, got)
		}
	}
}

func TestNativeRequestChecks(t *testing.T) {
	two := []model.ToolDefinition{patchTool("a", nativePatch), patchTool("b", nativePatch)}
	one := []model.ToolDefinition{patchTool("a", nativePatch)}
	cases := map[string]model.Request{
		"two native tools of one type": {Model: "m", Tools: two},
		"chaining":                     {Model: "m", Tools: one, PreviousResponseID: "resp_1"},
		"tool choice by name":          {Model: "m", Tools: one, Settings: model.Settings{ToolChoice: model.ToolChoiceTool("a")}},
	}
	for name, req := range cases {
		if _, _, err := buildRequest(req, false); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// Other choices and function tools are unaffected.
	if _, _, err := buildRequest(model.Request{Model: "m", Tools: one, Settings: model.Settings{ToolChoice: model.ToolChoiceRequired}}, false); err != nil {
		t.Errorf("required: %v", err)
	}
	if _, _, err := buildRequest(model.Request{Model: "m", Tools: []model.ToolDefinition{patchTool("a", nil)}, PreviousResponseID: "resp_1"}, false); err != nil {
		t.Errorf("chaining without native tools: %v", err)
	}
}

func TestNativeCallBecomesAFunctionCall(t *testing.T) {
	resp, err := parseResponse(fixture(t, "apply_patch_call.json"), "", map[string]string{"apply_patch": "edit"})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Output) != 1 || resp.Output[0].Kind != model.OutputFunctionCall || resp.Output[0].ID != "apc_1" {
		t.Fatalf("%+v", resp.Output)
	}
	c := resp.Output[0].ToolCall
	if c.ID != "call_p" || c.Name != "edit" {
		t.Fatalf("call %+v", c)
	}
	assertJSON(t, c.Arguments, `{"operations":[{"type":"update_file","path":"notes.txt","diff":"@@\n a\n-b\n+B\n"}]}`)
	if c.Native == nil || c.Native.Provider != "openai" || c.Native.Type != "apply_patch" {
		t.Fatalf("native %+v", c.Native)
	}
	var raw map[string]any
	if err := json.Unmarshal(c.Native.Data, &raw); err != nil || raw["call_id"] != "call_p" {
		t.Errorf("native data %s", c.Native.Data)
	}
}

func TestNativeCallWithoutDeclarationStaysRejected(t *testing.T) {
	resp, err := parseResponse(fixture(t, "apply_patch_call.json"), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Output[0].Kind != "apply_patch_call" {
		t.Errorf("kind = %q, want the unknown kind so that the Run rejects it", resp.Output[0].Kind)
	}
}

func TestMalformedNativeCall(t *testing.T) {
	natives := map[string]string{"apply_patch": "edit"}
	for name, item := range map[string]string{
		"no call id":   `{"type":"apply_patch_call","id":"x","operation":{"type":"delete_file","path":"p"}}`,
		"bad type":     `{"type":"apply_patch_call","id":"x","call_id":"c","operation":{"type":"rename","path":"SECRET-P"}}`,
		"no path":      `{"type":"apply_patch_call","id":"x","call_id":"c","operation":{"type":"delete_file"}}`,
		"no operation": `{"type":"apply_patch_call","id":"x","call_id":"c"}`,
	} {
		_, err := parseResponse([]byte(`{"status":"completed","output":[`+item+`]}`), "", natives)
		if !errors.Is(err, ErrInvalidResponse) || strings.Contains(err.Error(), "SECRET") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestNativeCallInAStream(t *testing.T) {
	item := strings.ReplaceAll(strings.TrimSpace(string(fixture(t, "apply_patch_call.json"))), "\n", "")
	body := "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + item + "}\n\n"
	var got *model.Response
	streamEvents(strings.NewReader(body), "req", map[string]string{"apply_patch": "edit"}, func(ev model.StreamEvent, err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == model.StreamCompleted {
			got = ev.Response
		}
		return true
	})
	if got == nil || got.Output[0].ToolCall == nil || got.Output[0].ToolCall.Name != "edit" {
		t.Fatalf("%+v", got)
	}
}

func nativeHistory(result items.FunctionResult) []items.Item {
	call := items.FunctionCall{ID: "call_p", Name: "edit", Arguments: json.RawMessage(`{"operations":[]}`),
		Native: &items.NativeCall{Provider: "openai", Type: "apply_patch", Data: []byte(`{"type":"apply_patch_call","call_id":"call_p","operation":{"type":"delete_file","path":"x"}}`)}}
	return []items.Item{userItem("go"),
		{Kind: items.ItemToolCall, ID: "apc_1", ToolCall: &call},
		{Kind: items.ItemToolResult, ToolResult: &result}}
}

func TestNativeHistoryReplay(t *testing.T) {
	tools := []model.ToolDefinition{patchTool("edit", nativePatch)}
	ok := mustBuild(t, model.Request{Model: "m", Tools: tools, Items: nativeHistory(items.FunctionResult{CallID: "call_p", Output: `{"applied":[{"op":"delete_file","path":"x"}]}`})})
	assertJSON(t, ok, `{"model":"m","tools":[{"type":"apply_patch"}],"input":[
		{"type":"message","role":"user","content":"go"},
		{"type":"apply_patch_call","call_id":"call_p","operation":{"type":"delete_file","path":"x"}},
		{"type":"apply_patch_call_output","call_id":"call_p","status":"completed","output":"The patch was applied."}]}`)

	failed := mustBuild(t, model.Request{Model: "m", Tools: tools, Items: nativeHistory(items.FunctionResult{CallID: "call_p", Output: `{"applied":[],"error":"operation 0: the file does not exist"}`})})
	if !strings.Contains(string(failed), `"status":"failed","output":"operation 0: the file does not exist"`) {
		t.Errorf("%s", failed)
	}
	generic := mustBuild(t, model.Request{Model: "m", Tools: tools, Items: nativeHistory(items.FunctionResult{CallID: "call_p", Output: "boom", IsError: true})})
	if !strings.Contains(string(generic), `"status":"failed","output":"The tool failed."`) || strings.Contains(string(generic), "boom") {
		t.Errorf("%s", generic)
	}
}

func TestNativeHistoryFallsBackToFunctionForm(t *testing.T) {
	// The same history for a request in which the tool is no longer native.
	got := mustBuild(t, model.Request{Model: "m", Tools: []model.ToolDefinition{patchTool("edit", nil)},
		Items: nativeHistory(items.FunctionResult{CallID: "call_p", Output: `{"applied":[]}`})})
	s := string(got)
	if strings.Contains(s, `"apc_1"`) || strings.Contains(s, "apply_patch_call") || !strings.Contains(s, `"type":"function_call"`) || !strings.Contains(s, `"type":"function_call_output"`) {
		t.Errorf("%s", s)
	}
}

func TestApplyPatchToolEndToEnd(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "notes.txt"), []byte("a\nb\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		if n == 0 {
			_, _ = w.Write(fixture(t, "apply_patch_call.json"))
			return
		}
		_, _ = w.Write([]byte(`{"id":"resp_2","status":"completed","output":[{"type":"message","id":"m","role":"assistant","content":[{"type":"output_text","text":"done"}]}]}`))
	})
	fnTool, err := ApplyPatchTool(root, applypatch.WithApprovalPolicy(tool.RequireApproval()))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("editor", agent.WithModel("gpt-test"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := newTestProvider(t, srv)
	rn, _ := runner.New(runner.WithProvider(p))
	_, err = rn.Run(context.Background(), ag, items.UserMessage("fix notes"))
	var ie *runner.InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v, want an interruption", err)
	}
	if got, _ := os.ReadFile(filepath.Join(root, "notes.txt")); string(got) != "a\nb\n" {
		t.Fatalf("file changed before approval: %q", got)
	}
	if err := ie.State.Approve("call_p"); err != nil {
		t.Fatal(err)
	}
	res, err := rn.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done" {
		t.Errorf("final = %q", res.FinalOutput)
	}
	if got, _ := os.ReadFile(filepath.Join(root, "notes.txt")); string(got) != "a\nB\n" {
		t.Errorf("file = %q", got)
	}
	first, second := string(rec.body(0)), string(rec.body(1))
	if !strings.Contains(first, `"tools":[{"type":"apply_patch"}]`) {
		t.Errorf("first request: %s", first)
	}
	if !strings.Contains(second, `"type":"apply_patch_call"`) || !strings.Contains(second, `"type":"apply_patch_call_output","call_id":"call_p","status":"completed"`) {
		t.Errorf("second request: %s", second)
	}
}

func TestApplyPatchToolOnAFunctionOnlyProvider(t *testing.T) {
	fnTool, err := ApplyPatchTool(t.TempDir(), applypatch.WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	if fnTool.Name() != "apply_patch" {
		t.Errorf("name = %q", fnTool.Name())
	}
}
