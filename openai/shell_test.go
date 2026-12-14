package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/shell"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

var nativeShell = &model.NativeForm{Provider: "openai", Type: "shell"}

func TestNativeShellDeclaration(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("x")},
		Tools: []model.ToolDefinition{patchTool("sh", nativeShell), patchTool("edit", nativePatch)}})
	assertJSON(t, got, `{"model":"m","input":[{"type":"message","role":"user","content":"x"}],
		"tools":[{"type":"shell","environment":{"type":"local"}},{"type":"apply_patch"}]}`)
}

func TestNativeShellRequestChecks(t *testing.T) {
	one := []model.ToolDefinition{patchTool("sh", nativeShell)}
	for name, req := range map[string]model.Request{
		"two shell tools": {Model: "m", Tools: []model.ToolDefinition{patchTool("a", nativeShell), patchTool("b", nativeShell)}},
		"chaining":        {Model: "m", Tools: one, PreviousResponseID: "r"},
		"choice by name":  {Model: "m", Tools: one, Settings: model.Settings{ToolChoice: model.ToolChoiceTool("sh")}},
	} {
		if _, _, err := buildRequest(req, false); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestShellCallBecomesAFunctionCall(t *testing.T) {
	resp, err := parseResponse(fixture(t, "shell_call.json"), "", map[string]string{"shell": "sh"})
	if err != nil {
		t.Fatal(err)
	}
	c := resp.Output[0].ToolCall
	if resp.Output[0].Kind != model.OutputFunctionCall || resp.Output[0].ID != "sc_1" || c.ID != "call_s" || c.Name != "sh" {
		t.Fatalf("%+v", resp.Output[0])
	}
	assertJSON(t, c.Arguments, `{"commands":["echo one","echo two >&2; exit 3"],"timeout_ms":5000}`)
	if c.Native == nil || c.Native.Type != "shell" || c.Native.Provider != "openai" {
		t.Errorf("native %+v", c.Native)
	}
}

func TestShellCallWithoutDeclarationStaysRejected(t *testing.T) {
	for _, natives := range []map[string]string{nil, {"apply_patch": "edit"}} {
		resp, err := parseResponse(fixture(t, "shell_call.json"), "", natives)
		if err != nil || resp.Output[0].Kind != "shell_call" {
			t.Errorf("natives %v: %+v, %v", natives, resp.Output, err)
		}
	}
}

func TestMalformedShellCall(t *testing.T) {
	for name, item := range map[string]string{
		"no call id":   `{"type":"shell_call","action":{"commands":["SECRET-CMD"]}}`,
		"no commands":  `{"type":"shell_call","call_id":"c","action":{"commands":[]}}`,
		"no action":    `{"type":"shell_call","call_id":"c"}`,
		"bad commands": `{"type":"shell_call","call_id":"c","action":{"commands":"SECRET-CMD"}}`,
	} {
		_, err := parseResponse([]byte(`{"status":"completed","output":[`+item+`]}`), "", map[string]string{"shell": "sh"})
		if !errors.Is(err, ErrInvalidResponse) || strings.Contains(err.Error(), "SECRET") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func shellHistory(result items.FunctionResult) []items.Item {
	call := items.FunctionCall{ID: "call_s", Name: "sh", Arguments: json.RawMessage(`{"commands":["a","b"]}`),
		Native: &items.NativeCall{Provider: "openai", Type: "shell", Data: []byte(`{"type":"shell_call","call_id":"call_s","action":{"commands":["a","b"]}}`)}}
	return []items.Item{userItem("go"), {Kind: items.ItemToolCall, ID: "sc_1", ToolCall: &call}, {Kind: items.ItemToolResult, ToolResult: &result}}
}

func TestShellHistoryReplayAndResults(t *testing.T) {
	tools := []model.ToolDefinition{patchTool("sh", nativeShell)}
	build := func(r items.FunctionResult) string {
		return string(mustBuild(t, model.Request{Model: "m", Tools: tools, Items: shellHistory(r)}))
	}
	ok := mustBuild(t, model.Request{Model: "m", Tools: tools, Items: shellHistory(items.FunctionResult{CallID: "call_s",
		Output: `{"exit_code":3,"stdout":"","stderr":"","timed_out":false,"stdout_truncated":false,"stderr_truncated":false,"results":[` +
			`{"exit_code":0,"stdout":"one\n","stderr":"","timed_out":false,"stdout_truncated":false,"stderr_truncated":false},` +
			`{"exit_code":3,"stdout":"","stderr":"two\n","timed_out":false,"stdout_truncated":false,"stderr_truncated":false}]}`})})
	assertJSON(t, ok, `{"model":"m","tools":[{"type":"shell","environment":{"type":"local"}}],"input":[
		{"type":"message","role":"user","content":"go"},
		{"type":"shell_call","call_id":"call_s","action":{"commands":["a","b"]}},
		{"type":"shell_call_output","call_id":"call_s","output":[
			{"stdout":"one\n","stderr":"","outcome":{"type":"exit","exit_code":0}},
			{"stdout":"","stderr":"two\n","outcome":{"type":"exit","exit_code":3}}]}]}`)

	timeout := build(items.FunctionResult{CallID: "call_s", Output: `{"exit_code":-1,"timed_out":true,"results":[{"exit_code":-1,"stdout":"x","stderr":"","timed_out":true}]}`})
	if !strings.Contains(timeout, `"outcome":{"type":"timeout"}`) || strings.Contains(timeout, `"exit_code":-1`) {
		t.Errorf("timeout: %s", timeout)
	}
	refused := build(items.FunctionResult{CallID: "call_s", Output: `{"exit_code":-1,"error":"a command is not allowed"}`})
	if !strings.Contains(refused, `"stderr":"a command is not allowed","outcome":{"type":"exit","exit_code":1}`) {
		t.Errorf("refused: %s", refused)
	}
	failed := build(items.FunctionResult{CallID: "call_s", Output: "SECRET-boom", IsError: true})
	if !strings.Contains(failed, `"stderr":"The tool failed."`) || strings.Contains(failed, "SECRET") {
		t.Errorf("failed: %s", failed)
	}
	garbage := build(items.FunctionResult{CallID: "call_s", Output: "not json SECRET"})
	if strings.Contains(garbage, "SECRET") || !strings.Contains(garbage, "The tool failed.") {
		t.Errorf("garbage: %s", garbage)
	}
}

func TestShellHistoryFallsBackToFunctionForm(t *testing.T) {
	got := string(mustBuild(t, model.Request{Model: "m", Tools: []model.ToolDefinition{patchTool("sh", nil)},
		Items: shellHistory(items.FunctionResult{CallID: "call_s", Output: `{}`})}))
	if strings.Contains(got, `"sc_1"`) || strings.Contains(got, "shell_call") || !strings.Contains(got, `"type":"function_call"`) || !strings.Contains(got, `"type":"function_call_output"`) {
		t.Errorf("%s", got)
	}
}

func TestShellCallInAStream(t *testing.T) {
	item := strings.ReplaceAll(strings.TrimSpace(string(fixture(t, "shell_call.json"))), "\n", "")
	body := "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + item + "}\n\n"
	var got *model.Response
	streamEvents(strings.NewReader(body), "req", map[string]string{"shell": "sh"}, func(ev model.StreamEvent, err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == model.StreamCompleted {
			got = ev.Response
		}
		return true
	})
	if got == nil || got.Output[0].ToolCall == nil || got.Output[0].ToolCall.Name != "sh" {
		t.Fatalf("%+v", got)
	}
}

func TestShellToolEndToEnd(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("runs Unix commands")
	}
	root := t.TempDir()
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		if n == 0 {
			_, _ = w.Write(fixture(t, "shell_call.json"))
			return
		}
		_, _ = w.Write([]byte(`{"id":"resp_2","status":"completed","output":[{"type":"message","id":"m","role":"assistant","content":[{"type":"output_text","text":"done"}]}]}`))
	})
	fnTool, err := ShellTool(root)
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("dev", agent.WithModel("gpt-test"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := newTestProvider(t, srv)
	rn, _ := runner.New(runner.WithProvider(p))
	_, err = rn.Run(context.Background(), ag, items.UserMessage("run it"))
	var ie *runner.InterruptedError
	if !errors.As(err, &ie) || len(ie.Pending) != 1 {
		t.Fatalf("err = %v, want an interruption", err)
	}
	if err := ie.State.Approve("call_s"); err != nil {
		t.Fatal(err)
	}
	res, err := rn.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if res.FinalOutput != "done" {
		t.Errorf("final = %q", res.FinalOutput)
	}
	first, second := string(rec.body(0)), string(rec.body(1))
	if !strings.Contains(first, `"tools":[{"environment":{"type":"local"},"type":"shell"}]`) {
		t.Errorf("first request: %s", first)
	}
	var req struct {
		Input []json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal([]byte(second), &req); err != nil {
		t.Fatal(err)
	}
	var last struct {
		Type   string `json:"type"`
		CallID string `json:"call_id"`
		Output []struct {
			Stdout  string `json:"stdout"`
			Stderr  string `json:"stderr"`
			Outcome struct {
				Type     string `json:"type"`
				ExitCode int    `json:"exit_code"`
			} `json:"outcome"`
		} `json:"output"`
	}
	if err := json.Unmarshal(req.Input[len(req.Input)-1], &last); err != nil {
		t.Fatal(err)
	}
	if last.Type != "shell_call_output" || last.CallID != "call_s" || len(last.Output) != 2 ||
		last.Output[0].Stdout != "one\n" || last.Output[1].Stderr != "two\n" || last.Output[1].Outcome.ExitCode != 3 {
		t.Errorf("answer %+v", last)
	}
}

func TestShellToolDefaultsAndOverride(t *testing.T) {
	root := t.TempDir()
	fnTool, err := ShellTool(root, shell.WithoutApproval())
	if err != nil || fnTool.Name() != "shell" {
		t.Fatalf("%v %v", fnTool, err)
	}
	if _, err := ShellTool(filepath.Join(root, "missing")); err == nil {
		t.Error("a missing root must fail")
	}
	if _, err := os.Stat(root); err != nil {
		t.Fatal(err)
	}
}
