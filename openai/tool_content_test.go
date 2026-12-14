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

func resultItem(text string, parts ...items.ContentPart) items.Item {
	r := &items.FunctionResult{CallID: "c1", Output: text}
	if len(parts) > 0 {
		r.Content = &items.UserContent{Parts: parts}
	}
	return items.Item{Kind: items.ItemToolResult, ToolResult: r}
}

func callItem() items.Item {
	return items.Item{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "shot", Arguments: json.RawMessage(`{}`)}}
}

func TestToolResultContentRequestBody(t *testing.T) {
	png := []byte{1, 2, 3}
	req := func(it items.Item) model.Request {
		return model.Request{Model: "m", Items: []items.Item{userItem("x"), callItem(), it}}
	}
	got := mustBuild(t, req(resultItem("Taken.", items.ImageData("image/png", png),
		items.FileURL("https://example.com/a.pdf"), items.ImageFileID("file-1"))))
	assertJSON(t, got, `{"model":"m","input":[
		{"type":"message","role":"user","content":"x"},
		{"type":"function_call","call_id":"c1","name":"shot","arguments":"{}"},
		{"type":"function_call_output","call_id":"c1","output":[
			{"type":"input_text","text":"Taken."},
			{"type":"input_image","image_url":"data:image/png;base64,AQID","detail":"auto"},
			{"type":"input_file","file_url":"https://example.com/a.pdf"},
			{"type":"input_image","file_id":"file-1","detail":"auto"}]}]}`)

	// Image only: no text item.
	got = mustBuild(t, req(resultItem("", items.ImageURL("https://example.com/s.png"))))
	if strings.Contains(string(got), "input_text") {
		t.Errorf("empty text was sent: %s", got)
	}

	// Without content the output stays a string.
	got = mustBuild(t, req(resultItem("plain")))
	if !strings.Contains(string(got), `"output":"plain"`) {
		t.Errorf("text-only output: %s", got)
	}
}

func TestProvidersReportToolResultContentSupport(t *testing.T) {
	var _ tool.ResultContentProvider = (*ResponsesProvider)(nil)
	var _ tool.ResultContentProvider = (*ChatCompletionsProvider)(nil)
	if !(&ResponsesProvider{}).SupportsToolResultContent() || (&ChatCompletionsProvider{}).SupportsToolResultContent() {
		t.Error("Responses must support tool result content and Chat Completions must not")
	}
}

func shotAgent(t *testing.T) *agent.Agent {
	t.Helper()
	fnTool, err := tool.FunctionOf("shot", "take a screenshot", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (tool.Content, error) {
			return tool.Content{Text: "Taken.", Parts: []items.ContentPart{items.ImageData("image/png", []byte{1, 2, 3})}}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	a, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestToolResultImageEndToEnd(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		if n == 0 {
			_, _ = w.Write([]byte(`{"id":"r1","status":"completed","output":[{"type":"function_call","call_id":"c1","name":"shot","arguments":"{}"}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"id":"r2","status":"completed","output":[{"type":"message","id":"m","role":"assistant","content":[{"type":"output_text","text":"seen"}]}]}`))
	})
	p, _ := newTestProvider(t, srv)
	rn, _ := runner.New(runner.WithProvider(p))
	res, err := rn.Run(context.Background(), shotAgent(t), items.UserMessage("go"))
	if err != nil || res.FinalOutput != "seen" {
		t.Fatalf("%v %v", res, err)
	}
	if !strings.Contains(string(rec.body(1)),
		`"output":[{"type":"input_text","text":"Taken."},{"type":"input_image","image_url":"data:image/png;base64,AQID","detail":"auto"}]`) {
		t.Errorf("second request: %s", rec.body(1))
	}
}

func TestChatCompletionsRejectsContentToolsBeforeAnyRequest(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {})
	p, _ := newChatTestProvider(t, srv)
	rn, _ := runner.New(runner.WithProvider(p))
	_, err := rn.Run(context.Background(), shotAgent(t), items.UserMessage("go"))
	if !errors.Is(err, runner.ErrUnsupportedToolContent) {
		t.Fatalf("err = %v", err)
	}
	if rec.calls() != 0 {
		t.Error("a request was sent")
	}
	// A history built elsewhere with a content result is refused, too.
	_, err = buildChatRequest(model.Request{Model: "m", Items: []items.Item{userItem("x"), callItem(),
		resultItem("t", items.ImageData("image/png", []byte("SECRET-BYTES")))}}, false)
	if !errors.Is(err, ErrInvalidRequest) || strings.Contains(err.Error(), "SECRET") {
		t.Errorf("err = %v", err)
	}
}
