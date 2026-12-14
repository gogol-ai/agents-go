package openai

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

var _ model.ResponseChainingProvider = (*ResponsesProvider)(nil)

func toolResultItem(callID, output string) items.Item {
	return items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: callID, Output: output}}
}

func TestChainedRequest(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", PreviousResponseID: "resp_1",
		Items: []items.Item{toolResultItem("call_1", `"sunny"`)}})
	assertJSON(t, got, `{"model":"m","previous_response_id":"resp_1",
		"input":[{"type":"function_call_output","call_id":"call_1","output":"\"sunny\""}]}`)

	plain := mustBuild(t, model.Request{Model: "m", Items: []items.Item{userItem("Hi")}})
	if field(t, plain, "previous_response_id") != nil {
		t.Fatalf("unchained request has previous_response_id: %s", plain)
	}
	if (&ResponsesProvider{}).SupportsResponseChaining() != true {
		t.Fatal("provider must report chaining support")
	}
}

func TestChainingSettingConflicts(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	storeFalse := Settings{Store: model.Ptr(false)}.Apply(model.Settings{})
	extraKey := model.Settings{Extra: map[string]json.RawMessage{"previous_response_id": json.RawMessage(`"resp_x"`)}}
	for name, req := range map[string]model.Request{
		"store false":          {Model: "m", PreviousResponseID: "resp_1", Settings: storeFalse},
		"extra key, chained":   {Model: "m", PreviousResponseID: "resp_1", Settings: extraKey},
		"extra key, unchained": {Model: "m", Settings: extraKey},
	} {
		if _, err := p.Generate(context.Background(), req); !errors.Is(err, ErrUnsupportedSetting) {
			t.Fatalf("%s: err = %v", name, err)
		}
		for _, err := range p.GenerateStream(context.Background(), req) {
			if !errors.Is(err, ErrUnsupportedSetting) {
				t.Fatalf("%s stream: err = %v", name, err)
			}
		}
	}
	if rec.calls() != 0 {
		t.Fatalf("%d HTTP requests made", rec.calls())
	}

	// store false stays allowed without chaining.
	got := mustBuild(t, model.Request{Model: "m", Settings: storeFalse})
	assertJSON(t, field(t, got, "store"), `false`)
}

func TestRunWithResponseChaining(t *testing.T) {
	srv, rec := serveJSON(t, "tool_reasoning.json", "after_tool.json", "text.json")
	p, _ := newTestProvider(t, srv)
	a, calls := weatherAgent(t)
	r, err := runner.New(runner.WithProvider(p), runner.WithResponseChaining())
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(context.Background(), a, items.UserMessage("Weather in Oslo?"))
	if err != nil || calls.Load() != 1 || res.LastResponseID != "resp_after" {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, calls.Load())
	}
	if field(t, rec.body(0), "previous_response_id") != nil {
		t.Fatalf("first request chained: %s", rec.body(0))
	}
	assertJSON(t, field(t, rec.body(1), "previous_response_id"), `"resp_tool"`)
	assertJSON(t, field(t, rec.body(1), "input"),
		`[{"type":"function_call_output","call_id":"call_1","output":"\"sunny in Oslo\""}]`)

	msg := items.UserMessage("And tomorrow?")
	msg.PreviousResponseID = res.LastResponseID
	if _, err := r.Run(context.Background(), a, msg); err != nil {
		t.Fatal(err)
	}
	assertJSON(t, field(t, rec.body(2), "previous_response_id"), `"resp_after"`)
	assertJSON(t, field(t, rec.body(2), "input"), `[{"type":"message","role":"user","content":"And tomorrow?"}]`)
}
