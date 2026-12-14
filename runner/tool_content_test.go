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
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// contentProvider is a fake provider that reports whether it supports tool
// result content.
type contentProvider struct {
	*faketest.Provider
	supports bool
}

func (p contentProvider) SupportsToolResultContent() bool { return p.supports }

var shotBytes = []byte{0x89, 'P', 'N', 'G', 1, 2, 3, 4}

func shotTool(t *testing.T, rec *recorder, name string, fn func() (tool.Content, error), opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (tool.Content, error) { rec.add(name); return fn() }, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func okShot() (tool.Content, error) {
	return tool.Content{Text: "Screenshot taken.", Parts: []items.ContentPart{items.ImageData("image/png", shotBytes)}}, nil
}

func runShot(t *testing.T, fnTool *tool.Function, supports bool, opts ...Option) (*agent.Result, *faketest.Provider, error) {
	t.Helper()
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", fnTool.Name(), `{}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	res, err := mustRunner(t, append([]Option{WithProvider(contentProvider{fake, supports})}, opts...)...).Run(context.Background(), ag, items.UserMessage("go"))
	return res, fake, err
}

func TestToolContentReachesTheNextRequest(t *testing.T) {
	rec := &recorder{}
	res, fake, err := runShot(t, shotTool(t, rec, "shot", okShot), true)
	if err != nil {
		t.Fatal(err)
	}
	var got *items.FunctionResult
	for _, it := range fake.Requests()[1].Items {
		if it.Kind == items.ItemToolResult {
			got = it.ToolResult
		}
	}
	if got == nil || got.Output != "Screenshot taken." || got.Content == nil || len(got.Content.Parts) != 1 ||
		string(got.Content.Parts[0].Data) != string(shotBytes) || got.Content.Parts[0].MediaType != "image/png" {
		t.Fatalf("result in request: %+v", got)
	}
	var inResult bool
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult && it.ToolResult.Content != nil {
			inResult = true
		}
	}
	if !inResult {
		t.Error("the run history lost the content")
	}
}

func TestPlainOutputsAreUnchanged(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "plain")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	// A provider without the capability is fine for tools without content.
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "plain", `{"n":1}`))}, faketest.Response{Response: faketest.TextResponse("ok")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult && (it.ToolResult.Content != nil || it.ToolResult.Output != `"done-plain"`) {
			t.Errorf("%+v", it.ToolResult)
		}
	}
}

func TestInvalidToolContentFailsTheRun(t *testing.T) {
	big := make([]byte, items.MaxResultInlineBytes+1)
	for i := range big {
		big[i] = 1
	}
	many := make([]items.ContentPart, items.MaxResultParts+1)
	for i := range many {
		many[i] = items.ImageURL("https://example.com/x.png")
	}
	cases := map[string]tool.Content{
		"no source": {Parts: []items.ContentPart{{Kind: items.ContentImage}}},
		"unknown":   {Parts: []items.ContentPart{{Kind: "audio", URL: "https://example.com/SECRET-URL"}}},
		"too many":  {Parts: many},
		"too big":   {Parts: []items.ContentPart{items.ImageData("image/png", big)}},
		"bad media": {Parts: []items.ContentPart{items.ImageData("text/plain", []byte("SECRET-DATA"))}},
	}
	for name, tc := range cases {
		rec := &recorder{}
		_, _, err := runShot(t, shotTool(t, rec, "shot", func() (tool.Content, error) { return tc, nil }), true)
		if !errors.Is(err, tool.ErrResult) || strings.Contains(err.Error(), "SECRET") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestToolContentTextLimit(t *testing.T) {
	rec := &recorder{}
	_, _, err := runShot(t, shotTool(t, rec, "shot", func() (tool.Content, error) {
		return tool.Content{Text: strings.Repeat("a", tool.MaxOutputBytes+1)}, nil
	}), true)
	if !errors.Is(err, tool.ErrLimitExceeded) {
		t.Errorf("err = %v", err)
	}
}

func TestHandlerErrorResultHasNoContent(t *testing.T) {
	rec := &recorder{}
	fnTool := shotTool(t, rec, "shot", func() (tool.Content, error) {
		return tool.Content{Parts: []items.ContentPart{items.ImageData("image/png", shotBytes)}}, errors.New("boom")
	})
	res, _, err := runShot(t, fnTool, true, WithToolErrorPolicy(ToolErrorPolicy{Execution: ReturnErrorToModel}))
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult && (!it.ToolResult.IsError || it.ToolResult.Content != nil) {
			t.Errorf("%+v", it.ToolResult)
		}
	}
}

func TestUnsupportedProviderFailsBeforeAnyCall(t *testing.T) {
	rec := &recorder{}
	fnTool := shotTool(t, rec, "shot", okShot)
	_, fake, err := runShot(t, fnTool, false)
	if !errors.Is(err, ErrUnsupportedToolContent) || strings.Contains(err.Error(), "PNG") {
		t.Fatalf("err = %v", err)
	}
	if len(fake.Requests()) != 0 || len(rec.get()) != 0 {
		t.Errorf("a model call or a tool ran: %d requests, %v", len(fake.Requests()), rec.get())
	}
	// A provider that does not implement the interface is unable, too.
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	plain := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
	if _, err := mustRunner(t, WithProvider(plain)).Run(context.Background(), ag, items.UserMessage("go")); !errors.Is(err, ErrUnsupportedToolContent) {
		t.Errorf("err = %v", err)
	}
	if len(plain.Requests()) != 0 {
		t.Error("a model call happened")
	}
}

func TestToolContentCheckFollowsHandoffsAndRoutes(t *testing.T) {
	rec := &recorder{}
	fnTool := shotTool(t, rec, "shot", okShot)
	child := mustAgent(t, "child", agent.WithModel("vision/m"), agent.WithTools(fnTool))
	root := mustAgent(t, "root", agent.WithModel("text/m"), agent.WithHandoffs(agent.HandoffTo(child)))
	text := faketest.New(faketest.Response{Response: faketest.TextResponse("x")})
	vision := contentProvider{faketest.New(), true}
	mp, err := model.NewMultiProvider(model.WithRoute("text", text), model.WithRoute("vision", vision))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mustRunner(t, WithProvider(mp)).Run(context.Background(), root, items.UserMessage("go")); err != nil {
		t.Fatalf("the supporting route serves the content tool: %v", err)
	}
	mp2, _ := model.NewMultiProvider(model.WithRoute("text", text), model.WithRoute("vision", faketest.New()))
	if _, err := mustRunner(t, WithProvider(mp2)).Run(context.Background(), root, items.UserMessage("go")); !errors.Is(err, ErrUnsupportedToolContent) {
		t.Errorf("err = %v, want the unsupported tool content error for the child Agent", err)
	}
}

func TestOutputGuardrailSeesAndRejectsContent(t *testing.T) {
	rec := &recorder{}
	var seen []byte
	g, err := tool.NewOutputGuardrail("no_images", func(_ context.Context, in tool.OutputGuardrailInput) (tool.GuardrailDecision, error) {
		if in.Content != nil {
			seen = append([]byte(nil), in.Content.Parts[0].Data...)
			in.Content.Parts[0].Data[0] = 0 // a copy
			return tool.RejectContent("images are not allowed"), nil
		}
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	res, fake, err := runShot(t, shotTool(t, rec, "shot", okShot, tool.WithOutputGuardrails(g)), true)
	if err != nil {
		t.Fatal(err)
	}
	if string(seen) != string(shotBytes) {
		t.Errorf("guardrail saw %v", seen)
	}
	for _, it := range fake.Requests()[1].Items {
		if it.Kind == items.ItemToolResult && (it.ToolResult.Content != nil || !strings.Contains(it.ToolResult.Output, "images are not allowed")) {
			t.Errorf("model received %+v", it.ToolResult)
		}
	}
	_ = res
}

func TestToolContentIsCopied(t *testing.T) {
	rec := &recorder{}
	src := append([]byte(nil), shotBytes...)
	fnTool := shotTool(t, rec, "shot", func() (tool.Content, error) {
		return tool.Content{Parts: []items.ContentPart{items.ImageData("image/png", src)}}, nil
	})
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	var calls int
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		calls++
		if calls == 1 {
			return callsResp(fc("c1", "shot", `{}`)), nil
		}
		for _, it := range req.Items {
			if it.Kind == items.ItemToolResult {
				it.ToolResult.Content.Parts[0].Data[0] = 0 // a provider scribbling on its copy
			}
		}
		return faketest.TextResponse("done"), nil
	})
	res, err := mustRunner(t, WithProvider(contentProvider{fake, true})).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	src[1] = 0 // the tool scribbling on its source after returning
	for _, it := range res.History() {
		if it.Kind == items.ItemToolResult && string(it.ToolResult.Content.Parts[0].Data) != string(shotBytes) {
			t.Errorf("history bytes changed: %v", it.ToolResult.Content.Parts[0].Data)
		}
	}
}

func TestToolResultItemShape(t *testing.T) {
	good := items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c", Output: "x", Content: &items.UserContent{Parts: []items.ContentPart{items.ImageURL("https://example.com/a.png")}}}}
	if err := validateItem(good); err != nil {
		t.Errorf("valid item: %v", err)
	}
	bad := map[string]*items.FunctionResult{
		"error with content": {CallID: "c", IsError: true, Content: good.ToolResult.Content},
		"empty content":      {CallID: "c", Content: &items.UserContent{}},
		"invalid part":       {CallID: "c", Content: &items.UserContent{Parts: []items.ContentPart{{Kind: items.ContentImage}}}},
	}
	for name, r := range bad {
		if err := validateItem(items.Item{Kind: items.ItemToolResult, ToolResult: r}); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

func TestToolContentSurvivesRunStateRoundTrip(t *testing.T) {
	rec := &recorder{}
	shot := shotTool(t, rec, "shot", okShot)
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(shot, risky))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "shot", `{}`))},
		faketest.Response{Response: callsResp(fc("c2", "risky", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	r := mustRunner(t, WithProvider(contentProvider{fake, true}))
	ie := pausedRun(t, r, ag)
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	var loaded RunState
	if err := loaded.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	if err := loaded.Approve("c2"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, &loaded)
	if err != nil {
		t.Fatal(err)
	}
	var found bool
	for _, it := range res.History() {
		if it.Kind == items.ItemToolResult && it.ToolResult.Content != nil && string(it.ToolResult.Content.Parts[0].Data) == string(shotBytes) {
			found = true
		}
	}
	if !found {
		t.Error("the content did not survive the state round trip")
	}

	// A document with an invalid part fails to load.
	var doc map[string]any
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	for _, it := range doc["items"].([]any) {
		if tr, ok := it.(map[string]any)["tool_result"].(map[string]any); ok {
			tr["content"] = []any{map[string]any{"kind": "image"}}
		}
	}
	bad, _ := json.Marshal(doc)
	var rs RunState
	if err := rs.UnmarshalJSON(bad); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("load err = %v", err)
	}
}
