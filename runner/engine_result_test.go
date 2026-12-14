package runner

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// Tests of the result construction contract:
// the Runner builds every result through agentimpl.NewResult, which copies the
// completed history, and gives it a decoded value nothing else holds.

// TestAgentToolRetainedResult checks that a nested result an output
// extractor keeps stays complete and unchanged after the calling execution
// goes on and the Run ends.
func TestAgentToolRetainedResult(t *testing.T) {
	inner := mustAgent(t, "inner", agent.WithModel("m"))
	var kept *agent.Result
	var snapshot []items.Item
	at := mustAgentTool(t, inner, agent.WithAgentToolOutputExtractor(func(_ context.Context, in agent.AgentToolOutputInput) (string, error) {
		kept, snapshot = in.Result, in.Result.History()
		return "extracted", nil
	}))
	outer := mustAgent(t, "outer", agent.WithModel("m"), agent.WithAgentTools(at))
	fake := faketest.New(
		calls(call("c1", "inner", `{"input":"task"}`)),
		text("nested answer"),
		calls(call("c2", "inner", `{"input":"again"}`)),
		text("second nested"),
		text("done"),
	)
	res, err := runWith(t, fake, outer, "go")
	if err != nil || res.FinalOutput != "done" {
		t.Fatalf("run: %v %v", res, err)
	}
	if kept == nil || kept == res {
		t.Fatal("extractor kept no separate nested result")
	}
	// The second nested execution and the outer turns changed nothing the
	// last kept result holds.
	if kept.FinalOutput != "second nested" || kept.LastAgent != inner || kept.FinalOutputValue != "second nested" {
		t.Fatalf("kept result: %q %v %v", kept.FinalOutput, kept.LastAgent, kept.FinalOutputValue)
	}
	if got := kept.History(); !reflect.DeepEqual(got, snapshot) || kinds(got) != "u:again a:second nested" {
		t.Fatalf("kept history = %s, want %s", kinds(got), kinds(snapshot))
	}
	if kinds(res.NewItems()) != "c:c1 r:c1 c:c2 r:c2 a:done" {
		t.Fatalf("outer items = %s", kinds(res.NewItems()))
	}
}

// TestSessionCommitErrorResult checks that a failed commit carries the
// completed result, whose history is independent of the error's items.
func TestSessionCommitErrorResult(t *testing.T) {
	s := newHookSession()
	if _, err := s.Memory.Append(context.Background(), 0, []items.Item{userItem("before"), assistantItem("old")}); err != nil {
		t.Fatal(err)
	}
	s.appendErr = errors.New("disk full")
	r := mustRunner(t, WithProvider(faketest.New(text("answer"))))
	res, err := r.Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.Message{Text: "hi", Parts: []items.ContentPart{items.ImageData("image/png", []byte{1, 2, 3})}}, WithSession(s))
	var ce *SessionCommitError
	if res != nil || !errors.As(err, &ce) || ce.Result == nil {
		t.Fatalf("%v %v", res, err)
	}
	if v, err := agent.FinalOutputAs[string](ce.Result); err != nil || v != "answer" || ce.Result.LastAgent == nil {
		t.Fatalf("result value = %q %v", v, err)
	}
	if kinds(ce.Result.History()) != "u:before a:old u:hi a:answer" || kinds(ce.Result.NewItems()) != "a:answer" {
		t.Fatalf("history = %s, new = %s", kinds(ce.Result.History()), kinds(ce.Result.NewItems()))
	}
	ce.Items[0].Content.Parts[0].Data[0] = 9
	ce.Items[0].Text = "changed"
	if h := ce.Result.History(); h[2].Content.Parts[0].Data[0] != 1 || h[2].Text != "hi" {
		t.Fatal("the error's items share memory with the result's history")
	}
}

// forecastOut is a structured answer with nested mutable values.
type forecastOut struct {
	Days  []string          `json:"days"`
	Temps map[string]int    `json:"temps"`
	Where *forecastLocation `json:"where"`
}

type forecastLocation struct {
	City  string   `json:"city"`
	Notes []string `json:"notes"`
}

const forecastAnswer = `{"days":["mon","tue"],"temps":{"mon":3},"where":{"city":"Oslo","notes":["windy"]}}`

func spoilForecast(f *forecastOut) {
	f.Days[0] = "SPOILED"
	f.Days = append(f.Days, "extra")
	f.Temps["mon"] = -100
	f.Temps["new"] = 1
	f.Where.City = "SPOILED"
	f.Where.Notes[0] = "SPOILED"
}

func pristineForecast(f *forecastOut) bool {
	return reflect.DeepEqual(f, &forecastOut{
		Days:  []string{"mon", "tue"},
		Temps: map[string]int{"mon": 3},
		Where: &forecastLocation{City: "Oslo", Notes: []string{"windy"}},
	})
}

// TestStructuredOutputOwnedByResult checks that the result's decoded value
// shares no maps, slices, or pointers with the values output guardrails and
// Agent end hooks received, before or after the Run ends (5.2).
func TestStructuredOutputOwnedByResult(t *testing.T) {
	ot, err := output.TypeOf[*forecastOut](json.RawMessage(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	var kept []*forecastOut
	keep := func(f *forecastOut) {
		spoilForecast(f)
		kept = append(kept, f)
	}
	g := func(name string) *guardrail.Output {
		return outputGuard(t, name, func(_ context.Context, in guardrail.OutputData[*forecastOut]) (guardrail.Result, error) {
			if !pristineForecast(in.Output) {
				t.Errorf("guardrail %s saw a value an earlier callback changed", name)
			}
			keep(in.Output)
			return guardrail.Result{}, nil
		})
	}
	end := hooks.Hooks{OnAgentEnd: func(_ context.Context, info hooks.AgentEndInfo) error {
		f := info.Value.(*forecastOut)
		if !pristineForecast(f) {
			t.Error("Agent end hook saw a value an earlier callback changed")
		}
		keep(f)
		return nil
	}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithOutputType(ot), agent.WithOutputGuardrails(g("agent")), agent.WithHooks(end))
	r := mustRunner(t, WithProvider(faketest.New(text(forecastAnswer))),
		WithRunOutputGuardrails(g("run")), WithRunHooks(end))
	res, err := r.Run(context.Background(), a, items.UserMessage("weather?"))
	if err != nil {
		t.Fatal(err)
	}
	if len(kept) != 4 {
		t.Fatalf("%d callbacks ran, want 4", len(kept))
	}
	v, err := agent.FinalOutputAs[*forecastOut](res)
	if err != nil || !pristineForecast(v) {
		t.Fatalf("result value = %+v %v", v, err)
	}
	// Changes after the Run, through any callback's value, do not reach it.
	for _, f := range kept {
		f.Where.Notes = append(f.Where.Notes, "late")
		f.Temps["late"] = 1
	}
	if !pristineForecast(v) {
		t.Fatal("a callback's value shares memory with the result's")
	}
	// Changing the result's value does not change its text or history.
	spoilForecast(v)
	if res.FinalOutput != forecastAnswer || res.FinalItem.Text != forecastAnswer || res.History()[1].Text != forecastAnswer {
		t.Fatal("the decoded value shares memory with the final text")
	}
}

type contentProviderFake struct{ *faketest.Provider }

func (contentProviderFake) SupportsToolResultContent() bool { return true }

// spoil overwrites every byte and item reachable from list.
func spoil(list []items.Item) {
	for i := range list {
		it := &list[i]
		it.Text, it.ID = "SPOILED", "SPOILED"
		if it.Content != nil {
			for j := range it.Content.Parts {
				spoilBytes(it.Content.Parts[j].Data)
			}
		}
		if it.ToolCall != nil {
			spoilBytes(it.ToolCall.Arguments)
			it.ToolCall.Name = "SPOILED"
		}
		if it.ToolResult != nil {
			it.ToolResult.Output = "SPOILED"
			if it.ToolResult.Content != nil {
				for j := range it.ToolResult.Content.Parts {
					spoilBytes(it.ToolResult.Content.Parts[j].Data)
				}
			}
		}
	}
}

func spoilBytes(b []byte) {
	for i := range b {
		b[i] = 'X'
	}
}

// TestCompletedHistoryOwnedByResult checks that the history the Runner
// transfers to the result without copying is reachable from nothing else:
// the input, the provider's responses, a tool's content, a tool guardrail's
// arguments, hooks, stream events, and the Session's loaded and appended
// items are all changed after the Run, and the result's history is not (5.3).
func TestCompletedHistoryOwnedByResult(t *testing.T) {
	ctx := context.Background()
	sess := &retainingSession{Memory: session.NewMemory()}
	if _, err := sess.Memory.Append(ctx, 0, []items.Item{
		{Kind: items.ItemUser, Content: &items.UserContent{Parts: []items.ContentPart{items.ImageData("image/png", []byte("old"))}}},
		assistantItem("old answer"),
	}); err != nil {
		t.Fatal(err)
	}

	args := json.RawMessage(`{"text":"shoot"}`)
	var responses []model.Response
	turn := 0
	fake := faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		turn++
		resp := faketest.TextResponse("final")
		if turn == 1 {
			resp = faketest.CallsResponse(items.FunctionCall{ID: "c1", Name: "shot", Arguments: args})
		}
		responses = append(responses, resp)
		return resp, nil
	})
	image := []byte("png-bytes")
	var guardArgs []json.RawMessage
	shot, err := tool.FunctionOf("shot", "Takes a screenshot.", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct {
			Text string `json:"text"`
		}) (tool.Content, error) {
			return tool.Content{Text: "taken", Parts: []items.ContentPart{items.ImageData("image/png", image)}}, nil
		},
		tool.WithInputGuardrails(mustToolInputGuard(t, func(in tool.InputGuardrailInput) { guardArgs = append(guardArgs, in.Arguments) })))
	if err != nil {
		t.Fatal(err)
	}
	var requests [][]items.Item
	var llmResponses []model.Response
	h := hooks.Hooks{
		OnLLMStart: func(_ context.Context, in hooks.LLMStartInfo) error {
			requests = append(requests, in.Request.Items)
			return nil
		},
		OnLLMEnd: func(_ context.Context, in hooks.LLMEndInfo) error {
			llmResponses = append(llmResponses, in.Response)
			return nil
		},
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(shot), agent.WithHooks(h))
	r := mustRunner(t, WithProvider(contentProviderFake{fake}))
	parts := []items.ContentPart{items.ImageData("image/png", []byte("input"))}
	stream, err := r.RunStreamed(ctx, a, items.Message{Text: "hi", Parts: parts}, WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	var streamed []items.Item
	for ev := range stream.Events() {
		if ie, ok := ev.(ItemEvent); ok {
			streamed = append(streamed, ie.Item)
		}
	}
	res, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	snapshot := res.History()
	if kinds(snapshot) != "u: a:old answer u:hi c:c1 r:c1 a:final" {
		t.Fatalf("history = %s", kinds(snapshot))
	}

	spoilBytes(args)
	spoilBytes(image)
	spoilBytes(parts[0].Data)
	for _, a := range guardArgs {
		spoilBytes(a)
	}
	for _, resp := range append(responses, llmResponses...) {
		for _, o := range resp.Output {
			if o.ToolCall != nil {
				spoilBytes(o.ToolCall.Arguments)
			}
		}
	}
	for _, list := range append(append(requests, sess.loaded...), sess.appended...) {
		spoil(list)
	}
	spoil(streamed)
	spoil(res.NewItems())

	if got := res.History(); !reflect.DeepEqual(got, snapshot) {
		t.Fatalf("the result's history changed:\n%s\nwant\n%s", kinds(got), kinds(snapshot))
	}
}

func mustToolInputGuard(t *testing.T, seen func(tool.InputGuardrailInput)) *tool.InputGuardrail {
	g, err := tool.NewInputGuardrail("keep", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		seen(in)
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return g
}
