package runner

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
)

// cite returns a URL citation of text[start:end] with raw provider data.
func cite(start, end int) items.Annotation {
	return items.Annotation{Kind: items.AnnotationURLCitation, Start: start, End: end, URL: "https://go.dev", Title: "Go",
		Provider: "test", Data: []byte(`{"type":"url_citation","n":1}`)}
}

// annotated returns a text output carrying annotations.
func annotated(id, text string, as ...items.Annotation) model.Output {
	out := faketest.TextOutput(id, text)
	out.Annotations = as
	return out
}

// --- 1.1 value ---

// --- 2.1 model boundary ---

func TestAnnotatedAnswerIsAccepted(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(resp(faketest.ResponseOf(annotated("m_1", "Go (go.dev)", cite(3, 11), cite(0, 2)))))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	want := items.Item{Kind: items.ItemAssistant, ID: "m_1", Text: "Go (go.dev)", Annotations: []items.Annotation{cite(3, 11), cite(0, 2)}}
	if res.FinalOutput != "Go (go.dev)" || res.FinalItem == nil || !faketest.SameItem(*res.FinalItem, want) {
		t.Fatalf("result = %+v, final item = %+v", res, res.FinalItem)
	}
	if got := res.FinalItem.Text[res.FinalItem.Annotations[0].Start:res.FinalItem.Annotations[0].End]; got != "(go.dev)" {
		t.Fatalf("span selects %q", got)
	}
}

func TestPlainAnswerHasNoAnnotations(t *testing.T) {
	fake := faketest.New(resp(faketest.ResponseOf(annotated("m_1", "plain"))))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "A", agent.WithModel("m")), items.UserMessage("hi"))
	if err != nil || res.FinalItem == nil || res.FinalItem.Annotations != nil || res.FinalItem.Text != "plain" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
}

func TestInvalidAnnotationsRejectResponse(t *testing.T) {
	c := call("c1", "get_weather", `{"city":"Oslo"}`)
	withAnn := func(o model.Output) model.Output { o.Annotations = []items.Annotation{cite(0, 0)}; return o }
	cases := map[string]model.Response{
		"span beyond text":     faketest.ResponseOf(annotated("", "0123456789", cite(0, 12))),
		"span inside a rune":   faketest.ResponseOf(annotated("", "é", cite(1, 2))),
		"data without owner":   faketest.ResponseOf(annotated("", "abc", items.Annotation{Kind: "k", Data: []byte(`{}`)})),
		"empty kind":           faketest.ResponseOf(annotated("", "abc", items.Annotation{End: 1})),
		"on a refusal":         faketest.ResponseOf(withAnn(faketest.RefusalOutput("", "no"))),
		"on a function call":   faketest.ResponseOf(withAnn(model.Output{Kind: model.OutputFunctionCall, ToolCall: &c})),
		"on reasoning":         faketest.ResponseOf(withAnn(faketest.ReasoningOutput("r")), faketest.TextOutput("", "x")),
		"on a provider item":   faketest.ResponseOf(withAnn(faketest.ProviderOutput("p", "search_call", `{}`)), faketest.TextOutput("", "x")),
		"invalid next to call": faketest.ResponseOf(annotated("", "note", cite(0, 9)), model.Output{Kind: model.OutputFunctionCall, ToolCall: &c}),
	}
	for name, response := range cases {
		calls := 0
		a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(weatherTool(t, &calls)))
		fake := faketest.New(resp(response))
		r := mustRunner(t, WithProvider(fake))
		state := r.newRootState(a, "hi")
		_, err := r.runLoop(context.Background(), state, r.runSingleTurn, r.runTools)
		if !errors.Is(err, model.ErrInvalidResponse) {
			t.Errorf("%s: err = %v", name, err)
			continue
		}
		if kinds(state.items) != "u:hi" || calls != 0 {
			t.Errorf("%s: history = %s, tool calls = %d", name, kinds(state.items), calls)
		}
		if strings.Contains(err.Error(), "go.dev") || strings.Contains(err.Error(), "0123456789") {
			t.Errorf("%s: error quotes content: %v", name, err)
		}
	}
}

// --- 2.2 history, requests, hooks ---

func TestAnnotationsFollowTheItem(t *testing.T) {
	calls := 0
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(weatherTool(t, &calls)))
	c := call("c1", "get_weather", `{"city":"Oslo"}`)
	first := faketest.ResponseOf(annotated("m_1", "Checking (go.dev)", cite(9, 17)), model.Output{Kind: model.OutputFunctionCall, ToolCall: &c})
	var hookSaw []items.Annotation
	n := -1
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		n++
		switch n {
		case 0:
			return first, nil
		case 1:
			// A provider that mutates what it received must not reach history.
			req.Items[1].Annotations[0].Data[2] = 'X'
			req.Items[1].Annotations[0].URL = "changed"
			return faketest.CallsResponse(call("c2", "get_weather", `{"city":"Rome"}`)), nil
		}
		return faketest.TextResponse("done"), nil
	})
	hooks := hooks.Hooks{OnLLMEnd: func(_ context.Context, info hooks.LLMEndInfo) error {
		if as := info.Response.Output[0].Annotations; len(as) > 0 && hookSaw == nil {
			hookSaw = items.CloneAnnotations(as)
			as[0].Data[2] = 'Y'
			as[0].Kind = "changed"
		}
		return nil
	}}
	res, err := mustRunner(t, WithProvider(fake), WithRunHooks(hooks)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil || res.FinalOutput != "done" || calls != 2 {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, calls)
	}
	if !reflect.DeepEqual(hookSaw, []items.Annotation{cite(9, 17)}) {
		t.Fatalf("hook saw %+v", hookSaw)
	}
	reqs := fake.Requests()
	for i := 1; i <= 2; i++ {
		it := reqs[i].Items[1]
		if !faketest.SameItem(it, items.Item{Kind: items.ItemAssistant, ID: "m_1", Text: "Checking (go.dev)", Annotations: []items.Annotation{cite(9, 17)}}) {
			t.Fatalf("request %d item = %+v", i, it)
		}
	}
	if res.FinalItem.Annotations != nil {
		t.Fatalf("final item took another item's annotations: %+v", res.FinalItem)
	}
}

// --- 2.3 sessions ---

func TestAnnotationsRoundTripThroughSession(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	fake := faketest.New(resp(faketest.ResponseOf(annotated("m_1", "Go (go.dev)", cite(3, 11)))), text("again"))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	res, err := runSession(t, r, s, a, "hi")
	if err != nil {
		t.Fatal(err)
	}
	// Changing the result must not reach what the Session stored.
	res.FinalItem.Annotations[0].Data[2] = 'X'
	res.FinalItem.Annotations[0].URL = "changed"
	if _, err := runSession(t, r, s, a, "more"); err != nil {
		t.Fatal(err)
	}
	want := items.Item{Kind: items.ItemAssistant, ID: "m_1", Text: "Go (go.dev)", Annotations: []items.Annotation{cite(3, 11)}}
	if got := fake.Requests()[1].Items[1]; !faketest.SameItem(got, want) {
		t.Fatalf("second Run replayed %+v", got)
	}
	if got := loadAll(t, s).Items[1]; !faketest.SameItem(got, want) {
		t.Fatalf("session holds %+v", got)
	}
}

// editingSession changes the stored history on Load.
type editingSession struct {
	*session.Memory
	edit func([]items.Item) []items.Item
}

func (e editingSession) Load(ctx context.Context) (session.History, error) {
	h, err := e.Memory.Load(ctx)
	h.Items = e.edit(h.Items)
	return h, err
}

func TestLoadedAnnotationsAreChecked(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	seed := func(t *testing.T) *session.Memory {
		t.Helper()
		s := session.NewMemory()
		fake := faketest.New(resp(faketest.ResponseOf(annotated("m_1", "Go (go.dev)", cite(3, 11)))))
		if _, err := runSession(t, mustRunner(t, WithProvider(fake)), s, a, "hi"); err != nil {
			t.Fatal(err)
		}
		return s
	}
	invalid := map[string]func([]items.Item) []items.Item{
		"text was shortened": func(list []items.Item) []items.Item { list[1].Text = "Go"; return list },
		"annotations on a user item": func(list []items.Item) []items.Item {
			list[0].Annotations = []items.Annotation{cite(0, 1)}
			return list
		},
	}
	for name, edit := range invalid {
		fake := faketest.New(text("x"))
		_, err := runSession(t, mustRunner(t, WithProvider(fake)), editingSession{seed(t), edit}, a, "more")
		if !errors.Is(err, session.ErrInvalidHistory) || fake.Calls() != 0 {
			t.Errorf("%s: err = %v, calls = %d", name, err, fake.Calls())
		}
	}

	// A Session that drops annotations still hands back valid items.
	drop := func(items []items.Item) []items.Item { items[1].Annotations = nil; return items }
	fake := faketest.New(text("x"))
	if _, err := runSession(t, mustRunner(t, WithProvider(fake)), editingSession{seed(t), drop}, a, "more"); err != nil {
		t.Fatal(err)
	}
	if got := fake.Requests()[0].Items[1]; !faketest.SameItem(got, items.Item{Kind: items.ItemAssistant, ID: "m_1", Text: "Go (go.dev)"}) {
		t.Fatalf("replayed %+v", got)
	}
}

// --- 3.1 run result ---

func TestFinalItemAfterHandoff(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("b"))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithHandoffs(agent.HandoffTo(b)))
	note := annotated("m_a", "Over to B", cite(0, 4))
	hc := hcall("h1", "transfer_to_b")
	fake := faketest.New(
		resp(faketest.ResponseOf(note, model.Output{Kind: model.OutputFunctionCall, ToolCall: &hc})),
		resp(faketest.ResponseOf(annotated("m_b", "B says (go.dev)", cite(7, 15)))),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	want := items.Item{Kind: items.ItemAssistant, ID: "m_b", Text: "B says (go.dev)", Annotations: []items.Annotation{cite(7, 15)}}
	if res.LastAgent != b || !faketest.SameItem(*res.FinalItem, want) {
		t.Fatalf("final item = %+v", res.FinalItem)
	}
}

func TestStructuredOutputKeepsAnnotations(t *testing.T) {
	ot, err := output.TypeOf[map[string]any]([]byte(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithOutputType(ot))
	fake := faketest.New(resp(faketest.ResponseOf(annotated("m_1", `{"v":"é"}`, cite(0, 10)))))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	v, err := agent.FinalOutputAs[map[string]any](res)
	if err != nil || v["v"] != "é" {
		t.Fatalf("value = %v, err = %v", v, err)
	}
	if !reflect.DeepEqual(res.FinalItem.Annotations, []items.Annotation{cite(0, 10)}) || res.FinalItem.Text != res.FinalOutput {
		t.Fatalf("final item = %+v", res.FinalItem)
	}
}

// --- 3.2 streaming and AgentTools ---

func TestStreamedAnswerCarriesAnnotations(t *testing.T) {
	a := mustAgent(t, "A", agent.WithModel("m"))
	f := faketest.NewStreaming(faketest.Stream{
		Deltas:   []model.StreamEvent{{Kind: model.StreamTextDelta, Delta: "Go (go.dev)"}},
		Response: faketest.ResponseOf(annotated("m_1", "Go (go.dev)", cite(3, 11))),
	})
	s := mustStream(t, mustRunner(t, WithProvider(f)), a, "hi")
	var list []items.Item
	for ev := range s.Events() {
		if ie, ok := ev.(ItemEvent); ok {
			list = append(list, ie.Item)
			// A consumer changing its copy must not reach the result.
			if len(ie.Item.Annotations) > 0 {
				ie.Item.Annotations[0].Data[2] = 'X'
			}
		}
	}
	res, err := s.Result()
	if err != nil {
		t.Fatal(err)
	}
	want := items.Item{Kind: items.ItemAssistant, ID: "m_1", Text: "Go (go.dev)", Annotations: []items.Annotation{cite(3, 11)}}
	if len(list) != 1 || list[0].Annotations[0].URL != "https://go.dev" || !faketest.SameItem(*res.FinalItem, want) {
		t.Fatalf("events = %+v, final item = %+v", list, res.FinalItem)
	}
}

func TestAgentToolResultHasNoAnnotations(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("1", "c", "task")), text("done")},
		"c": {resp(faketest.ResponseOf(annotated("m_c", "child (go.dev)", cite(6, 14))))},
	})
	res, err := runWith(t, fake, parent, "hi")
	if err != nil || res.FinalOutput != "done" || res.FinalItem.Annotations != nil {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	for _, it := range requestsFor(fake, "p")[1].Items {
		if len(it.Annotations) > 0 {
			t.Fatalf("parent history carries annotations: %+v", it)
		}
		if it.Kind == items.ItemToolResult && !strings.Contains(it.ToolResult.Output, "child (go.dev)") {
			t.Fatalf("tool result = %q", it.ToolResult.Output)
		}
	}
}
