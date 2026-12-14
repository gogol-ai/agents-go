package runner

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// imageItem is a user item carrying one inline image.
func imageItem(text string, data []byte) items.Item {
	return items.Item{Kind: items.ItemUser, Text: text, Content: &items.UserContent{Parts: []items.ContentPart{items.ImageData("image/png", data)}}}
}

// constTool returns a function tool that always answers out.
func constTool(t *testing.T, name, out string) *tool.Function {
	t.Helper()
	return concTool(t, name, func(context.Context) (string, error) { return out, nil })
}

// --- 1.1 result items ---

func TestRunResultIsNotComparable(t *testing.T) {
	if reflect.TypeFor[agent.Result]().Comparable() {
		t.Fatal("agent.Result must not be comparable")
	}
}

// requireTextResult checks every field of a result that ended with a plain
// text answer: the given output, Agent and turn count, and the zero value in
// all other fields.
func requireTextResult(t *testing.T, res *agent.Result, output string, a *agent.Agent, turns int) {
	t.Helper()
	if res.FinalOutput != output || res.FinalOutputValue != any(output) {
		t.Errorf("final output = %q, value = %v, want %q", res.FinalOutput, res.FinalOutputValue, output)
	}
	if res.FinalItem == nil || res.FinalItem.Text != output {
		t.Errorf("final item = %+v", res.FinalItem)
	}
	if res.AgentID != a.ID() || res.LastAgent != a {
		t.Errorf("agent = %v / %p, want %v / %p", res.AgentID, res.LastAgent, a.ID(), a)
	}
	if res.Turns != turns || res.RootTurns != turns {
		t.Errorf("turns = %d, root turns = %d, want %d", res.Turns, res.RootTurns, turns)
	}
	if res.History() == nil {
		t.Error("history is nil")
	}
	if res.Usage != (model.Usage{}) || res.Guardrails != nil || res.LastResponseID != "" ||
		res.Recovered != nil {
		t.Errorf("unexpected non-zero fields: %+v", res)
	}
}

func TestRunResultItemsZero(t *testing.T) {
	var a agent.Result
	if a.NewItems() != nil || a.History() != nil {
		t.Fatal("zero result reports items")
	}
	var nilRes *agent.Result
	if nilRes.NewItems() != nil || nilRes.History() != nil {
		t.Fatal("nil result reports items")
	}
}

// --- 1.2 contents of NewItems ---

func TestNewItemsToolTurn(t *testing.T) {
	fake := faketest.New(
		resp(faketest.ResponseOf(faketest.TextOutput("t1", "let me check"), faketest.ReasoningOutput("rs1", "thinking"), faketest.ProviderOutput("p1", "web_search_call", `{}`),
			faketest.CallOutput("o1", call("1", "x", `{}`)))),
		text("done"),
	)
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.NewItems()); got != "a:let me check rs:rs1 p:web_search_call c:1 r:1 a:done" {
		t.Fatalf("new items = %s", got)
	}
}

func TestNewItemsHandoff(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("m"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(b)))
	fake := faketest.New(calls(call("h", "transfer_to_b", `{}`)), text("from B"))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.NewItems()); got != "c:h r:h a:from B" {
		t.Fatalf("new items = %s", got)
	}
}

func TestNewItemsNestedExecution(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(constTool(t, "n", "N")))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))
	fake := faketest.New(
		calls(call("1", "ask_c", `{"input":"q"}`)),
		calls(call("2", "n", `{}`)),
		text("child done"),
		text("parent done"),
	)
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), parent, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.NewItems()); got != "c:1 r:1 a:parent done" {
		t.Fatalf("new items = %s", got)
	}
}

// --- 1.3 History ---

func TestHistoryPlainRun(t *testing.T) {
	fake := faketest.New(calls(call("1", "x", `{}`)), text("done"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.History()); got != "u:hi c:1 r:1 a:done" {
		t.Fatalf("history = %s", got)
	}
}

func TestHistorySessionBackedRun(t *testing.T) {
	fake := faketest.New(text("hello"), calls(call("1", "x", `{}`)), text("again"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	if _, err := runSession(t, r, s, a, "hi"); err != nil {
		t.Fatal(err)
	}
	res, err := runSession(t, r, s, a, "more")
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.History()); got != "u:hi a:hello u:more c:1 r:1 a:again" {
		t.Fatalf("history = %s", got)
	}
	if got := kinds(res.NewItems()); got != "c:1 r:1 a:again" {
		t.Fatalf("new items = %s", got)
	}
	committed := loadAll(t, s).Items[2:]
	want := append([]items.Item{{Kind: items.ItemUser, Text: "more"}}, res.NewItems()...)
	if len(committed) != len(want) {
		t.Fatalf("committed %s, want %s", kinds(committed), kinds(want))
	}
	for i := range want {
		if !faketest.SameItem(committed[i], want[i]) {
			t.Fatalf("committed item %d = %+v, want %+v", i, committed[i], want[i])
		}
	}
}

func TestHistoryChainedRun(t *testing.T) {
	fake := faketest.NewChaining(resp(faketest.WithID("resp_2", faketest.TextResponse("done"))))
	a := mustAgent(t, "A", agent.WithModel("m"))
	msg := items.UserMessage("next")
	msg.PreviousResponseID = "resp_1"
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, msg)
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.History()); got != "u:next a:done" {
		t.Fatalf("history = %s", got)
	}
}

// --- 1.4 isolation ---

func TestResultItemsAreCopies(t *testing.T) {
	fake := faketest.New(calls(call("1", "x", `{"k":1}`)), text("done"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(concTool(t, "x", func(context.Context) (string, error) { return "X", nil })))
	r := mustRunner(t, WithProvider(fake))
	s := session.NewMemory()
	res, err := r.Run(context.Background(), a, items.UserMessage("hi", items.ImageData("image/png", []byte{1, 2})), WithSession(s))
	if err != nil {
		t.Fatal(err)
	}
	first := res.History()
	before := res.History()
	first[0].Text = "changed"
	first[0].Content.Parts[0].Data[0] = 9
	first[1].ToolCall.Arguments[0] = 'X'
	n := res.NewItems()
	n[len(n)-1].Text = "changed"
	again := res.History()
	stored := loadAll(t, s).Items
	for i := range before {
		if !faketest.SameItem(again[i], before[i]) || !faketest.SameItem(stored[i], before[i]) {
			t.Fatalf("item %d changed: result %+v, session %+v, want %+v", i, again[i], stored[i], before[i])
		}
	}
}

// --- 2.1 validator sentinel ---

func TestMessageHistoryValidatorSentinel(t *testing.T) {
	bad := []items.Item{{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "1", Name: "x", Arguments: []byte(`{}`)}}}
	_, err := validateHistory(bad, ErrInvalidInput, "message history ")
	if !errors.Is(err, ErrInvalidInput) || errors.Is(err, session.ErrInvalidHistory) || !strings.Contains(err.Error(), "message history") {
		t.Fatalf("err = %v", err)
	}
	if _, err := validateSessionHistory(bad); !errors.Is(err, session.ErrInvalidHistory) || errors.Is(err, ErrInvalidInput) {
		t.Fatalf("session err = %v", err)
	}
}

// --- 2.2 message history validation ---

func TestMessageHistoryRejected(t *testing.T) {
	callItem := func(id string) items.Item {
		return items.Item{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: id, Name: "x", Arguments: []byte(`{}`)}}
	}
	resultItem := func(id string) items.Item {
		return items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: id, Output: `"SECRET"`}}
	}
	user := items.Item{Kind: items.ItemUser, Text: "SECRET"}
	cases := map[string]struct {
		history  []items.Item
		prev     string
		session  bool
		chaining bool
	}{
		"session":           {history: []items.Item{user}, session: true},
		"previous response": {history: []items.Item{user}, prev: "resp_1", chaining: true},
		"unanswered call":   {history: []items.Item{user, callItem("1")}},
		"result no call":    {history: []items.Item{user, resultItem("1")}},
		"repeated call id":  {history: []items.Item{callItem("1"), resultItem("1"), callItem("1"), resultItem("1")}},
		"invalid part":      {history: []items.Item{{Kind: items.ItemUser, Text: "SECRET", Content: &items.UserContent{Parts: []items.ContentPart{{Kind: items.ContentImage}}}}}},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			fake := faketest.New(text("done"))
			var p model.Provider = fake
			if c.chaining {
				p = faketest.Chaining{Provider: fake, Supports: true}
			}
			r := mustRunner(t, WithProvider(p))
			a := mustAgent(t, "A", agent.WithModel("m"))
			msg := items.UserMessage("hi")
			msg.History, msg.PreviousResponseID = c.history, c.prev
			var err error
			if c.session {
				s := newHookSession()
				_, err = r.Run(context.Background(), a, msg, WithSession(s))
				if s.loads.Load() != 0 {
					t.Fatal("session was loaded")
				}
			} else {
				_, err = r.Run(context.Background(), a, msg)
			}
			if !errors.Is(err, ErrInvalidInput) || fake.Calls() != 0 || strings.Contains(err.Error(), "SECRET") {
				t.Fatalf("err = %v, calls = %d", err, fake.Calls())
			}
		})
	}
}

// --- 2.3 running from a history ---

func TestMessageHistoryContinuesConversation(t *testing.T) {
	fake := faketest.New(calls(call("1", "x", `{}`)), text("first"), text("second"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	r := mustRunner(t, WithProvider(fake))
	first, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	msg := items.UserMessage("more")
	msg.History = first.History()
	second, err := r.Run(context.Background(), a, msg)
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(fake.Requests()[2].Items); got != "u:hi c:1 r:1 a:first u:more" {
		t.Fatalf("request = %s", got)
	}
	if got := kinds(second.History()); got != "u:hi c:1 r:1 a:first u:more a:second" {
		t.Fatalf("history = %s", got)
	}
	if got := kinds(second.NewItems()); got != "a:second" {
		t.Fatalf("new items = %s", got)
	}
}

func historyWithCall() []items.Item {
	return []items.Item{
		{Kind: items.ItemUser, Text: "hi"},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "1", Name: "x", Arguments: []byte(`{}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "1", Output: `"X"`}},
		{Kind: items.ItemAssistant, Text: "first"},
	}
}

func TestMessageHistoryReusedCallID(t *testing.T) {
	fake := faketest.New(calls(call("1", "x", `{}`)))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	msg := items.UserMessage("more")
	msg.History = historyWithCall()
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, msg)
	if !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("err = %v", err)
	}
}

func TestMessageHistoryBudgetsAndGuardrails(t *testing.T) {
	var seen []string
	g, err := guardrail.NewInput("g", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		seen = append(seen, in.Input)
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fake := faketest.New(text("done"))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")), agent.WithInputGuardrails(g))
	msg := items.UserMessage("more")
	msg.History = historyWithCall()
	res, err := mustRunner(t, WithProvider(fake), WithMaxTurns(1), WithMaxToolCalls(1)).Run(context.Background(), a, msg)
	if err != nil || res.Turns != 1 || res.RootTurns != 1 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if len(seen) != 1 || seen[0] != "more" {
		t.Fatalf("guardrail inputs = %q", seen)
	}
}

// --- 2.4 isolation, streaming, chaining ---

func TestMessageHistoryIsolationInStream(t *testing.T) {
	fake := faketest.New(text("done"))
	a := mustAgent(t, "A", agent.WithModel("m"))
	history := []items.Item{imageItem("hi", []byte{1, 2}), {Kind: items.ItemAssistant, Text: "first"}}
	msg := items.UserMessage("more")
	msg.History = history
	stream, err := mustRunner(t, WithProvider(fake)).RunStreamed(context.Background(), a, msg)
	if err != nil {
		t.Fatal(err)
	}
	history[0].Content.Parts[0].Data[0] = 9
	history[1].Text = "changed"
	msg.History = append(msg.History[:0], items.Item{Kind: items.ItemUser, Text: "replaced"})
	collect(stream)
	if _, err := stream.Result(); err != nil {
		t.Fatal(err)
	}
	list := fake.Requests()[0].Items
	if got := kinds(list); got != "u:hi a:first u:more" || list[0].Content.Parts[0].Data[0] != 1 {
		t.Fatalf("request = %s %+v", got, list[0])
	}
}

func TestResultItemsSameWhenStreamed(t *testing.T) {
	script := func() *faketest.Provider {
		return faketest.New(calls(call("1", "x", `{}`)), text("done"))
	}
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")))
	plain, err := mustRunner(t, WithProvider(script())).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	stream := mustStream(t, mustRunner(t, WithProvider(script())), a, "hi")
	collect(stream)
	streamed, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	p, s := plain.History(), streamed.History()
	if len(p) != len(s) || kinds(plain.NewItems()) != kinds(streamed.NewItems()) {
		t.Fatalf("plain %s, streamed %s", kinds(p), kinds(s))
	}
	for i := range p {
		if !faketest.SameItem(p[i], s[i]) {
			t.Fatalf("item %d: %+v vs %+v", i, p[i], s[i])
		}
	}
}

func TestMessageHistoryWithChaining(t *testing.T) {
	fake := faketest.NewChaining(resp(faketest.WithID("resp_1", faketest.TextResponse("done"))))
	a := mustAgent(t, "A", agent.WithModel("m"))
	msg := items.UserMessage("more")
	msg.History = historyWithCall()
	if _, err := mustRunner(t, WithProvider(fake), WithResponseChaining()).Run(context.Background(), a, msg); err != nil {
		t.Fatal(err)
	}
	if got := chainReq(fake.Requests()[0]); got != "|u:hi c:1 r:1 a:first u:more" {
		t.Fatalf("request = %s", got)
	}
}

func TestNewItemsToolUseBehaviorFinal(t *testing.T) {
	fake := faketest.New(resp(faketest.ResponseOf(faketest.CallOutput("o1", call("1", "x", `{}`)))))
	a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(constTool(t, "x", "X")), agent.WithToolUseBehavior(agent.StopOnFirstTool()))
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(res.NewItems()); got != "c:1 r:1 a:X" {
		t.Fatalf("new items = %s", got)
	}
	if got := kinds(res.History()); got != "u:hi c:1 r:1 a:X" {
		t.Fatalf("history = %s", got)
	}
}
