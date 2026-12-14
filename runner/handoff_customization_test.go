package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

type escalation struct {
	Reason string `json:"reason"`
}

func reasonCall(id, args string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: "transfer_to_b", Arguments: json.RawMessage(args)}
}

// handPair builds A (model "a", tool "a_tool") handing off to B (model "b")
// with opts on the handoff.
func handPair(t *testing.T, opts ...agent.HandoffOption) (a, b *agent.Agent) {
	t.Helper()
	b = mustAgent(t, "B", agent.WithModel("b"))
	a = mustAgent(t, "A", agent.WithModel("a"), agent.WithTools(constTool(t, "a_tool", "ok")),
		agent.WithHandoffs(agent.HandoffTo(b, opts...)))
	return a, b
}

// keepLast is a filter keeping the last user item and the transfer pair.
func keepLast(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
	var last items.Item
	for _, it := range in.History {
		if it.Kind == items.ItemUser {
			last = it
		}
	}
	n := len(in.History)
	in.History = []items.Item{last, in.History[n-2], in.History[n-1]}
	return in, nil
}

// --- 1.1 configuration ---

func TestHandoffCustomizationConfiguration(t *testing.T) {
	cb := func(context.Context, agent.HandoffCallbackInput) error { return nil }
	typed := func(context.Context, agent.HandoffCallbackInput, escalation) error { return nil }
	target := mustAgent(t, "T", agent.WithModel("m"))
	cases := map[string]struct {
		opts []agent.HandoffOption
		ok   bool
		also error
	}{
		"none":              {nil, true, nil},
		"callback":          {[]agent.HandoffOption{agent.WithHandoffCallback(cb)}, true, nil},
		"typed for":         {[]agent.HandoffOption{agent.WithHandoffInputFor(typed)}, true, nil},
		"typed of":          {[]agent.HandoffOption{agent.WithHandoffInputOf(json.RawMessage(`{"type":"object"}`), typed)}, true, nil},
		"filter":            {[]agent.HandoffOption{agent.WithHandoffInputFilter(agent.RemoveAllTools)}, true, nil},
		"callback + filter": {[]agent.HandoffOption{agent.WithHandoffCallback(cb), agent.WithHandoffInputFilter(agent.RemoveAllTools)}, true, nil},
		"nil callback":      {[]agent.HandoffOption{agent.WithHandoffCallback(nil)}, false, nil},
		"nil typed":         {[]agent.HandoffOption{agent.WithHandoffInputFor[escalation](nil)}, false, nil},
		"nil filter":        {[]agent.HandoffOption{agent.WithHandoffInputFilter(nil)}, false, nil},
		"callback twice":    {[]agent.HandoffOption{agent.WithHandoffCallback(cb), agent.WithHandoffCallback(cb)}, false, nil},
		"two kinds":         {[]agent.HandoffOption{agent.WithHandoffCallback(cb), agent.WithHandoffInputFor(typed)}, false, nil},
		"filter twice":      {[]agent.HandoffOption{agent.WithHandoffInputFilter(agent.RemoveAllTools), agent.WithHandoffInputFilter(agent.RemoveAllTools)}, false, nil},
		"bad schema":        {[]agent.HandoffOption{agent.WithHandoffInputOf(json.RawMessage(`{"type":"string"}`), typed)}, false, nil},
		"not an object":     {[]agent.HandoffOption{agent.WithHandoffInputOf(json.RawMessage(`{"type":"object"}`), func(context.Context, agent.HandoffCallbackInput, int) error { return nil })}, false, nil},
		"no schema":         {[]agent.HandoffOption{agent.WithHandoffInputFor(func(context.Context, agent.HandoffCallbackInput, map[string]any) error { return nil })}, false, schema.ErrGeneration},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := agent.New("A", agent.WithModel("m"), agent.WithHandoffs(agent.HandoffTo(target, c.opts...)))
			if c.ok != (err == nil) {
				t.Fatalf("err = %v", err)
			}
			if !c.ok && !errors.Is(err, agent.ErrInvalid) {
				t.Fatalf("err = %v, want agent.ErrInvalid", err)
			}
			if c.also != nil && !errors.Is(err, c.also) {
				t.Fatalf("err = %v, want %v", err, c.also)
			}
		})
	}
}

// --- 1.2 errors ---

func TestHandoffError(t *testing.T) {
	cause := errors.New("boom")
	err := error(&agent.HandoffError{AgentID: "id", Handoff: "transfer_to_b", Stage: agent.HandoffStageCallback, Err: cause})
	var he *agent.HandoffError
	if !errors.Is(err, agent.ErrHandoffFailed) || !errors.Is(err, cause) || !errors.As(err, &he) || he.Stage != agent.HandoffStageCallback {
		t.Fatalf("err = %v", err)
	}
	for _, s := range []error{agent.ErrInvalidHandoff, hooks.ErrFailed, tool.ErrExecution, agent.ErrInstructionsFailed, ErrAgentToolFailed} {
		if errors.Is(err, s) {
			t.Fatalf("matches %v", s)
		}
	}
	panicked := &agent.HandoffError{AgentID: "id", Handoff: "h", Stage: agent.HandoffStageInputFilter}
	if msg := panicked.Error(); !strings.Contains(msg, "panicked") || !strings.Contains(msg, "input_filter") {
		t.Fatalf("message = %q", msg)
	}
	if !errors.Is(panicked, agent.ErrHandoffFailed) {
		t.Fatal("panic error does not match the sentinel")
	}
}

// --- 2.1 typed input ---

func TestHandoffTypedInput(t *testing.T) {
	var got []escalation
	a, _ := handPair(t, agent.WithHandoffInputFor(func(_ context.Context, _ agent.HandoffCallbackInput, e escalation) error {
		got = append(got, e)
		return nil
	}))
	fake := faketest.New(calls(reasonCall("h1", `{"reason":"refund over limit"}`)), text("done"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Reason != "refund over limit" {
		t.Fatalf("callback got %+v", got)
	}
	params := fake.Requests()[0].Tools[1].Parameters
	var schema struct {
		Required []string `json:"required"`
	}
	if err := json.Unmarshal(params, &schema); err != nil || !reflect.DeepEqual(schema.Required, []string{"reason"}) {
		t.Fatalf("parameters = %s", params)
	}

	for _, args := range []string{`{}`, `{"reason":"x","extra":"SECRETVAL"}`, `{"reason":5}`, `[]`} {
		got = nil
		fake := faketest.New(calls(reasonCall("h1", args)), text("done"))
		res, err := runWith(t, fake, a, "hi")
		if !errors.Is(err, agent.ErrInvalidHandoff) || res != nil || got != nil || fake.Calls() != 1 {
			t.Fatalf("%s: err = %v, callback %v, calls %d", args, err, got, fake.Calls())
		}
		if strings.Contains(err.Error(), "SECRETVAL") {
			t.Fatalf("argument content leaked: %v", err)
		}
	}
}

func TestPlainHandoffKeepsEmptySchema(t *testing.T) {
	a, _ := handPair(t, agent.WithHandoffCallback(func(context.Context, agent.HandoffCallbackInput) error { return nil }))
	fake := faketest.New(calls(reasonCall("h1", `{"x":1}`)))
	if _, err := runWith(t, fake, a, "hi"); !errors.Is(err, agent.ErrInvalidHandoff) {
		t.Fatalf("err = %v", err)
	}
	if p := string(fake.Requests()[0].Tools[1].Parameters); p != handoffParams {
		t.Fatalf("parameters = %s", p)
	}
}

// --- 2.2 callback ---

func TestHandoffCallbackOrder(t *testing.T) {
	var log []string
	var in agent.HandoffCallbackInput
	cb := agent.WithHandoffCallback(func(_ context.Context, got agent.HandoffCallbackInput) error {
		in = got
		log = append(log, "callback")
		return nil
	})
	a, b := handPair(t, cb)
	hooks := hooks.Hooks{OnHandoff: func(context.Context, hooks.HandoffInfo) error { log = append(log, "hook"); return nil }}
	fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))
	st, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range st.Events() {
		if ie, ok := ev.(ItemEvent); ok && (ie.Name == ItemEventHandoffRequested || ie.Name == ItemEventHandoffOccurred) {
			log = append(log, string(ie.Name))
		}
	}
	if _, err := st.Result(); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(log, " "); got != "callback handoff_requested handoff_occurred hook" {
		t.Fatalf("order = %s", got)
	}
	if in.Agent != a.Info() || in.To != b.Info() || in.Depth != 0 || in.Call.ID != "h1" || in.Call.Name != "transfer_to_b" {
		t.Fatalf("input = %+v", in)
	}
}

func TestHandoffCallbackFailure(t *testing.T) {
	cause := errors.New("no")
	for name, fn := range map[string]agent.HandoffCallback{
		"error": func(context.Context, agent.HandoffCallbackInput) error { return cause },
		"panic": func(context.Context, agent.HandoffCallbackInput) error { panic("secret") },
	} {
		t.Run(name, func(t *testing.T) {
			a, _ := handPair(t, agent.WithHandoffCallback(fn))
			fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
			sess := session.NewMemory()
			r := mustRunner(t, WithProvider(fake))
			_, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
			var he *agent.HandoffError
			if !errors.As(err, &he) || he.Stage != agent.HandoffStageCallback || he.Handoff != "transfer_to_b" || he.AgentID != a.ID() {
				t.Fatalf("err = %v", err)
			}
			if name == "error" && !errors.Is(err, cause) {
				t.Fatalf("cause lost: %v", err)
			}
			if name == "panic" && strings.Contains(err.Error(), "secret") {
				t.Fatalf("panic value leaked: %v", err)
			}
			if fake.Calls() != 1 {
				t.Fatalf("calls = %d", fake.Calls())
			}
			h, _ := sess.Load(context.Background())
			if len(h.Items) != 0 {
				t.Fatalf("session = %s", kinds(h.Items))
			}
		})
	}
}

func TestHandoffCallbackCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	a, _ := handPair(t, agent.WithHandoffCallback(func(context.Context, agent.HandoffCallbackInput) error {
		cancel()
		return errors.New("late")
	}))
	fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
	_, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, agent.ErrHandoffFailed) {
		t.Fatalf("err = %v", err)
	}
}

// --- 3.1 input filter and request view ---

func TestHandoffInputFilterView(t *testing.T) {
	var seen []items.Item
	filter := func(ctx context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
		seen = in.History
		return keepLast(ctx, in)
	}
	b := mustAgent(t, "B", agent.WithModel("b"), agent.WithTools(constTool(t, "b_tool", "ok")))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithTools(constTool(t, "a_tool", "ok")),
		agent.WithHandoffs(agent.HandoffTo(b, agent.WithHandoffInputFilter(filter))))
	fake := faketest.New(
		calls(call("t1", "a_tool", `{}`)),
		calls(hcall("h1", "transfer_to_b")),
		calls(call("t2", "b_tool", `{}`)),
		text("done"),
	)
	sess := session.NewMemory()
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(seen); got != "u:hi c:t1 r:t1 c:h1 r:h1" {
		t.Fatalf("filter input = %s", got)
	}
	reqs := requestsFor(fake, "b")
	if got := kinds(reqs[0].Items); got != "u:hi c:h1 r:h1" {
		t.Fatalf("first destination request = %s", got)
	}
	if got := kinds(reqs[1].Items); got != "u:hi c:h1 r:h1 c:t2 r:t2" {
		t.Fatalf("second destination request = %s", got)
	}
	full := "u:hi c:t1 r:t1 c:h1 r:h1 c:t2 r:t2 a:done"
	if got := kinds(res.History()); got != full {
		t.Fatalf("history = %s", got)
	}
	if got := kinds(res.NewItems()); got != strings.TrimPrefix(full, "u:hi ") {
		t.Fatalf("new items = %s", got)
	}
	h, _ := sess.Load(context.Background())
	if got := kinds(h.Items); got != full {
		t.Fatalf("session = %s", got)
	}
}

func TestHandoffInputFilterStreamEvents(t *testing.T) {
	a, _ := handPair(t, agent.WithHandoffInputFilter(agent.RemoveAllTools))
	script := func() []faketest.Response {
		return []faketest.Response{calls(call("t1", "a_tool", `{}`)), calls(hcall("h1", "transfer_to_b")), text("done")}
	}
	plainFake := faketest.New(script()...)
	if _, err := runWith(t, plainFake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	fake := faketest.New(script()...)
	st := mustStream(t, mustRunner(t, WithProvider(fake)), a, "hi")
	var list []items.Item
	for _, ev := range collect(st) {
		if ie, ok := ev.(ItemEvent); ok {
			list = append(list, ie.Item)
		}
	}
	if got := kinds(list); got != "c:t1 r:t1 c:h1 r:h1 a:done" {
		t.Fatalf("stream items = %s", got)
	}
	if !reflect.DeepEqual(plainFake.Requests(), fake.Requests()) {
		t.Fatal("streaming requests differ from a plain Run")
	}
	if got := kinds(fake.Requests()[2].Items); got != "u:hi" {
		t.Fatalf("destination request = %s", got)
	}
}

func TestHandoffInputFilterFailure(t *testing.T) {
	cause := errors.New("no")
	cases := map[string]agent.HandoffInputFilter{
		"error": func(context.Context, agent.HandoffInputData) (agent.HandoffInputData, error) {
			return agent.HandoffInputData{}, cause
		},
		"panic": func(context.Context, agent.HandoffInputData) (agent.HandoffInputData, error) { panic("secret") },
		"orphan result": func(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
			in.History = in.History[len(in.History)-1:]
			return in, nil
		},
	}
	for name, fn := range cases {
		t.Run(name, func(t *testing.T) {
			a, _ := handPair(t, agent.WithHandoffInputFilter(fn))
			fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
			_, err := runWith(t, fake, a, "hi")
			var he *agent.HandoffError
			if !errors.As(err, &he) || he.Stage != agent.HandoffStageInputFilter || fake.Calls() != 1 {
				t.Fatalf("err = %v, calls = %d", err, fake.Calls())
			}
			if name == "error" && !errors.Is(err, cause) {
				t.Fatalf("cause lost: %v", err)
			}
			if strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), "transfer_to_b\"}") {
				t.Fatalf("content leaked: %v", err)
			}
		})
	}
}

func TestHandoffInputFilterCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	a, _ := handPair(t, agent.WithHandoffInputFilter(func(context.Context, agent.HandoffInputData) (agent.HandoffInputData, error) {
		cancel()
		return agent.HandoffInputData{}, errors.New("late")
	}))
	fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
	if _, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, items.UserMessage("hi")); !errors.Is(err, context.Canceled) || errors.Is(err, agent.ErrHandoffFailed) {
		t.Fatalf("err = %v", err)
	}
}

func TestSecondFilteredHandoffFiltersView(t *testing.T) {
	var second []items.Item
	c := mustAgent(t, "C", agent.WithModel("c"))
	b := mustAgent(t, "B", agent.WithModel("b"), agent.WithHandoffs(agent.HandoffTo(c, agent.WithHandoffInputFilter(
		func(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
			second = in.History
			return in, nil
		}))))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithTools(constTool(t, "a_tool", "ok")),
		agent.WithHandoffs(agent.HandoffTo(b, agent.WithHandoffInputFilter(agent.RemoveAllTools))))
	fake := faketest.New(
		calls(call("t1", "a_tool", `{}`)),
		calls(hcall("h1", "transfer_to_b")),
		calls(hcall("h2", "transfer_to_c")),
		text("done"),
	)
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(second); got != "u:hi c:h2 r:h2" {
		t.Fatalf("second filter input = %s", got)
	}
	if got := kinds(requestsFor(fake, "c")[0].Items); got != "u:hi c:h2 r:h2" {
		t.Fatalf("C request = %s", got)
	}
}

func TestFilteredHandoffWithChaining(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("b"), agent.WithTools(constTool(t, "b_tool", "ok")))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithHandoffs(agent.HandoffTo(b, agent.WithHandoffInputFilter(keepLast))))
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(hcall("h1", "transfer_to_b")))),
		resp(faketest.WithID("resp_2", faketest.CallsResponse(call("t2", "b_tool", `{}`)))),
		resp(faketest.WithID("resp_3", faketest.TextResponse("done"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if got := chainReq(reqs[1]); got != "|u:hi c:h1 r:h1" {
		t.Fatalf("first request after filter = %s", got)
	}
	if got := chainReq(reqs[2]); got != "resp_2|r:t2" {
		t.Fatalf("next request = %s", got)
	}
	if res.LastResponseID != "resp_3" {
		t.Fatalf("last response = %q", res.LastResponseID)
	}
}

// --- 3.2 RemoveAllTools ---

func TestRemoveAllTools(t *testing.T) {
	in := agent.HandoffInputData{History: []items.Item{
		{Kind: items.ItemUser, Text: "q"},
		{Kind: items.ItemReasoning, ID: "rs1", Reasoning: &items.Reasoning{Summary: []string{"s"}}},
		callItem("c1", "tool", `{}`),
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: "ok"}},
		{Kind: items.ItemReasoning, ID: "rs2", Reasoning: &items.Reasoning{Summary: []string{"s"}}},
		{Kind: items.ItemAssistant, Text: "x"},
		callItem("h1", "transfer_to_b", `{}`),
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "h1", Output: "{}"}},
	}}
	before := items.Clone(in.History)
	out, err := agent.RemoveAllTools(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(out.History); got != "u:q rs:rs2 a:x" {
		t.Fatalf("filtered = %s", got)
	}
	if !reflect.DeepEqual(in.History, before) {
		t.Fatal("input mutated")
	}
	out.History[0].Text = "changed"
	if in.History[0].Text != "q" {
		t.Fatal("result shares storage with the input")
	}
}

// --- 4.1 nested executions ---

func TestHandoffCallbackNested(t *testing.T) {
	fail := agent.WithHandoffCallback(func(context.Context, agent.HandoffCallbackInput) error { return errors.New("no") })
	d := mustAgent(t, "D", agent.WithModel("d"))
	c := mustAgent(t, "C", agent.WithModel("c"), agent.WithHandoffs(agent.HandoffTo(d, fail)))
	p := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"))))
	for name, policy := range policies {
		t.Run(name, func(t *testing.T) {
			fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
				switch {
				case req.Model == "c":
					return faketest.CallsResponse(hcall("h1", "transfer_to_d")), nil
				case len(req.Items) == 1:
					return faketest.CallsResponse(atcall("t1", "ask_c", "sub")), nil
				default:
					return faketest.TextResponse("parent done"), nil
				}
			})
			res, err := runWith(t, fake, p, "hi", WithToolErrorPolicy(ToolErrorPolicy{Execution: policy}))
			if policy == AbortExecution {
				if !errors.Is(err, ErrAgentToolFailed) || !errors.Is(err, agent.ErrHandoffFailed) {
					t.Fatalf("err = %v", err)
				}
				return
			}
			if err != nil || res.FinalOutput != "parent done" {
				t.Fatalf("res = %v, err = %v", res, err)
			}
			if got := fmt.Sprint(toolResults(requestsFor(fake, "p")[1])); !strings.HasPrefix(got, "[t1=") || !strings.HasSuffix(got, "!error]") {
				t.Fatalf("parent result = %s", got)
			}
		})
	}
}

func TestHandoffInputFilterCallIDsCannotBeReused(t *testing.T) {
	// The filter adds a call the history never had; the model then reuses
	// its ID, which would send two calls with one ID to the provider.
	filter := func(_ context.Context, in agent.HandoffInputData) (agent.HandoffInputData, error) {
		extra := []items.Item{
			{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "x", Name: "b_tool", Arguments: json.RawMessage(`{}`)}},
			{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "x", Output: `"ok"`}},
		}
		in.History = append(slices.Clone(in.History), extra...)
		return in, nil
	}
	b := mustAgent(t, "B", agent.WithModel("b"), agent.WithTools(constTool(t, "b_tool", "ok")))
	a := mustAgent(t, "A", agent.WithModel("a"), agent.WithHandoffs(agent.HandoffTo(b, agent.WithHandoffInputFilter(filter))))
	fake := faketest.New(
		calls(hcall("h1", "transfer_to_b")),
		calls(call("x", "b_tool", `{}`)),
		text("done"),
	)
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, items.UserMessage("hi"))
	if !errors.Is(err, ErrDuplicateToolCall) {
		t.Fatalf("err = %v, want ErrDuplicateToolCall", err)
	}
}
