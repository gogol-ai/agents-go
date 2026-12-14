package runner

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

func TestWithResponseChainingNeedsSupport(t *testing.T) {
	r, err := New(WithResponseChaining(), WithProvider(faketest.NewChaining()))
	if err != nil || !r.chaining {
		t.Fatalf("supported provider, option first: r=%v err=%v", r, err)
	}
	if r := mustRunner(t, WithProvider(faketest.NewChaining())); r.chaining {
		t.Fatal("chaining on without the option")
	}
	for name, p := range map[string]model.Provider{
		"plain fake":      faketest.New(),
		"reports false":   faketest.Chaining{Provider: faketest.New(), Supports: false},
		"streaming plain": faketest.NewStreaming(),
	} {
		if _, err := New(WithProvider(p), WithResponseChaining()); !errors.Is(err, ErrInvalidConfig) {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
}

// chainReq renders a request as "prev|items".
func chainReq(r model.Request) string { return r.PreviousResponseID + "|" + kinds(r.Items) }

func weatherCall(id string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: "get_weather", Arguments: []byte(`{"city":"Oslo"}`)}
}

func TestChainingOffUnchanged(t *testing.T) {
	ctx := context.Background()
	script := func() []faketest.Response {
		return []faketest.Response{
			resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
			resp(faketest.WithID("resp_2", faketest.TextResponse("done"))),
		}
	}
	plain := faketest.New(script()...)
	if _, err := mustRunner(t, WithProvider(plain)).Run(ctx, toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	capable := faketest.NewChaining(script()...)
	if _, err := mustRunner(t, WithProvider(capable)).Run(ctx, toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(plain.Requests(), capable.Requests()) {
		t.Fatalf("requests differ without the option:\n%+v\n%+v", plain.Requests(), capable.Requests())
	}
	if got := chainReq(capable.Requests()[1]); got != "|u:hi c:c1 r:c1" {
		t.Fatalf("second request = %s", got)
	}
}

func TestChainingAfterToolTurn(t *testing.T) {
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.WithID("resp_2", faketest.TextResponse("done"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	if _, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if got := chainReq(reqs[0]) + " / " + chainReq(reqs[1]); got != "|u:hi / resp_1|r:c1" {
		t.Fatalf("requests = %s", got)
	}
}

func TestChainingResponseWithoutID(t *testing.T) {
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.CallsResponse(weatherCall("c2"))),
		resp(faketest.WithID("resp_3", faketest.TextResponse("done"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	if _, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := chainReq(fake.Requests()[2]); got != "resp_1|r:c1 c:c2 r:c2" {
		t.Fatalf("third request = %s", got)
	}
}

func TestChainingAcrossHandoff(t *testing.T) {
	var aN, bN atomic.Int32
	a, _ := pair(t, &aN, &bN)
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(hcall("h1", "transfer_to_b")))),
		resp(faketest.WithID("resp_2", faketest.TextResponse("done by B"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	if _, err := r.Run(context.Background(), a, items.UserMessage("help")); err != nil {
		t.Fatal(err)
	}
	req := fake.Requests()[1]
	if got := chainReq(req); got != "resp_1|r:h1" {
		t.Fatalf("destination request = %s", got)
	}
	if req.Model != "model-b" || req.Instructions != "be B" || fmt.Sprint(toolNames(req.Tools)) != "[b_tool]" {
		t.Fatalf("destination request config = %q %q %v", req.Model, req.Instructions, toolNames(req.Tools))
	}
}

func TestChainingNestedAgentTool(t *testing.T) {
	f := newFamily(t)
	var mu sync.Mutex
	var reqs []model.Request
	scripts := map[string][]model.Response{
		"p": {faketest.WithID("p_1", faketest.CallsResponse(atcall("t1", "ask_c", "sub"))), faketest.WithID("p_2", faketest.TextResponse("parent done"))},
		"c": {faketest.WithID("c_1", faketest.CallsResponse(items.FunctionCall{ID: "cc1", Name: "c_tool", Arguments: []byte(`{}`)})), faketest.WithID("c_2", faketest.TextResponse("child done"))},
	}
	next := map[string]int{}
	fake := faketest.Chaining{Supports: true, Provider: faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		mu.Lock()
		defer mu.Unlock()
		reqs = append(reqs, req)
		r := scripts[req.Model][next[req.Model]]
		next[req.Model]++
		return r, nil
	})}
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	if _, err := r.Run(context.Background(), f.p, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, q := range reqs {
		got = append(got, q.Model+":"+chainReq(q))
	}
	want := []string{"p:|u:go", "c:|u:sub", "c:c_1|r:cc1", "p:p_1|r:t1"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("requests = %q, want %q", got, want)
	}
}

func TestChainingSessionFirstRequestHasHistory(t *testing.T) {
	ctx := context.Background()
	sess := session.NewMemory()
	if _, err := sess.Append(ctx, 0, []items.Item{userItem("earlier"), assistantItem("ok")}); err != nil {
		t.Fatal(err)
	}
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.WithID("resp_2", faketest.TextResponse("done"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining())
	if _, err := r.Run(ctx, toolAgent(t, weatherTool(t, nil)), items.UserMessage("now"), WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if got := chainReq(reqs[0]) + " / " + chainReq(reqs[1]); got != "|u:earlier a:ok u:now / resp_1|r:c1" {
		t.Fatalf("requests = %s", got)
	}
	if got := kinds(loadAll(t, sess).Items); got != "u:earlier a:ok u:now c:c1 r:c1 a:done" {
		t.Fatalf("session = %s", got)
	}
}

// TestChainingKeepsLocalHistory runs the same conversation (tool turn,
// handoff, final answer) with and without chaining, streamed and with a
// Session, and checks that everything but the requests is identical.
func TestChainingKeepsLocalHistory(t *testing.T) {
	ctx := context.Background()
	type outcome struct {
		events   []string
		session  []items.Item
		guard    []string
		hookReqs []string
		res      *agent.Result
	}
	run := func(chained bool) outcome {
		var o outcome
		var aN, bN atomic.Int32
		g, err := guardrail.NewInput("g", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
			o.guard = append(o.guard, in.Input)
			return guardrail.Result{}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		b := mustAgent(t, "B", agent.WithModel("model-b"), agent.WithTools(countingTool(t, "b_tool", &bN)))
		a := mustAgent(t, "A", agent.WithModel("model-a"), agent.WithInputGuardrails(g),
			agent.WithTools(countingTool(t, "a_tool", &aN)), agent.WithHandoffs(agent.HandoffTo(b)))
		fake := faketest.NewChaining(
			resp(faketest.WithUsage(faketest.WithID("r1", faketest.CallsResponse(hcall("t1", "a_tool"))), 5, 1)),
			resp(faketest.WithUsage(faketest.WithID("r2", faketest.CallsResponse(hcall("h1", "transfer_to_b"))), 7, 1)),
			resp(faketest.WithUsage(faketest.WithID("r3", faketest.TextResponse("done")), 9, 2)),
		)
		hooks := hooks.Hooks{OnLLMStart: func(_ context.Context, info hooks.LLMStartInfo) error {
			o.hookReqs = append(o.hookReqs, chainReq(info.Request))
			return nil
		}}
		opts := []Option{WithProvider(fake), WithRunHooks(hooks)}
		if chained {
			opts = append(opts, WithResponseChaining())
		}
		sess := session.NewMemory()
		stream, err := mustRunner(t, opts...).RunStreamed(ctx, a, items.UserMessage("help"), WithSession(sess))
		if err != nil {
			t.Fatal(err)
		}
		for ev := range stream.Events() {
			if ie, ok := ev.(ItemEvent); ok {
				o.events = append(o.events, string(ie.Name)+"="+kinds([]items.Item{ie.Item}))
			}
		}
		if o.res, err = stream.Result(); err != nil {
			t.Fatal(err)
		}
		o.session = loadAll(t, sess).Items
		return o
	}
	plain, chained := run(false), run(true)
	if !reflect.DeepEqual(plain.events, chained.events) || !reflect.DeepEqual(plain.session, chained.session) ||
		!reflect.DeepEqual(plain.guard, chained.guard) {
		t.Fatalf("local history differs:\n%+v\n%+v", plain, chained)
	}
	p, c := *plain.res, *chained.res
	if p.FinalOutput != c.FinalOutput || p.Turns != c.Turns || p.RootTurns != c.RootTurns || p.Usage != c.Usage || p.LastAgent.Name() != c.LastAgent.Name() {
		t.Fatalf("results differ: %+v %+v", p, c)
	}
	want := []string{"|u:help", "r1|r:t1", "r2|r:h1"}
	if !reflect.DeepEqual(chained.hookReqs, want) {
		t.Fatalf("hook requests = %q, want %q", chained.hookReqs, want)
	}
}

func TestPreviousResponseIDValidation(t *testing.T) {
	ctx := context.Background()
	msg := items.UserMessage("and tomorrow?")
	msg.PreviousResponseID = "resp_SECRET"
	var hookCalls, guardCalls atomic.Int32
	hooks := hooks.Hooks{OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { hookCalls.Add(1); return nil }}
	g, err := guardrail.NewInput("g", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		guardCalls.Add(1)
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	check := func(name string, err error) {
		t.Helper()
		if !errors.Is(err, ErrInvalidInput) || strings.Contains(err.Error(), "SECRET") {
			t.Fatalf("%s: err = %v", name, err)
		}
	}

	// Session-backed, even with a capable provider.
	capable := faketest.NewChaining(text("x"))
	r := mustRunner(t, WithProvider(capable), WithRunHooks(hooks))
	sess := newHookSession()
	_, err = r.Run(ctx, a, msg, WithSession(sess))
	check("Run+Session", err)
	stream, err := r.RunStreamed(ctx, a, msg, WithSession(sess))
	check("RunStreamed+Session", err)
	if stream != nil || sess.loads.Load() != 0 || sess.appends.Load() != 0 || capable.Calls() != 0 {
		t.Fatal("session or provider touched")
	}

	// Provider without chaining support.
	for name, p := range map[string]model.Provider{
		"plain":         faketest.New(text("x")),
		"reports false": faketest.Chaining{Provider: faketest.New(text("x"))},
	} {
		r := mustRunner(t, WithProvider(p), WithRunHooks(hooks))
		_, err := r.Run(ctx, a, msg)
		check(name+" Run", err)
		_, err = r.RunStreamed(ctx, a, msg)
		check(name+" RunStreamed", err)
	}
	if hookCalls.Load() != 0 || guardCalls.Load() != 0 {
		t.Fatalf("hooks=%d guardrails=%d before validation", hookCalls.Load(), guardCalls.Load())
	}
}

func TestPreviousResponseIDStartsChain(t *testing.T) {
	ctx := context.Background()
	for _, streamed := range []bool{false, true} {
		fake := faketest.NewChaining(
			resp(faketest.WithID("resp_10", faketest.CallsResponse(weatherCall("c1")))),
			resp(faketest.WithID("resp_11", faketest.TextResponse("done"))),
		)
		// No WithResponseChaining: the previous response turns it on.
		r := mustRunner(t, WithProvider(fake))
		msg := items.UserMessage("and tomorrow?")
		msg.PreviousResponseID = "resp_9"
		var res *agent.Result
		var err error
		if streamed {
			var stream *RunStream
			if stream, err = r.RunStreamed(ctx, toolAgent(t, weatherTool(t, nil)), msg); err != nil {
				t.Fatal(err)
			}
			for range stream.Events() {
			}
			res, err = stream.Result()
		} else {
			res, err = r.Run(ctx, toolAgent(t, weatherTool(t, nil)), msg)
		}
		if err != nil {
			t.Fatal(err)
		}
		reqs := fake.Requests()
		if got := chainReq(reqs[0]) + " / " + chainReq(reqs[1]); got != "resp_9|u:and tomorrow? / resp_10|r:c1" {
			t.Fatalf("streamed=%v requests = %s", streamed, got)
		}
		if res.LastResponseID != "resp_11" {
			t.Fatalf("LastResponseID = %q", res.LastResponseID)
		}
	}
}

func TestPreviousResponseIDNotInheritedByAgentTool(t *testing.T) {
	f := newFamily(t)
	inner := routedProvider(map[string][]faketest.Response{
		"p": {resp(faketest.WithID("p_1", faketest.CallsResponse(atcall("t1", "ask_c", "sub")))), resp(faketest.WithID("p_2", faketest.TextResponse("done")))},
		"c": {resp(faketest.WithID("c_1", faketest.TextResponse("child")))},
	})
	fake := faketest.Chaining{Provider: inner, Supports: true}
	msg := items.UserMessage("go")
	msg.PreviousResponseID = "resp_9"
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), f.p, msg); err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, q := range inner.Requests() {
		got = append(got, q.Model+":"+chainReq(q))
	}
	// Without WithResponseChaining the nested execution is unchained.
	want := []string{"p:resp_9|u:go", "c:|u:sub", "p:p_1|r:t1"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("requests = %q, want %q", got, want)
	}
}

func TestTextRunNeverNamesPreviousResponse(t *testing.T) {
	fake := faketest.NewChaining(resp(faketest.WithID("resp_1", faketest.TextResponse("ok"))))
	if _, err := mustRunner(t, WithProvider(fake), WithResponseChaining()).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if got := chainReq(fake.Requests()[0]); got != "|u:hi" {
		t.Fatalf("first request = %s", got)
	}
}

func TestLastResponseID(t *testing.T) {
	ctx := context.Background()
	a := toolAgent(t, weatherTool(t, nil))
	// Without chaining, from the final response.
	res, err := mustRunner(t, WithProvider(faketest.New(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.WithID("resp_2", faketest.TextResponse("done")))))).Run(ctx, a, items.UserMessage("hi"))
	if err != nil || res.LastResponseID != "resp_2" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	// Final response without an ID, after one with an ID.
	res, err = mustRunner(t, WithProvider(faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.TextResponse("done")))), WithResponseChaining()).Run(ctx, a, items.UserMessage("hi"))
	if err != nil || res.LastResponseID != "" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	// Nested AgentTool responses do not leak; the parent's final one wins.
	f := newFamily(t)
	res, err = mustRunner(t, WithProvider(routedProvider(map[string][]faketest.Response{
		"p": {resp(faketest.WithID("p_1", faketest.CallsResponse(atcall("t1", "ask_c", "sub")))), resp(faketest.WithID("p_2", faketest.TextResponse("done")))},
		"c": {resp(faketest.WithID("c_1", faketest.TextResponse("child")))},
	}))).Run(ctx, f.p, items.UserMessage("go"))
	if err != nil || res.LastResponseID != "p_2" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	// SessionCommitError carries it.
	sess := newHookSession()
	sess.appendErr = errors.New("disk full")
	_, err = mustRunner(t, WithProvider(faketest.New(resp(faketest.WithID("resp_7", faketest.TextResponse("ok")))))).Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"), WithSession(sess))
	var ce *SessionCommitError
	if !errors.As(err, &ce) || ce.Result.LastResponseID != "resp_7" {
		t.Fatalf("err = %v", err)
	}
}
