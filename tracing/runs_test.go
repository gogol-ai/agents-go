package tracing_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/gogol-ai/agents-go/tracing"
)

// reactive answers each request from its model's script, which reads the
// request instead of a shared queue, so concurrent Runs can share it.
type reactive map[string]func(model.Request) (model.Response, error)

func (p reactive) Generate(_ context.Context, req model.Request) (model.Response, error) {
	f := p[req.Model]
	if f == nil {
		return model.Response{}, errors.New("no script for " + req.Model)
	}
	return f(req)
}

// answered reports whether the history ends with a tool result.
func answered(req model.Request) bool {
	n := len(req.Items)
	return n > 0 && req.Items[n-1].Kind == items.ItemToolResult
}

// callThen calls the given tools (id, name pairs) in one response, then
// answers final once their results are in.
func callThen(final string, calls ...string) func(model.Request) (model.Response, error) {
	return func(req model.Request) (model.Response, error) {
		if answered(req) {
			return text(final), nil
		}
		var resp model.Response
		for i := 0; i+1 < len(calls); i += 2 {
			args := `{}`
			if strings.HasPrefix(calls[i+1], "ask_") {
				args = `{"input":"hi"}`
			}
			resp.Output = append(resp.Output, model.Output{Kind: model.OutputFunctionCall,
				ToolCall: &items.FunctionCall{ID: calls[i], Name: calls[i+1], Arguments: json.RawMessage(args)}})
		}
		return resp, nil
	}
}

func failing(model.Request) (model.Response, error) {
	return model.Response{}, errors.New("provider down")
}

func funcTool(t *testing.T, name string, fn func(ctx context.Context) (string, error)) *tool.Function {
	t.Helper()
	ft, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) { return fn(ctx) })
	if err != nil {
		t.Fatal(err)
	}
	return ft
}

func agentTool(t *testing.T, ag *agent.Agent, name string, opts ...agent.AgentToolOption) *agent.AgentTool {
	t.Helper()
	at, err := agent.NewAgentTool(ag, append([]agent.AgentToolOption{agent.WithAgentToolName(name)}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	return at
}

func mustAgent(t *testing.T, name string, opts ...agent.Option) *agent.Agent {
	t.Helper()
	ag, err := agent.New(name, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return ag
}

// top is the agent span of s's Run: its outermost agent ancestor (or s).
func top(s *tracing.RecordedSpan) *tracing.RecordedSpan {
	var last *tracing.RecordedSpan
	for p := s; p != nil; p = p.Parent {
		if p.Kind == tracing.KindAgent {
			last = p
		}
	}
	return last
}

// children lists the spans of kind and name whose parent is parent.
func children(spans []*tracing.RecordedSpan, parent *tracing.RecordedSpan, kind tracing.SpanKind, name string) []*tracing.RecordedSpan {
	var out []*tracing.RecordedSpan
	for _, s := range spans {
		if s.Parent == parent && s.Kind == kind && s.Name == name {
			out = append(out, s)
		}
	}
	return out
}

func only(t *testing.T, spans []*tracing.RecordedSpan, what string) *tracing.RecordedSpan {
	t.Helper()
	if len(spans) != 1 {
		t.Fatalf("%s: %d spans, want 1", what, len(spans))
	}
	return spans[0]
}

// checkEnded fails for a span other than the root that is not ended, or
// ended with an error while wantErr does not list its name.
func checkEnded(t *testing.T, spans []*tracing.RecordedSpan, wantErr ...string) {
	t.Helper()
	for _, s := range spans {
		if s.Kind == tracing.KindTrace {
			continue
		}
		if !s.Ended {
			t.Errorf("span %s/%s is still open", s.Kind, s.Name)
			continue
		}
		erred := false
		for _, n := range wantErr {
			erred = erred || n == s.Name
		}
		if (s.Err != nil) != erred {
			t.Errorf("span %s/%s ended with %v", s.Kind, s.Name, s.Err)
		}
	}
}

// barrier releases its waiters once n of them arrived.
type barrier struct {
	mu   sync.Mutex
	n    int
	done chan struct{}
}

func newBarrier(n int) *barrier { return &barrier{n: n, done: make(chan struct{})} }

func (b *barrier) wait(ctx context.Context) (string, error) {
	b.mu.Lock()
	if b.n--; b.n == 0 {
		close(b.done)
	}
	b.mu.Unlock()
	select {
	case <-b.done:
		return "ok", nil
	case <-ctx.Done():
		return "", ctx.Err()
	case <-time.After(10 * time.Second):
		return "", errors.New("barrier timed out")
	}
}

// Concurrent Runs under one trace, all reusing the same call IDs and all
// inside a nested execution at once, keep their own spans.
func TestConcurrentRunsUnderOneTrace(t *testing.T) {
	const n = 8
	b := newBarrier(n)
	wait := funcTool(t, "wait", b.wait)
	p := reactive{"m-root": callThen("done", "c1", "ask_inner"), "m-inner": callThen("inner done", "c1", "wait")}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	var wg sync.WaitGroup
	errs := make([]error, n)
	for i := range n {
		inner := mustAgent(t, fmt.Sprintf("inner%d", i), agent.WithModel("m-inner"), agent.WithTools(wait))
		root := mustAgent(t, fmt.Sprintf("root%d", i), agent.WithModel("m-root"),
			agent.WithAgentTools(agentTool(t, inner, "ask_inner")))
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, errs[i] = r.Run(ctx, root, items.UserMessage("go"))
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("run %d: %v", i, err)
		}
	}
	spans := rec.Spans()
	checkEnded(t, spans) // every Run ended its own spans before End
	tr.End(nil)
	wf := find(spans, tracing.KindTrace, "wf")
	for i := range n {
		root := only(t, children(spans, wf, tracing.KindAgent, fmt.Sprintf("root%d", i)), "root agent")
		ask := only(t, children(spans, root, tracing.KindTool, "ask_inner"), "AgentTool call")
		inner := only(t, children(spans, ask, tracing.KindAgent, fmt.Sprintf("inner%d", i)), "nested agent")
		only(t, children(spans, inner, tracing.KindTool, "wait"), "nested tool call")
		if got := len(children(spans, root, tracing.KindLLM, "llm m-root")); got != 2 {
			t.Errorf("run %d: %d root model spans, want 2", i, got)
		}
		if got := len(children(spans, inner, tracing.KindLLM, "llm m-inner")); got != 2 {
			t.Errorf("run %d: %d nested model spans, want 2", i, got)
		}
	}
	for _, s := range spans {
		name, _ := s.Attributes[tracing.AttrAgentName].(string)
		if s.Kind == tracing.KindTrace || name == "" {
			continue
		}
		if want := "root" + name[len(name)-1:]; top(s).Name != want {
			t.Errorf("span %s/%s of %s belongs to %s", s.Kind, s.Name, name, top(s).Name)
		}
	}
	if got := len(spans); got != 1+n*8 {
		t.Errorf("%d spans, want %d", got, 1+n*8)
	}
}

// An independent Run that a tool handler starts with its traced context is
// a Run of its own: it hangs under the trace's root and leaves the outer
// Run's spans alone, even with the same call IDs.
func TestRunStartedFromToolHandler(t *testing.T) {
	echo := funcTool(t, "echo", func(context.Context) (string, error) { return "x", nil })
	side := mustAgent(t, "side", agent.WithModel("m-side"), agent.WithTools(echo))
	var r *runner.Runner
	spawn := funcTool(t, "spawn", func(ctx context.Context) (string, error) {
		res, err := r.Run(ctx, side, items.UserMessage("side work"))
		if err != nil {
			return "", err
		}
		return res.FinalOutput, nil
	})
	outer := mustAgent(t, "outer", agent.WithModel("m-outer"), agent.WithTools(spawn))
	p := reactive{"m-outer": callThen("outer done", "c1", "spawn"), "m-side": callThen("side done", "c1", "echo")}
	var err error
	r, err = runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	if _, err := r.Run(ctx, outer, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	checkEnded(t, spans) // the outer activation was ended by its own Run
	tr.End(nil)
	wf := find(spans, tracing.KindTrace, "wf")
	outerAg := only(t, children(spans, wf, tracing.KindAgent, "outer"), "outer agent")
	sideAg := only(t, children(spans, wf, tracing.KindAgent, "side"), "side agent")
	spawnSpan := only(t, children(spans, outerAg, tracing.KindTool, "spawn"), "spawn call")
	echoSpan := only(t, children(spans, sideAg, tracing.KindTool, "echo"), "echo call")
	if got := len(children(spans, outerAg, tracing.KindLLM, "llm m-outer")); got != 2 {
		t.Errorf("%d outer model spans under the outer agent, want 2", got)
	}
	if got := len(children(spans, sideAg, tracing.KindLLM, "llm m-side")); got != 2 {
		t.Errorf("%d side model spans under the side agent, want 2", got)
	}
	// Not strict: a coarse clock gives spans that end together one time.
	if spawnSpan.EndTime.Before(sideAg.EndTime) || echoSpan.EndTime.After(sideAg.EndTime) {
		t.Errorf("end order: echo %v, side %v, spawn %v", echoSpan.EndTime, sideAg.EndTime, spawnSpan.EndTime)
	}
}

// Sibling nested executions whose own AgentTool calls share a call ID each
// parent their own nested execution.
func TestSiblingExecutionsWithSameCallID(t *testing.T) {
	echo := funcTool(t, "echo", func(context.Context) (string, error) { return "x", nil })
	leaf := mustAgent(t, "leaf", agent.WithModel("m-leaf"), agent.WithTools(echo))
	askLeaf := agentTool(t, leaf, "ask_leaf")
	a := mustAgent(t, "a", agent.WithModel("m-mid"), agent.WithAgentTools(askLeaf))
	b := mustAgent(t, "b", agent.WithModel("m-mid"), agent.WithAgentTools(askLeaf))
	root := mustAgent(t, "root", agent.WithModel("m-root"),
		agent.WithAgentTools(agentTool(t, a, "ask_a"), agentTool(t, b, "ask_b")))
	p := reactive{
		"m-root": callThen("done", "x", "ask_a", "y", "ask_b"),
		"m-mid":  callThen("mid done", "x", "ask_leaf"),
		"m-leaf": callThen("leaf done", "x", "echo"),
	}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	if _, err := r.Run(ctx, root, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	checkEnded(t, spans)
	tr.End(nil)
	rootAg := only(t, children(spans, find(spans, tracing.KindTrace, "wf"), tracing.KindAgent, "root"), "root agent")
	for _, mid := range []string{"a", "b"} {
		call := only(t, children(spans, rootAg, tracing.KindTool, "ask_"+mid), "ask_"+mid)
		midAg := only(t, children(spans, call, tracing.KindAgent, mid), mid+" agent")
		leafCall := only(t, children(spans, midAg, tracing.KindTool, "ask_leaf"), mid+"'s ask_leaf")
		leafAg := only(t, children(spans, leafCall, tracing.KindAgent, "leaf"), mid+"'s leaf agent")
		only(t, children(spans, leafAg, tracing.KindTool, "echo"), mid+"'s echo")
		if leafAg.Attributes[tracing.AttrAgentDepth] != 2 {
			t.Errorf("leaf depth %v", leafAg.Attributes[tracing.AttrAgentDepth])
		}
	}
}

// The spans a failed nested execution left open are ended when its
// AgentTool call ends, and no other Run's span is, although the other Run
// is inside a nested execution of the same depth at that moment.
func TestFailedNestedExecutionLeavesOtherRunsAlone(t *testing.T) {
	bInside, aDone := make(chan struct{}), make(chan struct{})
	block := funcTool(t, "block", func(ctx context.Context) (string, error) {
		close(bInside)
		select {
		case <-aDone:
			return "ok", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	})
	slow := mustAgent(t, "slow", agent.WithModel("m-slow"), agent.WithTools(block))
	fail := mustAgent(t, "fail", agent.WithModel("m-fail"))
	rootA := mustAgent(t, "rootA", agent.WithModel("m-root"), agent.WithAgentTools(agentTool(t, fail, "ask_fail")))
	rootB := mustAgent(t, "rootB", agent.WithModel("m-rootB"), agent.WithAgentTools(agentTool(t, slow, "ask_slow")))
	p := reactive{
		"m-root":  callThen("A done", "c1", "ask_fail"),
		"m-rootB": callThen("B done", "c1", "ask_slow"),
		"m-slow":  callThen("slow done", "c1", "block"),
		"m-fail":  failing,
	}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()),
		runner.WithToolErrorPolicy(runner.ToolErrorPolicy{Execution: runner.ReturnErrorToModel}))
	if err != nil {
		t.Fatal(err)
	}
	base, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(base, rec, "wf")
	errB := make(chan error, 1)
	go func() {
		_, err := r.Run(ctx, rootB, items.UserMessage("go"))
		errB <- err
	}()
	// Run B must be inside its nested execution before Run A fails; a B
	// that ends early or never gets there fails the test instead of
	// hanging it.
	select {
	case <-bInside:
	case err := <-errB:
		t.Fatalf("run B ended before its nested tool: %v", err)
	case <-base.Done():
		t.Fatal("run B never reached its nested tool")
	}
	_, errA := r.Run(ctx, rootA, items.UserMessage("go"))
	close(aDone)
	if errA != nil {
		t.Fatal(errA)
	}
	if err := <-errB; err != nil {
		t.Fatal(err)
	}
	spans := rec.Spans()
	checkEnded(t, spans, "fail", "llm m-fail", "ask_fail")
	tr.End(nil)
	failAg := find(spans, tracing.KindAgent, "fail")
	failCall := find(spans, tracing.KindTool, "ask_fail")
	if failAg.Parent != failCall || failAg.EndTime.After(failCall.EndTime) {
		t.Errorf("failed nested agent: parent %v, ended %v after its call %v", failAg.Parent, failAg.EndTime, failCall.EndTime)
	}
}

// A Run resumed after an approval keeps its Run ID: under the paused Run's
// trace, or under a new one, its nested execution hangs under its own
// AgentTool call.
func TestResumedRun(t *testing.T) {
	for _, sameTrace := range []bool{true, false} {
		t.Run(fmt.Sprintf("sameTrace=%v", sameTrace), func(t *testing.T) {
			echo := funcTool(t, "echo", func(context.Context) (string, error) { return "x", nil })
			inner := mustAgent(t, "inner", agent.WithModel("m-inner"), agent.WithTools(echo))
			root := mustAgent(t, "root", agent.WithModel("m-root"), agent.WithAgentTools(
				agentTool(t, inner, "ask_inner", agent.WithAgentToolNeedsApproval(tool.RequireApproval()))))
			p := reactive{"m-root": callThen("done", "c1", "ask_inner"), "m-inner": callThen("inner done", "c1", "echo")}
			r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
			if err != nil {
				t.Fatal(err)
			}
			rec := tracing.NewRecorder()
			ctx, tr := tracing.Start(context.Background(), rec, "wf")
			_, err = r.Run(ctx, root, items.UserMessage("go"))
			var paused *runner.InterruptedError
			if !errors.As(err, &paused) {
				t.Fatalf("want a pause, got %v", err)
			}
			if err := paused.State.Approve("c1"); err != nil {
				t.Fatal(err)
			}
			rec2, ctx2, tr2 := rec, ctx, tr
			if !sameTrace {
				tr.End(nil)
				rec2 = tracing.NewRecorder()
				ctx2, tr2 = tracing.Start(context.Background(), rec2, "wf2")
			}
			if _, err := r.Resume(ctx2, root, paused.State); err != nil {
				t.Fatal(err)
			}
			// The resumed Run must have ended its spans itself: check before
			// End, which would end any it left open.
			spans := rec2.Spans()
			checkEnded(t, spans)
			tr2.End(nil)
			// Under the paused Run's trace, the resumed Run's AgentTool call
			// hangs under the root Agent's activation from before the pause
			// (a resume starts no new activation); under a new trace, under
			// that trace's root. Either way it parents the nested execution.
			calls := []*tracing.RecordedSpan{}
			for _, s := range spans {
				if s.Kind == tracing.KindTool && s.Name == "ask_inner" {
					calls = append(calls, s)
				}
			}
			call := only(t, calls, "ask_inner")
			want := find(spans, tracing.KindTrace, "wf2")
			if sameTrace {
				want = find(spans, tracing.KindAgent, "root")
			}
			if call.Parent == nil || call.Parent != want {
				t.Fatalf("AgentTool call under %+v", call.Parent)
			}
			innerAg := only(t, children(spans, call, tracing.KindAgent, "inner"), "nested agent")
			only(t, children(spans, innerAg, tracing.KindTool, "echo"), "nested echo")
			if got := len(children(spans, innerAg, tracing.KindLLM, "llm m-inner")); got != 2 {
				t.Errorf("%d nested model spans, want 2", got)
			}
		})
	}
}

// spanLog records the spans of a test Tracer by number.
type spanLog struct {
	mu      sync.Mutex
	started int
	ends    map[int]int
	total   int
}

func (l *spanLog) start() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.started++
	return l.started
}

func (l *spanLog) end(id int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.ends[id]++
	l.total++
}

// sliceSpan is not comparable: comparing two of them as interface values
// panics.
type sliceSpan struct {
	log   *spanLog
	id    int
	attrs []tracing.Attribute
}

func (s sliceSpan) SetAttributes(...tracing.Attribute) {}
func (s sliceSpan) End(error)                          { s.log.end(s.id) }

// sameSpan values are all equal to each other.
type sameSpan struct{ log *spanLog }

func (s sameSpan) SetAttributes(...tracing.Attribute) {}
func (s sameSpan) End(error)                          { s.log.end(0) }

type tracerFunc func(ctx context.Context, parent tracing.Span, info tracing.SpanInfo) tracing.Span

func (f tracerFunc) StartSpan(ctx context.Context, parent tracing.Span, info tracing.SpanInfo) tracing.Span {
	return f(ctx, parent, info)
}

// Spans of any dynamic type work: not comparable, or all equal. Every span
// is ended exactly once, also those a failed nested execution left open and
// those a failed Run left to End.
func TestSpansOfAnyType(t *testing.T) {
	for name, mk := range map[string]func(*spanLog, tracing.SpanInfo) tracing.Span{
		"not comparable": func(l *spanLog, info tracing.SpanInfo) tracing.Span {
			return sliceSpan{log: l, id: l.start(), attrs: append([]tracing.Attribute(nil), info.Attributes...)}
		},
		"all equal": func(l *spanLog, _ tracing.SpanInfo) tracing.Span { l.start(); return sameSpan{log: l} },
	} {
		t.Run(name, func(t *testing.T) {
			echo := funcTool(t, "echo", func(context.Context) (string, error) { return "x", nil })
			inner := mustAgent(t, "inner", agent.WithModel("m-inner"), agent.WithTools(echo))
			root := mustAgent(t, "root", agent.WithModel("m-root"), agent.WithAgentTools(agentTool(t, inner, "ask_inner")))
			// The nested execution calls echo, then its provider fails:
			// its agent and model spans are left open for the AgentTool
			// call to end. Then the root's provider fails: End ends the rest.
			innerScript := callThen("", "c1", "echo")
			p := reactive{
				"m-root": func(req model.Request) (model.Response, error) {
					if answered(req) {
						return failing(req)
					}
					return callThen("", "c1", "ask_inner")(req)
				},
				"m-inner": func(req model.Request) (model.Response, error) {
					if answered(req) {
						return failing(req)
					}
					return innerScript(req)
				},
			}
			r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()),
				runner.WithToolErrorPolicy(runner.ToolErrorPolicy{Execution: runner.ReturnErrorToModel}))
			if err != nil {
				t.Fatal(err)
			}
			l := &spanLog{ends: map[int]int{}}
			tracer := tracerFunc(func(_ context.Context, _ tracing.Span, info tracing.SpanInfo) tracing.Span {
				return mk(l, info)
			})
			ctx, tr := tracing.Start(context.Background(), tracer, "wf")
			_, err = r.Run(ctx, root, items.UserMessage("go"))
			if err == nil {
				t.Fatal("want the root provider's failure")
			}
			tr.End(err)
			tr.End(err)
			l.mu.Lock()
			defer l.mu.Unlock()
			if l.total != l.started || l.started < 8 {
				t.Errorf("%d spans started, %d ends", l.started, l.total)
			}
			for id, n := range l.ends {
				if n != 1 && id != 0 {
					t.Errorf("span %d ended %d times", id, n)
				}
			}
		})
	}
}

// Errors are per trace, not per Run: the spans a failed Run left open are
// ended only by End, with End's error, while another Run's spans are ended
// by that Run. This pins the documented limit of several Runs under one
// trace.
func TestFailedRunAmongSeveral(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m-fail"))
	b := mustAgent(t, "b", agent.WithModel("m-ok"))
	p := reactive{"m-fail": failing, "m-ok": func(model.Request) (model.Response, error) { return text("ok"), nil }}
	r, err := runner.New(runner.WithProvider(p), runner.WithRunHooks(tracing.Hooks()))
	if err != nil {
		t.Fatal(err)
	}
	rec := tracing.NewRecorder()
	ctx, tr := tracing.Start(context.Background(), rec, "wf")
	if _, err := r.Run(ctx, a, items.UserMessage("go")); err == nil {
		t.Fatal("want run A to fail")
	}
	if _, err := r.Run(ctx, b, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	before := rec.Spans()
	for _, s := range before {
		name, _ := s.Attributes[tracing.AttrAgentName].(string)
		if name == "a" && s.Ended {
			t.Errorf("span %s of the failed run ended before End", s.Name)
		}
		if name == "b" && (!s.Ended || s.Err != nil) {
			t.Errorf("span %s of run B: ended=%v err=%v", s.Name, s.Ended, s.Err)
		}
	}
	tr.End(nil) // run B succeeded: the trace's outcome is success
	for _, s := range rec.Spans() {
		if !s.Ended || s.Err != nil {
			t.Errorf("span %s after End(nil): ended=%v err=%v", s.Name, s.Ended, s.Err)
		}
	}
}
