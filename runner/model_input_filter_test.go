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
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
)

// keepLastUser is a filter that keeps only the last user item and what
// follows it, and appends a note to the instructions.
func keepLastUser(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
	last := 0
	for i, it := range in.Items {
		if it.Kind == items.ItemUser {
			last = i
		}
	}
	return ModelInput{Instructions: in.Instructions + " Be brief.", Items: in.Items[last:]}, nil
}

func TestModelInputFilterConfiguration(t *testing.T) {
	p := faketest.New()
	for name, opts := range map[string][]Option{
		"nil":   {WithModelInputFilter(nil)},
		"twice": {WithModelInputFilter(keepLastUser), WithModelInputFilter(keepLastUser)},
	} {
		if _, err := New(append([]Option{WithProvider(p)}, opts...)...); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestModelInputFilterErrorContract(t *testing.T) {
	cause := errors.New("boom")
	var err error = &ModelInputFilterError{Err: cause}
	if !errors.Is(err, ErrModelInputFilter) || !errors.Is(err, cause) || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err = %v", err)
	}
	if msg := (&ModelInputFilterError{}).Error(); !strings.Contains(msg, "panicked") {
		t.Fatalf("panic message = %q", msg)
	}
}

func TestModelInputFilterReshapesRequest(t *testing.T) {
	sess := session.NewMemory()
	ctx := context.Background()
	if _, err := sess.Append(ctx, 0, []items.Item{userItem("earlier"), assistantItem("reply")}); err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInstructions("Help."), agent.WithTools(mustTool(t, "noop")))
	var started []model.Request
	hooks := hooks.Hooks{OnLLMStart: func(_ context.Context, info hooks.LLMStartInfo) error {
		started = append(started, info.Request)
		return nil
	}}
	fake := faketest.New(calls(hcall("c1", "noop")), text("ok"))
	plain := faketest.New(calls(hcall("c1", "noop")), text("ok"))
	r := mustRunner(t, WithProvider(fake), WithModelInputFilter(keepLastUser), WithRunHooks(hooks))
	res, err := r.Run(ctx, a, items.UserMessage("now"), WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	plainSession := session.NewMemory()
	if _, err := plainSession.Append(ctx, 0, []items.Item{userItem("earlier"), assistantItem("reply")}); err != nil {
		t.Fatal(err)
	}
	plainRes, err := mustRunner(t, WithProvider(plain)).Run(ctx, a, items.UserMessage("now"), WithSession(plainSession))
	if err != nil {
		t.Fatal(err)
	}

	reqs, plainReqs := fake.Requests(), plain.Requests()
	if len(reqs) != 2 || !reflect.DeepEqual(started, reqs) {
		t.Fatalf("hooks saw %d requests, provider %d, equal = %v", len(started), len(reqs), reflect.DeepEqual(started, reqs))
	}
	for i := range reqs {
		got, want := reqs[i], plainReqs[i]
		if got.Instructions != "Help. Be brief." || got.Items[0].Kind != items.ItemUser || got.Items[0].Text != "now" {
			t.Fatalf("request %d = %+v", i, got)
		}
		got.Instructions, got.Items = want.Instructions, want.Items
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("request %d differs outside instructions and items:\n%+v\n%+v", i, got, want)
		}
	}
	if !reflect.DeepEqual(res.History(), plainRes.History()) {
		t.Fatal("history changed by the filter")
	}
	stored, _ := sess.Load(ctx)
	plainStored, _ := plainSession.Load(ctx)
	if !reflect.DeepEqual(stored.Items, plainStored.Items) || stored.Items[0].Text != "earlier" {
		t.Fatalf("session = %+v", stored.Items)
	}
}

func TestModelInputFilterCopies(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(mustTool(t, "noop")))
	filter := func(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
		out := ModelInput{Instructions: in.Instructions, Items: append([]items.Item(nil), in.Items...)}
		for i := range in.Items {
			in.Items[i].Text = "mutated"
		}
		return out, nil
	}
	fake := faketest.New(calls(hcall("c1", "noop")), text("ok"))
	res, err := runWith(t, fake, a, "hi", WithModelInputFilter(filter))
	if err != nil {
		t.Fatal(err)
	}
	if h := res.History(); h[0].Text != "hi" || fake.Requests()[1].Items[0].Text != "hi" {
		t.Fatalf("history = %+v", h)
	}
}

func TestModelInputFilterNested(t *testing.T) {
	child := mustAgent(t, "C", agent.WithModel("c"))
	parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child)))
	var seen []runinfo.ExecutionInfo
	filter := func(_ context.Context, info runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
		seen = append(seen, info)
		return in, nil
	}
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("call-1", "c", "task")), text("done")},
		"c": {text("child")},
	})
	if _, err := runWith(t, fake, parent, "hi", WithModelInputFilter(filter)); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 3 || seen[0].Depth != 0 || seen[1].Depth != 1 || seen[1].ParentCallID != "call-1" ||
		seen[1].Agent != child.Info() || seen[2].Depth != 0 {
		t.Fatalf("seen = %+v", seen)
	}
}

func TestModelInputFilterFailures(t *testing.T) {
	cause := errors.New("filter broke")
	orphan := func(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
		return ModelInput{Items: append(in.Items, items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "x", Output: "{}"}})}, nil
	}
	malformed := func(context.Context, runinfo.ExecutionInfo, ModelInput) (ModelInput, error) {
		return ModelInput{Items: []items.Item{{Kind: items.ItemToolCall}}}, nil
	}
	failing := func(context.Context, runinfo.ExecutionInfo, ModelInput) (ModelInput, error) {
		return ModelInput{}, cause
	}
	panicking := func(context.Context, runinfo.ExecutionInfo, ModelInput) (ModelInput, error) { panic("secret value") }
	for name, f := range map[string]ModelInputFilter{"orphan": orphan, "malformed": malformed, "error": failing, "panic": panicking} {
		var starts int
		hooks := hooks.Hooks{OnLLMStart: func(context.Context, hooks.LLMStartInfo) error { starts++; return nil }}
		fake := faketest.New(text("never"))
		r := mustRunner(t, WithProvider(fake), WithModelInputFilter(f), WithRunHooks(hooks))
		s := r.newRootState(mustAgent(t, "a", agent.WithModel("m")), "hi")
		_, err := r.runLoop(context.Background(), s, r.runSingleTurn, r.runTools)
		var fe *ModelInputFilterError
		if !errors.As(err, &fe) || fake.Calls() != 0 || starts != 0 || s.budget.turns != 0 || strings.Contains(err.Error(), "secret") {
			t.Errorf("%s: err = %v, calls = %d, starts = %d, turns = %d", name, err, fake.Calls(), starts, s.budget.turns)
		}
		if name == "error" && !errors.Is(err, cause) {
			t.Errorf("error: cause lost: %v", err)
		}
	}
}

func TestModelInputFilterCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	filter := func(context.Context, runinfo.ExecutionInfo, ModelInput) (ModelInput, error) {
		cancel()
		return ModelInput{}, errors.New("ignored")
	}
	fake := faketest.New(text("never"))
	_, err := mustRunner(t, WithProvider(fake), WithModelInputFilter(filter)).Run(ctx, mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("hi"))
	if !errors.Is(err, context.Canceled) || errors.Is(err, ErrModelInputFilter) {
		t.Fatalf("err = %v", err)
	}
}

func TestModelInputFilterChainedRequest(t *testing.T) {
	var firsts []items.Kind
	filter := func(_ context.Context, _ runinfo.ExecutionInfo, in ModelInput) (ModelInput, error) {
		firsts = append(firsts, in.Items[0].Kind)
		return in, nil
	}
	fake := faketest.NewChaining(
		resp(faketest.WithID("resp_1", faketest.CallsResponse(weatherCall("c1")))),
		resp(faketest.WithID("resp_2", faketest.TextResponse("done"))),
	)
	r := mustRunner(t, WithProvider(fake), WithResponseChaining(), WithModelInputFilter(filter))
	if _, err := r.Run(context.Background(), toolAgent(t, weatherTool(t, nil)), items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	if len(firsts) != 2 || firsts[1] != items.ItemToolResult {
		t.Fatalf("first item kinds = %v", firsts)
	}
}
