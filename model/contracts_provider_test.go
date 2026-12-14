package model_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

func sp(s string) *string { return &s }

func richResponse() model.Response {
	return model.Response{ID: "r1", Usage: &model.Usage{InputTokens: 1}, Output: []model.Output{
		{Kind: model.OutputReasoning, ID: "rs", Reasoning: &items.Reasoning{Summary: []string{"s"}, Provider: "p", Data: json.RawMessage(`{"e":1}`)}},
		{Kind: model.OutputText, ID: "t", Text: sp("see [1]"), Annotations: []items.Annotation{{
			Kind: items.AnnotationURLCitation, Start: 4, End: 7, Provider: "p", Data: json.RawMessage(`{"a":1}`)}}},
		{Kind: model.OutputFunctionCall, ID: "f", ToolCall: &items.FunctionCall{ID: "c1", Name: "t", Arguments: json.RawMessage(`{"x":1}`),
			Native: &items.NativeCall{Provider: "p", Type: "apply_patch", Data: []byte(`{"n":1}`)}}},
		{Kind: model.OutputProviderItem, ID: "pi", Provider: &items.ProviderItem{Provider: "p", Type: "web_search_call", Data: json.RawMessage(`{"q":1}`)}},
	}}
}

func toJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// Interpret returns a Turn that shares nothing with the response, and whose
// Calls share nothing with its Items either.
func TestInterpretIsolatesTurn(t *testing.T) {
	resp := richResponse()
	turn, err := model.Interpret(resp)
	if err != nil {
		t.Fatal(err)
	}
	want := toJSON(t, turn)

	// The provider reuses its memory after returning the response.
	resp.Output[0].Reasoning.Summary[0] = "X"
	resp.Output[0].Reasoning.Data[2] = 'X'
	resp.Output[1].Annotations[0].Data[2] = 'X'
	resp.Output[2].ToolCall.Arguments[2] = 'X'
	resp.Output[2].ToolCall.Native.Data[2] = 'X'
	resp.Output[3].Provider.Data[2] = 'X'
	if got := toJSON(t, turn); got != want {
		t.Fatalf("Turn follows the response:\n got %s\nwant %s", got, want)
	}

	// The caller modifies Calls: Items must not change, and the reverse.
	turn.Calls[0].Arguments[2] = 'Y'
	turn.Calls[0].Native.Data[2] = 'Y'
	turn.Calls[0].Name = "Y"
	var call *items.FunctionCall
	for _, it := range turn.Items {
		if it.ToolCall != nil {
			call = it.ToolCall
		}
	}
	if string(call.Arguments) != `{"x":1}` || string(call.Native.Data) != `{"n":1}` || call.Name != "t" {
		t.Fatalf("Calls and Items share memory: %+v", *call)
	}
	call.Arguments[2] = 'Z'
	if string(turn.Calls[0].Arguments) != `{"Y":1}` {
		t.Fatalf("Items changed Calls: %s", turn.Calls[0].Arguments)
	}
}

func TestInterpretErrorTargets(t *testing.T) {
	for name, resp := range map[string]model.Response{
		"zero":     {},
		"no kind":  {Output: []model.Output{{}}},
		"no text":  {Output: []model.Output{{Kind: model.OutputText}}},
		"two text": {Output: []model.Output{{Kind: model.OutputText, Text: sp("a")}, {Kind: model.OutputText, Text: sp("b")}}},
	} {
		if _, err := model.Interpret(resp); !errors.Is(fmt.Errorf("wrap: %w", err), model.ErrInvalidResponse) {
			t.Errorf("%s: %v", name, err)
		}
	}
	_, err := model.Interpret(model.Response{Output: []model.Output{{Kind: "computer_call"}}})
	if !errors.Is(err, model.ErrUnsupportedAction) || errors.Is(err, model.ErrInvalidResponse) {
		t.Fatalf("unsupported kind: %v", err)
	}
	if turn, _ := model.Interpret(model.Response{}); !reflect.DeepEqual(turn, model.Turn{}) {
		t.Fatalf("a failed Interpret must return the zero Turn, got %+v", turn)
	}
}

// Interpret may run concurrently on a shared response nobody modifies.
func TestInterpretConcurrent(t *testing.T) {
	resp := richResponse()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				turn, err := model.Interpret(resp)
				if err != nil {
					t.Error(err)
					return
				}
				turn.Calls[0].Arguments[2] = 'X' // own copy
			}
		}()
	}
	wg.Wait()
}

// Consume: provider errors are reachable with errors.Is and errors.As, a nil
// sequence and protocol violations match ErrInvalidStream (and so
// ErrInvalidResponse), and a stop returns the zero Response.
func TestConsumeErrorTargetsAndStop(t *testing.T) {
	type myErr struct{ error }
	boom := &myErr{errors.New("boom")}
	seq := func(evs ...any) iter.Seq2[model.StreamEvent, error] {
		return func(yield func(model.StreamEvent, error) bool) {
			for _, e := range evs {
				switch v := e.(type) {
				case model.StreamEvent:
					if !yield(v, nil) {
						return
					}
				case error:
					yield(model.StreamEvent{}, v)
					return
				}
			}
		}
	}
	_, _, err := model.Consume(seq(model.StreamEvent{Kind: model.StreamTextDelta, Delta: "a"}, boom), nil)
	var target *myErr
	if !errors.Is(err, boom) || !errors.As(err, &target) || target != boom || errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("provider error: %v", err)
	}
	for name, s := range map[string]iter.Seq2[model.StreamEvent, error]{
		"nil":          nil,
		"empty":        seq(),
		"unknown kind": seq(model.StreamEvent{Kind: "bogus"}),
		"no response":  seq(model.StreamEvent{Kind: model.StreamCompleted}),
		"after done": seq(model.StreamEvent{Kind: model.StreamCompleted, Response: &model.Response{}},
			model.StreamEvent{Kind: model.StreamTextDelta}),
	} {
		_, _, err := model.Consume(s, nil)
		if !errors.Is(err, model.ErrInvalidStream) || !errors.Is(fmt.Errorf("w: %w", err), model.ErrInvalidResponse) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// onDelta == nil is valid; false stops, and the iterator is released.
	released := false
	stopping := func(yield func(model.StreamEvent, error) bool) {
		defer func() { released = true }()
		if yield(model.StreamEvent{Kind: model.StreamTextDelta, Delta: "a"}, nil) {
			t.Error("yield returned true after onDelta stopped")
		}
	}
	resp, stopped, err := model.Consume(stopping, func(model.StreamEvent) bool { return false })
	if !stopped || err != nil || !released || !reflect.DeepEqual(resp, model.Response{}) {
		t.Fatalf("stop: %+v %v %v released=%v", resp, stopped, err, released)
	}
	// The returned response shares its slices with the yielded one (documented).
	orig := &model.Response{Output: []model.Output{{Kind: model.OutputText, Text: sp("x")}}}
	got, _, err := model.Consume(seq(model.StreamEvent{Kind: model.StreamCompleted, Response: orig}), nil)
	if err != nil || &got.Output[0] != &orig.Output[0] {
		t.Fatalf("Consume result: %v", err)
	}
}

func TestHostedToolAndNativeFormClones(t *testing.T) {
	h := model.HostedTool{Provider: "p", Type: "t", Config: json.RawMessage(`{"k":"secret"}`)}
	c := model.CloneHostedTool(h)
	c.Config[2] = 'X'
	if string(h.Config) != `{"k":"secret"}` {
		t.Fatal("CloneHostedTool shares Config")
	}
	list := []model.HostedTool{h, {Provider: "p", Type: "u", Config: json.RawMessage(" \n")}}
	cl := model.CloneHostedTools(list)
	cl[0].Config[2] = 'X'
	cl[1].Provider = "X"
	if string(list[0].Config) != `{"k":"secret"}` || list[1].Provider != "p" {
		t.Fatal("CloneHostedTools shares memory")
	}
	if cl[1].Config != nil {
		t.Fatal("white-space-only config must become nil")
	}
	if model.CloneHostedTools(nil) != nil || model.CloneHostedTools([]model.HostedTool{}) != nil {
		t.Fatal("no tools must clone to nil")
	}
	if model.HostedToolProblem(model.HostedTool{}) == "" || model.HostedToolProblem(h) != "" {
		t.Fatal("zero HostedTool is invalid, h is valid")
	}
	if s := model.HostedToolProblem(model.HostedTool{Provider: "p", Type: "t", Config: json.RawMessage(`[secret]`)}); s == "" || containsAny(s, "secret") {
		t.Fatalf("problem %q must exist and not contain the configuration", s)
	}

	n := &model.NativeForm{Provider: "p", Type: "t", Config: []byte(`{"a":1}`)}
	nc := model.CloneNativeForm(n)
	nc.Config[2] = 'X'
	nc.Type = "X"
	if string(n.Config) != `{"a":1}` || n.Type != "t" {
		t.Fatal("CloneNativeForm shares memory")
	}
	if model.CloneNativeForm(nil) != nil {
		t.Fatal("CloneNativeForm(nil) must be nil")
	}
}

// recordingProvider records the requests it receives.
type recordingProvider struct {
	mu   sync.Mutex
	reqs []model.Request
}

func (p *recordingProvider) Generate(ctx context.Context, r model.Request) (model.Response, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, r)
	p.mu.Unlock()
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: sp("ok")}}}, ctx.Err()
}

// A zero or nil MultiProvider has no routes. The chosen provider receives a
// copy of the Request struct with only Model changed; nested memory is shared
// with the caller (documented).
func TestMultiProviderZeroValueAndRequestSharing(t *testing.T) {
	for name, m := range map[string]*model.MultiProvider{"zero": {}, "nil": nil} {
		if _, _, err := m.RouteModel("x/y"); !errors.Is(err, model.ErrNoRoute) {
			t.Errorf("%s RouteModel: %v", name, err)
		}
		if _, err := m.Generate(context.Background(), model.Request{Model: "m"}); !errors.Is(err, model.ErrNoRoute) {
			t.Errorf("%s Generate: %v", name, err)
		}
		n := 0
		for _, err := range m.GenerateStream(context.Background(), model.Request{Model: "m"}) {
			n++
			if !errors.Is(err, model.ErrNoRoute) {
				t.Errorf("%s GenerateStream: %v", name, err)
			}
		}
		if n != 1 {
			t.Errorf("%s GenerateStream yielded %d events, want 1", name, n)
		}
	}

	rec := &recordingProvider{}
	m, err := model.NewMultiProvider(model.WithRoute("fast", rec))
	if err != nil {
		t.Fatal(err)
	}
	req := model.Request{Model: "fast/gpt", Items: []items.Item{{Kind: items.ItemUser, Text: "a"}}, Settings: model.Settings{Temperature: model.Ptr(1.0)}}
	if _, err := m.Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	got := rec.reqs[0]
	if got.Model != "gpt" || req.Model != "fast/gpt" {
		t.Fatalf("models: provider %q, caller %q", got.Model, req.Model)
	}
	if &got.Items[0] != &req.Items[0] || got.Settings.Temperature != req.Settings.Temperature {
		t.Fatal("documented: nested memory of the request is shared, not copied")
	}
	// The fallback for a provider that cannot stream calls Generate lazily.
	seq := m.GenerateStream(context.Background(), model.Request{Model: "fast/gpt"})
	if len(rec.reqs) != 1 {
		t.Fatal("GenerateStream called Generate before the sequence was ranged over")
	}
	for ev, err := range seq {
		if err != nil || ev.Kind != model.StreamCompleted {
			t.Fatalf("event %+v %v", ev, err)
		}
	}
	if len(rec.reqs) != 2 {
		t.Fatal("the sequence did not call Generate")
	}
}

// Options are immutable and reusable; the cancelled context reaches the
// provider unchanged; concurrent use is safe when the provider is.
func TestMultiProviderOptionsReuseAndConcurrency(t *testing.T) {
	rec := &recordingProvider{}
	opts := []model.MultiProviderOption{model.WithRoute("a", rec), nil, model.WithDefaultRoute(rec)}
	var ms [2]*model.MultiProvider
	for i := range ms {
		m, err := model.NewMultiProvider(opts...)
		if err != nil {
			t.Fatalf("reusing options (%d): %v", i, err)
		}
		ms[i] = m
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if _, err := ms[g%2].Generate(context.Background(), model.Request{Model: "a/x"}); err != nil {
					t.Error(err)
				}
				if _, _, err := model.Resolve(ms[g%2], "other"); err != nil {
					t.Error(err)
				}
			}
		}(g)
	}
	wg.Wait()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := ms[0].Generate(ctx, model.Request{Model: "a/x"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled ctx: %v", err)
	}
}

func TestResolveNilAndErrors(t *testing.T) {
	for _, p := range []model.Provider{nil, (*recordingProvider)(nil)} {
		if got, name, err := model.Resolve(p, "m"); !errors.Is(err, model.ErrNoRoute) || got != nil || name != "" {
			t.Errorf("Resolve(%v) = %v %q %v", p, got, name, err)
		}
	}
	m, _ := model.NewMultiProvider(model.WithRoute("a", &recordingProvider{}))
	if _, _, err := model.Resolve(m, "zzz"); !errors.Is(fmt.Errorf("w: %w", err), model.ErrNoRoute) {
		t.Fatalf("unrouted model: %v", err)
	}
}
