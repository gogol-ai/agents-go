package model_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// maxRouteDepth mirrors the depth model.Resolve follows.
const maxRouteDepth = 8

func mustMulti(t *testing.T, opts ...model.MultiProviderOption) *model.MultiProvider {
	t.Helper()
	m, err := model.NewMultiProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// --- 1.1 construction ---

func TestNewMultiProvider(t *testing.T) {
	a, b := faketest.New(), faketest.New()
	valid := map[string][]model.MultiProviderOption{
		"one route":          {model.WithRoute("fast", a)},
		"default only":       {model.WithDefaultRoute(a)},
		"routes and default": {model.WithRoute("fast", a), model.WithRoute("smart", b), model.WithDefaultRoute(a), nil},
		"dotted prefix":      {model.WithRoute("eu.fast-1", a)},
	}
	for name, opts := range valid {
		if _, err := model.NewMultiProvider(opts...); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	invalid := map[string][]model.MultiProviderOption{
		"nothing":            nil,
		"nil route provider": {model.WithRoute("fast", nil)},
		"nil default":        {model.WithDefaultRoute(nil)},
		"typed nil route":    {model.WithRoute("fast", (*faketest.Provider)(nil))},
		"typed nil default":  {model.WithDefaultRoute((*faketest.Provider)(nil))},
		"empty prefix":       {model.WithRoute("", a)},
		"slash in prefix":    {model.WithRoute("a/b", a)},
		"space in prefix":    {model.WithRoute("a b", a)},
		"tab in prefix":      {model.WithRoute("a\tb", a)},
		"duplicate prefix":   {model.WithRoute("fast", a), model.WithRoute("fast", b)},
		"two defaults":       {model.WithDefaultRoute(a), model.WithDefaultRoute(b)},
	}
	for name, opts := range invalid {
		if m, err := model.NewMultiProvider(opts...); !errors.Is(err, model.ErrInvalidRoute) || m != nil {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

// --- 1.2 route selection ---

func TestRouteModel(t *testing.T) {
	smart, hub, def := faketest.New(), faketest.New(), faketest.New()
	withDefault := mustMulti(t, model.WithRoute("smart", smart), model.WithRoute("hub", hub), model.WithDefaultRoute(def))
	strict := mustMulti(t, model.WithRoute("smart", smart))

	routed := []struct {
		m          *model.MultiProvider
		model      string
		provider   model.Provider
		routedName string
	}{
		{withDefault, "smart/model-x", smart, "model-x"},
		{withDefault, "model-y", def, "model-y"},
		{withDefault, "org/model-z", def, "org/model-z"},
		{withDefault, "hub/org/model-z", hub, "org/model-z"},
		{withDefault, "Smart/model-x", def, "Smart/model-x"},
		{withDefault, "/model", def, "/model"},
		{strict, "smart/model-x", smart, "model-x"},
	}
	for _, c := range routed {
		p, name, err := c.m.RouteModel(c.model)
		if err != nil || p != c.provider || name != c.routedName {
			t.Errorf("RouteModel(%q) = %v, %q, %v", c.model, p, name, err)
		}
	}
	unrouted := []struct {
		m     *model.MultiProvider
		model string
	}{
		{strict, "model-y"},
		{strict, "org/model-z"},
		{strict, "smart/"},
		{withDefault, "smart/"},
		{withDefault, ""},
		{strict, ""},
		{nil, "smart/x"},
	}
	for _, c := range unrouted {
		if p, _, err := c.m.RouteModel(c.model); !errors.Is(err, model.ErrNoRoute) || p != nil {
			t.Errorf("RouteModel(%q) = %v, %v", c.model, p, err)
		}
	}
}

// --- 1.3 Generate ---

func TestMultiProviderGenerate(t *testing.T) {
	boom := errors.New("boom")
	fast := faketest.New(text("from fast"))
	smart := faketest.New(faketest.Response{Err: boom})
	m := mustMulti(t, model.WithRoute("fast", fast), model.WithRoute("smart", smart))

	req := model.Request{
		Model: "fast/a", Instructions: "be brief", Items: []items.Item{{Kind: items.ItemUser, Text: "hi"}},
		Tools:       []model.ToolDefinition{{Name: "t", Description: "d", Parameters: []byte(`{"type":"object"}`)}},
		HostedTools: []model.HostedTool{hosted("search", `{"n":1}`)},
		Settings:    model.Settings{Temperature: model.Ptr(0.5)},
	}
	resp, err := m.Generate(context.Background(), req)
	if err != nil || *resp.Output[0].Text != "from fast" {
		t.Fatalf("resp = %+v, err = %v", resp, err)
	}
	got := fast.Requests()[0]
	if got.Model != "a" || got.Instructions != "be brief" || kinds(got.Items) != "u:hi" || got.Tools[0].Name != "t" ||
		string(got.HostedTools[0].Config) != `{"n":1}` || *got.Settings.Temperature != 0.5 {
		t.Fatalf("forwarded request = %+v", got)
	}
	if req.Model != "fast/a" {
		t.Fatalf("caller's request changed: %q", req.Model)
	}

	if _, err := m.Generate(context.Background(), model.Request{Model: "smart/b"}); !errors.Is(err, boom) {
		t.Fatalf("provider error = %v", err)
	}
	if _, err := m.Generate(context.Background(), model.Request{Model: "other"}); !errors.Is(err, model.ErrNoRoute) {
		t.Fatalf("unroutable = %v", err)
	}
	if fast.Calls() != 1 || smart.Calls() != 1 {
		t.Fatalf("calls: fast %d, smart %d", fast.Calls(), smart.Calls())
	}
}

// --- 1.4 GenerateStream ---

func drainModelStream(seq func(func(model.StreamEvent, error) bool)) ([]model.StreamEvent, error) {
	var evs []model.StreamEvent
	for ev, err := range seq {
		if err != nil {
			return evs, err
		}
		evs = append(evs, ev)
	}
	return evs, nil
}

func TestMultiProviderGenerateStream(t *testing.T) {
	boom := errors.New("boom")
	streaming := faketest.NewStreaming(
		faketest.Stream{Deltas: []model.StreamEvent{{Kind: model.StreamTextDelta, Delta: "he"}, {Kind: model.StreamTextDelta, Delta: "llo"}},
			Response: faketest.TextResponse("hello")},
		faketest.Stream{Deltas: []model.StreamEvent{{Kind: model.StreamTextDelta, Delta: "x"}}, Response: faketest.TextResponse("x")},
	)
	plain := faketest.New(text("whole"), faketest.Response{Err: boom})
	m := mustMulti(t, model.WithRoute("s", streaming), model.WithRoute("p", plain))
	ctx := context.Background()

	evs, err := drainModelStream(m.GenerateStream(ctx, model.Request{Model: "s/a"}))
	if err != nil || len(evs) != 3 || evs[0].Delta != "he" || evs[2].Kind != model.StreamCompleted {
		t.Fatalf("streaming route: %+v, %v", evs, err)
	}
	if got := streaming.Requests()[0].Model; got != "a" {
		t.Fatalf("streamed model = %q", got)
	}
	// Stopping early releases the chosen provider's stream.
	for _, err := range m.GenerateStream(ctx, model.Request{Model: "s/a"}) {
		if err != nil {
			t.Fatal(err)
		}
		break
	}
	if generates, streams, cleanups := streaming.Counts(); generates != 0 || streams != 2 || cleanups != 2 {
		t.Fatalf("counts: generates %d, streams %d, cleanups %d", generates, streams, cleanups)
	}

	evs, err = drainModelStream(m.GenerateStream(ctx, model.Request{Model: "p/b"}))
	if err != nil || len(evs) != 1 || evs[0].Kind != model.StreamCompleted || *evs[0].Response.Output[0].Text != "whole" {
		t.Fatalf("plain route: %+v, %v", evs, err)
	}
	if got := plain.Requests()[0].Model; got != "b" {
		t.Fatalf("plain model = %q", got)
	}
	if evs, err = drainModelStream(m.GenerateStream(ctx, model.Request{Model: "p/b"})); !errors.Is(err, boom) || len(evs) != 0 {
		t.Fatalf("plain route failure: %+v, %v", evs, err)
	}
	if evs, err = drainModelStream(m.GenerateStream(ctx, model.Request{Model: "none"})); !errors.Is(err, model.ErrNoRoute) || len(evs) != 0 {
		t.Fatalf("unroutable: %+v, %v", evs, err)
	}
}

// --- 2.1 resolution ---

// typedNilRouter names a nil pointer in a provider interface.
type typedNilRouter struct{ *faketest.Provider }

func (typedNilRouter) RouteModel(string) (model.Provider, string, error) {
	return (*faketest.Provider)(nil), "", nil
}

// loopRouter answers every model with itself.
type loopRouter struct{ *faketest.Provider }

func (l loopRouter) RouteModel(modelName string) (model.Provider, string, error) {
	return l, modelName, nil
}

// nilRouter names no provider.
type nilRouter struct{ *faketest.Provider }

func (nilRouter) RouteModel(string) (model.Provider, string, error) { return nil, "", nil }

func TestResolveRoute(t *testing.T) {
	leaf := faketest.New()
	if p, name, err := model.Resolve(leaf, "a/b"); err != nil || p != model.Provider(leaf) || name != "a/b" {
		t.Fatalf("plain provider: %v, %q, %v", p, name, err)
	}
	for name, p := range map[string]model.Provider{"nil": nil, "typed nil": (*faketest.Provider)(nil), "typed nil router": (*model.MultiProvider)(nil)} {
		if got, _, err := model.Resolve(p, "m"); !errors.Is(err, model.ErrNoRoute) || got != nil {
			t.Errorf("%s provider: %v, %v", name, got, err)
		}
	}
	inner := mustMulti(t, model.WithRoute("eu", leaf))
	outer := mustMulti(t, model.WithRoute("vendor", inner))
	if p, name, err := model.Resolve(outer, "vendor/eu/model-x"); err != nil || p != model.Provider(leaf) || name != "model-x" {
		t.Fatalf("nested: %v, %q, %v", p, name, err)
	}
	if _, _, err := model.Resolve(outer, "vendor/us/model-x"); !errors.Is(err, model.ErrNoRoute) {
		t.Fatalf("inner route missing: %v", err)
	}
	for name, p := range map[string]model.Provider{"loop": loopRouter{leaf}, "nil": nilRouter{leaf}, "typed nil": typedNilRouter{leaf}} {
		if _, _, err := model.Resolve(p, "m"); !errors.Is(err, model.ErrNoRoute) {
			t.Errorf("%s router: %v", name, err)
		}
	}
	// Eight routers in a row are still followed.
	var chain model.Provider = leaf
	for range maxRouteDepth {
		chain = mustMulti(t, model.WithDefaultRoute(chain))
	}
	if p, _, err := model.Resolve(chain, "m"); err != nil || p != model.Provider(leaf) {
		t.Fatalf("chain of %d: %v, %v", maxRouteDepth, p, err)
	}
	if _, _, err := model.Resolve(mustMulti(t, model.WithDefaultRoute(chain)), "m"); !errors.Is(err, model.ErrNoRoute) {
		t.Fatalf("chain of %d: %v", maxRouteDepth+1, err)
	}
}

func text(s string) faketest.Response {
	return faketest.Response{Response: faketest.TextResponse(s)}
}

func hosted(typ, config string) model.HostedTool {
	return model.HostedTool{Provider: "test", Type: typ, Config: []byte(config)}
}
