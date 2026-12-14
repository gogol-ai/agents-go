package session_test

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// testSessionContract checks the Session contract documented on [Session].
// newSession must return a fresh, empty Session for each call.
func testSessionContract(t *testing.T, newSession func() session.Session) {
	ctx := context.Background()

	mustLoad := func(t *testing.T, s session.Session) session.History {
		t.Helper()
		h, err := s.Load(ctx)
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		return h
	}
	mustAppend := func(t *testing.T, s session.Session, v session.Version, list ...items.Item) session.Version {
		t.Helper()
		nv, err := s.Append(ctx, v, list)
		if err != nil {
			t.Fatalf("Append: %v", err)
		}
		return nv
	}
	texts := func(list []items.Item) []string {
		out := make([]string, len(list))
		for i, it := range list {
			out[i] = it.Text
		}
		return out
	}

	t.Run("EmptyLoad", func(t *testing.T) {
		h := mustLoad(t, newSession())
		if len(h.Items) != 0 || h.Version != 0 {
			t.Fatalf("history = %+v", h)
		}
	})

	t.Run("AppendOrder", func(t *testing.T) {
		s := newSession()
		v1 := mustAppend(t, s, 0, userItem("a"), assistantItem("b"))
		if v1 <= 0 {
			t.Fatalf("version did not advance: %d", v1)
		}
		v2 := mustAppend(t, s, v1, userItem("c"), assistantItem("d"))
		if v2 <= v1 {
			t.Fatalf("version %d not greater than %d", v2, v1)
		}
		h := mustLoad(t, s)
		if got := texts(h.Items); len(got) != 4 || got[0] != "a" || got[1] != "b" || got[2] != "c" || got[3] != "d" {
			t.Fatalf("items = %v", got)
		}
		if h.Version != v2 {
			t.Fatalf("loaded version %d, want %d", h.Version, v2)
		}
	})

	t.Run("StaleVersionConflict", func(t *testing.T) {
		s := newSession()
		v1 := mustAppend(t, s, 0, userItem("a"))
		_, err := s.Append(ctx, 0, []items.Item{userItem("x"), assistantItem("y")})
		if !errors.Is(err, session.ErrConflict) {
			t.Fatalf("err = %v", err)
		}
		h := mustLoad(t, s)
		if len(h.Items) != 1 || h.Version != v1 {
			t.Fatalf("conflicting batch was partially stored: %+v", h)
		}
	})

	t.Run("EmptyAppend", func(t *testing.T) {
		s := newSession()
		v1 := mustAppend(t, s, 0, userItem("a"))
		if v := mustAppend(t, s, v1); v != v1 {
			t.Fatalf("empty append changed version %d -> %d", v1, v)
		}
	})

	t.Run("ClearAdvancesVersion", func(t *testing.T) {
		s := newSession()
		v1 := mustAppend(t, s, 0, userItem("a"))
		if err := s.Clear(ctx); err != nil {
			t.Fatal(err)
		}
		h := mustLoad(t, s)
		if len(h.Items) != 0 || h.Version <= v1 {
			t.Fatalf("after clear: %+v (previous version %d)", h, v1)
		}
		if _, err := s.Append(ctx, v1, []items.Item{userItem("stale")}); !errors.Is(err, session.ErrConflict) {
			t.Fatalf("append with pre-clear version: %v", err)
		}
		mustAppend(t, s, h.Version, userItem("new"))
		if got := texts(mustLoad(t, s).Items); len(got) != 1 || got[0] != "new" {
			t.Fatalf("items = %v", got)
		}
	})

	t.Run("PopItem", func(t *testing.T) {
		s := newSession()
		r, ok := s.(session.ItemRemover)
		if !ok {
			t.Skip("session does not implement session.ItemRemover")
		}
		if it, ok, err := r.PopItem(ctx); err != nil || ok || it.Kind != "" {
			t.Fatalf("pop on empty: %+v %v %v", it, ok, err)
		}
		v := mustAppend(t, s, 0, userItem("a"), assistantItem("b"))
		it, ok, err := r.PopItem(ctx)
		if err != nil || !ok || it.Kind != items.ItemAssistant || it.Text != "b" {
			t.Fatalf("pop: %+v %v %v", it, ok, err)
		}
		h := mustLoad(t, s)
		if got := texts(h.Items); len(got) != 1 || got[0] != "a" || h.Version <= v {
			t.Fatalf("after pop: %v version %d (was %d)", got, h.Version, v)
		}
	})

	t.Run("CopyIsolation", func(t *testing.T) {
		s := newSession()
		in := []items.Item{userItem("q"), callItem("c1", "t", `{"a":1}`), resultItem("c1", "out")}
		v := mustAppend(t, s, 0, in...)
		in[0].Text = "changed"
		in[1].ToolCall.Arguments[2] = 'X'
		in[2].ToolResult.Output = "changed"

		h := mustLoad(t, s)
		h.Items[0].Text = "mut"
		h.Items[1].ToolCall.Arguments[2] = 'Y'
		h.Items[1].ToolCall.Name = "mut"
		h.Items[2].ToolResult.Output = "mut"

		h2 := mustLoad(t, s)
		if h2.Version != v || h2.Items[0].Text != "q" || string(h2.Items[1].ToolCall.Arguments) != `{"a":1}` ||
			h2.Items[1].ToolCall.Name != "t" || h2.Items[2].ToolResult.Output != "out" {
			t.Fatalf("stored history changed: %+v %+v %+v", h2.Items[0], *h2.Items[1].ToolCall, *h2.Items[2].ToolResult)
		}
	})

	t.Run("NewKindsRoundTrip", func(t *testing.T) {
		s := newSession()
		in := []items.Item{
			{Kind: items.ItemUser, ID: "u1", Text: "q"},
			reasoningItem("rs1", "think"),
			providerItem("ws1", "web_search_call", `{"q":"go"}`),
			{Kind: items.ItemRefusal, ID: "m1", Text: "no"},
			{Kind: items.ItemAssistant, ID: "m2", Text: "a"},
		}
		mustAppend(t, s, 0, in...)
		h := mustLoad(t, s)
		if len(h.Items) != len(in) {
			t.Fatalf("loaded %d items, want %d", len(h.Items), len(in))
		}
		for i, it := range h.Items {
			if it.Kind != in[i].Kind || it.ID != in[i].ID || it.Text != in[i].Text {
				t.Fatalf("item %d = %+v, want %+v", i, it, in[i])
			}
		}
		if r := h.Items[1].Reasoning; r == nil || len(r.Summary) != 1 || r.Summary[0] != "think" ||
			r.Provider != "test" || string(r.Data) != `{"enc":"abc"}` {
			t.Fatalf("reasoning = %+v", r)
		}
		if p := h.Items[2].Provider; p == nil || p.Provider != "test" || p.Type != "web_search_call" || string(p.Data) != `{"q":"go"}` {
			t.Fatalf("provider item = %+v", p)
		}
	})

	t.Run("NewKindsCopyIsolation", func(t *testing.T) {
		s := newSession()
		in := []items.Item{reasoningItem("rs1", "think"), providerItem("ws1", "web_search_call", `{"q":"go"}`)}
		mustAppend(t, s, 0, in...)
		in[0].Reasoning.Summary[0] = "changed"
		in[0].Reasoning.Data[2] = 'X'
		in[1].Provider.Data[2] = 'X'
		in[0].ID = "changed"

		h := mustLoad(t, s)
		h.Items[0].Reasoning.Summary[0] = "mut"
		h.Items[0].Reasoning.Data[2] = 'Y'
		h.Items[1].Provider.Data[2] = 'Y'
		h.Items[1].Provider.Type = "mut"

		h2 := mustLoad(t, s)
		r, p := h2.Items[0].Reasoning, h2.Items[1].Provider
		if h2.Items[0].ID != "rs1" || r.Summary[0] != "think" || string(r.Data) != `{"enc":"abc"}` ||
			string(p.Data) != `{"q":"go"}` || p.Type != "web_search_call" {
			t.Fatalf("stored history changed: %+v %+v", *r, *p)
		}
	})

	t.Run("ContentPartsRoundTrip", func(t *testing.T) {
		s := newSession()
		parts := allPartShapes()
		in := items.Item{Kind: items.ItemUser, ID: "u1", Text: "look", Content: &items.UserContent{Parts: parts}}
		mustAppend(t, s, 0, in)
		h := mustLoad(t, s)
		if len(h.Items) != 1 || h.Items[0].Text != "look" || h.Items[0].ID != "u1" || h.Items[0].Content == nil {
			t.Fatalf("items = %+v", h.Items)
		}
		assertPartsEqual(t, h.Items[0].Content.Parts, parts)
	})

	t.Run("ContentPartsInvalidRejected", func(t *testing.T) {
		s := newSession()
		bad := items.Item{Kind: items.ItemUser, Content: &items.UserContent{Parts: []items.ContentPart{{Kind: items.ContentImage}}}}
		if _, err := s.Append(ctx, 0, []items.Item{userItem("ok"), bad}); !errors.Is(err, session.ErrInvalidHistory) {
			t.Fatalf("Append: %v", err)
		}
		if h := mustLoad(t, s); len(h.Items) != 0 || h.Version != 0 {
			t.Fatalf("invalid batch partially stored: %+v", h)
		}
	})

	t.Run("ContentPartsCopyIsolation", func(t *testing.T) {
		s := newSession()
		in := []items.Item{{Kind: items.ItemUser, Content: &items.UserContent{Parts: []items.ContentPart{
			items.ImageData("image/png", []byte("png")), items.FileURL("https://example.com/r.pdf"),
		}}}}
		mustAppend(t, s, 0, in...)
		in[0].Content.Parts[0].Data[0] = 'X'
		in[0].Content.Parts[1].URL = "https://changed.example.com"

		h := mustLoad(t, s)
		h.Items[0].Content.Parts[0].Data[0] = 'Y'
		h.Items[0].Content.Parts[1].URL = "https://mutated.example.com"
		h.Items[0].Content.Parts = nil

		h2 := mustLoad(t, s)
		p := h2.Items[0].Content.Parts
		if len(p) != 2 || string(p[0].Data) != "png" || p[1].URL != "https://example.com/r.pdf" {
			t.Fatalf("stored parts changed: %+v", p)
		}
	})

	t.Run("CancelledContext", func(t *testing.T) {
		s := newSession()
		v := mustAppend(t, s, 0, userItem("a"))
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := s.Load(cctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("Load: %v", err)
		}
		if _, err := s.Append(cctx, v, []items.Item{userItem("b")}); !errors.Is(err, context.Canceled) {
			t.Fatalf("Append: %v", err)
		}
		if err := s.Clear(cctx); !errors.Is(err, context.Canceled) {
			t.Fatalf("Clear: %v", err)
		}
		if r, ok := s.(session.ItemRemover); ok {
			if _, _, err := r.PopItem(cctx); !errors.Is(err, context.Canceled) {
				t.Fatalf("PopItem: %v", err)
			}
		}
		if h := mustLoad(t, s); len(h.Items) != 1 || h.Version != v {
			t.Fatalf("cancelled operations changed the session: %+v", h)
		}
	})

	t.Run("ConcurrentAppendsOneWins", func(t *testing.T) {
		s := newSession()
		const n = 16
		var (
			wg        sync.WaitGroup
			start     = make(chan struct{})
			wins      = make(chan int, n)
			conflicts = make(chan struct{}, n)
		)
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				_, err := s.Append(ctx, 0, []items.Item{userItem("u"), assistantItem("a")})
				switch {
				case err == nil:
					wins <- i
				case errors.Is(err, session.ErrConflict):
					conflicts <- struct{}{}
				default:
					t.Errorf("Append: %v", err)
				}
			}()
		}
		close(start)
		wg.Wait()
		if len(wins) != 1 || len(conflicts) != n-1 {
			t.Fatalf("wins = %d, conflicts = %d", len(wins), len(conflicts))
		}
		if h := mustLoad(t, s); len(h.Items) != 2 {
			t.Fatalf("stored %d items, want exactly one batch", len(h.Items))
		}
	})
}

func TestMemorySessionContract(t *testing.T) {
	testSessionContract(t, func() session.Session { return session.NewMemory() })
}

func TestMemorySessionZeroValueContract(t *testing.T) {
	testSessionContract(t, func() session.Session { return new(session.Memory) })
}

func TestMemorySessionRejectsInvalidItems(t *testing.T) {
	s := session.NewMemory()
	ctx := context.Background()
	_, err := s.Append(ctx, 0, []items.Item{userItem("ok"), {Kind: items.ItemToolCall, Text: "x"}})
	if !errors.Is(err, session.ErrInvalidHistory) {
		t.Fatalf("err = %v", err)
	}
	if h, _ := s.Load(ctx); len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("invalid batch partially stored: %+v", h)
	}
}

func TestMemorySessionRejectsInvalidNewKinds(t *testing.T) {
	ctx := context.Background()
	bad := []items.Item{
		{Kind: items.ItemProvider, Provider: &items.ProviderItem{Type: "t", Data: []byte(`{}`)}},
		{Kind: items.ItemProvider, Provider: &items.ProviderItem{Provider: "p", Data: []byte(`{}`)}},
		{Kind: items.ItemProvider, Provider: &items.ProviderItem{Provider: "p", Type: "t", Data: []byte(`[1]`)}},
		{Kind: items.ItemReasoning},
		{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Data: []byte(`{}`)}},
		{Kind: items.ItemRefusal, Reasoning: &items.Reasoning{}},
		{Kind: "computer_call"},
	}
	for i, it := range bad {
		s := session.NewMemory()
		_, err := s.Append(ctx, 0, []items.Item{userItem("ok"), it})
		if !errors.Is(err, session.ErrInvalidHistory) {
			t.Fatalf("case %d: err = %v", i, err)
		}
		if h, _ := s.Load(ctx); len(h.Items) != 0 || h.Version != 0 {
			t.Fatalf("case %d: invalid batch partially stored: %+v", i, h)
		}
	}
}
