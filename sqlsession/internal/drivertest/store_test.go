package drivertest

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/sqlsession"
)

func user(text string) items.Item { return items.Item{Kind: items.ItemUser, Text: text} }

func appendAt(t *testing.T, s session.Session, v session.Version, items ...items.Item) session.Version {
	t.Helper()
	nv, err := s.Append(bg, v, items)
	if err != nil {
		t.Fatalf("Append at %d: %v", v, err)
	}
	return nv
}

func load(t *testing.T, s session.Session) session.History {
	t.Helper()
	h, err := s.Load(bg)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	return h
}

func texts(items []items.Item) string {
	var out []string
	for _, it := range items {
		out = append(out, it.Text)
	}
	return strings.Join(out, ",")
}

func TestSameIDAcrossStores(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		storeA, db, prefix := newStore(t, b)
		storeB := mustStore(t, db, b.dialect, prefix)
		id := "user:42/ünïcode conv"
		v := appendAt(t, mustSession(t, storeA, id), 0, user("a"), user("b"))
		h := load(t, mustSession(t, storeB, id))
		if h.Version != v || texts(h.Items) != "a,b" {
			t.Fatalf("second store sees version %d items %q, want version %d items a,b", h.Version, texts(h.Items), v)
		}
	})
}

func TestDifferentIDs(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, _, _ := newStore(t, b)
		s1, s2 := mustSession(t, store, newID(t)), mustSession(t, store, newID(t))
		appendAt(t, s1, 0, user("one"))
		appendAt(t, s2, 0, user("two"), user("three"))
		if got := texts(load(t, s1).Items); got != "one" {
			t.Errorf("first conversation holds %q", got)
		}
		if got := texts(load(t, s2).Items); got != "two,three" {
			t.Errorf("second conversation holds %q", got)
		}
	})
}

func TestPrefixIsolation(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		storeA, db, prefix := newStore(t, b)
		other := prefix + "x_"
		t.Cleanup(func() { _, _ = db.Exec(`DROP TABLE IF EXISTS ` + other + `session_items, ` + other + `sessions`) })
		storeB := mustStore(t, db, b.dialect, other)
		if err := storeB.CreateSchema(bg); err != nil {
			t.Fatal(err)
		}
		id := newID(t)
		appendAt(t, mustSession(t, storeA, id), 0, user("a"))
		if h := load(t, mustSession(t, storeB, id)); h.Version != 0 || len(h.Items) != 0 {
			t.Fatalf("store with another prefix sees version %d with %d items", h.Version, len(h.Items))
		}
	})
}

func TestClearSurvivesNewStore(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, db, prefix := newStore(t, b)
		id := newID(t)
		s := mustSession(t, store, id)
		v := appendAt(t, s, 0, user("a"))
		v = appendAt(t, s, v, user("b"))
		if err := s.Clear(bg); err != nil {
			t.Fatal(err)
		}
		h := load(t, mustSession(t, mustStore(t, db, b.dialect, prefix), id))
		if len(h.Items) != 0 || h.Version <= v {
			t.Fatalf("after Clear: %d items at version %d, want none at a version above %d", len(h.Items), h.Version, v)
		}
	})
}

func TestCreateSchemaTwice(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, _, _ := newStore(t, b)
		s := mustSession(t, store, newID(t))
		v := appendAt(t, s, 0, user("a"))
		if err := store.CreateSchema(bg); err != nil {
			t.Fatalf("second CreateSchema: %v", err)
		}
		if h := load(t, s); h.Version != v || texts(h.Items) != "a" {
			t.Fatalf("after second CreateSchema: version %d items %q", h.Version, texts(h.Items))
		}
	})
}

func TestMissingSchema(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		db, prefix := b.open(t)
		store := mustStore(t, db, b.dialect, prefix)
		s := mustSession(t, store, newID(t))
		if _, err := s.Load(bg); err == nil {
			t.Error("Load before CreateSchema succeeded")
		}
		if _, err := s.Append(bg, 0, []items.Item{user("a")}); err == nil {
			t.Error("Append before CreateSchema succeeded")
		}
		if err := s.Clear(bg); err == nil {
			t.Error("Clear before CreateSchema succeeded")
		}
		if _, _, err := s.PopItem(bg); err == nil {
			t.Error("PopItem before CreateSchema succeeded")
		}
		if err := store.CreateSchema(bg); err != nil {
			t.Fatal(err)
		}
		if h := load(t, s); h.Version != 0 || len(h.Items) != 0 {
			t.Fatalf("failed operations left version %d with %d items", h.Version, len(h.Items))
		}
	})
}

func TestCorruptedRow(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, db, prefix := newStore(t, b)
		id := newID(t)
		s := mustSession(t, store, id)
		v := appendAt(t, s, 0, user("a"), user("b"), user("c"))
		query := `UPDATE ` + prefix + `session_items SET data = 'secret{' WHERE seq = 2`
		if _, err := db.Exec(query); err != nil {
			t.Fatal(err)
		}
		_, err := s.Load(bg)
		if !errors.Is(err, session.ErrInvalidHistory) || !strings.Contains(err.Error(), "item 1") ||
			strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), id) {
			t.Errorf("Load error = %v, want session.ErrInvalidHistory naming item 1 only", err)
		}
		// The corrupted item is not the last one: PopItem removes c.
		if it, ok, err := s.PopItem(bg); err != nil || !ok || it.Text != "c" {
			t.Fatalf("PopItem = %v, %v, %v; want item c", it, ok, err)
		}
		_, _, err = s.PopItem(bg)
		if !errors.Is(err, session.ErrInvalidHistory) || strings.Contains(err.Error(), "secret") {
			t.Errorf("PopItem of the corrupted item: %v, want session.ErrInvalidHistory", err)
		}
		var version int64
		if err := db.QueryRow(`SELECT version FROM ` + prefix + `sessions`).Scan(&version); err != nil {
			t.Fatal(err)
		}
		if want := int64(v) + 1; version != want {
			t.Errorf("version after one successful and one failed PopItem = %d, want %d", version, want)
		}
	})
}

func TestCancelledContext(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, _, _ := newStore(t, b)
		s := mustSession(t, store, newID(t))
		v := appendAt(t, s, 0, user("a"))
		ctx, cancel := context.WithCancel(bg)
		cancel()
		check := func(op string, err error) {
			t.Helper()
			if !errors.Is(err, context.Canceled) {
				t.Errorf("%s with a cancelled context: %v", op, err)
			}
		}
		_, err := s.Load(ctx)
		check("Load", err)
		_, err = s.Append(ctx, v, []items.Item{user("b")})
		check("Append", err)
		check("Clear", s.Clear(ctx))
		_, _, err = s.PopItem(ctx)
		check("PopItem", err)
		check("CreateSchema", store.CreateSchema(ctx))
		if h := load(t, s); h.Version != v || texts(h.Items) != "a" {
			t.Errorf("cancelled operations changed the Session: version %d items %q", h.Version, texts(h.Items))
		}
	})
}

// TestConsistentLoads checks that each load sees one committed state: every
// append adds one item, so the version equals the number of items.
func TestConsistentLoads(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, _, _ := newStore(t, b)
		id := newID(t)
		writer, reader := mustSession(t, store, id), mustSession(t, store, id)
		const n = 40
		var wg sync.WaitGroup
		done := make(chan struct{})
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer close(done)
			var v session.Version
			for i := 0; i < n; i++ {
				nv, err := writer.Append(bg, v, []items.Item{user("x")})
				if err != nil {
					t.Errorf("Append %d: %v", i, err)
					return
				}
				v = nv
			}
		}()
		loads := 0
	loop:
		for {
			select {
			case <-done:
				break loop
			default:
			}
			h, err := reader.Load(bg)
			if err != nil {
				t.Errorf("Load: %v", err)
				break
			}
			if uint64(len(h.Items)) != uint64(h.Version) {
				t.Errorf("Load returned %d items at version %d", len(h.Items), h.Version)
				break
			}
			loads++
		}
		wg.Wait()
		if h := load(t, reader); len(h.Items) != n || h.Version != n {
			t.Errorf("final state: %d items at version %d, want %d", len(h.Items), h.Version, n)
		}
		t.Logf("%d loads during %d appends", loads, n)
	})
}

// TestFieldFidelityAcrossStores appends items with every kind of payload
// through one store and loads them through another.
func TestFieldFidelityAcrossStores(t *testing.T) {
	items := []items.Item{
		{Kind: items.ItemUser, ID: "u", Text: "look", Content: &items.UserContent{Parts: []items.ContentPart{
			items.ImageData("image/png", []byte{0, 1, 2, 255}).WithDetail(items.DetailLow),
			{Kind: items.ContentFile, FileID: "file_1"},
		}}},
		{Kind: items.ItemReasoning, ID: "r", Reasoning: &items.Reasoning{Summary: []string{"s"}, Provider: "p", Data: json.RawMessage(`{"enc":"\u0000<x>"}`)}},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "f", Arguments: json.RawMessage(`{"a": [1, 2]}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: `"ok"`}},
		{Kind: items.ItemProvider, ID: "p", Provider: &items.ProviderItem{Provider: "p", Type: "t", Data: json.RawMessage(`{"k":"v"}`)}},
		{Kind: items.ItemAssistant, ID: "a", Text: "done", Annotations: []items.Annotation{{Kind: items.AnnotationURLCitation, Start: 0, End: 4, URL: "https://e.x"}}},
	}
	forEach(t, func(t *testing.T, b backend) {
		store, db, prefix := newStore(t, b)
		id := newID(t)
		appendAt(t, mustSession(t, store, id), 0, items...)
		got := load(t, mustSession(t, mustStore(t, db, b.dialect, prefix), id)).Items
		if len(got) != len(items) {
			t.Fatalf("loaded %d items, want %d", len(got), len(items))
		}
		for i := range items {
			want, _ := session.EncodeItem(items[i])
			have, _ := session.EncodeItem(got[i])
			if !bytes.Equal(want, have) {
				t.Errorf("item %d changed:\n got %s\nwant %s", i, have, want)
			}
		}
	})
}

func TestStoreDoesNotCloseDB(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, db, _ := newStore(t, b)
		appendAt(t, mustSession(t, store, newID(t)), 0, user("a"))
		if err := db.PingContext(bg); err != nil {
			t.Fatalf("db unusable after store use: %v", err)
		}
	})
}

var _ = sqlsession.ErrInvalidStore
