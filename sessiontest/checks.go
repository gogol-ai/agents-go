package sessiontest

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

var bg = context.Background()

// load loads s or stops the check.
func load(t tester, s session.Session) session.History {
	t.Helper()
	h, err := s.Load(bg)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	return h
}

// appendAt appends items at version or stops the check.
func appendAt(t tester, s session.Session, version session.Version, list []items.Item) session.Version {
	t.Helper()
	v, err := s.Append(bg, version, list)
	if err != nil {
		t.Fatalf("Append at version %d failed: %v", version, err)
	}
	return v
}

// expectItems fails the check unless s holds exactly want at version.
func expectItems(t tester, s session.Session, want []items.Item, what string) session.History {
	t.Helper()
	h := load(t, s)
	if len(h.Items) != len(want) {
		t.Errorf("%s: history has %d items, want %d", what, len(h.Items), len(want))
	} else if i := sameItems(h.Items, want); i >= 0 {
		t.Errorf("%s: history differs at %s", what, describe(want, i))
	}
	return h
}

func checkOrder(t tester, s session.Session) {
	t.Helper()
	h := load(t, s)
	if len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("a new Session must be empty with version 0, got %d items at version %d", len(h.Items), h.Version)
	}
	var want []items.Item
	v := h.Version
	for i, batch := range [][]items.Item{{user("a")}, {assistant("b"), user("c")}, {assistant("d")}} {
		v = appendAt(t, s, v, batch)
		want = append(want, batch...)
		expectItems(t, s, want, fmt.Sprintf("after batch %d", i))
	}
}

func checkConditionalAppend(t tester, s session.Session) {
	t.Helper()
	v1 := appendAt(t, s, 0, []items.Item{user("a"), assistant("b")})
	if v1 <= 0 {
		t.Errorf("version after the first Append is %d, want greater than 0", v1)
	}
	if h := load(t, s); h.Version != v1 {
		t.Errorf("Load reports version %d, Append returned %d", h.Version, v1)
	}
	v2 := appendAt(t, s, v1, []items.Item{user("c")})
	if v2 <= v1 {
		t.Errorf("version after the second Append is %d, want greater than %d", v2, v1)
	}
	if h := load(t, s); h.Version != v2 || len(h.Items) != 3 {
		t.Errorf("after two Appends: version %d with %d items, want version %d with 3 items", h.Version, len(h.Items), v2)
	}
}

func checkConflict(t tester, s session.Session) {
	t.Helper()
	v1 := appendAt(t, s, 0, []items.Item{user("a")})
	v2 := appendAt(t, s, v1, []items.Item{assistant("b")})
	before := load(t, s)
	for _, stale := range []session.Version{0, v1, v2 + 1} {
		_, err := s.Append(bg, stale, []items.Item{user("lost"), assistant("lost")})
		if !errors.Is(err, session.ErrConflict) {
			t.Errorf("Append at version %d (current %d): error %v, want session.ErrConflict", stale, v2, err)
		}
		after := load(t, s)
		if after.Version != before.Version || sameItems(after.Items, before.Items) >= 0 {
			t.Errorf("a conflicting Append at version %d changed the Session", stale)
		}
	}
}

func checkEmptyAppend(t tester, s session.Session) {
	t.Helper()
	v := appendAt(t, s, 0, []items.Item{user("a")})
	for name, list := range map[string][]items.Item{"nil": nil, "empty": {}} {
		got, err := s.Append(bg, v, list)
		if err != nil || got != v {
			t.Errorf("Append of %s items at the current version: got version %d, error %v; want version %d and no error", name, got, err, v)
		}
		if h := load(t, s); h.Version != v || len(h.Items) != 1 {
			t.Errorf("Append of %s items changed the Session", name)
		}
	}
}

func checkMonotonicVersions(t tester, s session.Session) {
	t.Helper()
	seen := map[session.Version]string{0: "the initial state"}
	last := session.Version(0)
	step := func(what string, v session.Version) {
		t.Helper()
		if v <= last {
			t.Errorf("version after %s is %d, want greater than %d", what, v, last)
		}
		if prev, dup := seen[v]; dup {
			t.Errorf("version %d after %s repeats the version of %s", v, what, prev)
		}
		seen[v] = what
		last = v
	}
	v := appendAt(t, s, 0, []items.Item{user("a")})
	step("the first Append", v)
	v = appendAt(t, s, v, []items.Item{assistant("b")})
	step("the second Append", v)
	if err := s.Clear(bg); err != nil {
		t.Fatalf("Clear failed: %v", err)
	}
	step("Clear", load(t, s).Version)
	v = appendAt(t, s, load(t, s).Version, []items.Item{user("c")})
	step("an Append after Clear", v)
}

func checkClear(t tester, s session.Session) {
	t.Helper()
	v := appendAt(t, s, 0, []items.Item{user("a"), assistant("b")})
	if err := s.Clear(bg); err != nil {
		t.Fatalf("Clear failed: %v", err)
	}
	h := load(t, s)
	if len(h.Items) != 0 {
		t.Errorf("Clear left %d items", len(h.Items))
	}
	if h.Version <= v {
		t.Errorf("version after Clear is %d, want greater than %d", h.Version, v)
	}
	if _, err := s.Append(bg, v, []items.Item{user("late")}); !errors.Is(err, session.ErrConflict) {
		t.Errorf("Append at the version from before Clear: error %v, want session.ErrConflict", err)
	}
	if err := s.Clear(bg); err != nil {
		t.Errorf("Clear of an empty Session failed: %v", err)
	}
}

func checkFieldFidelity(t tester, s session.Session) {
	t.Helper()
	appendAt(t, s, 0, fixtures())
	h := expectItems(t, s, fixtures(), "after appending every item kind")
	again := load(t, s)
	if again.Version != h.Version || sameItems(again.Items, h.Items) >= 0 {
		t.Errorf("two Loads in a row returned different histories")
	}
}

func checkCopyIsolation(t tester, s session.Session) {
	t.Helper()
	list := fixtures()
	appendAt(t, s, 0, list)
	scribble(list) // the caller changes what it appended
	expectItems(t, s, fixtures(), "after the caller changed appended items")

	got := load(t, s)
	scribble(got.Items) // the caller changes what it loaded
	expectItems(t, s, fixtures(), "after the caller changed loaded items")
}

func checkAppendValidation(t tester, s session.Session) {
	t.Helper()
	v := appendAt(t, s, 0, []items.Item{user("a")})
	bad := []items.Item{assistant("ok"), {Kind: items.ItemToolCall}} // a call without its payload
	_, err := s.Append(bg, v, bad)
	if err == nil {
		return // the contract does not require validation on Append
	}
	if !errors.Is(err, session.ErrInvalidHistory) {
		t.Errorf("a rejected malformed item must match session.ErrInvalidHistory, got %v", err)
	}
	if h := load(t, s); h.Version != v || len(h.Items) != 1 {
		t.Errorf("a rejected Append changed the Session")
	}
}

func checkContext(t tester, s session.Session) {
	t.Helper()
	v := appendAt(t, s, 0, []items.Item{user("a")})
	ctx, cancel := context.WithCancel(bg)
	cancel()
	if _, err := s.Load(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("Load with a cancelled context: error %v, want context.Canceled", err)
	}
	if _, err := s.Append(ctx, v, []items.Item{user("late")}); !errors.Is(err, context.Canceled) {
		t.Errorf("Append with a cancelled context: error %v, want context.Canceled", err)
	}
	if err := s.Clear(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("Clear with a cancelled context: error %v, want context.Canceled", err)
	}
	if h := load(t, s); h.Version != v || len(h.Items) != 1 {
		t.Errorf("a call with a cancelled context changed the Session")
	}
}

const (
	writers          = 8
	appendsPerWriter = 6
	maxRetries       = 100000
)

func checkConcurrentAppend(t tester, s session.Session) {
	t.Helper()
	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		fails []string
	)
	fail := func(format string, args ...any) {
		mu.Lock()
		fails = append(fails, fmt.Sprintf(format, args...))
		mu.Unlock()
	}
	for w := range writers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range appendsPerWriter {
				item := user(fmt.Sprintf("w%d-%d", w, j))
				for try := 0; ; try++ {
					if try == maxRetries {
						fail("writer %d gave up on append %d after %d conflicts", w, j, try)
						return
					}
					h, err := s.Load(bg)
					if err != nil {
						fail("writer %d: Load failed: %v", w, err)
						return
					}
					// Yield so that writers interleave between Load and Append
					// even with one processor; otherwise each writer finishes
					// alone and a Session that loses concurrent updates passes.
					runtime.Gosched()
					_, err = s.Append(bg, h.Version, []items.Item{item})
					if err == nil {
						break
					}
					if !errors.Is(err, session.ErrConflict) {
						fail("writer %d: Append failed with %v, want success or session.ErrConflict", w, err)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	for _, f := range fails {
		t.Errorf("%s", f)
	}
	if len(fails) > 0 {
		return
	}
	h := load(t, s)
	if len(h.Items) != writers*appendsPerWriter {
		t.Errorf("after %d concurrent single-item appends the history has %d items (lost or duplicated updates)", writers*appendsPerWriter, len(h.Items))
		return
	}
	next := make([]int, writers) // the next index expected from each writer
	for i, it := range h.Items {
		var w, j int
		if _, err := fmt.Sscanf(it.Text, "w%d-%d", &w, &j); err != nil || w < 0 || w >= writers {
			t.Errorf("the history holds an unknown item at position %d", i)
			return
		}
		if j != next[w] {
			t.Errorf("writer %d's items are out of order or repeated at position %d", w, i)
			return
		}
		next[w]++
	}
	if h.Version < writers*appendsPerWriter {
		t.Errorf("final version %d is lower than the number of successful appends (%d)", h.Version, writers*appendsPerWriter)
	}
}

func checkPopItem(t tester, s session.Session) {
	t.Helper()
	r, ok := s.(session.ItemRemover)
	if !ok {
		t.Skipf("the Session does not implement session.ItemRemover")
		return
	}
	if _, ok, err := r.PopItem(bg); ok || err != nil {
		t.Fatalf("PopItem on an empty Session: ok %v, error %v; want false and no error", ok, err)
	}
	v := appendAt(t, s, 0, []items.Item{user("a"), assistant("b")})
	it, ok, err := r.PopItem(bg)
	if err != nil || !ok || sameItems([]items.Item{it}, []items.Item{assistant("b")}) >= 0 {
		t.Fatalf("PopItem returned ok %v, error %v, wrong item or none", ok, err)
	}
	h := load(t, s)
	if len(h.Items) != 1 || h.Version <= v {
		t.Errorf("after PopItem: %d items at version %d, want 1 item and a version above %d", len(h.Items), h.Version, v)
	}
	if _, err := s.Append(bg, v, []items.Item{user("late")}); !errors.Is(err, session.ErrConflict) {
		t.Errorf("Append at the version from before PopItem: error %v, want session.ErrConflict", err)
	}
}
