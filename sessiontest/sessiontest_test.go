package sessiontest

import (
	"context"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

func TestMemorySessionPasses(t *testing.T) {
	Run(t, func(*testing.T) session.Session { return session.NewMemory() })
}

func TestNoGoroutinesLeftAfterRun(t *testing.T) {
	Run(t, func(*testing.T) session.Session { return session.NewMemory() })
	for range 1000 {
		if !kitGoroutinesRunning() {
			return
		}
		runtime.Gosched()
	}
	t.Fatal("goroutines started by the kit are still running")
}

func kitGoroutinesRunning() bool {
	buf := make([]byte, 1<<20)
	n := runtime.Stack(buf, true)
	return strings.Contains(string(buf[:n]), "created by github.com/gogol-ai/agents-go/sessiontest.")
}

// --- a recording tester, to observe the checks failing ---

type stop struct{ skip bool }

type recorder struct {
	mu     sync.Mutex
	failed map[string]string // check name -> first failure message
	skips  map[string]bool
	name   string
	msgs   *[]string
}

func newRecorder() *recorder {
	return &recorder{failed: map[string]string{}, skips: map[string]bool{}, msgs: new([]string)}
}

func (r *recorder) Helper() {}
func (r *recorder) Errorf(format string, args ...any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	msg := fmt.Sprintf(format, args...)
	*r.msgs = append(*r.msgs, msg)
	if _, ok := r.failed[r.name]; !ok {
		r.failed[r.name] = msg
	}
}
func (r *recorder) Fatalf(format string, args ...any) {
	r.Errorf(format, args...)
	panic(stop{})
}
func (r *recorder) Skipf(string, ...any) {
	r.mu.Lock()
	r.skips[r.name] = true
	r.mu.Unlock()
	panic(stop{skip: true})
}
func (r *recorder) testingT() *testing.T { return nil }
func (r *recorder) Run(name string, f func(t tester)) {
	child := &recorder{failed: r.failed, skips: r.skips, name: name, msgs: r.msgs, mu: sync.Mutex{}}
	func() {
		defer func() {
			if v := recover(); v != nil {
				if _, ok := v.(stop); !ok {
					panic(v)
				}
			}
		}()
		f(child)
	}()
}

// --- a configurable Session with optional defects ---

type defects struct {
	noCopyIn, noCopyOut     bool
	ignoreExpected          bool
	truncateAtExpected      bool
	repeatVersionAfterClear bool
	dropID                  bool
	dropNative              bool
	dropResultContent       bool
	ignoreContext           bool
}

type flexSession struct {
	d       defects
	mu      sync.Mutex
	items   []items.Item
	version session.Version
}

func (s *flexSession) Load(ctx context.Context) (session.History, error) {
	if !s.d.ignoreContext {
		if err := ctx.Err(); err != nil {
			return session.History{}, err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.d.noCopyOut {
		return session.History{Items: s.items, Version: s.version}, nil
	}
	return session.History{Items: cloneItems(s.items), Version: s.version}, nil
}

func (s *flexSession) Append(ctx context.Context, expected session.Version, list []items.Item) (session.Version, error) {
	if !s.d.ignoreContext {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case s.d.truncateAtExpected:
		n := min(int(expected), len(s.items))
		s.items = append(s.items[:n:n], cloneItems(list)...)
		s.version++
		return s.version, nil
	case expected != s.version && !s.d.ignoreExpected:
		return 0, fmt.Errorf("%w: have %d", session.ErrConflict, s.version)
	}
	if len(list) == 0 {
		return s.version, nil
	}
	in := list
	if !s.d.noCopyIn {
		in = cloneItems(list)
	}
	if s.d.dropID {
		for i := range in {
			in[i].ID = ""
		}
	}
	if s.d.dropResultContent {
		for i := range in {
			if r := in[i].ToolResult; r != nil {
				cp := *r
				cp.Content = nil
				in[i].ToolResult = &cp
			}
		}
	}
	if s.d.dropNative {
		for i := range in {
			if c := in[i].ToolCall; c != nil {
				cp := *c
				cp.Native = nil
				in[i].ToolCall = &cp
			}
		}
	}
	s.items = append(s.items, in...)
	s.version++
	return s.version, nil
}

func (s *flexSession) Clear(ctx context.Context) error {
	if !s.d.ignoreContext {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.items = nil
	if !s.d.repeatVersionAfterClear {
		s.version++
	} else if s.version > 0 {
		s.version--
	}
	return nil
}

func runKit(d defects) *recorder {
	r := newRecorder()
	run(r, func(tester) session.Session { return &flexSession{d: d} })
	return r
}

func TestFlexSessionWithoutDefectsPasses(t *testing.T) {
	r := runKit(defects{})
	if len(r.failed) != 0 {
		t.Fatalf("a correct Session failed checks: %v", r.failed)
	}
	if !r.skips["PopItem"] {
		t.Error("PopItem should be skipped for a Session without session.ItemRemover")
	}
}

func TestKitDetectsDefects(t *testing.T) {
	tests := []struct {
		name string
		d    defects
		want []string
	}{
		{"retains caller memory", defects{noCopyIn: true}, []string{"CopyIsolation"}},
		{"returns held memory", defects{noCopyOut: true}, []string{"CopyIsolation"}},
		{"ignores the expected version", defects{ignoreExpected: true}, []string{"Conflict"}},
		{"repeats a version after Clear", defects{repeatVersionAfterClear: true}, []string{"MonotonicVersions", "Clear"}},
		{"drops the item ID", defects{dropID: true}, []string{"FieldFidelity"}},
		{"drops tool result content", defects{dropResultContent: true}, []string{"FieldFidelity"}},
		{"drops native call data", defects{dropNative: true}, []string{"FieldFidelity"}},
		{"ignores cancelled contexts", defects{ignoreContext: true}, []string{"Context"}},
		{"loses items under concurrent appends", defects{truncateAtExpected: true}, []string{"ConcurrentAppend"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := runKit(tt.d)
			for _, name := range tt.want {
				if _, ok := r.failed[name]; !ok {
					t.Errorf("check %s did not fail; failed checks: %v", name, r.failed)
				}
			}
		})
	}
}

func TestFailureMessagesNeverContainItemContent(t *testing.T) {
	r := runKit(defects{dropID: true, noCopyIn: true, ignoreExpected: true})
	for _, msg := range *r.msgs {
		for _, secret := range []string{"héllo", "lookup", "first", "example.com", "I cannot", "file_123", "abc"} {
			if strings.Contains(msg, secret) {
				t.Errorf("message %q contains item content %q", msg, secret)
			}
		}
	}
	if !slices.ContainsFunc(*r.msgs, func(m string) bool { return strings.Contains(m, "position") }) {
		t.Error("no message names an item position")
	}
}

// cloneItems deep-copies items, for the correct half of the test Session.
func cloneItems(list []items.Item) []items.Item {
	out := make([]items.Item, len(list))
	for i, it := range list {
		if it.Content != nil {
			c := &items.UserContent{}
			for _, p := range it.Content.Parts {
				p.Data = slices.Clone(p.Data)
				c.Parts = append(c.Parts, p)
			}
			it.Content = c
		}
		var anns []items.Annotation
		for _, a := range it.Annotations {
			a.Data = slices.Clone(a.Data)
			anns = append(anns, a)
		}
		it.Annotations = anns
		if c := it.ToolCall; c != nil {
			cp := *c
			cp.Arguments = slices.Clone(c.Arguments)
			if n := c.Native; n != nil {
				nc := *n
				nc.Data = slices.Clone(n.Data)
				cp.Native = &nc
			}
			it.ToolCall = &cp
		}
		if r := it.ToolResult; r != nil {
			cp := *r
			if r.Content != nil {
				c := &items.UserContent{}
				for _, p := range r.Content.Parts {
					p.Data = slices.Clone(p.Data)
					c.Parts = append(c.Parts, p)
				}
				cp.Content = c
			}
			it.ToolResult = &cp
		}
		if r := it.Reasoning; r != nil {
			cp := *r
			cp.Summary = slices.Clone(r.Summary)
			cp.Data = slices.Clone(r.Data)
			it.Reasoning = &cp
		}
		if p := it.Provider; p != nil {
			cp := *p
			cp.Data = slices.Clone(p.Data)
			it.Provider = &cp
		}
		out[i] = it
	}
	return out
}
