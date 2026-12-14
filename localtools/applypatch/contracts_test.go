package applypatch

import (
	"context"
	"encoding/json"
	"reflect"
	"sync"
	"testing"
)

func testConfig(t *testing.T) (*config, string) {
	t.Helper()
	root := t.TempDir()
	cfg := &config{root: root, maxOps: 8, maxFile: 1 << 16, maxTotal: 1 << 20}
	return cfg, root
}

// The tool reads its input and never modifies it, including the edits and
// the operations derived from a diff.
func TestInputIsNotModified(t *testing.T) {
	cfg, root := testConfig(t)
	write(t, root, "a.txt", "one\ntwo\nthree\n")
	write(t, root, "b.txt", "alpha\n")
	in := Input{Operations: []Operation{
		{Type: OpUpdate, Path: "a.txt", Edits: []Edit{{Old: "one", New: "1"}}, MoveTo: "moved/a.txt"},
		{Type: OpUpdate, Path: "b.txt", Diff: "@@\n-alpha\n+beta\n"},
		{Type: OpCreate, Path: "c.txt", Content: "new"},
		{Type: OpCreate, Path: "d.txt", Diff: "+x\n+y\n"},
	}}
	before, _ := json.Marshal(in)
	res := cfg.apply(context.Background(), in)
	if res.Error != "" || len(res.Applied) != 4 {
		t.Fatalf("result %+v", res)
	}
	after, _ := json.Marshal(in)
	if string(before) != string(after) {
		t.Errorf("input changed:\n%s\n%s", before, after)
	}
}

// The result shares nothing with the input: changing it does not change the
// input, and the paths are copies of strings.
func TestResultIsOwnedByTheCaller(t *testing.T) {
	cfg, _ := testConfig(t)
	in := Input{Operations: []Operation{{Type: OpCreate, Path: "a.txt", Content: "x"}}}
	res := cfg.apply(context.Background(), in)
	res.Applied[0].Path = "changed"
	if in.Operations[0].Path != "a.txt" {
		t.Error("changing the result changed the input")
	}
}

func TestFailureHasEmptyNotNilApplied(t *testing.T) {
	cfg, _ := testConfig(t)
	for name, in := range map[string]Input{
		"zero input": {},
		"bad type":   {Operations: []Operation{{Type: "x", Path: "a"}}},
		"zero op":    {Operations: []Operation{{}}},
	} {
		res := cfg.apply(context.Background(), in)
		if res.Error == "" || res.Applied == nil || len(res.Applied) != 0 || res.RolledBack != nil {
			t.Errorf("%s: %+v", name, res)
		}
		b, _ := json.Marshal(res)
		var m map[string]json.RawMessage
		_ = json.Unmarshal(b, &m)
		if string(m["applied"]) != "[]" {
			t.Errorf("%s: applied encodes as %s, want []", name, m["applied"])
		}
	}
	// The zero Edit never matches.
	cfg2, root := testConfig(t)
	write(t, root, "a.txt", "x")
	res := cfg2.apply(context.Background(), Input{Operations: []Operation{{Type: OpUpdate, Path: "a.txt", Edits: []Edit{{}}}}})
	if res.Error == "" {
		t.Error("the zero Edit was applied")
	}
}

// A context that is done while the call is validated yields a result, not an
// error, and nothing is written.
func TestCancelledContextWritesNothing(t *testing.T) {
	cfg, root := testConfig(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res := cfg.apply(ctx, Input{Operations: []Operation{{Type: OpCreate, Path: "a.txt", Content: "x"}}})
	if res.Error != "cancelled" || len(res.Applied) != 0 {
		t.Errorf("result %+v, want cancelled", res)
	}
	if _, ok := read(t, root, "a.txt"); ok {
		t.Error("a cancelled call wrote a file")
	}
}

// Cancellation during writing is not observed: the call completes.
func TestCancellationAfterValidationDoesNotInterruptWriting(t *testing.T) {
	cfg, root := testConfig(t)
	ctx, cancel := context.WithCancel(context.Background())
	cfg.beforeWrite = func(int) error { cancel(); return nil }
	res := cfg.apply(ctx, Input{Operations: []Operation{
		{Type: OpCreate, Path: "a.txt", Content: "x"}, {Type: OpCreate, Path: "b.txt", Content: "y"},
	}})
	if res.Error != "" || len(res.Applied) != 2 {
		t.Fatalf("result %+v", res)
	}
	for _, f := range []string{"a.txt", "b.txt"} {
		if _, ok := read(t, root, f); !ok {
			t.Errorf("%s missing", f)
		}
	}
}

// One Input value is applied by several goroutines at once: it is only read,
// and the file is created exactly once.
func TestConcurrentCallsWithOneInput(t *testing.T) {
	cfg, root := testConfig(t)
	in := Input{Operations: []Operation{{Type: OpCreate, Path: "dir/a.txt", Content: "x"}}}
	var (
		wg sync.WaitGroup
		mu sync.Mutex
		ok int
	)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if res := cfg.apply(context.Background(), in); res.Error == "" {
				mu.Lock()
				ok++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if ok != 1 {
		t.Errorf("%d calls created the file, want exactly 1", ok)
	}
	if got, _ := read(t, root, "dir/a.txt"); got != "x" {
		t.Errorf("content %q", got)
	}
	if !reflect.DeepEqual(in.Operations[0].Content, "x") {
		t.Error("input changed")
	}
}
