package clone

import "testing"

type obj struct {
	n    int
	tags []string
}

func TestAll(t *testing.T) {
	if All[obj](nil) != nil {
		t.Fatal("nil slice became non-nil")
	}
	if got := All([]*obj{}); got == nil || len(got) != 0 {
		t.Fatalf("empty slice = %#v", got)
	}
	a := &obj{n: 1, tags: []string{"x"}}
	src := []*obj{a, nil}
	got := All(src)
	if len(got) != 2 || got[1] != nil {
		t.Fatalf("got %#v", got)
	}
	if got[0] == a || got[0].n != 1 {
		t.Fatal("element was not copied")
	}
	a.n = 2
	src[0] = nil
	if got[0].n != 1 || got[0] == nil {
		t.Fatal("copy changed with the source")
	}
	// The copy is shallow: values an object points to stay shared.
	a.tags[0] = "y"
	if got[0].tags[0] != "y" {
		t.Fatal("All copied deeply")
	}
}
