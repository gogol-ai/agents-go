package jsonfields

import (
	"reflect"
	"testing"
)

type jfBase struct {
	Shared string `json:"shared"`
	Base   int    `json:"base"`
}

type jfPtrBase struct {
	PtrField bool
}

type jfOuter struct {
	Tagged     string `json:"tagged,omitempty"`
	Untagged   int
	hidden     int    //nolint:unused // exercises the unexported-field rule
	Skipped    string `json:"-"`
	Shared     string `json:"shared"`
	Opts       int    `json:"opts,omitzero,string"`
	jfBase            // embedded: Base flattened, Shared loses to the outer field
	*jfPtrBase        // pointer-embedded: flattened
}

func TestOf(t *testing.T) {
	got := Of(reflect.TypeFor[jfOuter]())
	type row struct {
		name, path                 string
		omitEmpty, omitZero, asStr bool
	}
	var rows []row
	for _, f := range got {
		rows = append(rows, row{f.Name, f.Path, f.OmitEmpty, f.OmitZero, f.AsString})
	}
	want := []row{
		{"tagged", "jfOuter.Tagged", true, false, false},
		{"Untagged", "jfOuter.Untagged", false, false, false},
		{"shared", "jfOuter.Shared", false, false, false},
		{"opts", "jfOuter.Opts", false, true, true},
		{"base", "jfOuter.jfBase.Base", false, false, false},
		{"PtrField", "jfOuter.jfPtrBase.PtrField", false, false, false},
	}
	if !reflect.DeepEqual(rows, want) {
		t.Fatalf("Of:\n got %+v\nwant %+v", rows, want)
	}
	if got[0].Type != reflect.TypeFor[string]() {
		t.Fatalf("typ = %v", got[0].Type)
	}
}

type recSelf struct {
	*recSelf        //nolint:unused // the self-embedding is what the test exercises
	Value    string `json:"value"`
}

type recA struct {
	*recB
	A string
}

type recB struct {
	*recA
	B string
}

type recShared struct{ S string }

type recLeft struct{ recShared }

type recRight struct {
	recShared
	R string
}

type recSiblings struct {
	recLeft
	recRight
}

func names(fs []Field) []string {
	var out []string
	for _, f := range fs {
		out = append(out, f.Name)
	}
	return out
}

func TestOfRecursiveEmbeddedPointer(t *testing.T) {
	got := names(Of(reflect.TypeFor[recSelf]()))
	if want := []string{"value"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestOfMutuallyRecursiveEmbeddedPointers(t *testing.T) {
	if got, want := names(Of(reflect.TypeFor[recA]())), []string{"B", "A"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("recA: got %v, want %v", got, want)
	}
	if got, want := names(Of(reflect.TypeFor[recB]())), []string{"A", "B"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("recB: got %v, want %v", got, want)
	}
}

// A type embedded in two independent branches is not mistaken for a cycle.
func TestOfSharedEmbeddedTypeInSiblingBranches(t *testing.T) {
	got := names(Of(reflect.TypeFor[recSiblings]()))
	if want := []string{"S", "R"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
