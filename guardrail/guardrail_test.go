package guardrail_test

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/runinfo"
)

func TestConstruction(t *testing.T) {
	fn := func(context.Context, guardrail.InputData) (guardrail.Result, error) { return guardrail.Result{}, nil }
	ofn := func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		return guardrail.Result{}, nil
	}
	g, err := guardrail.NewInput("ok_name-1", fn)
	if err != nil || g.Name() != "ok_name-1" || g.Parallel() {
		t.Fatalf("valid: %v %v", g, err)
	}
	if p, _ := guardrail.NewInput("p", fn, guardrail.WithParallel()); !p.Parallel() {
		t.Fatal("parallel option")
	}
	bad := []func() error{
		func() error { _, err := guardrail.NewInput("", fn); return err },
		func() error { _, err := guardrail.NewInput("a b", fn); return err },
		func() error { _, err := guardrail.NewInput(strings.Repeat("a", 65), fn); return err },
		func() error { _, err := guardrail.NewInput("x", nil); return err },
		func() error { _, err := guardrail.NewInput("x", fn, nil); return err },
		func() error { _, err := guardrail.OutputOf[string]("", ofn); return err },
		func() error { _, err := guardrail.OutputOf[string]("x", nil); return err },
	}
	for i, f := range bad {
		if err := f(); !errors.Is(err, guardrail.ErrInvalid) {
			t.Fatalf("case %d: %v", i, err)
		}
	}
	if o, err := guardrail.OutputOf[string]("o", ofn); err != nil || o.Name() != "o" {
		t.Fatalf("output: %v", err)
	}
}

func TestValidAndCheck(t *testing.T) {
	var nilIn *guardrail.Input
	var nilOut *guardrail.Output
	if nilIn.Valid() || (&guardrail.Input{}).Valid() || nilOut.Valid() || (&guardrail.Output{}).Valid() {
		t.Fatal("nil or zero guardrail reported valid")
	}
	in, err := guardrail.NewInput("in", func(_ context.Context, d guardrail.InputData) (guardrail.Result, error) {
		return guardrail.Result{TripwireTriggered: d.Input == "bad", Info: d.Agent.Name}, nil
	})
	if err != nil || !in.Valid() {
		t.Fatalf("guardrail.NewInput: %v", err)
	}
	if r, err := in.Check(context.Background(), guardrail.InputData{Input: "bad"}); err != nil || !r.TripwireTriggered {
		t.Fatalf("input check: %+v %v", r, err)
	}
}

type weather struct{ City string }

func TestOutputValueTypeAndCheck(t *testing.T) {
	var got guardrail.OutputData[*weather]
	g, err := guardrail.OutputOf("w", func(_ context.Context, d guardrail.OutputData[*weather]) (guardrail.Result, error) {
		got = d
		return guardrail.Result{}, nil
	})
	if err != nil || !g.Valid() || g.ValueType() != reflect.TypeFor[*weather]() {
		t.Fatalf("guardrail.OutputOf: %v %v", g.ValueType(), err)
	}
	w := &weather{City: "Oslo"}
	if _, err := g.Check(context.Background(), runinfo.AgentInfo{ID: "a", Name: "A"}, w, "{}"); err != nil {
		t.Fatal(err)
	}
	if got.Output != w || got.Text != "{}" || got.Agent.ID != "a" {
		t.Fatalf("data %+v", got)
	}
	// A nil value reaches the function as the zero T.
	if _, err := g.Check(context.Background(), runinfo.AgentInfo{}, nil, ""); err != nil || got.Output != nil {
		t.Fatalf("nil value: %+v %v", got, err)
	}
	called := false
	g2, _ := guardrail.OutputOf("s", func(context.Context, guardrail.OutputData[string]) (guardrail.Result, error) {
		called = true
		return guardrail.Result{}, nil
	})
	_, err = g2.Check(context.Background(), runinfo.AgentInfo{}, w, "SECRET")
	if err == nil || called || strings.Contains(err.Error(), "SECRET") || strings.Contains(err.Error(), "Oslo") {
		t.Fatalf("mismatched value: called=%v err=%v", called, err)
	}
}

type namedMap map[string]string

type namedCity struct {
	City string
}

// TestOutputCheckAssignsUnnamedToNamed checks that Check follows Go's
// assignability, as ValueType documents and Agents check: a value of an
// unnamed type reaches a guardrail declared for a named type with the same
// underlying type, which a type assertion alone would reject.
func TestOutputCheckAssignsUnnamedToNamed(t *testing.T) {
	var gotMap namedMap
	gm, _ := guardrail.OutputOf("m", func(_ context.Context, d guardrail.OutputData[namedMap]) (guardrail.Result, error) {
		gotMap = d.Output
		return guardrail.Result{}, nil
	})
	value := map[string]string{"city": "Oslo"}
	if !reflect.TypeOf(value).AssignableTo(gm.ValueType()) {
		t.Fatal("precondition: map[string]string is assignable to namedMap")
	}
	if _, err := gm.Check(context.Background(), runinfo.AgentInfo{}, value, "{}"); err != nil || gotMap["city"] != "Oslo" {
		t.Fatalf("named map: %v %v", gotMap, err)
	}

	var gotCity namedCity
	gs, _ := guardrail.OutputOf("s", func(_ context.Context, d guardrail.OutputData[namedCity]) (guardrail.Result, error) {
		gotCity = d.Output
		return guardrail.Result{}, nil
	})
	if _, err := gs.Check(context.Background(), runinfo.AgentInfo{}, struct{ City string }{"Bergen"}, "{}"); err != nil || gotCity.City != "Bergen" {
		t.Fatalf("named struct: %+v %v", gotCity, err)
	}
	// Not assignable: a named value for a different named type.
	if _, err := gs.Check(context.Background(), runinfo.AgentInfo{}, namedMap{}, "{}"); err == nil {
		t.Fatal("namedMap reached a namedCity guardrail")
	}
}
