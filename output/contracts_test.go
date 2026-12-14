package output_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
)

type contractWeather struct {
	City  string  `json:"city"`
	TempC float64 `json:"temp_c"`
}

const contractSchema = `{"type":"object","properties":{"city":{"type":"string"},"temp_c":{"type":"number"}},"required":["city","temp_c"]}`

// TestErrorHidesRejectedTextFromOtherPackages checks, from outside the
// package, that a rejection exposes the rejected text through none of its
// public surface: message, formatting verbs, exported fields, the cause, or
// any error in its Unwrap tree. Only the module-internal channel the Runner
// uses reads it.
func TestErrorHidesRejectedTextFromOtherPackages(t *testing.T) {
	ot, err := output.TypeOf[contractWeather](json.RawMessage(contractSchema))
	if err != nil {
		t.Fatal(err)
	}
	const secret = "SECRET-REJECTED"
	for _, text := range []string{
		secret,
		`{"city":"` + secret + `"}`,
		`{"city":"Oslo","temp_c":"` + secret + `"}`,
		`{"city":"Oslo","temp_c":1,"` + secret + `":1}`,
	} {
		_, err := ot.Decode(text, "agent")
		var oe *output.Error
		if !errors.As(err, &oe) {
			t.Fatalf("%q: want *output.Error, got %v", text, err)
		}
		if !errors.Is(err, output.ErrInvalidFinal) || !errors.Is(err, model.ErrInvalidResponse) {
			t.Fatalf("%q: sentinels not matched: %v", text, err)
		}
		var seen []string
		seen = append(seen, err.Error())
		for _, verb := range []string{"%v", "%+v", "%s", "%q", "%#v"} {
			seen = append(seen, fmt.Sprintf(verb, err))
		}
		walk(err, func(e error) { seen = append(seen, e.Error()) })
		v := reflect.ValueOf(oe).Elem()
		for i := range v.NumField() {
			f := v.Type().Field(i)
			if !f.IsExported() {
				continue
			}
			seen = append(seen, fmt.Sprint(v.Field(i).Interface()))
		}
		copied := *oe // what an invalid-final-output handler is given
		seen = append(seen, copied.Error(), fmt.Sprintf("%#v", &copied), oe.GoString())
		for _, verb := range []string{"%v", "%+v", "%#v", "%s", "%q", "%x"} {
			// a dereferenced value is not an error and has no GoString:
			// fmt prints its fields, and must not reach the text
			seen = append(seen, fmt.Sprintf(verb, copied), fmt.Sprintf(verb, *oe))
		}
		for _, s := range seen {
			if strings.Contains(s, secret) {
				t.Fatalf("%q: public surface carries the rejected text: %q", text, s)
			}
		}
	}
}

// walk calls fn for err and every error in its Unwrap tree.
func walk(err error, fn func(error)) {
	if err == nil {
		return
	}
	fn(err)
	switch u := err.(type) {
	case interface{ Unwrap() []error }:
		for _, e := range u.Unwrap() {
			walk(e, fn)
		}
	case interface{ Unwrap() error }:
		walk(u.Unwrap(), fn)
	}
}

// TestDecodeReturnsIndependentValues checks the contract output guardrails
// and hooks rely on: every call allocates its own value.
func TestDecodeReturnsIndependentValues(t *testing.T) {
	type nested struct {
		Tags  map[string][]string `json:"tags"`
		Inner *struct {
			N []int `json:"n"`
		} `json:"inner"`
	}
	ot, err := output.TypeOf[*nested](json.RawMessage(`{"type":"object"}`))
	if err != nil {
		t.Fatal(err)
	}
	const text = `{"tags":{"k":["a"]},"inner":{"n":[1]}}`
	a, err := ot.Decode(text, "a")
	if err != nil {
		t.Fatal(err)
	}
	b, err := ot.Decode(text, "a")
	if err != nil {
		t.Fatal(err)
	}
	na, nb := a.(*nested), b.(*nested)
	na.Tags["k"][0] = "changed"
	na.Tags["x"] = nil
	na.Inner.N[0] = 9
	if nb.Tags["k"][0] != "a" || len(nb.Tags) != 1 || nb.Inner.N[0] != 1 || na.Inner == nb.Inner {
		t.Fatalf("decoded values share state: %+v", nb)
	}
}

func TestDecodeRejectsNilAndZeroType(t *testing.T) {
	var nilType *output.Type
	for _, ot := range []*output.Type{nilType, {}} {
		if v, err := ot.Decode(`{}`, "a"); !errors.Is(err, output.ErrInvalidType) || v != nil {
			t.Fatalf("Decode on %v: %v, %v", ot, v, err)
		}
	}
	if (&output.Type{}).GoType() != nil || nilType.ModelSchema() != nil {
		t.Fatal("zero Type has a Go type, or nil Type a model schema")
	}
}

func TestErrorGoString(t *testing.T) {
	var nilErr *output.Error
	if got := fmt.Sprintf("%#v", nilErr); got != "(*output.Error)(nil)" {
		t.Fatalf("nil: %s", got)
	}
	e := &output.Error{AgentID: "a", Reason: output.ReasonInvalidJSON}
	if got := fmt.Sprintf("%#v", e); got != `&output.Error{AgentID:"a", Reason:1, Err:<nil>}` {
		t.Fatalf("GoString = %s", got)
	}
}
