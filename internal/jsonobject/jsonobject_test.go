package jsonobject

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

type args struct {
	City string `json:"city"`
	N    int    `json:"n"`
}

var subject = Subject{Label: "tool", Resource: "tools", Sentinel: errors.New("invalid")}

const schema = `{"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"}},"required":["city"]}`

func compile(t *testing.T) *jsonschema.Schema {
	t.Helper()
	v, err := Compile(subject, "t", []byte(schema))
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestCompatible(t *testing.T) {
	for typ, want := range map[reflect.Type]bool{
		reflect.TypeFor[args]():           true,
		reflect.TypeFor[*args]():          true,
		reflect.TypeFor[map[string]int](): true,
		reflect.TypeFor[map[int]int]():    false,
		reflect.TypeFor[string]():         false,
		reflect.TypeFor[[]args]():         false,
	} {
		if got := Compatible(typ); got != want {
			t.Errorf("Compatible(%v) = %v, want %v", typ, got, want)
		}
	}
}

func TestCompileRejectsBadSchemas(t *testing.T) {
	for name, s := range map[string]string{
		"not json":     `{`,
		"not object":   `{"type":"string"}`,
		"remote $ref":  `{"type":"object","properties":{"a":{"$ref":"https://example.com/x.json"}}}`,
		"relative ref": `{"type":"object","properties":{"a":{"$ref":"other.json"}}}`,
	} {
		if _, err := Compile(subject, "t", []byte(s)); !errors.Is(err, subject.Sentinel) {
			t.Errorf("%s: err = %v, want the sentinel", name, err)
		}
	}
}

func TestDecode(t *testing.T) {
	v := compile(t)
	keys := NewKeyPlan(reflect.TypeFor[args]())
	cases := []struct {
		name string
		raw  string
		want Reason // 0 means success
	}{
		{"ok", `{"city":"Oslo","n":2}`, 0},
		{"syntax", `{"city":`, InvalidJSON},
		{"not an object", `[1]`, InvalidJSON},
		{"schema", `{"n":2}`, SchemaViolation},
		{"case-insensitive key", `{"city":"Oslo","N":2}`, DecodeFailure},
		{"unknown field", `{"city":"Oslo","extra":1}`, DecodeFailure},
	}
	for _, c := range cases {
		got, fail := Decode[args](v, keys, []byte(c.raw), "arguments")
		switch {
		case c.want == 0 && fail != nil:
			t.Errorf("%s: %v", c.name, fail.Cause)
		case c.want == 0 && got != (args{City: "Oslo", N: 2}):
			t.Errorf("%s: got %+v", c.name, got)
		case c.want != 0 && (fail == nil || fail.Reason != c.want):
			t.Errorf("%s: fail = %+v, want reason %d", c.name, fail, c.want)
		}
	}
}

func TestCausesDoNotEchoValues(t *testing.T) {
	v := compile(t)
	_, fail := Decode[args](v, NewKeyPlan(reflect.TypeFor[args]()), []byte(`{"city":"SECRET-VALUE","n":"SECRET-NUMBER"}`), "arguments")
	if fail == nil {
		t.Fatal("expected a failure")
	}
	for _, s := range []string{"SECRET-VALUE", "SECRET-NUMBER"} {
		if strings.Contains(fail.Cause.Error(), s) {
			t.Errorf("cause echoes %q: %v", s, fail.Cause)
		}
	}
}
