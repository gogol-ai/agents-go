package jsonobject

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// esc is a JSON backslash, written so the source holds no escape sequence.
const esc = "\x5c"

func TestDuplicateKey(t *testing.T) {
	many := func(dup bool) string {
		var sb strings.Builder
		sb.WriteString("{")
		for i := range 40 {
			fmt.Fprintf(&sb, `"k%d":%d,`, i, i)
		}
		if dup {
			sb.WriteString(`"k7":0`)
		} else {
			sb.WriteString(`"last":0`)
		}
		sb.WriteString("}")
		return sb.String()
	}
	for _, tc := range []struct {
		name string
		in   string
		loc  string // "" means no duplicate
	}{
		{"no keys", `{}`, ""},
		{"scalar", `1`, ""},
		{"distinct", `{"a":1,"b":{"a":2},"c":[{"a":3}]}`, ""},
		{"top level", `{"a":1,"a":2}`, "/a"},
		{"top level after others", `{"a":1,"b":2,"a":3}`, "/a"},
		{"nested", `{"config":{"danger":true,"danger":false}}`, "/config/danger"},
		{"repeated object", `{"config":{"danger":true},"config":{"safe":true}}`, "/config"},
		{"inside array", `{"list":[{"x":1},{"y":1,"y":2}]}`, "/list/1/y"},
		{"top-level array", `[1,[2,{"a":1,"a":1}]]`, "/1/1/a"},
		{"escaped", `{"a":1,"` + esc + `u0061":2}`, "/a"},
		{"escaped both", `{"` + esc + `n":1,"` + esc + `u000a":2}`, "/\n"},
		{"same key in siblings", `{"a":{"k":1},"b":{"k":2},"c":[{"k":1},{"k":2}]}`, ""},
		{"same key at different depths", `{"k":{"k":{"k":1}}}`, ""},
		{"key equal to a value", `{"a":"b","b":"a"}`, ""},
		{"case differs", `{"a":1,"A":2}`, ""},
		{"key after nested value", `{"a":{"b":1},"b":2,"a":3}`, "/a"},
		{"key after array value", `{"a":[1,"b"],"b":2}`, ""},
		{"slash in key", `{"a/b":1,"a/b":2}`, "/a~1b"},
		{"slash in path", `{"a":{"b":1,"b":2}}`, "/a/b"},
		{"tilde in key", `{"~":{"x~1":1,"x~1":2}}`, "/~0/x~01"},
		{"many keys", many(false), ""},
		{"many keys duplicate", many(true), "/k7"},
	} {
		if !json.Valid([]byte(tc.in)) {
			t.Fatalf("%s: test input is not valid JSON", tc.name)
		}
		loc, dup := duplicateKey([]byte(tc.in))
		if dup != (tc.loc != "") || loc != tc.loc {
			t.Errorf("%s: duplicateKey(%s) = %q, %v; want %q", tc.name, tc.in, loc, dup, tc.loc)
		}
	}
}

type dangerConfig struct {
	Danger bool `json:"danger,omitempty"`
	Safe   bool `json:"safe,omitempty"`
}

type dangerArgs struct {
	Config dangerConfig `json:"config"`
}

// TestDecodeRejectsDuplicateKeys is the reported bypass: the schema forbids
// danger: true, and the last "config" passes it, while encoding/json would
// decode both into the same struct.
func TestDecodeRejectsDuplicateKeys(t *testing.T) {
	const s = `{"type":"object","properties":{"config":{"type":"object",` +
		`"properties":{"danger":{"const":false},"safe":{"type":"boolean"}},"additionalProperties":false}},` +
		`"required":["config"],"additionalProperties":false}`
	v, err := Compile(subject, "danger", []byte(s))
	if err != nil {
		t.Fatal(err)
	}
	keys := NewKeyPlan(reflect.TypeFor[dangerArgs]())
	for _, raw := range []string{
		`{"config":{"danger":true},"config":{"safe":true}}`,
		`{"config":{"danger":true,"danger":false}}`,
		`{"config":{"safe":true},"` + esc + `u0063onfig":{"danger":true}}`,
	} {
		got, fail := Decode[dangerArgs](v, keys, []byte(raw), "arguments")
		if fail == nil {
			t.Errorf("%s: decoded %+v, want a failure", raw, got)
			continue
		}
		if fail.Reason != InvalidJSON {
			t.Errorf("%s: reason = %d, want InvalidJSON", raw, fail.Reason)
		}
		if !strings.Contains(fail.Cause.Error(), "repeated") || strings.Contains(fail.Cause.Error(), "true") {
			t.Errorf("%s: cause = %q", raw, fail.Cause)
		}
	}
	// The same keys in sibling objects are fine.
	if _, fail := Decode[map[string]dangerConfig](mustCompile(t, `{"type":"object"}`), nil,
		[]byte(`{"a":{"safe":true},"b":{"safe":true}}`), "arguments"); fail != nil {
		t.Errorf("siblings: %v", fail.Cause)
	}
}

func TestDuplicateKeyCause(t *testing.T) {
	v := mustCompile(t, `{"type":"object"}`)
	long := strings.Repeat("k", 100)
	_, fail := Decode[map[string]any](v, nil, []byte(`{"`+long+`":"SECRET","`+long+`":"SECRET"}`), "output")
	if fail == nil || fail.Reason != InvalidJSON {
		t.Fatalf("fail = %+v, want InvalidJSON", fail)
	}
	msg := fail.Cause.Error()
	if strings.Contains(msg, "SECRET") || strings.Contains(msg, long) || !strings.Contains(msg, "...") {
		t.Errorf("cause = %q, want a truncated location and no values", msg)
	}
}

func mustCompile(t *testing.T, s string) *jsonschema.Schema {
	t.Helper()
	v, err := Compile(subject, "x", []byte(s))
	if err != nil {
		t.Fatal(err)
	}
	return v
}
