package runner

import (
	"context"
	"encoding/json"
	"net"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/tool"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

// roundTripSchema generates and compiles the schema of T.
func roundTripSchema[T any](t *testing.T) (string, *jsonschema.Schema) {
	t.Helper()
	b, err := schema.For[T]()
	if err != nil {
		t.Fatalf("schema.For: %v", err)
	}
	v, err := jsonobject.Compile(jsonobject.Subject{Label: "output type", Resource: "outputs", Sentinel: output.ErrInvalidType}, "test", b)
	if err != nil {
		t.Fatalf("compile %s: %v", b, err)
	}
	return string(b), v
}

// schemaValidates reports whether the JSON document doc satisfies v.
func schemaValidates(t *testing.T, v *jsonschema.Schema, doc string) bool {
	t.Helper()
	inst, err := jsonschema.UnmarshalJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("parse %s: %v", doc, err)
	}
	return v.Validate(inst) == nil
}

type rtInner struct {
	Label string   `json:"label"`
	Tags  []string `json:"tags"`
}

type rtValue struct {
	Name    string             `json:"name"`
	Score   float64            `json:"score"`
	Count   uint16             `json:"count"`
	Ptr     *int               `json:"ptr"`
	NilPtr  *rtInner           `json:"nil_ptr"`
	Inner   rtInner            `json:"inner"`
	List    []rtInner          `json:"list"`
	NilList []int              `json:"nil_list"`
	Map     map[string]rtInner `json:"map"`
	NilMap  map[string]int     `json:"nil_map"`
	Fixed   [2]bool            `json:"fixed"`
	When    time.Time          `json:"when"`
	Raw     []byte             `json:"raw"`
	IP      net.IP             `json:"ip"`
	Any     any                `json:"any"`
	Quoted  int64              `json:"quoted,string"`
	Tree    rtTree             `json:"tree"`
	rtFlat
}

type rtFlat struct {
	City  string `json:"city"`
	Count int    `json:"count"`
}

type rtTree struct {
	Name     string   `json:"name"`
	Children []rtTree `json:"children"`
}

func TestSchemaForRoundTrip(t *testing.T) {
	_, v := roundTripSchema[rtValue](t)
	keys := jsonobject.NewKeyPlan(reflect.TypeFor[rtValue]())
	seven := 7
	values := []rtValue{
		{},
		{
			Name: "n", Score: 1.5, Count: 3, Ptr: &seven,
			Inner:  rtInner{Label: "i", Tags: []string{"a"}},
			List:   []rtInner{{Label: "x"}, {Label: "y", Tags: []string{}}},
			Map:    map[string]rtInner{"k": {Label: "v"}},
			Fixed:  [2]bool{true, false},
			When:   time.Date(2026, 11, 15, 12, 0, 0, 0, time.UTC),
			Raw:    []byte{0, 1, 2},
			IP:     net.ParseIP("192.0.2.1"),
			Any:    map[string]any{"z": []any{1.0, "s"}},
			Quoted: 42,
			Tree:   rtTree{Name: "r", Children: []rtTree{{Name: "c"}}},
			// rtFlat.Count is shadowed by the outer "count" field.
			rtFlat: rtFlat{City: "Paris"},
		},
	}
	for i, in := range values {
		raw, err := json.Marshal(in)
		if err != nil {
			t.Fatal(err)
		}
		if !schemaValidates(t, v, string(raw)) {
			t.Fatalf("value %d does not validate: %s", i, raw)
		}
		out, fail := jsonobject.Decode[rtValue](v, keys, raw, "output")
		if fail != nil {
			t.Fatalf("value %d does not decode: %v", i, fail.Cause)
		}
		if !reflect.DeepEqual(out, in) {
			t.Fatalf("value %d round trip:\n got %+v\nwant %+v", i, out, in)
		}
	}
}

type embedsItself struct {
	*embedsItself        //nolint:unused // the self-embedding is what the test exercises
	Value         string `json:"value"`
}

// A struct that embeds itself must not hang schema generation or the strict
// decoder's key plan.
func TestSchemaForSelfEmbeddingStruct(t *testing.T) {
	b, err := schema.For[embedsItself]()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"value"`) {
		t.Fatalf("schema = %s", b)
	}
	if _, err := tool.FunctionFor("t", "d", func(context.Context, embedsItself) (string, error) { return "", nil }); err != nil {
		t.Fatal(err)
	}
}
