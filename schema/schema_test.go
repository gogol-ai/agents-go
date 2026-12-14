package schema

import (
	"bytes"
	"encoding/json"
	"errors"
	"math/big"
	"reflect"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// mustSchema generates and compiles the schema for T, failing the test on
// any error.
// compileSchema compiles a generated schema with the validator the tool layer
// uses, so tests check that the output is a valid Draft 2020-12 schema.
func compileSchema(schema []byte) (*jsonschema.Schema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(schema))
	if err != nil {
		return nil, err
	}
	c := jsonschema.NewCompiler()
	c.DefaultDraft(jsonschema.Draft2020)
	const loc = "https://agents-go.invalid/schema/test.json"
	if err := c.AddResource(loc, doc); err != nil {
		return nil, err
	}
	return c.Compile(loc)
}

func mustSchema[T any](t *testing.T) (string, *jsonschema.Schema) {
	t.Helper()
	b, err := For[T]()
	if err != nil {
		t.Fatalf("For: %v", err)
	}
	v, err := compileSchema(b)
	if err != nil {
		t.Fatalf("compile %s: %v", b, err)
	}
	return string(b), v
}

// validates reports whether the JSON document doc satisfies v.
func validates(t *testing.T, v *jsonschema.Schema, doc string) bool {
	t.Helper()
	inst, err := jsonschema.UnmarshalJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("parse %s: %v", doc, err)
	}
	return v.Validate(inst) == nil
}

func assertSchemaGenErr(t *testing.T, err error, wantSubstr string) {
	t.Helper()
	if !errors.Is(err, ErrGeneration) {
		t.Fatalf("err = %v, want ErrGeneration", err)
	}
	if !strings.HasPrefix(err.Error(), "agents: ") {
		t.Fatalf("err %q lacks agents: prefix", err)
	}
	if wantSubstr != "" && !strings.Contains(err.Error(), wantSubstr) {
		t.Fatalf("err %q does not contain %q", err, wantSubstr)
	}
}

type flatArgs struct {
	City  string `json:"city"`
	Count int    `json:"count"`
}

func TestSchemaForFlatGolden(t *testing.T) {
	got, _ := mustSchema[flatArgs](t)
	want := `{"type":"object","properties":{"city":{"type":"string"},"count":{"type":"integer"}},"required":["city","count"],"additionalProperties":false}`
	if got != want {
		t.Fatalf("schema:\n got %s\nwant %s", got, want)
	}
	again, _ := For[flatArgs]()
	if string(again) != got {
		t.Fatal("repeated generation is not byte-identical")
	}
	ptr, _ := For[*flatArgs]()
	if string(ptr) != got {
		t.Fatalf("pointer root differs: %s", ptr)
	}
}

func TestSchemaForNonStructRoots(t *testing.T) {
	cases := map[string]func() (json.RawMessage, error){
		"map":       For[map[string]any],
		"slice":     For[[]flatArgs],
		"int":       For[int],
		"interface": For[any],
		"time":      For[time.Time],
	}
	for name, gen := range cases {
		t.Run(name, func(t *testing.T) {
			b, err := gen()
			if b != nil {
				t.Fatalf("schema = %s, want nil", b)
			}
			assertSchemaGenErr(t, err, "is not a struct")
		})
	}
}

type textID struct{ v string }

func (id textID) MarshalText() ([]byte, error) { return []byte(id.v), nil }

type mappingArgs struct {
	B   bool            `json:"b"`
	I   int64           `json:"i"`
	U   uint32          `json:"u"`
	F   float32         `json:"f"`
	S   string          `json:"s"`
	Raw []byte          `json:"raw"`
	L   []string        `json:"l"`
	A   [3]int          `json:"a"`
	M   map[string]bool `json:"m"`
	N   flatArgs        `json:"n"`
	T   time.Time       `json:"t"`
	ID  textID          `json:"id"`
	J   json.RawMessage `json:"j"`
	X   any             `json:"x"`
	Q   int             `json:"q,string"`
}

func TestSchemaForTypeMapping(t *testing.T) {
	got, _ := mustSchema[mappingArgs](t)
	var doc struct {
		Properties map[string]json.RawMessage `json:"properties"`
		Required   []string                   `json:"required"`
		Additional *bool                      `json:"additionalProperties"`
	}
	if err := json.Unmarshal([]byte(got), &doc); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"b":   `{"type":"boolean"}`,
		"i":   `{"type":"integer"}`,
		"u":   `{"type":"integer","minimum":0}`,
		"f":   `{"type":"number"}`,
		"s":   `{"type":"string"}`,
		"raw": `{"type":["string","null"],"contentEncoding":"base64"}`,
		"l":   `{"type":["array","null"],"items":{"type":"string"}}`,
		"a":   `{"type":"array","items":{"type":"integer"},"minItems":3,"maxItems":3}`,
		"m":   `{"type":["object","null"],"additionalProperties":{"type":"boolean"}}`,
		"n":   `{"type":"object","properties":{"city":{"type":"string"},"count":{"type":"integer"}},"required":["city","count"],"additionalProperties":false}`,
		"t":   `{"type":"string","format":"date-time"}`,
		"id":  `{"type":"string"}`,
		"j":   `{}`,
		"x":   `{}`,
		"q":   `{"type":"string"}`,
	}
	for name, w := range want {
		if g := string(doc.Properties[name]); g != w {
			t.Errorf("property %s:\n got %s\nwant %s", name, g, w)
		}
	}
	wantReq := []string{"b", "i", "u", "f", "s", "raw", "l", "a", "m", "n", "t", "id", "j", "x", "q"}
	if !reflect.DeepEqual(doc.Required, wantReq) {
		t.Errorf("required = %v", doc.Required)
	}
	if doc.Additional == nil || *doc.Additional {
		t.Error("additionalProperties is not false")
	}
}

type badChan struct {
	C chan int `json:"c"`
}
type badFunc struct {
	Cb func() `json:"cb"`
}
type badComplex struct {
	Z complex128
}
type badUnsafe struct {
	P unsafe.Pointer
}
type badUintptr struct {
	P uintptr
}
type badMapKey struct {
	M map[int]string
}
type badMarshaler struct {
	N *big.Int `json:"n"`
}

type onlyUnmarshaler struct{}

func (*onlyUnmarshaler) UnmarshalJSON([]byte) error { return nil }

type badUnmarshaler struct {
	U onlyUnmarshaler
}
type badNested struct {
	Inner struct {
		Items []badChan `json:"items"`
	} `json:"inner"`
}

func TestSchemaForUnsupportedTypes(t *testing.T) {
	cases := map[string]struct {
		gen  func() (json.RawMessage, error)
		want string
	}{
		"chan":         {For[badChan], "badChan.C"},
		"func":         {For[badFunc], "badFunc.Cb: func"},
		"complex":      {For[badComplex], "badComplex.Z"},
		"unsafe":       {For[badUnsafe], "badUnsafe.P"},
		"uintptr":      {For[badUintptr], "badUintptr.P"},
		"mapKey":       {For[badMapKey], "map key type int"},
		"marshaler":    {For[badMarshaler], "custom JSON marshaling"},
		"unmarshaler":  {For[badUnmarshaler], "badUnmarshaler.U"},
		"nestedInList": {For[badNested], "badChan.C"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := c.gen()
			assertSchemaGenErr(t, err, c.want)
		})
	}
}

type nullArgs struct {
	Ptr   *string           `json:"ptr"`
	PP    **int             `json:"pp"`
	Slice []int             `json:"slice"`
	Map   map[string]string `json:"map"`
	Empty string            `json:"empty,omitempty"`
	Zero  int               `json:"zero,omitzero"`
	Enum  *string           `json:"enum" jsonschema:"enum=a|b"`
	Plain string            `json:"plain"`
	Any   any               `json:"any,omitempty"`
	Ref   *nullNode         `json:"ref"`
	Items []*int            `json:"items"`
}

type nullNode struct {
	Next *nullNode `json:"next"`
	Leaf *leafNode `json:"leaf"`
}

type leafNode struct {
	Up *nullNode `json:"up"`
}

func TestSchemaForNullability(t *testing.T) {
	got, v := mustSchema[nullArgs](t)
	for _, frag := range []string{
		`"ptr":{"type":["string","null"]}`,
		`"pp":{"type":["integer","null"]}`,
		`"slice":{"type":["array","null"],"items":{"type":"integer"}}`,
		`"map":{"type":["object","null"],"additionalProperties":{"type":"string"}}`,
		`"empty":{"type":["string","null"]}`,
		`"zero":{"type":["integer","null"]}`,
		`"enum":{"type":["string","null"],"enum":["a","b",null]}`,
		`"plain":{"type":"string"}`,
		`"any":{}`,
		`"items":{"type":["array","null"],"items":{"type":["integer","null"]}}`,
	} {
		if !strings.Contains(got, frag) {
			t.Errorf("schema lacks %s\n%s", frag, got)
		}
	}
	base := `{"ptr":null,"pp":null,"slice":null,"map":null,"empty":null,"zero":null,"enum":null,"plain":"x","any":null,"ref":null,"items":[1,null]}`
	if !validates(t, v, base) {
		t.Fatalf("nulls rejected: %s", got)
	}
	if validates(t, v, strings.Replace(base, `"plain":"x"`, `"plain":null`, 1)) {
		t.Fatal("null accepted for a plain string field")
	}
	if validates(t, v, strings.Replace(base, `"enum":null`, `"enum":"c"`, 1)) {
		t.Fatal("value outside enum accepted")
	}
	if validates(t, v, strings.Replace(base, `"ptr":null,`, ``, 1)) {
		t.Fatal("missing nullable field accepted; it must stay required")
	}
}

func TestSchemaForNullableRef(t *testing.T) {
	got, v := mustSchema[nullNode](t)
	want := `{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]},"leaf":{"type":["object","null"],"properties":{"up":{"anyOf":[{"$ref":"#"},{"type":"null"}]}},"required":["up"],"additionalProperties":false}},"required":["next","leaf"],"additionalProperties":false}`
	if got != want {
		t.Fatalf("schema:\n got %s\nwant %s", got, want)
	}
	if !validates(t, v, `{"next":{"next":null,"leaf":null},"leaf":{"up":{"next":null,"leaf":null}}}`) {
		t.Fatal("valid recursive value rejected")
	}
	if validates(t, v, `{"next":{"next":null},"leaf":null}`) {
		t.Fatal("recursive value missing a required key accepted")
	}
}

type tagArgs struct {
	Desc    bool    `json:"desc" jsonschema:"description=Use metric\\, please"`
	Unit    string  `json:"unit" jsonschema:"description=Unit,enum=celsius|fahrenheit"`
	Level   int     `json:"level" jsonschema:"enum=1|2|3,minimum=1,maximum=3"`
	Ratio   float64 `json:"ratio" jsonschema:"enum=0.5|1e3,minimum=-1.5,maximum=2"`
	Name    string  `json:"name" jsonschema:"minLength=1,maxLength=10,pattern=^[a-z]+$"`
	Email   *string `json:"email" jsonschema:"format=email"`
	Count   uint    `json:"count" jsonschema:"maximum=5"`
	Strings []int   `json:"strings" jsonschema:"description=List"`
	Quoted  int     `json:"quoted,string" jsonschema:"pattern=^[0-9]+$"`
}

func TestSchemaForTags(t *testing.T) {
	got, v := mustSchema[tagArgs](t)
	for _, frag := range []string{
		`"desc":{"type":"boolean","description":"Use metric, please"}`,
		`"unit":{"type":"string","description":"Unit","enum":["celsius","fahrenheit"]}`,
		`"level":{"type":"integer","enum":[1,2,3],"minimum":1,"maximum":3}`,
		`"ratio":{"type":"number","enum":[0.5,1e3],"minimum":-1.5,"maximum":2}`,
		`"name":{"type":"string","minLength":1,"maxLength":10,"pattern":"^[a-z]+$"}`,
		`"email":{"type":["string","null"],"format":"email"}`,
		`"count":{"type":"integer","minimum":0,"maximum":5}`,
		`"strings":{"type":["array","null"],"description":"List","items":{"type":"integer"}}`,
		`"quoted":{"type":"string","pattern":"^[0-9]+$"}`,
	} {
		if !strings.Contains(got, frag) {
			t.Errorf("schema lacks %s\n%s", frag, got)
		}
	}
	ok := `{"desc":true,"unit":"celsius","level":2,"ratio":0.5,"name":"abc","email":null,"count":5,"strings":null,"quoted":"12"}`
	if !validates(t, v, ok) {
		t.Fatal("valid value rejected")
	}
	for _, bad := range []string{
		strings.Replace(ok, `"name":"abc"`, `"name":"ABC"`, 1),
		strings.Replace(ok, `"level":2`, `"level":4`, 1),
		strings.Replace(ok, `"count":5`, `"count":6`, 1),
	} {
		if validates(t, v, bad) {
			t.Errorf("constraint not enforced: %s", bad)
		}
	}
}

type (
	tagEmpty struct {
		A string `jsonschema:""`
	}
	tagUnknown struct {
		A string `jsonschema:"title=City"`
	}
	tagRepeated struct {
		A string `jsonschema:"description=a,description=b"`
	}
	tagNoEquals struct {
		A string `jsonschema:"description"`
	}
	tagEmptyValue struct {
		A string `jsonschema:"description="`
	}
	tagBoolMinimum struct {
		A bool `jsonschema:"minimum=0"`
	}
	tagStringMinimum struct {
		A string `jsonschema:"minimum=0"`
	}
	tagIntPattern struct {
		A int `jsonschema:"pattern=x"`
	}
	tagObjectEnum struct {
		A flatArgs `jsonschema:"enum=a"`
	}
	tagMinLength struct {
		A string `jsonschema:"minLength=-1"`
	}
	tagEnumType struct {
		A int `jsonschema:"enum=1|two"`
	}
	tagFloatEnum struct {
		A int `jsonschema:"enum=1.5"`
	}
	tagNumberHex struct {
		A float64 `jsonschema:"minimum=0x10"`
	}
	tagBadPattern struct {
		A string `jsonschema:"pattern=[a-"`
	}
)

func TestSchemaForTagErrors(t *testing.T) {
	cases := map[string]struct {
		gen  func() (json.RawMessage, error)
		want string
	}{
		"empty":         {For[tagEmpty], "tagEmpty.A: jsonschema tag: empty tag"},
		"unknown":       {For[tagUnknown], `tagUnknown.A: jsonschema tag: unknown key "title"`},
		"repeated":      {For[tagRepeated], `repeated key "description"`},
		"noEquals":      {For[tagNoEquals], `has no '='`},
		"emptyValue":    {For[tagEmptyValue], `empty value`},
		"boolMinimum":   {For[tagBoolMinimum], `"minimum" does not apply to boolean fields`},
		"stringMinimum": {For[tagStringMinimum], `does not apply to string fields`},
		"intPattern":    {For[tagIntPattern], `does not apply to integer fields`},
		"objectEnum":    {For[tagObjectEnum], `does not apply to object fields`},
		"minLength":     {For[tagMinLength], `not a non-negative integer`},
		"enumType":      {For[tagEnumType], `enum value "two": not an integer`},
		"floatEnum":     {For[tagFloatEnum], `not an integer`},
		"numberHex":     {For[tagNumberHex], `not a number`},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := c.gen()
			assertSchemaGenErr(t, err, c.want)
		})
	}
	// An invalid pattern is caught when the generated schema is compiled.
	b, err := For[tagBadPattern]()
	if err != nil {
		t.Fatalf("For: %v", err)
	}
	if _, err := compileSchema(b); err == nil {
		t.Fatal("invalid pattern compiled")
	}
}

type treeNode struct {
	Name     string     `json:"name"`
	Children []treeNode `json:"children"`
}

type mutualRoot struct {
	A mutualA `json:"a"`
}
type mutualA struct {
	B *mutualB `json:"b"`
}
type mutualB struct {
	A []mutualA `json:"a"`
}

func TestSchemaForRecursion(t *testing.T) {
	t.Run("self", func(t *testing.T) {
		got, v := mustSchema[treeNode](t)
		want := `{"type":"object","properties":{"name":{"type":"string"},"children":{"type":["array","null"],"items":{"$ref":"#"}}},"required":["name","children"],"additionalProperties":false}`
		if got != want {
			t.Fatalf("schema:\n got %s\nwant %s", got, want)
		}
		if !validates(t, v, `{"name":"r","children":[{"name":"c","children":null}]}`) {
			t.Fatal("valid tree rejected")
		}
		if validates(t, v, `{"name":"r","children":[{"name":"c"}]}`) {
			t.Fatal("child missing a required key accepted")
		}
	})
	t.Run("mutual", func(t *testing.T) {
		got, v := mustSchema[mutualRoot](t)
		want := `{"type":"object","properties":{"a":{"$ref":"#/$defs/mutualA"}},"required":["a"],"additionalProperties":false,"$defs":{"mutualA":{"type":"object","properties":{"b":{"type":["object","null"],"properties":{"a":{"type":["array","null"],"items":{"$ref":"#/$defs/mutualA"}}},"required":["a"],"additionalProperties":false}},"required":["b"],"additionalProperties":false}}}`
		if got != want {
			t.Fatalf("schema:\n got %s\nwant %s", got, want)
		}
		if !validates(t, v, `{"a":{"b":{"a":[{"b":null}]}}}`) {
			t.Fatal("valid value rejected")
		}
	})
	t.Run("nameCollision", func(t *testing.T) {
		type node struct {
			Next *node `json:"next"`
		}
		first := reflect.TypeFor[node]()
		second := func() reflect.Type {
			type node struct {
				Prev *node `json:"prev"`
			}
			return reflect.TypeFor[node]()
		}()
		if first.Name() != second.Name() {
			t.Fatal("test setup: names differ")
		}
		root := reflect.StructOf([]reflect.StructField{
			{Name: "X", Type: first, Tag: `json:"x"`},
			{Name: "Y", Type: second, Tag: `json:"y"`},
		})
		b, err := OfType(root)
		if err != nil {
			t.Fatal(err)
		}
		got := string(b)
		for _, frag := range []string{`"x":{"$ref":"#/$defs/node"}`, `"y":{"$ref":"#/$defs/node_2"}`, `"$defs":{"node":`, `"node_2":`} {
			if !strings.Contains(got, frag) {
				t.Errorf("schema lacks %s\n%s", frag, got)
			}
		}
		if _, err := compileSchema(b); err != nil {
			t.Fatal(err)
		}
		again, _ := OfType(root)
		if !bytes.Equal(again, b) {
			t.Fatal("not deterministic")
		}
	})
}

func TestOfTypeNil(t *testing.T) {
	var value any
	_, err := OfType(reflect.TypeOf(value))
	if !errors.Is(err, ErrGeneration) {
		t.Fatalf("OfType(nil) error = %v, want ErrGeneration", err)
	}
}

type selfMap map[string]selfMap
type selfSlice []selfSlice
type selfPtr *selfPtr

func TestSchemaForSelfContainingContainers(t *testing.T) {
	type viaMap struct {
		Data selfMap `json:"data"`
	}
	type viaSlice struct {
		Data selfSlice `json:"data"`
	}
	type viaPtr struct {
		Data selfPtr `json:"data"`
	}
	for name, typ := range map[string]reflect.Type{
		"map": reflect.TypeFor[viaMap](), "slice": reflect.TypeFor[viaSlice](), "pointer": reflect.TypeFor[viaPtr](),
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := OfType(typ); !errors.Is(err, ErrGeneration) {
				t.Fatalf("error = %v, want ErrGeneration", err)
			}
		})
	}
}

type containerNode struct {
	Kids map[string]containerNode `json:"kids"`
	List []*containerNode         `json:"list"`
}

func TestSchemaForRecursiveStructThroughContainers(t *testing.T) {
	if _, err := OfType(reflect.TypeFor[containerNode]()); err != nil {
		t.Fatal(err)
	}
}

func TestOfTypeRecursiveRootPointer(t *testing.T) {
	_, err := OfType(reflect.TypeFor[selfPtr]())
	if !errors.Is(err, ErrGeneration) {
		t.Fatalf("got %v, want ErrGeneration", err)
	}
}
