// Package schema generates JSON Schema (Draft 2020-12) documents from Go
// struct types by reflection. The schemas follow the strict subset model
// providers accept: every property required, no additional properties.
// It has no external dependencies.
//
// Most applications never call it directly: tool.FunctionFor and
// output.TypeFor generate the schema of their Go type with it. Call [For] to
// look at the schema a type gets, or to adjust it and pass the result to
// tool.FunctionOf or output.TypeOf:
//
//	type Args struct {
//		City string `json:"city" jsonschema:"description=City name"`
//		Unit string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
//	}
//	raw, err := schema.For[Args]()
//
// The documentation of [For] lists how Go types map to JSON Schema, the keys
// of the `jsonschema` field tag, and the types generation refuses.
package schema

import (
	"bytes"
	"cmp"
	"encoding"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/gogol-ai/agents-go/internal/jsonfields"
)

var rawMessageType = reflect.TypeFor[json.RawMessage]()

// For generates a JSON Schema (Draft 2020-12) for the Go struct type T,
// or a pointer to one. The result describes exactly the JSON objects that
// tool.FunctionFor and output.TypeFor accept for T, and is the schema they
// use. Applications that need to adjust it can edit the result and pass it
// to tool.FunctionOf or output.TypeOf.
//
// The schema is deterministic and strict-compatible: properties follow Go
// field order, every property is required, and every struct object sets
// "additionalProperties": false. Field names and visibility follow
// encoding/json: JSON tag names, Go names when untagged, untagged embedded
// structs flattened, unexported and `json:"-"` fields omitted.
//
// Types map as follows: bool to boolean; integers to integer (unsigned with
// "minimum": 0); floats to number; strings, encoding.TextMarshaler types,
// and `json:",string"` fields to string; time.Time to a "date-time" string;
// []byte to a base64 string; slices to arrays; [N]T to arrays of exactly N
// items; map[string]V to an object of V; structs to nested objects;
// interfaces and json.RawMessage to {} (any value).
//
// A field also accepts null, and stays required, when its type is a
// pointer, slice, or map, or when it is tagged omitempty or omitzero. A
// model that omits such a value must send null.
//
// A field may carry a `jsonschema` tag of comma-separated key=value pairs:
// description (any field); enum, values separated by "|" (string, integer,
// number); minimum and maximum (integer, number); minLength, maxLength,
// pattern, and format (string). Write a comma inside a value as `\,`:
//
//	type Args struct {
//		City string `json:"city" jsonschema:"description=City\, country"`
//		Unit string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
//	}
//
// Recursive struct types are described with local references: the root as
// "#", any other recursive type under "$defs".
//
// Generation fails with an error matching [ErrGeneration] for a root
// that is not a struct; for channels, functions, complex numbers, unsafe
// pointers, uintptr, and maps with non-string keys; for types with custom
// JSON marshaling or unmarshaling other than time.Time; and for a malformed
// `jsonschema` tag or a tag key that does not apply to the field's type.
//
// The SDK does not check a provider's strict-mode subset: map and interface
// fields produce valid schemas that some providers reject in strict mode.
//
// Contract: For is a pure function of T. It keeps no state or cache, is safe
// for concurrent use (concurrent-safe), does not block and takes no context.
// Every call returns a new byte slice that the caller owns and may modify.
// Errors match [ErrGeneration] with [errors.Is] (see [OfType]); on error the
// result is nil.
func For[T any]() (json.RawMessage, error) {
	b, err := OfType(reflect.TypeFor[T]())
	if err != nil {
		return nil, fmt.Errorf("agents: %w", err)
	}
	return b, nil
}

var (
	timeType             = reflect.TypeFor[time.Time]()
	jsonMarshalerType    = reflect.TypeFor[json.Marshaler]()
	jsonUnmarshalerType  = reflect.TypeFor[json.Unmarshaler]()
	textMarshalerType    = reflect.TypeFor[encoding.TextMarshaler]()
	schemaKeywordOrder   = []string{"$ref", "type", "description", "enum", "format", "contentEncoding", "minimum", "maximum", "minLength", "maxLength", "pattern", "items", "minItems", "maxItems", "properties", "required", "additionalProperties", "anyOf", "$defs"}
	schemaKeywordIndexes = func() map[string]int {
		m := make(map[string]int, len(schemaKeywordOrder))
		for i, k := range schemaKeywordOrder {
			m[k] = i
		}
		return m
	}()
)

// OfType returns the compact schema bytes for t, like [For] for a type known
// only at run time. Errors wrap [ErrGeneration] and carry no "agents:"
// prefix, so callers add their own context.
//
// A nil t is an error matching [ErrGeneration], not a panic. A pointer type
// that contains itself, or a root that is not a struct, is such an error too.
// Like [For], OfType is a pure function of t: concurrent-safe, no shared
// state, and the returned bytes are owned by the caller.
func OfType(t reflect.Type) (json.RawMessage, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil type", ErrGeneration)
	}
	root := t
	seen := map[reflect.Type]bool{}
	for root.Kind() == reflect.Pointer {
		if seen[root] {
			return nil, fmt.Errorf("%w: type %s contains itself", ErrGeneration, t)
		}
		seen[root] = true
		root = root.Elem()
	}
	if root.Kind() != reflect.Struct || isSpecialType(root) {
		return nil, fmt.Errorf("%w: root type %s is not a struct", ErrGeneration, t)
	}
	g := &schemaGen{
		root:      root,
		recursive: map[reflect.Type]bool{},
		defName:   map[reflect.Type]string{},
		nameOwner: map[string]reflect.Type{},
		chain:     map[reflect.Type]bool{},
	}
	g.scan(root, map[reflect.Type]bool{}, map[reflect.Type]bool{})
	s, err := g.structSchema(root)
	if err != nil {
		return nil, err
	}
	if len(g.defs) > 0 {
		s["$defs"] = g.defs
	}
	var buf bytes.Buffer
	writeSchemaValue(&buf, s)
	return buf.Bytes(), nil
}

// schema is one JSON Schema object; keys are written in schemaKeywordOrder.
type schema map[string]any

// orderedObject is a JSON object written in insertion order, used for
// "properties" and "$defs".
type orderedObject []schemaMember

type schemaMember struct {
	key   string
	value schema
}

type schemaGen struct {
	root      reflect.Type
	recursive map[reflect.Type]bool // struct types that close a cycle
	defName   map[reflect.Type]string
	nameOwner map[string]reflect.Type
	defs      orderedObject
	// chain holds the pointer, slice, array and map types being walked
	// since the last struct, to reject container types that contain
	// themselves (type Tree map[string]Tree), which no struct reference
	// can break.
	chain map[reflect.Type]bool
}

// isSpecialType reports types handled before their kind: they are never
// walked into as structs.
func isSpecialType(t reflect.Type) bool {
	return t == rawMessageType || t == timeType || hasCustomJSON(t) || isTextMarshaler(t)
}

func hasCustomJSON(t reflect.Type) bool {
	p := reflect.PointerTo(t)
	return t.Implements(jsonMarshalerType) || p.Implements(jsonMarshalerType) ||
		t.Implements(jsonUnmarshalerType) || p.Implements(jsonUnmarshalerType)
}

func isTextMarshaler(t reflect.Type) bool {
	return t.Implements(textMarshalerType) || reflect.PointerTo(t).Implements(textMarshalerType)
}

// scan marks every struct type that is reached again while it is still
// being walked, so that emission can break each cycle with a reference.
func (g *schemaGen) scan(t reflect.Type, stack, done map[reflect.Type]bool) {
	seen := map[reflect.Type]bool{}
	for k := t.Kind(); k == reflect.Pointer || k == reflect.Slice || k == reflect.Array || k == reflect.Map; k = t.Kind() {
		if seen[t] {
			return // self-containing container; typeSchema reports it
		}
		seen[t] = true
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct || isSpecialType(t) {
		return
	}
	if stack[t] {
		g.recursive[t] = true
		return
	}
	if done[t] {
		return
	}
	stack[t] = true
	for _, f := range jsonfields.Of(t) {
		g.scan(f.Type, stack, done)
	}
	delete(stack, t)
	done[t] = true
}

// typeSchema returns the schema for a value of type t, at Go path path.
// Pointers are nullable.
func (g *schemaGen) typeSchema(t reflect.Type, path string) (schema, error) {
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Array, reflect.Map:
		if g.chain[t] {
			return nil, fmt.Errorf("%w: %s: type %s contains itself", ErrGeneration, path, t)
		}
		g.chain[t] = true
		defer delete(g.chain, t)
	}
	if t.Kind() == reflect.Pointer {
		s, err := g.typeSchema(t.Elem(), path)
		if err != nil {
			return nil, err
		}
		return nullable(s), nil
	}
	switch {
	case t == rawMessageType, t.Kind() == reflect.Interface:
		return schema{}, nil
	case t == timeType:
		return schema{"type": "string", "format": "date-time"}, nil
	case hasCustomJSON(t):
		return nil, fmt.Errorf("%w: %s: type %s has custom JSON marshaling", ErrGeneration, path, t)
	case isTextMarshaler(t):
		return schema{"type": "string"}, nil
	}
	switch t.Kind() {
	case reflect.Bool:
		return schema{"type": "boolean"}, nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return schema{"type": "integer"}, nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return schema{"type": "integer", "minimum": json.Number("0")}, nil
	case reflect.Float32, reflect.Float64:
		return schema{"type": "number"}, nil
	case reflect.String:
		return schema{"type": "string"}, nil
	case reflect.Slice:
		if t.Elem().Kind() == reflect.Uint8 {
			return schema{"type": "string", "contentEncoding": "base64"}, nil
		}
		list, err := g.typeSchema(t.Elem(), path+"[]")
		if err != nil {
			return nil, err
		}
		return schema{"type": "array", "items": list}, nil
	case reflect.Array:
		list, err := g.typeSchema(t.Elem(), path+"[]")
		if err != nil {
			return nil, err
		}
		n := json.Number(strconv.Itoa(t.Len()))
		return schema{"type": "array", "items": list, "minItems": n, "maxItems": n}, nil
	case reflect.Map:
		if t.Key().Kind() != reflect.String {
			return nil, fmt.Errorf("%w: %s: map key type %s is not a string", ErrGeneration, path, t.Key())
		}
		values, err := g.typeSchema(t.Elem(), path+"[]")
		if err != nil {
			return nil, err
		}
		return schema{"type": "object", "additionalProperties": values}, nil
	case reflect.Struct:
		outer := g.chain
		g.chain = map[reflect.Type]bool{}
		defer func() { g.chain = outer }()
		return g.structRef(t)
	default:
		return nil, fmt.Errorf("%w: %s: %s types are not supported", ErrGeneration, path, t.Kind())
	}
}

// structRef returns an inline schema for a non-recursive struct, or a
// reference for a recursive one, defining it under $defs on first use.
func (g *schemaGen) structRef(t reflect.Type) (schema, error) {
	if !g.recursive[t] {
		return g.structSchema(t)
	}
	if t == g.root {
		return schema{"$ref": "#"}, nil
	}
	name, ok := g.defName[t]
	if !ok {
		name = g.newDefName(t)
		g.defName[t] = name
		// Reserve the slot before walking the body, so that nested uses
		// produce a reference and $defs order follows first encounter.
		idx := len(g.defs)
		g.defs = append(g.defs, schemaMember{key: name})
		body, err := g.structSchema(t)
		if err != nil {
			return nil, err
		}
		g.defs[idx].value = body
	}
	return schema{"$ref": "#/$defs/" + name}, nil
}

func (g *schemaGen) newDefName(t reflect.Type) string {
	base := sanitizeDefName(t.Name())
	name := base
	for i := 2; ; i++ {
		if owner, taken := g.nameOwner[name]; !taken || owner == t {
			break
		}
		name = base + "_" + strconv.Itoa(i)
	}
	g.nameOwner[name] = t
	return name
}

func sanitizeDefName(name string) string {
	if name == "" {
		return "T"
	}
	var b strings.Builder
	for _, r := range name {
		if r == '_' || r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

// structSchema returns the strict object schema for struct type t.
func (g *schemaGen) structSchema(t reflect.Type) (schema, error) {
	fields := jsonfields.Of(t)
	props := make(orderedObject, 0, len(fields))
	required := make([]any, 0, len(fields))
	for _, f := range fields {
		s, err := g.fieldSchema(f)
		if err != nil {
			return nil, err
		}
		props = append(props, schemaMember{key: f.Name, value: s})
		required = append(required, f.Name)
	}
	return schema{
		"type":                 "object",
		"properties":           props,
		"required":             required,
		"additionalProperties": false,
	}, nil
}

// fieldSchema builds a field's schema: the base type's schema, then its
// `jsonschema` tag, then nullability.
func (g *schemaGen) fieldSchema(f jsonfields.Field) (schema, error) {
	base, pointers := f.Type, 0
	seenPtr := map[reflect.Type]bool{}
	for base.Kind() == reflect.Pointer {
		if seenPtr[base] {
			return nil, fmt.Errorf("%w: %s: type %s contains itself", ErrGeneration, f.Path, f.Type)
		}
		seenPtr[base] = true
		base = base.Elem()
		pointers++
	}
	var s schema
	if f.AsString && isStringOptionKind(base.Kind()) && !isSpecialType(base) {
		s = schema{"type": "string"}
	} else {
		var err error
		if s, err = g.typeSchema(base, f.Path); err != nil {
			return nil, err
		}
	}
	if err := applySchemaTag(s, f); err != nil {
		return nil, err
	}
	k := base.Kind()
	if pointers > 0 || k == reflect.Slice || k == reflect.Map || f.OmitEmpty || f.OmitZero {
		s = nullable(s)
	}
	return s, nil
}

// isStringOptionKind reports kinds that encoding/json's ",string" option
// applies to.
func isStringOptionKind(k reflect.Kind) bool {
	switch k {
	case reflect.Bool, reflect.String,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
		reflect.Float32, reflect.Float64:
		return true
	}
	return false
}

// nullable makes s also accept null. It is idempotent.
func nullable(s schema) schema {
	if len(s) == 0 {
		return s // {} already accepts null
	}
	switch typ := s["type"].(type) {
	case string:
		s["type"] = []any{typ, "null"}
		if enum, ok := s["enum"].([]any); ok {
			s["enum"] = append(enum, nil)
		}
		return s
	case []any:
		return s // already nullable
	}
	if anyOf, ok := s["anyOf"].([]any); ok && len(s) == 1 && len(anyOf) == 2 {
		if last, ok := anyOf[1].(schema); ok && last["type"] == "null" && len(last) == 1 {
			return s
		}
	}
	return schema{"anyOf": []any{s, schema{"type": "null"}}}
}

// applySchemaTag adds the field's `jsonschema` tag keys to s, which must not
// yet be nullable.
func applySchemaTag(s schema, f jsonfields.Field) error {
	tag, ok := f.Tag.Lookup("jsonschema")
	if !ok {
		return nil
	}
	fail := func(format string, args ...any) error {
		return fmt.Errorf("%w: field %s: jsonschema tag: %s", ErrGeneration, f.Path, fmt.Sprintf(format, args...))
	}
	if tag == "" {
		return fail("empty tag")
	}
	typ, _ := s["type"].(string)
	seen := map[string]bool{}
	for _, part := range splitSchemaTag(tag) {
		key, value, ok := strings.Cut(part, "=")
		if !ok {
			return fail("%q has no '='", part)
		}
		if seen[key] {
			return fail("repeated key %q", key)
		}
		seen[key] = true
		if value == "" {
			return fail("key %q has an empty value", key)
		}
		var allowed []string
		switch key {
		case "description":
		case "enum":
			allowed = []string{"string", "integer", "number"}
		case "minimum", "maximum":
			allowed = []string{"integer", "number"}
		case "minLength", "maxLength", "pattern", "format":
			allowed = []string{"string"}
		default:
			return fail("unknown key %q", key)
		}
		if allowed != nil && !slices.Contains(allowed, typ) {
			return fail("key %q does not apply to %s", key, describeSchemaType(typ))
		}
		switch key {
		case "description", "pattern", "format":
			s[key] = value
		case "enum":
			var values []any
			for _, v := range strings.Split(value, "|") {
				ev, err := parseSchemaScalar(typ, v)
				if err != nil {
					return fail("enum value %q: %v", v, err)
				}
				values = append(values, ev)
			}
			s[key] = values
		case "minimum", "maximum":
			n, err := parseSchemaScalar(typ, value)
			if err != nil {
				return fail("%s %q: %v", key, value, err)
			}
			s[key] = n
		case "minLength", "maxLength":
			if _, err := strconv.ParseUint(value, 10, 31); err != nil {
				return fail("%s %q is not a non-negative integer", key, value)
			}
			s[key] = json.Number(value)
		}
	}
	return nil
}

func describeSchemaType(typ string) string {
	if typ == "" {
		return "this field's schema"
	}
	return typ + " fields"
}

// splitSchemaTag splits a tag on commas, treating `\,` as a literal comma.
func splitSchemaTag(tag string) []string {
	var parts []string
	var cur strings.Builder
	for i := 0; i < len(tag); i++ {
		switch {
		case tag[i] == '\\' && i+1 < len(tag) && tag[i+1] == ',':
			cur.WriteByte(',')
			i++
		case tag[i] == ',':
			parts = append(parts, cur.String())
			cur.Reset()
		default:
			cur.WriteByte(tag[i])
		}
	}
	return append(parts, cur.String())
}

// parseSchemaScalar parses v as a value of JSON Schema type typ: a string,
// an integer, or a JSON number.
func parseSchemaScalar(typ, v string) (any, error) {
	switch typ {
	case "string":
		return v, nil
	case "integer":
		if _, err := strconv.ParseInt(v, 10, 64); err != nil {
			return nil, errors.New("not an integer")
		}
		return json.Number(v), nil
	default: // number
		var f float64
		if strings.TrimSpace(v) != v || json.Unmarshal([]byte(v), &f) != nil {
			return nil, errors.New("not a number")
		}
		return json.Number(v), nil
	}
}

// writeSchemaValue writes v as compact JSON. Schema objects are written in
// schemaKeywordOrder; orderedObject in insertion order.
func writeSchemaValue(buf *bytes.Buffer, v any) {
	switch v := v.(type) {
	case schema:
		keys := make([]string, 0, len(v))
		for k := range v {
			if _, ok := schemaKeywordIndexes[k]; !ok {
				panic("agents: schema generator produced unknown keyword " + k)
			}
			keys = append(keys, k)
		}
		slices.SortStableFunc(keys, func(a, b string) int {
			return cmp.Compare(schemaKeywordIndexes[a], schemaKeywordIndexes[b])
		})
		buf.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, k)
			buf.WriteByte(':')
			writeSchemaValue(buf, v[k])
		}
		buf.WriteByte('}')
	case orderedObject:
		buf.WriteByte('{')
		for i, m := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeJSONString(buf, m.key)
			buf.WriteByte(':')
			writeSchemaValue(buf, m.value)
		}
		buf.WriteByte('}')
	case []any:
		buf.WriteByte('[')
		for i, e := range v {
			if i > 0 {
				buf.WriteByte(',')
			}
			writeSchemaValue(buf, e)
		}
		buf.WriteByte(']')
	case json.Number:
		buf.WriteString(string(v))
	case string:
		writeJSONString(buf, v)
	case bool:
		buf.WriteString(strconv.FormatBool(v))
	case nil:
		buf.WriteString("null")
	default:
		panic(fmt.Sprintf("agents: schema generator produced unexpected value %T", v))
	}
}

func writeJSONString(buf *bytes.Buffer, s string) {
	b, _ := json.Marshal(s) // marshaling a string cannot fail
	buf.Write(b)
}
