package jsonobject

import (
	"encoding/json"
	"errors"
	"reflect"

	"github.com/gogol-ai/agents-go/internal/jsonfields"
)

// Compatible reports whether a JSON object can decode into t.
func Compatible(t reflect.Type) bool {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	switch t.Kind() {
	case reflect.Struct, reflect.Interface:
		return true
	case reflect.Map:
		return t.Key().Kind() == reflect.String
	default:
		return false
	}
}

// KeyPlan records, for a Go type, which JSON object keys decode into it
// exactly. It is built once per tool by reflection; checking arguments
// against it uses no reflection.
type KeyPlan struct {
	// fields maps exact JSON names to the plan of each field's type. It is
	// non-nil only for structs.
	fields map[string]*KeyPlan
	// elem is the plan for map values and slice/array elements.
	elem *KeyPlan
}

var rawMessageType = reflect.TypeFor[json.RawMessage]()

// NewKeyPlan builds the plan for t.
func NewKeyPlan(t reflect.Type) *KeyPlan {
	return buildKeyPlan(t, map[reflect.Type]*KeyPlan{})
}

// buildKeyPlan returns nil for types whose contents need no key checks.
func buildKeyPlan(t reflect.Type, seen map[reflect.Type]*KeyPlan) *KeyPlan {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if p, ok := seen[t]; ok {
		return p // recursive type: reuse the plan under construction
	}
	switch {
	case t == rawMessageType:
		return nil
	case t.Kind() == reflect.Struct:
		p := &KeyPlan{fields: map[string]*KeyPlan{}}
		seen[t] = p
		addStructFields(p, t, seen)
		return p
	case t.Kind() == reflect.Map, t.Kind() == reflect.Slice, t.Kind() == reflect.Array:
		p := &KeyPlan{}
		seen[t] = p
		p.elem = buildKeyPlan(t.Elem(), seen)
		if p.elem == nil {
			delete(seen, t)
			return nil
		}
		return p
	default:
		return nil
	}
}

// addStructFields adds t's JSON-visible fields.
func addStructFields(p *KeyPlan, t reflect.Type, seen map[reflect.Type]*KeyPlan) {
	for _, f := range jsonfields.Of(t) {
		p.fields[f.Name] = buildKeyPlan(f.Type, seen)
	}
}

// Check walks a parsed JSON value (as produced by jsonschema.UnmarshalJSON)
// and rejects object keys that are not exact field names.
func (p *KeyPlan) Check(v any) error {
	if p == nil {
		return nil
	}
	switch v := v.(type) {
	case map[string]any:
		for k, child := range v {
			var next *KeyPlan
			if p.fields != nil {
				fp, ok := p.fields[k]
				if !ok {
					return errors.New("an object key does not exactly match a field name of the input type")
				}
				next = fp
			} else {
				next = p.elem
			}
			if err := next.Check(child); err != nil {
				return err
			}
		}
	case []any:
		for _, child := range v {
			if err := p.elem.Check(child); err != nil {
				return err
			}
		}
	}
	return nil
}
