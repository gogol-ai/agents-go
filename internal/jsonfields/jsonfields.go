// Package jsonfields enumerates the JSON-visible fields of a struct type for
// the SDK's strict decoder and schema generator, so that both agree on the
// field names. Embedded structs are flattened and the first field wins when
// JSON names collide; these rules follow the SDK's own decoder, not every
// detail of encoding/json's dominance rules.
package jsonfields

import (
	"reflect"
	"strings"
)

// Field is one JSON-visible field of a struct type.
type Field struct {
	Name string       // exact JSON object key
	Type reflect.Type // the field's Go type
	Path string       // Go path for error messages, e.g. "Outer.Inner.Field"
	Tag  reflect.StructTag

	OmitEmpty bool
	OmitZero  bool
	AsString  bool
}

// Of lists t's JSON-visible fields in declaration order, flattening
// untagged embedded structs as encoding/json does. Unexported and
// `json:"-"` fields are skipped; when two fields share a name, the first
// one wins. It is the single source of field names for strict decoding and
// schema generation.
func Of(t reflect.Type) []Field {
	var out []Field
	seen := map[string]bool{}
	appendFields(&out, seen, map[reflect.Type]bool{}, t, t.Name())
	return out
}

// appendFields adds t's fields. visiting holds the struct types on the
// current embedding path: a type that embeds itself, directly or through
// another embedded type, contributes its fields once, as in encoding/json.
// Types are removed on the way out, so a type embedded in two independent
// branches is still visited in each.
func appendFields(out *[]Field, seen map[string]bool, visiting map[reflect.Type]bool, t reflect.Type, prefix string) {
	if visiting[t] {
		return
	}
	visiting[t] = true
	defer delete(visiting, t)
	for i := range t.NumField() {
		f := t.Field(i)
		tag := f.Tag.Get("json")
		if tag == "-" {
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		if f.Anonymous && name == "" {
			ft := f.Type
			for ft.Kind() == reflect.Pointer {
				ft = ft.Elem()
			}
			if ft.Kind() == reflect.Struct {
				appendFields(out, seen, visiting, ft, prefix+"."+f.Name)
				continue
			}
		}
		if !f.IsExported() {
			continue
		}
		if name == "" {
			name = f.Name
		}
		if seen[name] {
			continue
		}
		seen[name] = true
		jf := Field{Name: name, Type: f.Type, Path: prefix + "." + f.Name, Tag: f.Tag}
		for _, o := range strings.Split(opts, ",") {
			switch o {
			case "omitempty":
				jf.OmitEmpty = true
			case "omitzero":
				jf.OmitZero = true
			case "string":
				jf.AsString = true
			}
		}
		*out = append(*out, jf)
	}
}
