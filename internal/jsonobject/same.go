package jsonobject

import (
	"bytes"
	"reflect"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// SameJSON reports whether a and b encode the same JSON value, ignoring
// whitespace and key order. Numbers compare by their literal text, so 1 and
// 1.0 differ and large integers keep every digit. Byte-identical inputs are
// the same even when they are not valid JSON; otherwise invalid JSON is
// never the same as anything, and so is JSON in which an object repeats a key
// (see duplicateKey): readers disagree about its value, and Decode rejects it.
func SameJSON(a, b []byte) bool {
	if bytes.Equal(a, b) {
		return true
	}
	va, errA := jsonschema.UnmarshalJSON(bytes.NewReader(a))
	vb, errB := jsonschema.UnmarshalJSON(bytes.NewReader(b))
	if errA != nil || errB != nil || !reflect.DeepEqual(va, vb) {
		return false
	}
	_, dupA := duplicateKey(a)
	_, dupB := duplicateKey(b)
	return !dupA && !dupB
}
