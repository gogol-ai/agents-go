package jsonobject

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// dupFrame is one open object or array of the duplicate-key scan.
type dupFrame struct {
	object  bool
	wantKey bool                // object: the next string token is a key
	key     string              // object: the key whose value is being read
	keys    map[string]struct{} // object: keys seen
	index   int                 // array: index of the element being read
}

// add records k and reports whether it was new.
func (f *dupFrame) add(k string) bool {
	if _, ok := f.keys[k]; ok {
		return false
	}
	if f.keys == nil {
		f.keys = make(map[string]struct{})
	}
	f.keys[k] = struct{}{}
	return true
}

// duplicateKey reports whether the JSON text b holds an object, at any
// depth, that repeats a key, and if so the location of the repeated member
// as a JSON Pointer (RFC 6901) of keys and array indexes ("/a/0/b", with
// "~" and "/" in keys written "~0" and "~1"). Keys
// compare exactly as decoded, after unescaping, so "a" and "\u0061" are the
// same key. b must be valid JSON; for invalid JSON the result is
// unspecified. It makes one streaming pass and keeps only the keys of the
// objects currently open.
//
// encoding/json and the schema validator both let the last of repeated keys
// win, but encoding/json decodes a repeated object into the same struct
// again without zeroing it, so a value can carry fields the validated
// object did not have. Rejecting repeated keys makes every reader agree.
func duplicateKey(b []byte) (string, bool) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var stack []dupFrame
	// startValue marks the start of a value in the innermost container.
	startValue := func() {
		if n := len(stack); n > 0 {
			if top := &stack[n-1]; top.object {
				top.wantKey = true
			} else {
				top.index++
			}
		}
	}
	for {
		tok, err := dec.Token()
		if err != nil {
			return "", false // end of input (or invalid JSON)
		}
		if d, ok := tok.(json.Delim); ok {
			switch d {
			case '{':
				startValue()
				stack = append(stack, dupFrame{object: true, wantKey: true})
			case '[':
				startValue()
				stack = append(stack, dupFrame{index: -1})
			default: // '}' or ']'
				// Clear the closed frame so its keys can be collected now.
				n := len(stack) - 1
				stack[n] = dupFrame{}
				stack = stack[:n]
			}
			continue
		}
		if n := len(stack); n > 0 && stack[n-1].object && stack[n-1].wantKey {
			top := &stack[n-1]
			k, _ := tok.(string)
			top.wantKey = false
			top.key = k
			if !top.add(k) {
				return dupPath(stack), true
			}
			continue
		}
		startValue()
	}
}

// pointerEscaper escapes a key as a JSON Pointer reference token.
var pointerEscaper = strings.NewReplacer("~", "~0", "/", "~1")

// dupPath renders the location of the innermost frame's current member.
func dupPath(stack []dupFrame) string {
	var sb strings.Builder
	for _, f := range stack {
		sb.WriteByte('/')
		if f.object {
			sb.WriteString(pointerEscaper.Replace(f.key))
		} else {
			sb.WriteString(strconv.Itoa(f.index))
		}
	}
	return sb.String()
}
