package jsonobject

import (
	"encoding/json"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// refDuplicateKey is an independent reference for duplicateKey: a recursive
// descent over the decoder's tokens that keeps a set per object on the Go
// stack. It reports the first repeated member in document order.
func refDuplicateKey(b []byte) (string, bool) {
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.UseNumber()
	loc, dup, err := refValue(dec, "")
	if err != nil {
		return "", false
	}
	return loc, dup
}

func refValue(dec *json.Decoder, path string) (string, bool, error) {
	tok, err := dec.Token()
	if err != nil {
		return "", false, err
	}
	switch tok {
	case json.Delim('{'):
		seen := map[string]bool{}
		for dec.More() {
			kt, err := dec.Token()
			if err != nil {
				return "", false, err
			}
			k := kt.(string)
			p := path + "/" + strings.ReplaceAll(strings.ReplaceAll(k, "~", "~0"), "/", "~1")
			if seen[k] {
				return p, true, nil
			}
			seen[k] = true
			if loc, dup, err := refValue(dec, p); dup || err != nil {
				return loc, dup, err
			}
		}
		_, err = dec.Token() // '}'
		return "", false, err
	case json.Delim('['):
		for i := 0; dec.More(); i++ {
			if loc, dup, err := refValue(dec, path+"/"+strconv.Itoa(i)); dup || err != nil {
				return loc, dup, err
			}
		}
		_, err = dec.Token() // ']'
		return "", false, err
	}
	return "", false, nil
}

// FuzzDuplicateKey checks duplicateKey against the reference on valid JSON,
// and that a text without repeated keys decodes to the same value as its
// re-encoding (so no reader can see anything else).
func FuzzDuplicateKey(f *testing.F) {
	for _, s := range []string{
		`{}`, `[]`, `1`, `"x"`, `null`,
		`{"a":1,"a":2}`,
		`{"config":{"danger":true},"config":{"safe":true}}`,
		`{"list":[{"x":1},{"y":1,"y":2}]}`,
		`[1,[2,{"a":1,"a":1}]]`,
		`{"a":1,"\u0061":2}`,
		`{"a/b":1,"a/b":2}`,
		`{"~":{"x~1":1,"x~1":2}}`,
		`{"a":{"k":1},"b":{"k":2},"c":[{"k":1},{"k":2}]}`,
		`{"a":{"b":1},"b":2,"a":3}`,
		`{"a":[1,"b"],"b":2}`,
		`{"a":"b","b":"a"}`,
	} {
		f.Add([]byte(s))
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		if !json.Valid(b) {
			return
		}
		loc, dup := duplicateKey(b)
		wantLoc, wantDup := refDuplicateKey(b)
		if dup != wantDup || loc != wantLoc {
			t.Fatalf("duplicateKey(%q) = %q, %v; reference %q, %v", b, loc, dup, wantLoc, wantDup)
		}
		if dup {
			return
		}
		v, err := decodeNumbers(b)
		if err != nil {
			t.Fatal(err)
		}
		re, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if w, err := decodeNumbers(re); err != nil || !reflect.DeepEqual(v, w) {
			t.Fatalf("%q: re-encoding changed the value", b)
		}
	})
}

// decodeNumbers decodes b keeping numbers as their literal text.
func decodeNumbers(b []byte) (any, error) {
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.UseNumber()
	var v any
	err := dec.Decode(&v)
	return v, err
}
