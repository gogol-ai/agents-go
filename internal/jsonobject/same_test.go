package jsonobject

import "testing"

func TestSameJSON(t *testing.T) {
	for _, tc := range []struct {
		name string
		a, b string
		want bool
	}{
		{"identical", `{"a":1,"b":[true,null]}`, `{"a":1,"b":[true,null]}`, true},
		{"key order", `{"a":1,"b":2}`, `{"b":2,"a":1}`, true},
		{"whitespace", `{"a": [1, 2]}`, "{\n\t\"a\":[1,2]\n}", true},
		{"number literal", `{"n":1}`, `{"n":1.0}`, false},
		{"array order", `[1,2]`, `[2,1]`, false},
		{"large integers", `12345678901234567890`, `12345678901234567891`, false},
		{"same invalid bytes", `{"a":`, `{"a":`, true},
		{"different invalid bytes", `{"a":`, `{"b":`, false},
		{"invalid and valid", `{"a":`, `{"a":1}`, false},
		{"duplicate key and its last value", `{"a":1,"a":2}`, `{"a":2}`, false},
		{"last value and duplicate key", `{"a":2}`, `{"a":1,"a":2}`, false},
		{"nested duplicate", `{"c":{"d":true},"c":{"s":true}}`, `{"c":{"s":true}}`, false},
		{"duplicates reordered", `{"a":1,"a":2}`, `{"a":1, "a":2}`, false},
		{"same duplicate bytes", `{"a":1,"a":2}`, `{"a":1,"a":2}`, true},
		{"same key in siblings", `{"x":{"k":1},"y":{"k":1}}`, `{"y":{"k":1},"x":{"k":1}}`, true},
	} {
		if got := SameJSON([]byte(tc.a), []byte(tc.b)); got != tc.want {
			t.Errorf("%s: SameJSON(%s, %s) = %v, want %v", tc.name, tc.a, tc.b, got, tc.want)
		}
	}
}
