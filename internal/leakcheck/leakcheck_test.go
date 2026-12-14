package leakcheck

import (
	"strings"
	"testing"
)

func stack(id int, top, created, file string) string {
	return "goroutine " + string(rune('0'+id)) + " [select]:\n" + top + "\n\t/x/y.go:1 +0x1\n" +
		"created by " + created + " in goroutine 1\n\t" + file + " +0x2"
}

func TestParse(t *testing.T) {
	sdk := stack(1, "main.wait()", module+".(*Runner).executeConcurrent", "/r/tool_executor.go:200")
	mcp := stack(2, "main.wait()", module+"/mcp.(*Client).readLoop", "/r/mcp/client.go:50")
	test := stack(3, "main.wait()", module+".TestSomething", "/r/runner_test.go:10")
	testHelper := stack(4, "main.wait()", module+".startHelper", "/r/runner_test.go:20")
	http := stack(5, "net/http.(*Transport).dial()", "net/http.(*Transport).queueForDial", "/go/net/http/transport.go:1")
	other := stack(6, "main.wait()", module+"-other/pkg.Start", "/o/pkg.go:1")
	prefix := stack(7, "main.wait()", module+"x.Start", "/o/x.go:1")
	noCreator := "goroutine 8 [running]:\nmain.main()\n\t/x/main.go:1 +0x1"

	tests := []struct {
		name  string
		input []string
		want  []string
	}{
		{"empty dump", nil, nil},
		{"SDK root package", []string{sdk}, []string{sdk}},
		{"SDK subpackage", []string{mcp}, []string{mcp}},
		{"test function", []string{test}, nil},
		{"test helper in a test file", []string{testHelper}, nil},
		{"standard library", []string{http}, nil},
		{"module sharing the prefix after a dash", []string{other}, nil},
		{"module sharing the prefix without a separator", []string{prefix}, nil},
		{"goroutine with no creator", []string{noCreator}, nil},
		{"several leaks among others", []string{noCreator, sdk, http, test, mcp}, []string{sdk, mcp}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Parse(strings.Join(tc.input, "\n\n"))
			if strings.Join(got, "|") != strings.Join(tc.want, "|") {
				t.Fatalf("Parse = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestParseOnLiveDump(t *testing.T) {
	if got := Goroutines(); len(got) != 0 {
		t.Fatalf("unexpected SDK goroutines in this package's test: %q", got)
	}
	if !strings.Contains(snapshot(), "TestParseOnLiveDump") {
		t.Fatal("snapshot lost the calling goroutine")
	}
}
