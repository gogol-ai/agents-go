package checks

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
)

type fakeCheck struct {
	name string
	fs   []Finding
	err  error
}

func (c *fakeCheck) Name() string { return c.name }
func (c *fakeCheck) Scan(context.Context, string) ([]Finding, error) {
	return c.fs, c.err
}

func TestReportStringHasNoText(t *testing.T) {
	text := "contact alice@example.com now"
	r := &Report{Guardrail: "g", Findings: []Finding{
		{Check: "pii", Kind: "email", Start: 8, End: 25},
		{Check: "pii", Kind: "email", Start: 8, End: 25},
		{Check: "sec", Kind: "jwt", Start: 0, End: 3},
	}}
	s := r.String()
	if strings.Contains(s, "alice") || strings.Contains(s, text[8:25]) {
		t.Fatalf("report string leaks text: %s", s)
	}
	want := `guardrail "g": 3 finding(s): pii/email=2, sec/jwt=1`
	if s != want {
		t.Fatalf("String() = %q, want %q", s, want)
	}
	if got := r.Kinds(); len(got) != 2 || got[0] != "email" || got[1] != "jwt" {
		t.Fatalf("Kinds() = %v", got)
	}
	var nilReport *Report
	if nilReport.String() != "<nil>" || nilReport.Kinds() != nil {
		t.Fatal("nil report")
	}
}

func TestValidateName(t *testing.T) {
	for _, name := range []string{"", strings.Repeat("a", 65), "a b", "é", "x/y"} {
		err := validateName("check name", name)
		if !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("validateName(%q) = %v, want ErrInvalidGuardrail", name, err)
		}
	}
	for _, name := range []string{"a", "A-b_9", strings.Repeat("z", 64)} {
		if err := validateName("check name", name); err != nil {
			t.Errorf("validateName(%q) = %v", name, err)
		}
	}
}

func TestValidateChecks(t *testing.T) {
	var typedNil *fakeCheck
	cases := map[string][]Check{
		"none":      nil,
		"nil":       {nil},
		"typed nil": {typedNil},
		"bad name":  {&fakeCheck{name: "a b"}},
		"duplicate": {&fakeCheck{name: "a"}, &fakeCheck{name: "a"}},
	}
	for name, checks := range cases {
		if err := validateChecks(checks); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	if err := validateChecks([]Check{&fakeCheck{name: "a"}, &fakeCheck{name: "b"}}); err != nil {
		t.Fatal(err)
	}
}

func TestScanSetsCheckAndPath(t *testing.T) {
	c := &fakeCheck{name: "real", fs: []Finding{{Check: "spoofed", Kind: "k", Start: 1, End: 2}}}
	fs, err := scan(context.Background(), []Check{c}, "abc", "/x")
	if err != nil {
		t.Fatal(err)
	}
	if len(fs) != 1 || fs[0].Check != "real" || fs[0].Path != "/x" {
		t.Fatalf("findings = %+v", fs)
	}
	boom := errors.New("boom")
	if _, err := scan(context.Background(), []Check{&fakeCheck{name: "e", err: boom}}, "", ""); !errors.Is(err, boom) {
		t.Fatalf("err = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := scan(ctx, []Check{c}, "", ""); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestSortFindings(t *testing.T) {
	fs := []Finding{{Path: "/b", Start: 0, End: 1}, {Path: "/a", Start: 5, End: 9}, {Path: "/a", Start: 5, End: 6}, {Path: "/a", Start: 1, End: 2}}
	sortFindings(fs)
	want := []Finding{{Path: "/a", Start: 1, End: 2}, {Path: "/a", Start: 5, End: 6}, {Path: "/a", Start: 5, End: 9}, {Path: "/b", Start: 0, End: 1}}
	for i := range want {
		if fs[i] != want[i] {
			t.Fatalf("sorted = %+v", fs)
		}
	}
}

func TestRedact(t *testing.T) {
	text := "mail me at a@b.co"
	got, err := Redact(text, []Finding{{Kind: "email", Start: 11, End: 17}})
	if err != nil || got != "mail me at [email]" {
		t.Fatalf("Redact = %q, %v", got, err)
	}
	// Overlapping spans merge, adjacent spans do not, empty spans are ignored.
	got, err = Redact("0123456789", []Finding{
		{Kind: "b", Start: 3, End: 6}, {Kind: "a", Start: 1, End: 4}, {Kind: "c", Start: 6, End: 8}, {Kind: "e", Start: 9, End: 9},
	})
	if err != nil || got != "0[a][c]89" {
		t.Fatalf("Redact overlap = %q, %v", got, err)
	}
	for _, f := range []Finding{{Start: -1, End: 1}, {Start: 2, End: 1}, {Start: 0, End: 99}} {
		if _, err := Redact("abc", []Finding{f}); err == nil {
			t.Errorf("Redact(%+v) succeeded", f)
		}
	}
	if _, err := Redact("é", []Finding{{Start: 1, End: 2}}); err == nil {
		t.Error("Redact inside a character succeeded")
	}
	if got, _ := Redact("abc", nil); got != "abc" {
		t.Fatalf("Redact(nil) = %q", got)
	}
}
