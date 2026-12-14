package checks_test

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"

	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/model"
)

// ownedCheck returns a slice it owns, the same one on every call, and counts
// scans. The adapters must neither modify nor keep it.
type ownedCheck struct {
	name string
	own  []checks.Finding
}

func (c *ownedCheck) Name() string { return c.name }
func (c *ownedCheck) Scan(context.Context, string) ([]checks.Finding, error) {
	return c.own, nil
}

func TestAdaptersDoNotModifyTheSliceOfACheck(t *testing.T) {
	own := []checks.Finding{
		{Kind: "k", Start: 5, End: 6}, // out of order on purpose: adapters sort their own copy
		{Kind: "k", Start: 1, End: 2},
	}
	want := append([]checks.Finding(nil), own...)
	c := &ownedCheck{name: "owned", own: own}
	g, err := checks.Input("g", []checks.Check{c})
	if err != nil {
		t.Fatal(err)
	}
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
	_, err = run(t, p, ag, "hello world")
	r := tripReport(t, err, guardrail.KindInput)
	if !reflect.DeepEqual(own, want) {
		t.Errorf("the check's slice was modified: %+v", own)
	}
	if len(r.Findings) != 2 || r.Findings[0].Start != 1 || r.Findings[0].Check != "owned" {
		t.Errorf("report = %+v", r.Findings)
	}
	// The report is the receiver's: changing it must not reach the check.
	r.Findings[0].Start = 99
	if !reflect.DeepEqual(own, want) {
		t.Error("the report shares memory with the check's slice")
	}
}

// The slice of checks is copied when the guardrail is built.
func TestCheckSliceIsCopied(t *testing.T) {
	re, _ := checks.NewRegex("re", "word", "hello")
	other, _ := checks.NewRegex("other", "word", "zzz")
	configured := []checks.Check{re}
	g, err := checks.Input("g", configured)
	if err != nil {
		t.Fatal(err)
	}
	configured[0] = other
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
	if _, err := run(t, p, ag, "hello"); err == nil {
		t.Error("the guardrail follows the caller's slice")
	}

	tg, err := checks.ToolOutput("t", checks.Reject, re)
	if err != nil || tg == nil {
		t.Fatal(err)
	}
}

func TestZeroValuesAreNotUsableChecks(t *testing.T) {
	zeros := map[string]checks.Check{
		"PII": &checks.PII{}, "Secrets": &checks.Secrets{}, "Regex": &checks.Regex{},
		"Length": &checks.Length{}, "URLs": &checks.URLs{},
	}
	for name, c := range zeros {
		if c.Name() != "" {
			t.Errorf("%s: zero value has the name %q", name, c.Name())
		}
		if _, err := checks.Input("g", []checks.Check{c}); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: Input accepted a zero check: %v", name, err)
		}
		if _, err := checks.Output("g", c); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: Output accepted a zero check: %v", name, err)
		}
		if _, err := checks.ToolInput("g", checks.Reject, c); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: ToolInput accepted a zero check: %v", name, err)
		}
	}
}

func TestNilChecksAndZeroReport(t *testing.T) {
	var typedNil *checks.PII
	for name, c := range map[string]checks.Check{"nil": nil, "typed nil": typedNil} {
		if _, err := checks.Input("g", []checks.Check{c}); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: Input = %v", name, err)
		}
		if _, err := checks.ToolOutput("g", checks.Tripwire, c); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("%s: ToolOutput = %v", name, err)
		}
	}
	if _, err := checks.ToolInput("g", checks.Action(0), mustPII(t)); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("zero Action: %v", err)
	}
	var nilReport *checks.Report
	if nilReport.String() != "<nil>" || nilReport.Kinds() != nil {
		t.Error("a nil *Report must be safe")
	}
	var zero checks.Report
	if zero.Kinds() != nil || !strings.Contains(zero.String(), "0 finding") {
		t.Errorf("zero Report: %q %v", zero.String(), zero.Kinds())
	}
}

func TestRedactDoesNotTouchItsInput(t *testing.T) {
	text := "my mail is ann@example.com and more"
	findings := []checks.Finding{
		{Kind: "b", Start: 20, End: 25}, {Kind: "a", Start: 11, End: 27}, {Kind: "empty", Start: 3, End: 3},
	}
	want := append([]checks.Finding(nil), findings...)
	got, err := checks.Redact(text, findings)
	if err != nil || got != "my mail is [a]and more" {
		t.Fatalf("Redact = %q, %v", got, err)
	}
	if !reflect.DeepEqual(findings, want) {
		t.Errorf("Redact reordered or changed its findings: %+v", findings)
	}
	if out, err := checks.Redact(text, nil); err != nil || out != text {
		t.Errorf("no findings: %q, %v", out, err)
	}
	out, err := checks.Redact(text, []checks.Finding{{Start: 0, End: 999}})
	if err == nil || out != "" || errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("invalid span: %q, %v; want an empty text and a plain error", out, err)
	}
}

type errCheck struct{ err error }

func (errCheck) Name() string { return "bad" }
func (c errCheck) Scan(context.Context, string) ([]checks.Finding, error) {
	return nil, c.err
}

type backendError struct{ code int }

func (e *backendError) Error() string { return "backend failed" }

// A check's own error, including a context error, is reachable with
// errors.Is and errors.As through the guardrail's wrapping.
func TestCheckErrorsAreReachable(t *testing.T) {
	sentinel := errors.New("sentinel")
	for name, tc := range map[string]struct {
		err   error
		check func(error) bool
	}{
		"sentinel": {sentinel, func(e error) bool { return errors.Is(e, sentinel) }},
		"type": {&backendError{7}, func(e error) bool {
			var be *backendError
			return errors.As(e, &be) && be.code == 7
		}},
		"canceled": {context.Canceled, func(e error) bool { return errors.Is(e, context.Canceled) }},
	} {
		g, err := checks.Input("g", []checks.Check{errCheck{tc.err}})
		if err != nil {
			t.Fatal(err)
		}
		ag, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
		p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
		_, err = run(t, p, ag, "hi")
		var gerr *guardrail.Error
		if err == nil || !errors.As(err, &gerr) || !tc.check(err) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

// One guardrail and its checks are used by many Runs at once; run with -race.
func TestSharedGuardrailAcrossRuns(t *testing.T) {
	g, err := checks.Input("g", []checks.Check{mustPII(t), mustSecrets(t)})
	if err != nil {
		t.Fatal(err)
	}
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p := &scripted{steps: map[string][]model.Response{"m": {text("ok")}}}
			input, trips := "plain", false
			if i%2 == 0 {
				input, trips = "mail ann@example.com", true
			}
			_, err := run(t, p, ag, input)
			var trip *guardrail.TripwireError
			if got := errors.As(err, &trip); got != trips {
				t.Errorf("run %d: tripped = %v, err = %v", i, got, err)
			}
		}()
	}
	wg.Wait()
}

// The built-in checks scan one shared text from many goroutines and give
// every caller its own slice.
func TestChecksAreConcurrentSafe(t *testing.T) {
	configured := []checks.Check{mustPII(t), mustSecrets(t)}
	re, _ := checks.NewRegex("re", "word", "hello")
	ln, _ := checks.NewLength("len", 0, 10)
	urls, _ := checks.NewURLs("urls")
	configured = append(configured, re, ln, urls)
	text := "hello ann@example.com ftp://x.example/a " + awsKey
	var wg sync.WaitGroup
	for _, c := range configured {
		first, err := c.Scan(context.Background(), text)
		if err != nil {
			t.Fatal(err)
		}
		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				got, err := c.Scan(context.Background(), text)
				if err != nil || !reflect.DeepEqual(got, first) {
					t.Errorf("%s: %+v, %v; want %+v", c.Name(), got, err, first)
				}
				for i := range got { // each caller owns its slice
					got[i].Start = -1
				}
			}()
		}
	}
	wg.Wait()
}
