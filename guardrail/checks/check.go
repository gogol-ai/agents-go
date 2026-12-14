package checks

import (
	"context"
	"fmt"
	"reflect"
	"sort"
	"strings"

	"github.com/gogol-ai/agents-go/guardrail"
)

// Check scans text for content an application wants to stop.
//
// Scan must honor ctx, must be safe for concurrent use, and must not keep
// text. It returns the findings in text, ordered by start and then end, or an
// error. Name identifies the check in findings and reports; it must match
// ^[a-zA-Z0-9_-]{1,64}$ and be unique among the checks of one guardrail, and
// must return the same value every time. Check is an extension point:
// implement it for application rules next to the built-in checks. An
// implementation is concurrent-safe and holds no resource the guardrail
// would have to release. A returned slice is read by the adapters and never
// modified or retained by them; the implementation may return a fresh slice
// per call or one it owns and does not change.
type Check interface {
	Name() string
	Scan(ctx context.Context, text string) ([]Finding, error)
}

// Finding is one match of a check. It locates the match and never contains
// the matched text. It is plain data, immutable once built, and its zero
// value is a valid empty finding.
type Finding struct {
	// Check is the name of the check that reported the finding.
	Check string
	// Kind says what was found, for example "email". Built-in kinds are
	// listed with each check.
	Kind string
	// Start and End are the byte offsets of the match in the scanned text:
	// Start inclusive, End exclusive, both on character boundaries.
	Start, End int
	// Path is the JSON Pointer of the argument the finding was made in,
	// for a finding of a [ToolInput] guardrail; it is empty otherwise.
	Path string
}

// Report is the diagnostic information of a guardrail built by this package.
// It is the Info of the guardrail's tripwire. An adapter builds a new Report
// for each evaluation and hands it to the tripwire; Findings is not shared
// with any check. Its zero value is a valid empty report, and its methods
// accept a nil *Report. Treat it as immutable once received; it is safe to
// read from several goroutines when nobody modifies it.
type Report struct {
	// Guardrail is the guardrail's name.
	Guardrail string
	// Findings are the findings of every check, ordered by Path, Start, and
	// End.
	Findings []Finding
}

// String summarizes the report by check and kind. It never contains scanned
// text.
func (r *Report) String() string {
	if r == nil {
		return "<nil>"
	}
	type key struct{ check, kind string }
	counts := map[key]int{}
	var keys []key
	for _, f := range r.Findings {
		k := key{f.Check, f.Kind}
		if counts[k] == 0 {
			keys = append(keys, k)
		}
		counts[k]++
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].check != keys[j].check {
			return keys[i].check < keys[j].check
		}
		return keys[i].kind < keys[j].kind
	})
	var b strings.Builder
	fmt.Fprintf(&b, "guardrail %q: %d finding(s)", r.Guardrail, len(r.Findings))
	for i, k := range keys {
		if i == 0 {
			b.WriteString(": ")
		} else {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%s/%s=%d", k.check, k.kind, counts[k])
	}
	return b.String()
}

// Kinds returns the distinct kinds of the report's findings, sorted.
func (r *Report) Kinds() []string {
	if r == nil {
		return nil
	}
	seen := map[string]struct{}{}
	var out []string
	for _, f := range r.Findings {
		if _, ok := seen[f.Kind]; !ok {
			seen[f.Kind] = struct{}{}
			out = append(out, f.Kind)
		}
	}
	sort.Strings(out)
	return out
}

const maxNameLen = 64

func invalid(format string, args ...any) error {
	return fmt.Errorf("guardrails: %w: %s", guardrail.ErrInvalid, fmt.Sprintf(format, args...))
}

// validateName applies the core's guardrail name rule to a check name or a
// finding kind.
func validateName(what, name string) error {
	if name == "" || len(name) > maxNameLen {
		return invalid("%s must be 1-%d characters", what, maxNameLen)
	}
	for _, r := range name {
		ok := r == '_' || r == '-' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
		if !ok {
			return invalid("%s %q may contain only letters, digits, '_' and '-'", what, truncate(name, maxNameLen))
		}
	}
	return nil
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}

// isNil reports whether c is nil or a typed nil pointer.
func isNil(c Check) bool {
	if c == nil {
		return true
	}
	v := reflect.ValueOf(c)
	switch v.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Func, reflect.Interface, reflect.Chan:
		return v.IsNil()
	}
	return false
}

// validateChecks checks the checks of one guardrail.
func validateChecks(checks []Check) error {
	if len(checks) == 0 {
		return invalid("at least one check is required")
	}
	seen := map[string]struct{}{}
	for i, c := range checks {
		if isNil(c) {
			return invalid("check %d is nil", i)
		}
		name := c.Name()
		if err := validateName("check name", name); err != nil {
			return err
		}
		if _, dup := seen[name]; dup {
			return invalid("duplicate check name %q", name)
		}
		seen[name] = struct{}{}
	}
	return nil
}

// sortFindings orders findings by Path, Start, and End, keeping the relative
// order of equal findings.
func sortFindings(fs []Finding) {
	sort.SliceStable(fs, func(i, j int) bool {
		a, b := fs[i], fs[j]
		if a.Path != b.Path {
			return a.Path < b.Path
		}
		if a.Start != b.Start {
			return a.Start < b.Start
		}
		return a.End < b.End
	})
}

// scan runs every check over text and returns their findings, with Check set
// to each check's name and Path to path.
func scan(ctx context.Context, checks []Check, text, path string) ([]Finding, error) {
	var out []Finding
	for _, c := range checks {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		name := c.Name()
		fs, err := c.Scan(ctx, text)
		if err != nil {
			return nil, fmt.Errorf("guardrails: check %q: %w", name, err)
		}
		for _, f := range fs {
			f.Check = name
			f.Path = path
			out = append(out, f)
		}
	}
	return out, nil
}
