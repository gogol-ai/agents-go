package checks

import (
	"context"
	"regexp"
)

// detector finds candidates of one kind with a linear-time regular
// expression and keeps those its validator accepts.
type detector struct {
	kind string
	re   *regexp.Regexp
	// group selects the submatch the finding covers; 0 is the whole match.
	group int
	// valid, if not nil, decides whether text[start:end] is a real match
	// and may shorten it, returning the end of the finding.
	valid func(text string, start, end int) (int, bool)
}

func (d detector) find(text string, out []Finding) []Finding {
	for _, m := range d.re.FindAllStringSubmatchIndex(text, -1) {
		start, end := m[2*d.group], m[2*d.group+1]
		if start < 0 || start == end {
			continue
		}
		if d.valid != nil {
			var ok bool
			if end, ok = d.valid(text, start, end); !ok {
				continue
			}
		}
		out = append(out, Finding{Kind: d.kind, Start: start, End: end})
	}
	return out
}

// runDetectors scans text with each detector and returns the findings in
// span order.
func runDetectors(ctx context.Context, name, text string, ds []detector) ([]Finding, error) {
	var out []Finding
	for _, d := range ds {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		out = d.find(text, out)
	}
	for i := range out {
		out[i].Check = name
	}
	sortFindings(out)
	return out, nil
}

func isAlnum(b byte) bool {
	return b >= '0' && b <= '9' || b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z'
}

// standalone reports whether text[start:end] is not glued to letters or
// digits on either side.
func standalone(text string, start, end int) bool {
	return (start == 0 || !isAlnum(text[start-1])) && (end == len(text) || !isAlnum(text[end]))
}

// accept adapts a yes/no validator.
func accept(f func(text string, start, end int) bool) func(string, int, int) (int, bool) {
	return func(text string, start, end int) (int, bool) { return end, f(text, start, end) }
}

func digitsOf(s string) []byte {
	var d []byte
	for i := 0; i < len(s); i++ {
		if s[i] >= '0' && s[i] <= '9' {
			d = append(d, s[i])
		}
	}
	return d
}
