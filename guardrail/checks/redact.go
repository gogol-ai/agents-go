package checks

import (
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

// Redact returns text with the span of every finding replaced by a mask
// naming the finding's kind, such as "[email]". Overlapping spans are merged
// and masked once, with the kind of the finding that starts first; empty
// spans are ignored and the rest of the text is unchanged.
//
// The findings must refer to text: a span outside it or not on character
// boundaries is an error: a plain error that matches no sentinel, and the
// returned text is empty. The findings slice and its elements are only read,
// never modified or retained, and the result is a new string, so Redact is
// safe to call concurrently on shared inputs. A nil or empty findings slice
// returns text unchanged. Findings of a [ToolInput] guardrail refer to the
// argument at their Path, not to the whole arguments.
func Redact(text string, findings []Finding) (string, error) {
	spans := make([]Finding, 0, len(findings))
	for _, f := range findings {
		if f.Start < 0 || f.End < f.Start || f.End > len(text) {
			return "", fmt.Errorf("guardrails: redact: span [%d,%d) is outside the text of %d bytes", f.Start, f.End, len(text))
		}
		if !boundary(text, f.Start) || !boundary(text, f.End) {
			return "", fmt.Errorf("guardrails: redact: span [%d,%d) is not on character boundaries", f.Start, f.End)
		}
		if f.Start < f.End {
			spans = append(spans, f)
		}
	}
	sort.SliceStable(spans, func(i, j int) bool {
		if spans[i].Start != spans[j].Start {
			return spans[i].Start < spans[j].Start
		}
		return spans[i].End > spans[j].End
	})
	var b strings.Builder
	pos := 0
	for i := 0; i < len(spans); {
		start, end, kind := spans[i].Start, spans[i].End, spans[i].Kind
		for i++; i < len(spans) && spans[i].Start < end; i++ {
			end = max(end, spans[i].End)
		}
		b.WriteString(text[pos:start])
		b.WriteString("[" + kind + "]")
		pos = end
	}
	b.WriteString(text[pos:])
	return b.String(), nil
}

func boundary(s string, i int) bool {
	return i == len(s) || utf8.RuneStart(s[i])
}
