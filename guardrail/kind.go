package guardrail

import "fmt"

// Kind distinguishes input, output, and tool guardrails. It is an
// immutable value, usable in its zero state (which matches no listed kind).
type Kind uint8

// The kinds are named with a Kind prefix so they cannot collide with the
// guardrail contract types ([Input], [Output]) this package declares.
const (
	// KindInput identifies an input guardrail.
	KindInput Kind = iota + 1
	// KindOutput identifies an output guardrail.
	KindOutput
	// KindToolInput identifies a tool input guardrail.
	KindToolInput
	// KindToolOutput identifies a tool output guardrail.
	KindToolOutput
)

// String returns "input", "output", "tool input", or "tool output", or
// "GuardrailKind(n)" for any other value (the text predates this package and
// is kept so messages do not change).
func (k Kind) String() string {
	switch k {
	case KindInput:
		return "input"
	case KindOutput:
		return "output"
	case KindToolInput:
		return "tool input"
	case KindToolOutput:
		return "tool output"
	default:
		return fmt.Sprintf("GuardrailKind(%d)", uint8(k))
	}
}
