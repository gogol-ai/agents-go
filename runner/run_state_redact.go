package runner

import (
	"fmt"
	"log/slog"

	"github.com/gogol-ai/agents-go/internal/errfmt"
)

// A RunState holds the Run's full history and its pending arguments, and
// must not reach a log. These methods make the usual ways of printing one
// show a summary without content: fmt verbs (%v, %+v, %#v, %s) and a
// structured logger given the state as an attribute. String and GoString
// have value receivers, so fmt covers a state passed as a value or as a
// pointer and prints a nil pointer itself. LogValue has a pointer receiver
// to handle a nil pointer: a RunState value given to slog is printed by the
// text handler as the summary and by the JSON handler as an empty object,
// never as content. They do not affect
// [RunState.MarshalJSON], which writes the whole state for storage.
//
// The guarantee ends where the state is no longer the printed value itself;
// see the documentation of [RunState].

// String returns a one-line summary of the state: the Agent's name, the
// counters, and how many calls wait for a decision. It never includes
// history, arguments, or reasons. The Agent's name is included, so it should
// not carry sensitive data such as a user's address.
func (s RunState) String() string {
	pending, decided := 0, 0
	for _, c := range s.pending.calls {
		if c.status != callNeedsApproval {
			continue
		}
		pending++
		if c.decision != nil {
			decided++
		}
	}
	return fmt.Sprintf("runner.RunState(agent %q, %d items, %d turns, %d tool calls, %d model attempts, %d of %d pending calls decided, consumed %t)",
		errfmt.Truncate(s.cp.Agent, errfmt.MaxKindInError), len(s.items), s.cp.Turns, s.cp.ToolCalls, s.cp.ModelAttempts, decided, pending, s.consumed)
}

// GoString returns the same summary for the %#v verb.
func (s RunState) GoString() string { return s.String() }

// LogValue implements [slog.LogValuer]: a logger given the state logs its
// summary, not the JSON form of the state. A nil state logs as
// "runner.RunState(nil)".
func (s *RunState) LogValue() slog.Value {
	if s == nil {
		return slog.StringValue("runner.RunState(nil)")
	}
	return slog.StringValue(s.String())
}
