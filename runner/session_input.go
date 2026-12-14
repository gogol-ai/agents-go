package runner

import (
	"context"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
)

// SessionInputData is what a [SessionInputFilter] receives. It and
// everything it references belong to the filter alone: History and Input are
// independent deep copies that it may change and keep, with no effect on the
// Session or the Run. It needs no synchronization.
type SessionInputData struct {
	// ExecutionInfo identifies the root execution that is about to start:
	// Agent is the starting Agent and Depth is 0.
	runinfo.ExecutionInfo
	// History is the Session's loaded history after the session limit
	// ([WithSessionLimit]), in stored order. It is an independent copy.
	History []items.Item
	// Input is an independent copy of the Run's new user item. It is given
	// for information: the Run always sends and commits its own user item
	// after the history the filter returns.
	Input items.Item
}

// SessionInputFilter decides which history a Session-backed Run starts from.
// It returns the items that precede the Run's new user item. See
// [WithSessionInputFilter]. The returned slice is deep-copied by the Runner
// when the filter returns, so the filter may reuse or change what it
// returned afterwards without effect on the Run. The filter is called on the
// Run's goroutine with the Run's context, and concurrently by concurrent
// Runs of a shared Runner, so it must be safe for that; it should return
// promptly when ctx is done.
type SessionInputFilter func(ctx context.Context, in SessionInputData) ([]items.Item, error)

// limitHistory returns the latest n items of a valid history, without the
// tool results whose calls are not among them, so the result is valid too:
// every call of a valid history has exactly one later result, so a call
// within the window keeps its result and only results can lose their call.
// The result may share storage with items.
func limitHistory(list []items.Item, n int) []items.Item {
	if n >= len(list) {
		return list
	}
	window := list[len(list)-n:]
	calls := make(map[string]struct{})
	orphans := 0
	for _, it := range window {
		switch it.Kind {
		case items.ItemToolCall:
			calls[it.ToolCall.ID] = struct{}{}
		case items.ItemToolResult:
			if _, ok := calls[it.ToolResult.CallID]; !ok {
				orphans++
			}
		}
	}
	if orphans == 0 {
		return window
	}
	out := make([]items.Item, 0, len(window)-orphans)
	for _, it := range window {
		if it.Kind == items.ItemToolResult {
			if _, ok := calls[it.ToolResult.CallID]; !ok {
				continue
			}
		}
		out = append(out, it)
	}
	return out
}

// sessionStart returns the history a Session-backed Run starts from: loaded
// (a validated, independent snapshot of the complete stored history) after
// the Runner's session limit and input filter. state is the fresh root
// state, holding only the Run's user item. registry is the complete
// history's call registry; calls that only the filter's result contains are
// added to it, so every call ID of the store and of the request counts as
// used.
func (r *executor) sessionStart(ctx context.Context, state *runState, loaded []items.Item, registry map[string]*invocationRecord) ([]items.Item, error) {
	if r.sessionLimit > 0 {
		loaded = limitHistory(loaded, r.sessionLimit)
	}
	if r.sessionFilter == nil {
		return loaded, nil
	}
	in := SessionInputData{
		ExecutionInfo: state.execInfo(state.current),
		History:       items.Clone(loaded),
		Input:         items.Clone(state.items[:1])[0],
	}
	out, err := callRecovered(func() ([]items.Item, error) { return r.sessionFilter(ctx, in) })
	if cerr := cancelled(ctx, "during session input filter"); cerr != nil {
		return nil, cerr
	}
	if err != nil {
		return nil, &SessionInputFilterError{Err: panicCause(err)}
	}
	out = items.Clone(out)
	added, err := validateHistory(out, ErrSessionInputFilter, "filtered history ")
	if err != nil {
		return nil, &SessionInputFilterError{Err: err}
	}
	for id, rec := range added {
		if _, ok := registry[id]; !ok {
			registry[id] = rec
		}
	}
	return out, nil
}
