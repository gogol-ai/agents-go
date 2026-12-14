package tool

import (
	"context"

	"github.com/gogol-ai/agents-go/internal/callctx"
	"github.com/gogol-ai/agents-go/runinfo"
)

// CallInfo is the information of the function tool call whose handler is
// running: which Run, which execution of it, and which call.
type CallInfo struct {
	// RunID is the ID of the Run the call belongs to.
	RunID runinfo.RunID
	// ExecutionID is the ID of the execution that made the call: "" for the
	// root execution.
	ExecutionID runinfo.ExecutionID
	// CallID is the call's ID, as the model returned it.
	CallID string
	// Execution describes the Agent and execution of the call; its RunID and
	// ExecutionID equal the fields above.
	Execution runinfo.ExecutionInfo
}

// Key returns the call's idempotency key: the Run ID, a colon, the execution
// ID, a colon, and the call ID verbatim. Neither ID contains a colon and both
// have a fixed format (the execution ID is empty or 32 characters), so the
// key is unambiguous for any call ID. The encoding is a stable contract: it
// does not depend on the process or the Go version, and stays the same
// across compatible SDK versions.
//
// The key is unique among the calls of one actual execution of the Run tree
// (up to a negligible chance of a hash collision in execution IDs). For a
// call recorded in a paused state (runner.RunState), it is the same when the
// call runs after a resume from any copy of that state, on any worker, so a
// tool can deduplicate its side effect by it across a takeover.
//
// Keys of calls produced again carry no meaning across executions: calls
// the model returns after a resume, and every call inside an AgentTool
// execution that runs again, may get different keys for the same operation,
// or the key of a different earlier call (a model may reuse a call ID, and
// the execution ID of a nested execution is deterministic). Neither equal
// nor different keys of such calls prove anything about the business
// operation. An operation that must happen once, whichever model call
// requests it, needs a domain key of its own. The SDK does not make tool
// execution exactly-once.
func (c CallInfo) Key() string {
	return string(c.RunID) + ":" + string(c.ExecutionID) + ":" + c.CallID
}

// CallInfoFromContext returns the information of the function tool call
// whose handler runs with ctx, or a context derived from it, and reports
// whether ctx carries any. A context that does not come from a function tool
// handler carries none. AgentTool calls run a nested execution rather than a
// handler and carry none either; the handlers of the nested execution read
// their own. A Run started from a context derived from a handler's context
// hides the outer call's information: its callbacks read none, and its own
// handlers read their own.
func CallInfoFromContext(ctx context.Context) (CallInfo, bool) {
	info, ok := callctx.From(ctx)
	if !ok {
		return CallInfo{}, false
	}
	return CallInfo{RunID: info.Execution.RunID, ExecutionID: info.Execution.ExecutionID, CallID: info.CallID, Execution: info.Execution}, true
}
