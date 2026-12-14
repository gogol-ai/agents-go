package hooks

import (
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// Application API: the Info types below, with [GuardrailVerdict], are plain
// values passed to the one callback that receives them. They are not shared
// between callbacks or Runs, so they need no synchronization (concurrency
// category: not concurrent-safe, and not shared), their zero values are
// valid and empty, and the SDK never changes one after passing it. See
// [Hooks] for ownership of what they reference.

// AgentStartInfo describes an Agent activation.
type AgentStartInfo struct {
	runinfo.ExecutionInfo
}

// AgentEndInfo describes an accepted final answer.
type AgentEndInfo struct {
	runinfo.ExecutionInfo
	// Output is the final text.
	Output string
	// Value is the decoded value for an Agent with an output type, or Output
	// for a text Agent. It is the callback's own copy, decoded from Output;
	// changing it does not affect the result or other callbacks.
	Value any
}

// LLMStartInfo describes a model invocation about to start.
type LLMStartInfo struct {
	runinfo.ExecutionInfo
	// Request is an independent copy of the request sent to the provider.
	Request model.Request
}

// LLMEndInfo describes a successful model response.
type LLMEndInfo struct {
	runinfo.ExecutionInfo
	// Response is an independent copy of the provider's response.
	Response model.Response
}

// ToolStartInfo describes a tool call about to execute.
type ToolStartInfo struct {
	runinfo.ExecutionInfo
	// Call is an independent copy of the call.
	Call items.FunctionCall
	// ToolType distinguishes tool.Function from AgentTool calls.
	ToolType tool.Type
}

// ToolEndInfo describes a tool call that has a result.
type ToolEndInfo struct {
	runinfo.ExecutionInfo
	// Call is an independent copy of the call.
	Call items.FunctionCall
	// ToolType distinguishes tool.Function from AgentTool calls.
	ToolType tool.Type
	// Result is the result about to be recorded. IsError is set for a
	// failure reported to the model as a generic error result.
	Result items.FunctionResult
}

// HandoffInfo describes an accepted handoff. Its Agent is the destination.
type HandoffInfo struct {
	runinfo.ExecutionInfo
	// From describes the Agent that handed off.
	From runinfo.AgentInfo
	// To describes the destination Agent.
	To runinfo.AgentInfo
	// Call is an independent copy of the handoff call.
	Call items.FunctionCall
}

// GuardrailVerdict is the outcome of one guardrail evaluation. It is an
// immutable value; its zero value matches none of the verdicts below.
type GuardrailVerdict uint8

const (
	// GuardrailPassed means the guardrail let the input, output, or call
	// through.
	GuardrailPassed GuardrailVerdict = iota + 1
	// GuardrailTripped means the guardrail's tripwire triggered.
	GuardrailTripped
	// GuardrailRejected means a tool guardrail rejected the call or its
	// result with a message for the model.
	GuardrailRejected
	// GuardrailFailed means the guardrail returned an error or panicked.
	GuardrailFailed
)

// String returns "passed", "tripped", "rejected", or "failed".
func (v GuardrailVerdict) String() string {
	switch v {
	case GuardrailPassed:
		return "passed"
	case GuardrailTripped:
		return "tripped"
	case GuardrailRejected:
		return "rejected"
	case GuardrailFailed:
		return "failed"
	default:
		return fmt.Sprintf("GuardrailVerdict(%d)", uint8(v))
	}
}

// GuardrailInfo describes one evaluated guardrail.
type GuardrailInfo struct {
	runinfo.ExecutionInfo
	// Kind is the guardrail's kind.
	Kind guardrail.Kind
	// Guardrail is the guardrail's name.
	Guardrail string
	// RunLevel reports a guardrail registered on the Runner
	// (`runner.WithRunInputGuardrails`, `runner.WithRunOutputGuardrails`).
	RunLevel bool
	// Parallel reports an input guardrail that ran alongside the model call.
	Parallel bool
	// CallID and ToolName identify the call of a tool guardrail.
	CallID, ToolName string
	// Started is when the evaluation began and Duration how long it took.
	Started  time.Time
	Duration time.Duration
	// Verdict is the outcome.
	Verdict GuardrailVerdict
	// Err is the error the Run fails with for a GuardrailFailed verdict (a
	// [*guardrail.Error]), or nil. It is the Run's own error value, not a
	// copy: do not modify it.
	Err error
}
