package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// ToolErrorAction is what the Runner does with one class of tool call
// failure. It is application API, a plain value (immutable) whose zero value
// is [AbortExecution].
type ToolErrorAction uint8

const (
	// AbortExecution fails the execution that made the call with the
	// failure's error. In the root execution that fails the Run. In a nested
	// AgentTool execution it fails only that execution: the calling
	// execution sees an AgentTool failure ([ErrAgentToolFailed] wrapping the
	// error) and handles it with its own Execution action.
	AbortExecution ToolErrorAction = iota
	// ReturnErrorToModel answers the call with an error result (IsError set)
	// that the model sees on its next turn, and the execution continues. The
	// result never carries a handler's error text or a value of the call's
	// arguments.
	ReturnErrorToModel
)

// ToolErrorPolicy selects, per class of failure, what the Runner does with a
// function tool or AgentTool call that fails. Set it with
// [WithToolErrorPolicy]; it applies to every execution of every Run of the
// Runner, nested AgentTool executions included. It is application API, a
// plain value (immutable). Its zero value aborts on every class; the
// Runner's default is [DefaultToolErrorPolicy].
//
// A model that keeps making failing calls is bounded by the turn limits.
// The failures the policy does not decide are listed under
// [WithToolErrorPolicy].
type ToolErrorPolicy struct {
	// NotFound is a call whose name matches no function tool or AgentTool
	// the request offered: a name the Agent does not have, or an operation
	// disabled for that request ([tool.WithIsEnabled]). AbortExecution fails
	// with [ErrToolNotFound] before any call of the batch runs.
	// ReturnErrorToModel answers it with {"error":"tool not found",
	// "tool":"<name>"}.
	NotFound ToolErrorAction
	// Arguments is a call whose arguments are rejected: not a single JSON
	// object, violating the tool's JSON Schema, or not decodable into the
	// handler's input type. AbortExecution fails with a
	// [*tool.ArgumentsError] before any call of the batch runs.
	// ReturnErrorToModel answers it with {"error":"invalid tool arguments",
	// "tool":"<name>","reason":"<reason>","detail":"<cause>"}, where reason
	// is the [tool.ArgumentsReason] text and detail the sanitized cause: it
	// names a JSON location, schema keyword, or field, never a value.
	Arguments ToolErrorAction
	// Execution is an error returned (or a panic raised) by a function tool
	// handler, or the failure of an AgentTool's nested execution
	// ([ErrAgentToolFailed]) other than its own turn limit. AbortExecution
	// fails with an error wrapping [tool.ErrExecution] and the cause.
	// ReturnErrorToModel answers it with {"error":"tool execution failed"}.
	Execution ToolErrorAction
	// LimitExceeded is a call that ran out of its own limit: a function tool
	// call that exceeded its timeout ([tool.WithTimeout]), or an AgentTool
	// whose nested execution exhausted its own turn limit
	// ([agent.WithAgentToolMaxTurns]). These are bounded, expected
	// conditions. AbortExecution fails with a [*tool.TimeoutError], or with
	// an error wrapping [tool.ErrExecution], [ErrAgentToolFailed] and
	// [ErrAgentToolMaxTurnsExceeded]. ReturnErrorToModel answers the call
	// with [tool.TimeoutOutput], or with {"error":"agent tool turn limit
	// exceeded"}. A timeout result does not cancel the rest of the batch.
	//
	// Only the limit of the call itself is in this class. A failure that
	// merely matches [ErrAgentToolMaxTurnsExceeded], such as one a function
	// tool handler returns or one a deeper AgentTool raised and its own
	// execution did not absorb, is an Execution failure.
	LimitExceeded ToolErrorAction
}

// DefaultToolErrorPolicy returns the policy of a Runner built without
// [WithToolErrorPolicy]: LimitExceeded is [ReturnErrorToModel] and every
// other class is [AbortExecution], so unknown tools, bad arguments, and
// handler errors are not hidden by default. Start from it to change one
// class:
//
//	p := runner.DefaultToolErrorPolicy()
//	p.NotFound = runner.ReturnErrorToModel
//	r, err := runner.New(runner.WithProvider(prov), runner.WithToolErrorPolicy(p))
func DefaultToolErrorPolicy() ToolErrorPolicy {
	return ToolErrorPolicy{LimitExceeded: ReturnErrorToModel}
}

// WithToolErrorPolicy sets what the Runner does with each class of failing
// tool call; see [ToolErrorPolicy]. It replaces the whole policy, the
// default ([DefaultToolErrorPolicy]) included.
//
// A call answered under ReturnErrorToModel is recorded in call order with
// the batch's other results, and its item events report the tool's type;
// the built-in tool use behaviors skip it as they skip every error result.
// A NotFound or Arguments call runs no handler, tool hook, approval policy,
// or tool guardrail and is not charged to the tool-call budget
// ([WithMaxToolCalls]), but its call ID is registered like any other, so
// the model cannot reuse it. A handler is never retried.
//
// A batch paused for approval keeps its NotFound and Arguments calls with
// their answers, in the [RunState] and its JSON form. A resume does not
// resolve or validate them again, whatever tools the resumed Agent has:
// a resuming Runner whose policy is AbortExecution for that class fails the
// resume ([ErrInvalidRunState] for NotFound, an error matching
// [tool.ErrArguments] for Arguments) and leaves the state resumable.
//
// Failures fall into three categories:
//
//  1. Tool failures the policy decides, per class: answered to the model
//     or aborting the execution that made the call.
//  2. Protocol violations by the model of an execution, which always abort
//     that execution: arguments that are not valid JSON at all
//     ([model.ErrInvalidResponse]; they must never enter the history),
//     arguments over the size limit and more calls in one response than
//     the per-response limit ([tool.ErrLimitExceeded]), duplicate call IDs
//     ([ErrDuplicateToolCall]), and a call to a handoff mixed with other
//     calls ([agent.ErrAmbiguousHandoff]). In a nested AgentTool execution
//     they are, like any failure that aborts it, an AgentTool failure the
//     calling execution handles with its Execution action: the nested
//     model's misbehavior is the AgentTool's failure, not the Run's.
//  3. Failures that always fail the whole Run, at any depth, because no
//     execution can answer them: cancellation of the Run, its time limit
//     ([ErrDurationExceeded]) included; the Run's shared budgets
//     ([ErrTotalTurnsExceeded], [ErrToolCallBudgetExceeded],
//     [ErrModelAttemptsExceeded], [ErrTokenBudgetExceeded],
//     [ErrAgentToolDepthExceeded]); hook failures ([hooks.ErrFailed]); and
//     internal invariant violations ([ErrInvalidStep]). Turning a shared
//     budget into a result would let the calling model keep spending it.
//
// A value that is not one of the [ToolErrorAction] constants fails [New]
// with [ErrInvalidConfig] (errors.Is).
func WithToolErrorPolicy(p ToolErrorPolicy) Option {
	return func(c *runnerConfig) error {
		for _, f := range []struct {
			name string
			a    ToolErrorAction
		}{{"NotFound", p.NotFound}, {"Arguments", p.Arguments}, {"Execution", p.Execution}, {"LimitExceeded", p.LimitExceeded}} {
			if f.a != AbortExecution && f.a != ReturnErrorToModel {
				return fmt.Errorf("agents: %w: unknown tool error action %d for %s", ErrInvalidConfig, f.a, f.name)
			}
		}
		c.toolErrors = p
		return nil
	}
}

// isFatalToolError reports whether err, returned by a nested AgentTool
// execution, must fail the whole Run (category 3 under
// [WithToolErrorPolicy]) instead of being an AgentTool failure: cancellation
// of the Run (its ctx is done), the Run's shared budgets, hook failures, and
// internal invariant violations. A context error that does not come from
// the Run's ctx, such as a provider's own request timeout, is an ordinary
// nested failure.
func isFatalToolError(ctx context.Context, err error) bool {
	return ctx.Err() != nil ||
		errors.Is(err, hooks.ErrFailed) ||
		errors.Is(err, ErrInvalidStep) ||
		errors.Is(err, ErrTotalTurnsExceeded) ||
		errors.Is(err, ErrToolCallBudgetExceeded) ||
		errors.Is(err, ErrModelAttemptsExceeded) ||
		errors.Is(err, ErrTokenBudgetExceeded) ||
		errors.Is(err, ErrAgentToolDepthExceeded)
}

// turnLimitError is the error of a nested execution that exhausted its own
// turn limit. It records the execution, so the AgentTool call that started
// it can tell its own limit from one a deeper execution raised. Its message
// and matching are those of [ErrAgentToolMaxTurnsExceeded].
type turnLimitError struct {
	state *runState
	limit int
}

func (e *turnLimitError) Error() string {
	return fmt.Sprintf("agents: %s: limit is %d", ErrAgentToolMaxTurnsExceeded, e.limit)
}

func (e *turnLimitError) Unwrap() error { return ErrAgentToolMaxTurnsExceeded }

// agentToolLimitError is the handler error of an AgentTool call whose
// nested execution exhausted its own turn limit: the LimitExceeded class.
// Only invokeAgentTool creates it, and settle recognizes it only as the
// direct handler error of an AgentTool call, so an error that merely wraps
// one, such as a function tool returning another Runner's error, stays an
// Execution failure.
type agentToolLimitError struct{ err error }

func (e *agentToolLimitError) Error() string { return e.err.Error() }

func (e *agentToolLimitError) Unwrap() error { return e.err }

// agentToolLimitOutput is the model-visible Output of an AgentTool call
// whose nested execution exhausted its own turn limit, under
// LimitExceeded: ReturnErrorToModel.
const agentToolLimitOutput = `{"error":"agent tool turn limit exceeded"}`

// toolErrorOutput is the model-visible Output of a failed call under
// Execution: ReturnErrorToModel. It deliberately contains no handler
// details.
const toolErrorOutput = `{"error":"tool execution failed"}`

// toolArgumentsRejection is the error result for a call with rejected
// arguments. Names are JSON-encoded, never interpolated, and the detail is
// the sanitized cause, which holds no argument values.
func toolArgumentsRejection(call items.FunctionCall, ae *tool.ArgumentsError) string {
	out := struct {
		Error  string `json:"error"`
		Tool   string `json:"tool"`
		Reason string `json:"reason"`
		Detail string `json:"detail,omitempty"`
	}{Error: "invalid tool arguments", Tool: call.Name, Reason: ae.Reason.String()}
	if ae.Err != nil {
		out.Detail = ae.Err.Error()
	}
	b, err := json.Marshal(out)
	if err != nil {
		// Unreachable: strings always encode.
		return `{"error":"invalid tool arguments"}`
	}
	return string(b)
}

// toolNotFoundResult is the error result of a call that names no offered
// tool. The name is JSON-encoded, never interpolated, and the arguments are
// left out.
func toolNotFoundResult(call items.FunctionCall) items.FunctionResult {
	name, err := json.Marshal(call.Name)
	if err != nil {
		// Unreachable: a string always encodes.
		name = []byte(`""`)
	}
	return items.FunctionResult{
		CallID:  call.ID,
		Output:  `{"error":"tool not found","tool":` + string(name) + `}`,
		IsError: true,
	}
}
