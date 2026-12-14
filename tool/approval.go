package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/runinfo"
)

// ErrApprovalCheckFailed reports an [ApprovalPolicy] that returned an error
// or panicked. The concrete error is an [*ApprovalCheckError]. It fails the
// Run before any call of the batch runs.
var ErrApprovalCheckFailed = errors.New("approval policy failed")

// ApprovalCheckError reports an [ApprovalPolicy] that returned an error or
// panicked. It matches [ErrApprovalCheckFailed] and the returned error
// (Unwrap returns both, and just the sentinel after a recovered panic), so
// errors.Is reaches the policy's own error and errors.As the type, also through
// wrapping. A recovered panic's value is never included. Concurrency: not
// concurrent-safe (plain data; built by the Runner per failure). The zero value
// is a valid error.
type ApprovalCheckError struct {
	// CallID and Tool identify the call the policy was deciding.
	CallID, Tool string
	// Err is the error the policy returned, or nil after a recovered panic.
	Err error
}

// Error implements error.
func (e *ApprovalCheckError) Error() string {
	msg := fmt.Sprintf("agents: %s: tool %q (call %q)", ErrApprovalCheckFailed,
		errfmt.Truncate(e.Tool, errfmt.MaxKindInError), errfmt.Truncate(e.CallID, errfmt.MaxKindInError))
	return msg + errfmt.CauseSuffix(e.Err, "policy panicked")
}

// Unwrap returns [ErrApprovalCheckFailed] and the cause.
func (e *ApprovalCheckError) Unwrap() []error {
	return errfmt.WithCause(ErrApprovalCheckFailed, e.Err)
}

// ApprovalInput is what an [ApprovalPolicy] decides on. The policy owns the
// input: Arguments is an independent copy, so it may be modified.
// Concurrency: not concurrent-safe (plain data).
type ApprovalInput struct {
	// ExecutionInfo identifies the Agent and execution of the call.
	runinfo.ExecutionInfo
	// CallID and Tool identify the call, and ToolType says what kind of tool
	// it is.
	CallID   string
	Tool     string
	ToolType Type
	// Arguments is an independent copy of the call's JSON arguments, already
	// validated against the tool's schema.
	Arguments json.RawMessage
}

// ApprovalPolicy decides whether one call to a tool needs a person's
// approval before it runs. It runs once per call, after the whole batch of
// the model response was validated and charged and before any call of the
// batch runs, in call order, on the Run's goroutine. It does not run again
// when a paused Run resumes. A returned error or a panic fails the Run with
// an [*ApprovalCheckError].
//
// ctx is the Run's context; a policy that blocks must honor its cancellation.
// A nil ApprovalPolicy is not a policy: [WithNeedsApproval] rejects it with
// [ErrInvalidTool]. Concurrency category: conditionally safe: the Runner calls
// a policy on a Run's goroutine, but concurrent Runs that share the tool call
// it concurrently, so it must be safe for that.
type ApprovalPolicy func(ctx context.Context, in ApprovalInput) (bool, error)

// RequireApproval is the [ApprovalPolicy] that needs approval for every
// call. The returned function is stateless and safe for concurrent use.
func RequireApproval() ApprovalPolicy {
	return func(context.Context, ApprovalInput) (bool, error) { return true, nil }
}

// WithNeedsApproval makes calls to a function tool need approval when
// policy says so. A nil policy, or the option given twice, fails
// construction with [ErrInvalidTool]. The policy is kept, not copied.
func WithNeedsApproval(policy ApprovalPolicy) Option {
	return func(c *config) error {
		if err := CheckApprovalPolicy(policy, c.approval); err != nil {
			return fmt.Errorf("agents: %w: %s", ErrInvalidTool, err)
		}
		c.approval = policy
		return nil
	}
}

// CheckApprovalPolicy reports why policy cannot be registered next to
// existing: it is nil, or existing is already set. The Runner applies
// the same rule to an AgentTool's options.
func CheckApprovalPolicy(policy, existing ApprovalPolicy) error {
	if policy == nil {
		return errors.New("approval policy is nil")
	}
	if existing != nil {
		return errors.New("approval policy given twice")
	}
	return nil
}

// ApprovalRequest is a tool call waiting for a decision. It is an
// independent copy: changing it changes nothing in the RunState (Arguments
// included; see [CloneApprovalRequest]). Concurrency: not concurrent-safe
// (plain data). The zero value is an empty request.
type ApprovalRequest struct {
	// CallID is the ID of the call. Decide it with RunState.Approve or
	// RunState.Reject.
	CallID string
	// Tool is the name of the tool the model called.
	Tool string
	// ToolType says whether it is a function tool or an AgentTool.
	ToolType Type
	// Arguments is the call's JSON arguments, as the model produced them.
	Arguments json.RawMessage
}

// CloneApprovalRequest returns r with its own copy of Arguments. It does not
// modify r.
func CloneApprovalRequest(r ApprovalRequest) ApprovalRequest {
	r.Arguments = bytes.Clone(r.Arguments)
	return r
}
