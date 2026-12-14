package tool

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
)

// IsEnabledInput is what an [IsEnabledFunc] receives: the execution the
// model request belongs to, and the model-visible name of the operation it
// decides. ExecutionInfo.Agent describes the Agent making the request. It is
// passed by value and is plain data (not concurrent-safe, no pointers).
type IsEnabledInput struct {
	runinfo.ExecutionInfo
	// Name is the operation's model-visible name.
	Name string
}

// IsEnabledFunc decides whether a function tool, AgentTool, or handoff is
// offered in one model request. It is called on the Run's goroutine with the
// Run's context, once for every model request of the Agent, after the
// instructions are resolved and before the turn is charged and the LLM start
// hooks run. A disabled operation is left out of the request, and a call to
// it fails like a call to a tool the Agent does not have. A returned error
// or a panic fails the execution with an *IsEnabledError.
//
// ctx is the Run's context and a blocking function must honor its
// cancellation. A nil IsEnabledFunc is not valid: [WithIsEnabled] rejects it
// with [ErrInvalidTool]. Concurrency category: conditionally safe: concurrent
// Runs that share the tool call it concurrently, so it must be safe for that.
//
// The functions of the current Agent's operations are called in the order the
// operations appear in the request, before the provider is called. An
// operation without a function is always offered. A disabled handoff is not a
// handoff for that request, and a named tool choice of a disabled operation is
// dropped for that request; a disabled handoff's target is still validated
// before the Run starts.
type IsEnabledFunc func(ctx context.Context, in IsEnabledInput) (bool, error)

// Option customizes a [Function]. Options are created only by the With
// functions of this package, so every configuration is validated. An Option
// is immutable and holds no per-tool state: it may be reused for several tools
// and used from several goroutines. A nil Option passed to [FunctionOf] or
// [FunctionFor] fails construction with [ErrInvalidTool]. Slices given to the
// function that creates the option are kept until the tool is built (see the
// package documentation).
type Option func(*config) error

// config holds the optional configuration of a [Function]. It is private and
// never handed out: [Function] exposes it only through accessors that return
// values or independent copies, so a built tool cannot be changed.
type config struct {
	isEnabled IsEnabledFunc
	approval  ApprovalPolicy
	guards    Guards
	native    *model.NativeForm
	timeout   time.Duration
}

// WithIsEnabled makes a function tool offered only in model requests for
// which fn returns true. A nil fn, or the option given twice, fails
// construction with [ErrInvalidTool]. fn is kept, not copied.
func WithIsEnabled(fn IsEnabledFunc) Option {
	return func(c *config) error {
		if err := CheckIsEnabled(fn, c.isEnabled); err != nil {
			return fmt.Errorf("agents: %w: %s", ErrInvalidTool, err)
		}
		c.isEnabled = fn
		return nil
	}
}

// CheckIsEnabled reports why fn cannot be registered next to existing: it is
// nil, or existing is already set. The Runner applies the same rule to an
// AgentTool's options.
func CheckIsEnabled(fn, existing IsEnabledFunc) error {
	if fn == nil {
		return errors.New("is-enabled function is nil")
	}
	if existing != nil {
		return errors.New("is-enabled function given twice")
	}
	return nil
}
