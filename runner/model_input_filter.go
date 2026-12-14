package runner

import (
	"context"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
)

// ModelInput is the part of a model request a [ModelInputFilter] can
// change: the instructions and the conversation items. A ModelInput the
// filter receives is an independent deep copy that the filter may change; a
// ModelInput it returns is deep-copied by the Runner when the filter
// returns, so the filter must not change it afterwards and may keep nothing
// the Runner uses. The zero value is valid: no instructions and no items.
type ModelInput struct {
	// Instructions is the request's system prompt.
	Instructions string
	// Items is the conversation sent to the model.
	Items []items.Item
}

// ModelInputFilter reshapes each model request of a Run just before it is
// sent. It receives the execution the request belongs to and copies of the
// request's instructions and items, and returns the instructions and items
// to send instead. See [WithModelInputFilter]. The filter is called on the
// Run's goroutine with the Run's context, and concurrently by concurrent
// Runs of a shared Runner, so it must be safe for that; it should return
// promptly when ctx is done.
type ModelInputFilter func(ctx context.Context, info runinfo.ExecutionInfo, in ModelInput) (ModelInput, error)

// ErrModelInputFilter reports a [ModelInputFilter] that returned an error,
// panicked, or returned invalid items. The concrete error is a
// [*ModelInputFilterError]. The model is not called and no turn is charged.
var ErrModelInputFilter = errors.New("model input filter failed")

// ModelInputFilterError reports a failed [ModelInputFilter]. It matches
// [ErrModelInputFilter] and the error the filter returned. It never includes
// item content or a recovered panic's value; an invalid item is identified
// by its index in the returned items.
//
// Application API. Concurrency: immutable once returned; the SDK never
// changes it, so concurrent readers need no synchronization. The pointer
// that errors.As returns is the Run's own value: do not modify it. A nil
// pointer is not a valid error value.
type ModelInputFilterError struct {
	// Err is the error the filter returned or the reason its result is
	// invalid, or nil after a recovered panic.
	Err error
}

// Error implements error.
func (e *ModelInputFilterError) Error() string {
	return "agents: " + ErrModelInputFilter.Error() + errfmt.CauseSuffix(e.Err, "function panicked")
}

// Unwrap returns [ErrModelInputFilter] and the cause.
func (e *ModelInputFilterError) Unwrap() []error {
	return errfmt.WithCause(ErrModelInputFilter, e.Err)
}

// WithModelInputFilter makes fn reshape every model request of the Runner's
// Runs, including those of nested AgentTool executions, which
// [runinfo.ExecutionInfo.Depth] and ParentCallID tell apart. fn runs on the Run's
// goroutine with the Run's context, after the request is prepared and
// before the turn is charged and the model start hooks fire, so hooks,
// tracing, and the provider all see the filtered request.
//
// Only the instructions and items change; tools, settings, the output
// schema, and the response chain are unchanged. The filter's result is
// copied and never recorded: the Run's history, its Session, its result,
// and its events are what they would be without it. Every returned item
// must be well-formed, and a request without response chaining must also
// satisfy the Session history rules (every tool result answers an earlier
// call, and every call has a result). A request chained to an earlier
// response carries only the items after that response, so its order is
// trusted.
//
// An fn that returns an error, panics, or returns invalid items fails the
// Run with a [*ModelInputFilterError] before the turn is charged;
// cancellation of the Run takes precedence. A nil fn, or the option given
// twice, fails [New] with [ErrInvalidConfig].
func WithModelInputFilter(fn ModelInputFilter) Option {
	return func(c *runnerConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: model input filter is nil", ErrInvalidConfig)
		}
		if c.modelFilter != nil {
			return fmt.Errorf("agents: %w: model input filter given more than once", ErrInvalidConfig)
		}
		c.modelFilter = fn
		return nil
	}
}

// filterModelInput applies the Runner's model input filter, if any, to req.
func (r *executor) filterModelInput(ctx context.Context, state *runState, req model.Request) (model.Request, error) {
	if r.modelFilter == nil {
		return req, nil
	}
	in := ModelInput{Instructions: req.Instructions, Items: items.Clone(req.Items)}
	out, err := callRecovered(func() (ModelInput, error) { return r.modelFilter(ctx, state.execInfo(state.current), in) })
	if cerr := cancelled(ctx, "during model input filter"); cerr != nil {
		return req, cerr
	}
	if err != nil {
		return req, &ModelInputFilterError{Err: panicCause(err)}
	}
	list := items.Clone(out.Items)
	if req.PreviousResponseID == "" {
		_, err = validateHistory(list, ErrModelInputFilter, "filtered ")
	} else {
		err = shapeErrors(list)
	}
	if err != nil {
		return req, &ModelInputFilterError{Err: err}
	}
	req.Instructions, req.Items = out.Instructions, list
	return req, nil
}

// shapeErrors reports the first malformed item of a filtered chained
// request.
func shapeErrors(list []items.Item) error {
	for i, it := range list {
		if reason := items.ShapeError(it); reason != "" {
			return fmt.Errorf("agents: %w: filtered item %d: %s", ErrModelInputFilter, i, reason)
		}
	}
	return nil
}
