package runner

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"time"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/model"
)

// DefaultMaxTurns is the turn limit used when [WithMaxTurns] is not supplied.
const DefaultMaxTurns = 10

// DefaultMaxAgentToolDepth is the AgentTool nesting depth limit used when
// [WithMaxAgentToolDepth] is not supplied.
const DefaultMaxAgentToolDepth = 8

// RunConfig holds the execution limits applied to every Run of a Runner.
//
// RunConfig is an implementation detail of [Runner]: no exported function
// accepts or returns it, so it is not part of the supported API for
// applications or extensions. It is a plain value of integers and a duration,
// without pointers, so copies are independent; it is immutable in the sense
// that the Runner never changes the copy it holds. The zero value is not a
// valid configuration (its limits must be greater than zero).
type RunConfig struct {
	// MaxTurns limits model invocations in the root execution, including
	// handoffs. Always > 0.
	MaxTurns int
	// MaxTotalTurns limits model invocations across the root and all nested
	// AgentTool executions. Always > 0. Defaults to the final MaxTurns.
	MaxTotalTurns int
	// MaxToolCalls is the maximum number of tool invocations (function tools
	// and AgentTools, including nested ones) per Run. Handoffs do not count.
	// Always > 0. The default is MaxTotalTurns × 16, which a Run without
	// AgentTools cannot reach before its turn limit.
	MaxToolCalls int
	// MaxDuration limits the time a Run spends executing, from its start to
	// its end, a pause for approval not counted. Zero means no limit, which
	// is the default.
	MaxDuration time.Duration
	// MaxModelAttempts limits provider calls per Run, retries included,
	// across the root and every nested AgentTool execution. Zero means no
	// limit, which is the default.
	MaxModelAttempts int
	// MaxTotalTokens limits the accounted usage total
	// ([model.Usage.TotalTokens]) per Run, across the root and every nested
	// AgentTool execution. Zero means no limit, which is the default.
	MaxTotalTokens int64
	// MaxAgentToolDepth is the maximum AgentTool nesting depth per Run: the
	// root execution has depth 0 and each nested execution adds one. Always
	// > 0. The default is [DefaultMaxAgentToolDepth].
	MaxAgentToolDepth int
}

// Option configures a Runner during [New]. Application API.
//
// An option is a closure over its arguments and is safe to apply to several
// [New] calls, from several goroutines, as long as the values it was
// built from (a provider, handlers, hooks) are themselves safe for that. A
// nil option, and an option with an invalid value, fails [New] with
// [ErrInvalidConfig]. Options that
// take slices, hooks, or settings copy them when the option is built, so
// changes the caller makes to those values afterwards, also before
// [New] is called, have no effect. Callback arguments (hooks, handlers,
// filters, policies) are stored by reference: the Runner calls them on the
// goroutine of each Run, so a callback shared by concurrent Runs must be safe
// for concurrent calls.
type Option func(*runnerConfig) error

// runnerConfig is a Runner's configuration: assembled by the options during
// [New], completed by New, and never changed afterwards. It is the one place
// the Runner's settings live; nothing copies them field by field.
type runnerConfig struct {
	provider model.Provider
	config   RunConfig
	// toolErrors is the WithToolErrorPolicy value.
	toolErrors ToolErrorPolicy
	// toolConcurrency is the WithToolConcurrency limit, at least 1.
	toolConcurrency int
	// hooks are the Runner-level lifecycle hooks, in registration order.
	hooks []hooks.Hooks
	// settings are the default model settings, a private copy.
	settings model.Settings
	// chaining reports WithResponseChaining; set only for a provider that
	// supports it.
	chaining bool
	// sessionLimit is the WithSessionLimit value, or 0 for no limit.
	sessionLimit int
	// sessionFilter is the WithSessionInputFilter function, or nil.
	sessionFilter SessionInputFilter
	// resumeClaim is the WithResumeClaim function, or nil.
	resumeClaim ResumeClaimFunc
	// modelFilter is the WithModelInputFilter function, or nil.
	modelFilter ModelInputFilter
	// inputGuardrails and outputGuardrails are the Runner's guardrails, in
	// registration order; only the root execution of a Run evaluates them.
	inputGuardrails  []*guardrail.Input
	outputGuardrails []*guardrail.Output
	// recoveryHandler is the WithRecoveryHandler function, or nil.
	recoveryHandler RecoveryHandler
	// invalidOutputRetries is the WithInvalidFinalOutputRetries value.
	invalidOutputRetries int
	// explicitTotal and explicitToolCalls report that the total turn and
	// tool-call limits were set by options rather than derived; New sets
	// them.
	explicitTotal, explicitToolCalls bool
}

// executor is the execution engine of one Run or Resume call: the Runner's
// configuration with the call's RunOptions applied, and the methods that run
// the call. The engine reads its settings only from here. It is never
// changed once the call starts, and a Run's nested executions share it.
type executor struct {
	runnerConfig
	// model and runSettings are the OverrideModel and OverrideModelSettings
	// values, or empty.
	model       string
	runSettings *model.Settings
}

// defaultMaxToolCalls returns maxTurns × the per-response call limit,
// saturating instead of overflowing.
func defaultMaxToolCalls(maxTurns int) int {
	if maxTurns > math.MaxInt/maxToolCallsPerResponse {
		return math.MaxInt
	}
	return maxTurns * maxToolCallsPerResponse
}

// WithToolConcurrency sets how many function tool handlers of one model
// response may run at the same time, in the root execution and in every
// nested AgentTool execution. The default is 1: calls run one after the
// other on the Run's goroutine and the SDK starts no goroutine for them. n
// must be greater than zero. A value above the number of function tool calls
// in a response acts as that number.
//
// With n greater than 1, a response with at least two calls, at least one of
// them a function tool call, runs its function tool handlers on at most n
// goroutines, always joined before the batch ends. Calls are handed to the
// goroutines in call order, but their handlers may begin in any order, so
// calls that depend on each other need n of 1. AgentTool calls still run one at a time, in call order, on the Run's
// goroutine, while the handlers run. hooks.Hooks, history, and stream events stay
// on the Run's goroutine and in call order: tool start fires for every
// function tool call before the handlers start, and tool end fires and
// results are recorded only after every call of the batch has finished.
//
// A failure that fails the Run (see [ToolErrorPolicy]) cancels the context
// the batch's other calls see; the Run fails with the first such failure in
// time once every started call has returned, and no result of that batch is
// recorded. Handlers used with n greater than 1 must tolerate overlapping
// calls within one Run, as they already must across Runs, and must honor
// cancellation.
func WithToolConcurrency(n int) Option {
	return func(c *runnerConfig) error {
		if n < 1 {
			return fmt.Errorf("agents: %w: tool concurrency must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.toolConcurrency = n
		return nil
	}
}

// WithProvider sets the model.Provider used for every Run. It is required.
// The provider is shared, not copied, by every Run of the Runner, including
// concurrent ones, so it must be safe for concurrent use. A nil provider, or
// an interface holding a typed nil, fails [New] with
// [ErrInvalidConfig]. The provider remains owned by the application;
// the Runner never closes it.
func WithProvider(provider model.Provider) Option {
	return func(c *runnerConfig) error {
		if isNilValue(provider) {
			return fmt.Errorf("agents: %w: provider is nil", ErrInvalidConfig)
		}
		c.provider = provider
		return nil
	}
}

// WithMaxTurns sets the root execution's local model-invocation limit.
// max must be greater than zero; unlimited execution is not supported.
func WithMaxTurns(max int) Option {
	return func(c *runnerConfig) error {
		if max <= 0 {
			return fmt.Errorf("agents: %w: max turns must be greater than zero, got %d",
				ErrInvalidConfig, max)
		}
		c.config.MaxTurns = max
		return nil
	}
}

// WithMaxTotalTurns sets the shared model-invocation limit for a Run and all
// nested AgentTool executions. If omitted, it defaults to the final MaxTurns.
// max must be greater than zero.
func WithMaxTotalTurns(max int) Option {
	return func(c *runnerConfig) error {
		if max <= 0 {
			return fmt.Errorf("agents: %w: max total turns must be greater than zero, got %d", ErrInvalidConfig, max)
		}
		c.config.MaxTotalTurns = max
		return nil
	}
}

// isNilValue reports whether v is nil or an interface holding a typed nil.
func isNilValue(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Func, reflect.Chan, reflect.Slice, reflect.Interface:
		return rv.IsNil()
	default:
		return false
	}
}

// WithMaxToolCalls sets the maximum number of tool invocations per Run,
// counted across the root execution and every nested AgentTool execution.
// A response whose calls would exceed the remaining budget fails the Run
// with [ErrToolCallBudgetExceeded] before any of its calls runs. n must be
// greater than zero. Without this option the limit is MaxTotalTurns × 16,
// computed from the final MaxTotalTurns.
func WithMaxToolCalls(n int) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: max tool calls must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.config.MaxToolCalls = n
		return nil
	}
}

// WithMaxDuration limits how long a Run executes: the time between its
// start and its end, or between a [Runner.Resume] and the next pause or end,
// summed over the resumes of one Run. The time a Run waits paused for an
// approval is not counted, and a [RunState] carries the time spent, so a
// resumed Run continues with what is left. Time spent waiting on the
// consumer of a stream counts, and so do the Session's Load and Append, the
// session input filter, and the first event of a stream. The time is
// measured even by a Runner without a limit, so a Run resumed under another
// Runner continues with what it has really spent.
//
// When the limit is reached the Run's context is cancelled, so a model call
// or a tool that honors its context stops, and the Run fails with an error
// matching [ErrDurationExceeded] and [context.DeadlineExceeded]. A tool that
// ignores its context is waited for, as with any cancellation, and its side
// effects are not undone. A deadline the caller's own context carries is
// not this limit and keeps failing with that context's error. d must be
// greater than zero. Without this option the duration is unlimited.
func WithMaxDuration(d time.Duration) Option {
	return func(c *runnerConfig) error {
		if d <= 0 {
			return fmt.Errorf("agents: %w: max duration must be greater than zero, got %s",
				ErrInvalidConfig, d)
		}
		c.config.MaxDuration = d
		return nil
	}
}

// WithMaxModelAttempts limits the calls a Run makes to the provider
// ([model.Provider.Generate] and the streaming provider's GenerateStream),
// counted across the root execution and every nested AgentTool execution.
// Every call counts: the first of a turn and each retry the Runner makes
// under its [model.Retry] policy ([model.DefaultRetry] unless one is set).
// [WithMaxTotalTurns] does not bound them while retries are on, because a
// retry charges no turn.
//
// When the limit is reached, a turn that has not started fails the Run with
// [ErrModelAttemptsExceeded] before its model hooks run, and a failed call
// that the retry policy would retry fails with an error matching both
// [ErrModelAttemptsExceeded] and the provider's error, without waiting. When
// a turn limit is reached at the same time, the turn limit is reported.
//
// Only the Runner's calls are counted. The OpenAI providers make one
// http.Client.Do call per model call and no SDK-level retries, so for them
// the limit counts those calls; redirects and retries that the HTTP client
// or its transport performs are not counted separately, and a provider that
// retries inside one call is counted once per call. The limit does not
// bound token usage or cost.
//
// A paused Run keeps its count in the state, and a resumed Run continues it,
// even under a smaller limit. A state saved before the count existed
// restores with none spent. n must be greater than zero. Without this option
// the attempts are unlimited and only the turn limits apply.
func WithMaxModelAttempts(n int) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: max model attempts must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.config.MaxModelAttempts = n
		return nil
	}
}

// WithMaxTotalTokens limits the tokens a Run spends: no provider call is
// made once the Run's accounted usage total ([model.Usage.TotalTokens]),
// summed over every model response of the root execution, every Agent
// reached by handoff, and every nested AgentTool execution, has reached n.
// The call is refused before its model hooks run and the Run fails with
// [ErrTokenBudgetExceeded], which always fails the Run, carries its usage
// ([UsageFromError]), and is not handled by [WithRecoveryHandler]. A turn or
// attempt limit exhausted at the same time is reported instead.
//
// The limit applies to the usage providers report, not to the tokens
// actually consumed or billed: a call that fails or is cut off before it
// reports usage, and retries a provider makes internally, count nothing, so
// it is not an upper bound on cost. An admitted call may itself cross the
// limit: its response is used as usual, so its tools run, with their side
// effects, and its final answer is accepted, and only later calls are
// refused. While the limit stays the same, accounted usage exceeds it by at
// most that one response. An invalid final output retry
// ([WithInvalidFinalOutputRetries]) that the limit forbids is not made.
//
// The limit fails closed: once a response of the Run reports no usage, or
// usage the Runner rejects as invalid (in a nested execution too, even when
// its failure became a tool result), the next provider call is refused, so
// a provider that never reports usage cannot be used with this option.
// Runs record such responses with or without a limit, and a paused Run
// keeps the record and its usage: a Run resumed under a limit (also one
// smaller than what was already spent) continues with both.
// [OverrideMaxTotalTokens] sets the limit for one Run. n must be greater
// than zero. Without this option usage never limits a Run.
func WithMaxTotalTokens(n int64) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: max total tokens must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.config.MaxTotalTokens = n
		return nil
	}
}

// WithMaxAgentToolDepth sets the maximum AgentTool nesting depth per Run.
// The root execution has depth 0; an AgentTool called from depth d runs at
// depth d+1, and a batch containing an AgentTool call that would exceed the
// limit fails the Run with [ErrAgentToolDepthExceeded] before any of its
// calls runs. n must be greater than zero. The default is
// [DefaultMaxAgentToolDepth].
func WithMaxAgentToolDepth(n int) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: max agent tool depth must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.config.MaxAgentToolDepth = n
		return nil
	}
}

// WithRunHooks registers lifecycle hooks that observe every Agent of every
// Run of the Runner, including nested AgentTool executions, streaming Runs,
// and Session-backed Runs. Repeated options accumulate in order. The hooks
// are copied when the option is built, so later changes to the caller's
// slice or [hooks.Hooks] values have no effect; the callbacks themselves are shared
// by every Run of the Runner and are called concurrently by concurrent Runs.
// See [hooks.Hooks].
func WithRunHooks(h ...hooks.Hooks) Option {
	h = slices.Clone(h)
	return func(c *runnerConfig) error {
		c.hooks = append(c.hooks, h...)
		return nil
	}
}

// WithDefaultModelSettings sets model settings that apply to every Agent of
// every Run of the Runner, including nested AgentTool executions, wherever
// the Agent does not set the field itself with [agent.WithModelSettings]. Given
// more than once, a later option overrides the fields it sets and keeps the
// others. The settings are copied, including everything their pointer, map,
// and slice fields reference, when the option is built: later changes to the
// caller's values have no effect.
//
// Invalid settings are rejected with [model.ErrInvalidSettings], and so is a
// [model.ToolChoiceTool]: a Runner cannot know its Agents' operations.
func WithDefaultModelSettings(settings model.Settings) Option {
	settings = model.CloneSettings(settings)
	return func(c *runnerConfig) error {
		if err := model.ValidateSettings(settings); err != nil {
			return fmt.Errorf("agents: %w: %w", ErrInvalidConfig, err)
		}
		if settings.ToolChoice.Mode() == model.ToolChoiceModeTool {
			return fmt.Errorf("agents: %w: %w: default settings cannot name a tool choice",
				ErrInvalidConfig, model.ErrInvalidSettings)
		}
		c.settings = model.MergeSettings(c.settings, model.CloneSettings(settings))
		return nil
	}
}

// WithResponseChaining makes every execution of every Run of the Runner
// continue from its latest response on the provider's side: the first
// request of an execution carries the full history, and each later request
// names the latest response that had an ID ([model.Request.PreviousResponseID])
// and carries only the items accepted after that response's outputs. This
// holds across handoffs and for each nested AgentTool execution within its
// own history. History recorded locally, Sessions, events, and results are
// unchanged.
//
// The provider must implement [model.ResponseChainingProvider] and report support;
// otherwise [New] fails with [ErrInvalidConfig]. Without this
// option a Run chains only when started from a [items.Message] with
// PreviousResponseID.
func WithResponseChaining() Option {
	return func(c *runnerConfig) error {
		c.chaining = true
		return nil
	}
}

// WithSessionLimit makes every Session-backed Run of the Runner start from
// at most the latest n items of the Session's history instead of all of it,
// which bounds what a long conversation sends to the model. n counts stored
// history items, not the Run's new user item, and must be greater than
// zero; given more than once, the last value wins.
//
// The complete history is still loaded and validated first, so a corrupt
// store fails the Run with [session.ErrInvalidHistory] whatever the limit. A
// tool result whose call falls outside the latest n items is dropped, so
// the Run may start from fewer than n items and never from a result without
// its call. The window is otherwise cut at an item boundary, not a turn
// boundary: it can start with an assistant item, or with a tool call whose
// reasoning item was cut, which some providers reject. Use
// [WithSessionInputFilter], which receives the limited history, to cut at a
// user item instead.
//
// The limit changes only what the Run starts from. The Session keeps its
// complete history, the Run commits its user item and new items after it,
// and call IDs of the complete history still count as used.
// [agent.Result.History] starts with the limited history. Runs without a
// Session, a [items.Message.History], and nested AgentTool executions are not
// affected.
func WithSessionLimit(n int) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: session limit must be greater than zero, got %d", ErrInvalidConfig, n)
		}
		c.sessionLimit = n
		return nil
	}
}

// WithSessionInputFilter makes fn choose the history every Session-backed
// Run of the Runner starts from. After the Session's history is loaded,
// validated, and limited ([WithSessionLimit]), fn receives a copy of it and
// a copy of the Run's new user item, and returns the items that precede
// that user item in the Run: fewer items, other items, or items the Session
// does not hold, such as a summary. The Run's user item is not fn's to
// change: it always follows the returned history and is always committed.
//
// fn runs once per Session-backed Run, also on an empty Session, on the
// goroutine executing the Run with the Run's context, before guardrails,
// hooks, and the first model call; in a streaming Run, when consumption
// starts. Its result is copied and must satisfy the Session history rules.
// An fn that returns an error, panics, or returns an invalid history fails
// the Run with a [*SessionInputFilterError] matching
// [ErrSessionInputFilter], and nothing is written to the Session;
// cancellation of the Run takes precedence.
//
// Like the limit, the filter changes only what the Run starts from: its
// result is never stored, the commit appends the user item and the new
// items to the Session's complete history, and call IDs of that complete
// history still count as used. [agent.Result.History] starts with the
// returned history. Runs without a Session, a [items.Message.History], and nested
// AgentTool executions are not affected.
//
// A nil fn, or the option given twice, fails [New] with
// [ErrInvalidConfig].
func WithSessionInputFilter(fn SessionInputFilter) Option {
	return func(c *runnerConfig) error {
		if fn == nil {
			return fmt.Errorf("agents: %w: session input filter is nil", ErrInvalidConfig)
		}
		if c.sessionFilter != nil {
			return fmt.Errorf("agents: %w: session input filter given more than once", ErrInvalidConfig)
		}
		c.sessionFilter = fn
		return nil
	}
}
