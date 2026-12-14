package runner

import (
	"context"
	"errors"
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// Runner executes Agents through a model.Provider. Application API.
//
// Concurrency: concurrent-safe, conditionally on what it calls. A Runner is
// immutable after construction, and every Run call has its own state,
// history, turn counter, and result, so one Runner serves any number of
// concurrent Runs. The provider, hooks, handlers, filters, guardrails, tools,
// and Sessions it calls are shared by those Runs and must be safe for the
// concurrency the application uses them with.
//
// Zero value: not usable. Create Runners with [New]. Every Run and
// Resume method on a zero Runner, or on a nil *Runner, fails with
// [ErrInvalidConfig] before any I/O; it does not panic.
//
// Ownership: the Runner copies its options when it is built, so nothing the
// application passed to [New] is changed by, or aliased with, the
// Runner's own state, except the shared references named above. It starts no
// goroutine of its own except for function tool handlers under
// [WithToolConcurrency] and parallel input guardrails, which it always joins
// before the Run returns, and it holds no resource: it needs no Close and
// never closes its provider or a Session.
type Runner struct {
	// executor runs every call without RunOptions, on the Runner's
	// configuration with no per-call overrides. Calls with RunOptions run on
	// a copy (withRunOptions).
	executor
}

// New constructs a validated Runner. A provider must be supplied with
// [WithProvider]. New does not call the provider or perform I/O.
//
// A nil option, an invalid option, and a missing provider are errors matching
// [ErrInvalidConfig]; New never panics for them, and returns a
// nil Runner with the error. With no options besides the provider the
// defaults apply ([DefaultMaxTurns], [DefaultMaxAgentToolDepth], no duration
// limit). The Runner shares nothing mutable with the options' arguments; see
// [Option].
func New(opts ...Option) (*Runner, error) {
	cfg := runnerConfig{
		config:          RunConfig{MaxTurns: DefaultMaxTurns, MaxAgentToolDepth: DefaultMaxAgentToolDepth},
		toolErrors:      DefaultToolErrorPolicy(),
		toolConcurrency: 1,
	}
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalidConfig, ""); err != nil {
		return nil, err
	}
	if cfg.provider == nil {
		return nil, fmt.Errorf("agents: %w: provider must be set with WithProvider", ErrInvalidConfig)
	}
	if cfg.chaining && !supportsChaining(cfg.provider) {
		return nil, fmt.Errorf("agents: %w: response chaining needs a provider that supports it", ErrInvalidConfig)
	}
	cfg.explicitTotal, cfg.explicitToolCalls = cfg.config.MaxTotalTurns != 0, cfg.config.MaxToolCalls != 0
	if cfg.config.MaxTotalTurns == 0 {
		cfg.config.MaxTotalTurns = cfg.config.MaxTurns
	}
	if cfg.config.MaxToolCalls == 0 {
		cfg.config.MaxToolCalls = defaultMaxToolCalls(cfg.config.MaxTotalTurns)
	}
	return &Runner{executor{runnerConfig: cfg}}, nil
}

// Run executes agent with msg as the new user message and returns the
// completed result.
//
// Run is synchronous and starts no goroutines, except those of function tool
// handlers under [WithToolConcurrency] and of parallel input guardrails,
// which are joined before Run returns. ctx is passed unchanged to the
// model.Provider, and it must not be nil ([ErrInvalidConfig]). If ctx
// is already done, the provider is not called. If ctx is found to be done
// after the provider returns, the context error is returned instead of the
// response; the error matches [context.Canceled] or
// [context.DeadlineExceeded], and a Run that has stopped holds no resource,
// started goroutine, or provider stream. A nil agent, or one not created
// with [agent.New], fails with [agent.ErrInvalid].
//
// Ownership: agent is shared, not copied; Agents are immutable, so one Agent
// may serve concurrent Runs. The returned [agent.Result] is the caller's, and
// shares no mutable memory with the Runner or with other results; see
// [agent.Result]. Errors wrap the SDK sentinel errors, the
// provider's error, or the context error, and support [errors.Is] and
// [errors.As]. A non-nil agent.Result is returned only with a nil error.
//
// Before the first model call, Run checks every handoff reachable from agent
// and fails with [agent.ErrInvalidHandoff] if one targets an unbound [agent.Ref].
// When the model requests a handoff, the Run continues with the destination
// Agent's model, instructions, tools, and handoffs, and the full history.
// All turns across handoffs count against the root's local turn limit; control
// does not return to an earlier Agent unless the model hands off back to it.
//
// The same check covers AgentTools: an unbound target ref fails with
// [agent.ErrInvalidAgentTool] before the first model call. An AgentTool call runs
// its target in a nested execution of this Run, on the same goroutine and
// with the same ctx, and shares the Run's total limit on turns, tool calls
// ([WithMaxToolCalls]), and nesting depth ([WithMaxAgentToolDepth]); see the
// package documentation for the accounting rules. Each invocation also has
// its own local limit. A nested execution never
// creates another Runner and never outlives the Run.
//
// msg may carry images and files besides its text; build a text-only one
// with [items.UserMessage]. It is validated together with the other
// arguments and fails with [ErrInvalidInput] before any I/O, hook,
// guardrail, or model call. Its parts and history, including everything
// behind their pointers and byte slices, are copied before Run proceeds, so
// later changes to msg, from any goroutine, do not affect the Run, and the
// Run never changes msg.
//
// Without [WithSession], Run never touches a Session. With it, Run continues
// the conversation stored in the Session and persists the new items when
// the Run succeeds; see [WithSession] for the load, validation, and commit
// rules.
func (r *Runner) Run(ctx context.Context, ag *agent.Agent, msg items.Message, opts ...RunOption) (*agent.Result, error) {
	cfg, sess, err := r.withRunOptions(opts)
	if err != nil {
		return nil, err
	}
	if err := cfg.checkRun(ctx, ag); err != nil {
		return nil, err
	}
	checked, err := cfg.checkMessage(msg, sess != nil)
	if err != nil {
		return nil, err
	}
	if sess != nil {
		return cfg.runSession(ctx, sess, ag, msg.Text, checked.parts, nil)
	}
	// Context cancellation is checked by the loop before every model turn,
	// including the first.
	return cfg.runRoot(ctx, cfg.newMessageState(ag, msg, checked))
}

// checkedMessage is a validated message's independent copies: its parts,
// and its history with the call registry built from it.
type checkedMessage struct {
	parts    []items.ContentPart
	history  []items.Item
	registry map[string]*invocationRecord
}

// checkMessage validates msg for a Run, Session-backed or not, and returns
// independent copies of its parts and history. A previous response needs a
// provider that supports chaining, no Session, and no history; a history
// needs no Session. The errors never include the ID or item content.
func (r *executor) checkMessage(msg items.Message, sessionBacked bool) (checkedMessage, error) {
	parts, err := messageParts(msg)
	if err != nil {
		return checkedMessage{}, err
	}
	if msg.PreviousResponseID != "" {
		if sessionBacked {
			return checkedMessage{}, fmt.Errorf("agents: %w: a previous response ID cannot be used with a session", ErrInvalidInput)
		}
		if len(msg.History) > 0 {
			return checkedMessage{}, fmt.Errorf("agents: %w: a previous response ID cannot be used with a message history", ErrInvalidInput)
		}
		if !supportsChaining(r.provider) {
			return checkedMessage{}, fmt.Errorf("agents: %w: a previous response ID needs a provider that supports response chaining", ErrInvalidInput)
		}
	}
	checked := checkedMessage{parts: parts}
	if len(msg.History) > 0 {
		if sessionBacked {
			return checkedMessage{}, fmt.Errorf("agents: %w: a message history cannot be used with a session", ErrInvalidInput)
		}
		checked.history = items.Clone(msg.History)
		checked.registry, err = validateHistory(checked.history, ErrInvalidInput, "message history ")
		if err != nil {
			return checkedMessage{}, err
		}
	}
	return checked, nil
}

// newMessageState is newRootState for msg as checked: a history is placed
// before the new user item as loaded Session history is, and a previous
// response chains the root execution from it, anchored before the new user
// item, which is then the root's only item (the two never combine).
func (r *executor) newMessageState(ag *agent.Agent, msg items.Message, checked checkedMessage) *runState {
	s := r.newRootState(ag, msg.Text, checked.parts...)
	if checked.history != nil {
		s.prependHistory(checked.history, checked.registry)
	}
	if msg.PreviousResponseID != "" {
		s.chained, s.chainID, s.chainBase = true, msg.PreviousResponseID, 0
	}
	return s
}

// newRootState initializes the root execution of a Run: a fresh budget
// from the Runner's limits, and the Runner's hooks and default settings,
// which every nested execution of the Run inherits. parts must be validated
// and owned by the state.
func (r *executor) newRootState(ag *agent.Agent, input string, parts ...items.ContentPart) *runState {
	s := newRootRunState(ag, input, r.config, parts...)
	s.runHooks = r.hooks
	s.runInputGuards, s.runOutputGuards = r.inputGuardrails, r.outputGuardrails
	s.modelOverride, s.runSettings = r.model, r.runSettings
	s.defaults = &r.settings
	s.chained, s.chainNested = r.chaining, r.chaining
	return s
}

// checkRun performs the validation shared by every Run and Resume: the
// context, the Runner, the Agent, and every Agent reachable from it. It
// performs no I/O.
func (r *executor) checkRun(ctx context.Context, ag *agent.Agent) error {
	if ctx == nil {
		return fmt.Errorf("agents: %w: nil context", ErrInvalidConfig)
	}
	if r == nil || r.provider == nil || r.config.MaxTurns <= 0 || r.config.MaxTotalTurns <= 0 ||
		r.config.MaxToolCalls <= 0 || r.config.MaxAgentToolDepth <= 0 {
		return fmt.Errorf("agents: %w: runner was not created with runner.New", ErrInvalidConfig)
	}
	if err := ag.Validate(); err != nil {
		return err
	}
	if err := validateGraph(ag, r.provider, r.model); err != nil {
		return err
	}
	return r.checkRunGuardrails(ag)
}

// runSession is the single Session-backed execution path, used by Run
// (emit == nil) and RunStreamed with [WithSession]. It loads and
// validates the history, applies the session limit and input filter, runs
// on the result, and commits once after success on the loaded version; a streamed
// Run's final item event precedes the commit, and its finished event
// follows the commit's outcome.
func (r *executor) runSession(ctx context.Context, sess session.Session, ag *agent.Agent, input string, parts []items.ContentPart, emit func(StreamEvent) bool) (*agent.Result, error) {
	// The duration limit covers the Session's Load and Append and the input
	// filter too, not only the model and tool calls.
	ctx, d := r.beginDuration(ctx, 0)
	defer d.end()
	if err := cancelled(ctx, "before session load"); err != nil {
		return d.settle(nil, err)
	}
	hist, err := sess.Load(ctx)
	if err != nil {
		// A Session may run other Runs; none of them speaks for this one.
		return d.settle(nil, noRunUsage(fmt.Errorf("agents: %w: %w", ErrSessionLoad, err)))
	}
	loaded := items.Clone(hist.Items)
	registry, err := validateSessionHistory(loaded)
	if err != nil {
		return nil, err
	}
	state := r.newRootState(ag, input, parts...)
	d.attach(state)
	start, err := r.sessionStart(ctx, state, loaded, registry)
	if err != nil {
		// The input filter may run other Runs; none speaks for this one.
		return d.settle(nil, withRunUsage(err, state))
	}
	base := state.prependHistory(start, registry)
	var res *agent.Result
	if emit != nil {
		state.emit = emit
		res, err = r.runStreamedState(ctx, state)
	} else {
		res, err = r.run(ctx, state)
	}
	// Judged before the commit: a Run that was out of time does not commit.
	res, err = d.settle(res, err)
	if err != nil {
		return nil, pauseSession(err, base, hist.Version, loaded)
	}
	return commitSession(ctx, sess, hist.Version, state, base, res)
}

// commitSession persists the items the Run added, after index base, with
// one append conditioned on the version the Run loaded.
func commitSession(ctx context.Context, sess session.Session, version session.Version, state *runState, base int, res *agent.Result) (*agent.Result, error) {
	added := state.items[base:]
	if err := contextError(ctx); err != nil {
		return nil, &SessionCommitError{Result: res, Items: items.Clone(added), Err: err}
	}
	if _, err := sess.Append(ctx, version, items.Clone(added)); err != nil {
		if context.Cause(ctx) == errDurationCause && !errors.Is(err, errDurationCause) {
			// The limit expired inside Append: keep it next to the store's error.
			err = errors.Join(errDurationCause, err)
		}
		return nil, &SessionCommitError{Result: res, Items: items.Clone(added), Err: err}
	}
	return res, nil
}

// pauseSession records, on the state of an interruption, what a resumed
// Session-backed Run needs to commit. The history is hashed only when the
// Run really paused: any other error returns as it is.
func pauseSession(err error, base int, version session.Version, loaded []items.Item) error {
	// The Run's own interruption only: a provider may run another Run on
	// another Session, and the pause it returns, wrapped, is not this one's.
	ie, ok := err.(*InterruptedError)
	if !ok || ie.State == nil {
		return err
	}
	digest, derr := historyDigest(loaded)
	if derr != nil {
		return fmt.Errorf("agents: %w: the paused Run cannot be bound to its Session: %w", session.ErrInvalidHistory, derr)
	}
	ie.State.session = &sessionInfo{base: base, version: version, digest: digest}
	return err
}

// keepSession records an already known sessionInfo on a resumed Run's pause.
func keepSession(err error, info sessionInfo) {
	if ie, ok := err.(*InterruptedError); ok && ie.State != nil {
		ie.State.session = &info
	}
}

// RunStreamed prepares a streaming execution of agent with msg as the new
// user message. It validates its arguments, msg included, exactly as
// [Runner.Run] does and returns those errors immediately; it performs no I/O
// and does not call the provider. msg is copied before RunStreamed returns,
// so changes to it afterwards, including before the stream is iterated, do
// not affect the Run. The Run executes when the returned stream's
// [RunStream.Events] is ranged over.
//
// Concurrency and lifecycle: the returned stream is single-use and not
// concurrent-safe, see [RunStream]. Neither the stream nor the Run holds a
// resource that needs releasing: if the stream is never ranged over, nothing
// ever runs.
//
// Execution semantics are those of Run: the same transitions, validation,
// tool ordering, failure handling, and budgets, and for the same completed
// model responses the same [agent.Result]. The root execution streams from a
// provider implementing [model.StreamingProvider]; with any other provider,
// the stream carries every item, Agent, and finished event but no
// [RawModelEvent]. Nested AgentTool executions run as in Run, and their
// events are not delivered. See [RunStream] for ordering, backpressure,
// early exit, and the terminal outcome. With [WithSession], the Session is
// loaded when iteration starts and committed before the [RunFinishedEvent];
// see [WithSession].
func (r *Runner) RunStreamed(ctx context.Context, ag *agent.Agent, msg items.Message, opts ...RunOption) (*RunStream, error) {
	cfg, sess, err := r.withRunOptions(opts)
	if err != nil {
		return nil, err
	}
	if err := cfg.checkRun(ctx, ag); err != nil {
		return nil, err
	}
	checked, err := cfg.checkMessage(msg, sess != nil)
	if err != nil {
		return nil, err
	}
	if sess != nil {
		text := msg.Text
		return &RunStream{run: func(emit func(StreamEvent) bool) (*agent.Result, error) {
			return cfg.runSession(ctx, sess, ag, text, checked.parts, emit)
		}}, nil
	}
	msg.Parts, msg.History = nil, nil // checked holds the validated copies
	return &RunStream{run: func(emit func(StreamEvent) bool) (*agent.Result, error) {
		state := cfg.newMessageState(ag, msg, checked)
		state.emit = emit
		return cfg.runStreamedRoot(ctx, state)
	}}, nil
}

// runRoot runs a root execution that holds no Session, as one stretch of the
// Run's duration.
func (r *executor) runRoot(ctx context.Context, state *runState) (*agent.Result, error) {
	ctx, d := r.beginDuration(ctx, state.budget.elapsed)
	defer d.end()
	d.attach(state)
	return d.settle(r.run(ctx, state))
}

// runStreamedRoot is runRoot for a streaming Run. The stretch starts before
// the first event and ends after the last item event has been handled by the
// consumer, whose time counts.
func (r *executor) runStreamedRoot(ctx context.Context, state *runState) (*agent.Result, error) {
	ctx, d := r.beginDuration(ctx, state.budget.elapsed)
	defer d.end()
	d.attach(state)
	return d.settle(r.runStreamedState(ctx, state))
}

// runStreamedState announces the starting Agent and runs the loop. A
// context that is done before the start yields no event besides the
// finished one. Because consumer code runs between the final item event and
// the end, the context is checked again before success is reported, so a
// cancellation the consumer caused there is not reported as success.
func (r *executor) runStreamedState(ctx context.Context, state *runState) (*agent.Result, error) {
	if err := cancelled(ctx, "before model invocation"); err != nil {
		state.resume.release()
		return nil, withRunUsage(err, state)
	}
	if err := state.emitEvent(AgentUpdatedEvent{Agent: state.current}); err != nil {
		return nil, withRunUsage(err, state)
	}
	res, err := r.run(ctx, state)
	if err != nil {
		return nil, err
	}
	if err := cancelled(ctx, "before stream completion"); err != nil {
		// The Run finished and its tokens were spent.
		return nil, withRunUsage(err, state)
	}
	return res, nil
}
