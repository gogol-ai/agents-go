package runner

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"slices"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// Resume continues a Run that paused for approval ([*InterruptedError]) from
// its state, with every pending call approved or rejected on it. agent is
// the Agent the original Run started with; the Agent the Run was executing
// is found by name among the Agents reachable from it through handoffs.
//
// Before any model call, hook, or handler runs, Resume fails with
// [ErrUndecidedApproval] if a pending call has no decision, and with
// [ErrInvalidRunState] if the state was already resumed, was Session-backed
// and is resumed without [WithSession] (or the reverse), needs response chaining the provider
// does not support, names an Agent that is not reachable from agent or that
// is ambiguous by name, or holds a batch whose tools or arguments no longer
// fit the Agent, including a call whose name the Agent now has as another
// kind of tool (a function tool call paused under a name that is now an
// AgentTool, or the reverse). It fails with [ErrDurationExceeded] if the
// time the Run spent has reached this Runner's [WithMaxDuration], and with
// [ErrToolCallBudgetExceeded] if the tool calls the Run reserved, the paused
// batch included, exceed this Runner's [WithMaxToolCalls] (after the
// options of this call). It validates the Runner and the Agent graph as
// [Runner.Run] does.
//
// The Run continues with the counters the state carries (turns, tool calls,
// usage) against this Runner's limits. The paused batch runs first, in call
// order: approved calls and calls that needed no approval run as in any
// batch (tool hooks fire now, and [WithToolConcurrency] applies), and each
// rejected call gets an error result for the model without running its
// handler or firing tool hooks. The tool-call budget is not charged again
// and approval policies are not evaluated again. The turn, model-attempt,
// and token limits are not checked at resume: they apply at the next model
// call, including one made by a nested execution of a replayed AgentTool
// call. The Run may pause again; the new [*InterruptedError] holds a new
// state.
//
// Resume with a configuration compatible with the one that paused: the same
// tools under the same names, with the same approval intent. A state holds
// no configuration, so the SDK checks only what it can see: the Agents by
// name, each pending call's tool by name and kind, its arguments against
// the current schema, the AgentTool depth limit, and the duration and
// tool-call budgets. It does not evaluate approval policies again (a call
// approved before the pause runs, and a call that needed no approval runs
// even if its tool needs approval now), and the handlers, schemas, and tool
// guardrails are the current ones. An application that changes tools while
// states are stored should record its own configuration version with each
// state and check it before resuming.
//
// Resume consumes state, except when it fails before anything of the paused
// batch ran: a context already done, a batch that no longer fits the Agent
// ([ErrInvalidRunState]), or a budget the state already exceeds. Such a
// state can be resumed again, for example with a corrected Agent. A ResumeStreamed stream that is never
// ranged over still consumes it. The returned result describes the whole Run, so
// [agent.Result.History] holds the history from before the pause too.
//
// Ownership: Resume copies everything it needs out of state before the Run
// starts, so nothing the Run produces aliases state, and later changes to
// state do not affect the Run. state is not concurrent-safe: do not use it
// from another goroutine during the call. agent is shared, not copied. A nil
// state fails with [ErrInvalidRunState], as does a zero RunState (it names
// no Agent). The options apply to this call only and are not stored in the
// state. ctx cancellation is handled as in [Runner.Run]. A state paused by a
// Session-backed Run is resumed with [WithSession]; see it for the Session
// check and the commit.
func (r *Runner) Resume(ctx context.Context, ag *agent.Agent, state *RunState, opts ...RunOption) (*agent.Result, error) {
	cfg, sess, err := r.withRunOptions(opts)
	if err != nil {
		return nil, err
	}
	if err := cfg.checkRun(ctx, ag); err != nil {
		return nil, err
	}
	st, err := cfg.restore(ag, state, sess != nil)
	if err != nil {
		return nil, err
	}
	if sess != nil {
		return cfg.resumeSession(ctx, sess, st, *state.session, nil)
	}
	return cfg.runRoot(ctx, st)
}

// ResumeStreamed is [Runner.Resume] for a streaming Run, with the semantics
// of [Runner.RunStreamed]: it validates immediately, runs when the returned
// stream's events are ranged over, and starts with an [AgentUpdatedEvent]
// for the Agent being resumed. A Run that pauses again emits an
// [ApprovalRequestedEvent] per pending call and ends with the new
// [*InterruptedError]. With [WithSession], the Session is checked when the
// events are first ranged over, not when the stream is created.
func (r *Runner) ResumeStreamed(ctx context.Context, ag *agent.Agent, state *RunState, opts ...RunOption) (*RunStream, error) {
	cfg, sess, err := r.withRunOptions(opts)
	if err != nil {
		return nil, err
	}
	if err := cfg.checkRun(ctx, ag); err != nil {
		return nil, err
	}
	st, err := cfg.restore(ag, state, sess != nil)
	if err != nil {
		return nil, err
	}
	if sess != nil {
		info := *state.session
		return &RunStream{run: func(emit func(StreamEvent) bool) (*agent.Result, error) {
			// The check runs when the stream starts, not when it is created:
			// the application may change the Session in between.
			return cfg.resumeSession(ctx, sess, st, info, emit)
		}}, nil
	}
	return &RunStream{run: func(emit func(StreamEvent) bool) (*agent.Result, error) {
		st.emit = emit
		return cfg.runStreamedRoot(ctx, st)
	}}, nil
}

// resumeSession continues a restored Session-backed Run (streaming when
// emit is not nil): it checks the Session is the one the Run paused on,
// runs, and commits once on the version the original Run loaded. The
// duration limit covers the check's Load and the commit too.
func (r *executor) resumeSession(ctx context.Context, sess session.Session, st *runState, info sessionInfo, emit func(StreamEvent) bool) (*agent.Result, error) {
	ctx, d := r.beginDuration(ctx, st.budget.elapsed)
	defer d.end()
	d.attach(st)
	if err := checkResumeSession(ctx, sess, info); err != nil {
		st.resume.release()
		return d.settle(nil, withRunUsage(err, st))
	}
	var res *agent.Result
	var err error
	if emit != nil {
		st.emit = emit
		res, err = d.settle(r.runStreamedState(ctx, st))
	} else {
		res, err = d.settle(r.run(ctx, st))
	}
	if err != nil {
		keepSession(err, info)
		return nil, err
	}
	return commitSession(ctx, sess, info.version, st, info.base, res)
}

// restore validates state against the Runner and the Agent graph and
// builds the root execution to continue, consuming state. It does no I/O
// and calls no hook or user function.
func (r *executor) restore(ag *agent.Agent, st *RunState, wantSession bool) (*runState, error) {
	if st == nil || st.consumed {
		return nil, fmt.Errorf("agents: %w: the state is nil or was already resumed", ErrInvalidRunState)
	}
	if wantSession != (st.session != nil) {
		if wantSession {
			return nil, fmt.Errorf("agents: %w: the state was not paused by a Session-backed Run; resume it without WithSession", ErrInvalidRunState)
		}
		return nil, fmt.Errorf("agents: %w: the state was paused by a Session-backed Run; resume it with WithSession", ErrInvalidRunState)
	}
	if limit := r.config.MaxDuration; limit > 0 && st.cp.Elapsed >= limit {
		return nil, fmt.Errorf("agents: %w: the Run spent %s before it paused and the limit is %s",
			errDurationCause, st.cp.Elapsed, limit)
	}
	// The paused batch was charged before the pause and is not charged
	// again; this Runner refuses it as reserveToolCalls would have.
	if limit := r.config.MaxToolCalls; st.cp.ToolCalls > limit {
		return nil, fmt.Errorf("agents: %w: the Run reserved %d tool call(s) before it paused and the limit is %d",
			ErrToolCallBudgetExceeded, st.cp.ToolCalls, limit)
	}
	if id, open := st.undecided(); open {
		return nil, fmt.Errorf("agents: %w: call %q", ErrUndecidedApproval, errfmt.Truncate(id, errfmt.MaxKindInError))
	}
	if st.chained && !supportsChaining(r.provider) {
		return nil, fmt.Errorf("agents: %w: the state continues a provider-side conversation and this provider does not support response chaining", ErrInvalidRunState)
	}
	reachable := reachableByHandoff(ag)
	current, err := agentByName(reachable, st.cp.Agent)
	if err != nil {
		return nil, err
	}
	if err := checkPendingKinds(current, &st.pending); err != nil {
		return nil, err
	}
	used := make(map[*agent.Agent]struct{}, len(st.cp.ToolsUsed))
	for _, name := range st.cp.ToolsUsed {
		a, err := agentByName(reachable, name)
		if err != nil {
			return nil, err
		}
		used[a] = struct{}{}
	}

	budget := newExecutionBudget(r.config)
	budget.turns, budget.toolCalls, budget.usage = st.cp.Turns, st.cp.ToolCalls, st.cp.Usage.usage()
	budget.elapsed = st.cp.Elapsed
	budget.receivedResponse = st.cp.Turns > 0
	budget.attempts = st.cp.ModelAttempts
	budget.unaccounted = st.cp.Unaccounted
	s := &runState{
		current:       current,
		items:         items.Clone(st.items),
		inputIndex:    st.cp.InputIndex,
		turn:          st.cp.Turn,
		outputRetries: st.cp.OutputRetries,
		maxTurns:      r.config.MaxTurns,
		budget:        budget,

		invocations: make(map[string]*invocationRecord, len(st.registry)),

		inputChecked:   true,
		inputOutcomes:  slices.Clone(st.inputOutcomes),
		outputOutcomes: slices.Clone(st.outputOutcomes),

		runHooks:        r.hooks,
		runOutputGuards: r.outputGuardrails,
		modelOverride:   r.model,
		runSettings:     r.runSettings,
		agentStarted:    true,
		defaults:        &r.settings,
		toolsUsed:       used,

		chained:     st.chained,
		chainNested: r.chaining,
		chainID:     st.chainID,
		chainBase:   st.chainBase,

		viewed:     st.viewed,
		viewPrefix: items.Clone(st.viewPrefix),
		viewFrom:   st.viewFrom,

		resume: st.pending.clone(st),
	}
	for _, rec := range st.registry {
		s.invocations[rec.id] = &invocationRecord{name: rec.name, arguments: bytes.Clone(rec.arguments), completed: rec.completed}
	}
	s.runID = st.cp.RunID
	st.consumed = true
	return s, nil
}

// checkPendingKinds fails with ErrInvalidRunState when ag offers the name
// of a pending call as another kind of tool than the one the call was
// paused, and approved, as: a function tool call would run as an AgentTool,
// or the reverse. Calls the paused Run answered itself (unknown tools,
// rejected arguments) keep their answer and are skipped, and so is a name
// ag no longer offers, which the replay handles as an unknown tool.
func checkPendingKinds(ag *agent.Agent, p *pendingBatch) error {
	for _, pc := range p.calls {
		c := pc.call
		if pc.status == callRejected || pc.status == callUnresolved {
			continue
		}
		var now tool.Type
		if _, ok := ag.Tool(c.Name); ok {
			now = tool.TypeFunction
		} else if _, ok := ag.AgentTool(c.Name); ok {
			now = tool.TypeAgent
		} else {
			continue
		}
		if now != pc.toolType {
			return fmt.Errorf("agents: %w: call %q was paused as a %s tool call and agent %q now has %q as a %s tool",
				ErrInvalidRunState, errfmt.Truncate(c.ID, errfmt.MaxKindInError), pc.toolType,
				errfmt.Truncate(ag.Name(), errfmt.MaxKindInError), errfmt.Truncate(c.Name, errfmt.MaxKindInError), now)
		}
	}
	return nil
}

// reachableByHandoff lists the distinct Agents reachable from start through
// handoffs, start included: the Agents a root execution can be running.
func reachableByHandoff(start *agent.Agent) []*agent.Agent {
	return reachableAgents([]*agent.Agent{start}, false)
}

// reachableAgents lists, in breadth-first order, the distinct Agents
// reachable from starts through handoffs and, with viaAgentTools, through
// AgentTools; starts are included. Nil starts and unbound refs are skipped.
func reachableAgents(starts []*agent.Agent, viaAgentTools bool) []*agent.Agent {
	seen := map[*agent.Agent]struct{}{}
	var out []*agent.Agent
	push := func(a *agent.Agent) {
		if a == nil {
			return
		}
		if _, ok := seen[a]; !ok {
			seen[a] = struct{}{}
			out = append(out, a)
		}
	}
	for _, a := range starts {
		push(a)
	}
	for i := 0; i < len(out); i++ {
		for _, h := range out[i].Handoffs() {
			push(h.Target())
		}
		if viaAgentTools {
			for _, t := range out[i].AgentTools() {
				push(t.Target())
			}
		}
	}
	return out
}

// agentByName finds the one Agent called name, or fails with
// ErrInvalidRunState when there is none or more than one.
func agentByName(agents []*agent.Agent, name string) (*agent.Agent, error) {
	var found *agent.Agent
	for _, a := range agents {
		if a.Name() != name {
			continue
		}
		if found != nil {
			return nil, fmt.Errorf("agents: %w: more than one reachable agent is named %q", ErrInvalidRunState, errfmt.Truncate(name, errfmt.MaxKindInError))
		}
		found = a
	}
	if found == nil {
		return nil, fmt.Errorf("agents: %w: no agent named %q is reachable from the agent given", ErrInvalidRunState, errfmt.Truncate(name, errfmt.MaxKindInError))
	}
	return found, nil
}

// historyDigest identifies a Session history: a SHA-256 over every item's
// stored encoding, each prefixed by its length. It fails when an item
// cannot be encoded.
func historyDigest(items []items.Item) (string, error) {
	h := sha256.New()
	var n [8]byte
	for _, it := range items {
		data, err := session.EncodeItem(it)
		if err != nil {
			return "", err
		}
		binary.BigEndian.PutUint64(n[:], uint64(len(data)))
		h.Write(n[:])
		h.Write(data)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// checkResumeSession loads session and checks it is the one the Run paused
// on, still at the version it loaded, before anything of the paused batch
// runs: a Session that has changed would fail the commit after the approved
// calls had already run, and a state resumed on another user's Session
// would be appended to it. It does I/O, so callers run it after the local
// validation of restore.
func checkResumeSession(ctx context.Context, sess session.Session, info sessionInfo) error {
	if err := cancelled(ctx, "before session load"); err != nil {
		return err
	}
	hist, err := sess.Load(ctx)
	if err != nil {
		return fmt.Errorf("agents: %w: %w", ErrSessionLoad, err)
	}
	if hist.Version != info.version {
		return fmt.Errorf("agents: %w: the Session is at version %d and the Run paused at version %d; nothing ran",
			session.ErrConflict, hist.Version, info.version)
	}
	digest, err := historyDigest(hist.Items)
	if err != nil {
		return fmt.Errorf("agents: %w: %w", session.ErrInvalidHistory, err)
	}
	if digest != info.digest {
		return fmt.Errorf("agents: %w: the state was paused on a different Session; nothing ran", ErrInvalidRunState)
	}
	return nil
}
