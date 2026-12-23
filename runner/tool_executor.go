package runner

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/internal/callctx"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

// toolExecutor resolves, validates, and runs the function calls of one model
// turn for one execution. It is internal and holds no state beyond the
// Agent, the Runner's policy, and the Run's executor,
// which AgentTool invocations re-enter for their nested execution.
type toolExecutor struct {
	agent *agent.Agent
	// policy is the Runner's WithToolErrorPolicy value.
	policy ToolErrorPolicy
	runner *executor
}

// preparedCall is a fully validated call ready to execute.
type preparedCall struct {
	call   items.FunctionCall
	invoke tool.Invocation
	// timeout is the function tool's timeout; zero without one.
	timeout time.Duration
	// toolType is the kind of tool the call runs; an unresolved call counts
	// as a function tool.
	toolType tool.Type
	// approval and guards are the approval policy and guardrails of the
	// tool the call runs.
	approval tool.ApprovalPolicy
	guards   tool.Guards
	// unresolved reports a call to a tool the request did not offer, kept
	// under NotFound: ReturnErrorToModel: it runs nothing and is answered with
	// toolNotFoundResult.
	unresolved bool
	// rejection is the error output of a call whose arguments were rejected
	// under Arguments: ReturnErrorToModel: it runs nothing and is answered with it.
	// A paused state keeps it, like unresolved.
	rejection string
}

// skipped reports that the call runs nothing and is answered with
// skipResult.
func (p preparedCall) skipped() bool { return p.unresolved || p.rejection != "" }

// skipResult is the result of a skipped call.
func (p preparedCall) skipResult() items.FunctionResult {
	if p.unresolved {
		return toolNotFoundResult(p.call)
	}
	return items.FunctionResult{CallID: p.call.ID, Output: p.rejection, IsError: true}
}

// notFoundError returns the error for a call naming no offered tool, or nil
// when the policy keeps such a call as unresolved.
func (e toolExecutor) notFoundError(c items.FunctionCall) error {
	if e.policy.NotFound == ReturnErrorToModel {
		return nil
	}
	return fmt.Errorf("agents: %w: %q (call %q)",
		ErrToolNotFound, errfmt.Truncate(c.Name, errfmt.MaxKindInError), errfmt.Truncate(c.ID, errfmt.MaxKindInError))
}

// onRunGoroutine reports that the call must stay on the Run's goroutine: an
// AgentTool call runs a nested execution there. The handlers of other calls
// may run on goroutines of their own (see executeConcurrent).
func (p preparedCall) onRunGoroutine() bool { return p.toolType == tool.TypeAgent }

// prepareBatch validates the whole batch before any handler runs: batch size,
// call IDs (against the execution and within the batch), tool resolution,
// arguments, the AgentTool depth limit, and the Run's tool call budget. On
// success the batch is charged to the budget and the calls are registered
// in state. A call naming no offered tool fails the batch with
// ErrToolNotFound, or, under NotFound: ReturnErrorToModel, becomes an unresolved
// call: registered, but neither validated further nor charged. Rejected
// arguments fail the batch with a *tool.ArgumentsError, or, under
// Arguments: ReturnErrorToModel, make the call a rejected one, answered with an
// error result and likewise not charged.
//
// With paused, the batch is the one a paused Run already charged and
// registered: it is validated again (tools and arguments still fit) but
// neither checked against the registry, nor charged, nor registered twice.
// The calls the paused Run kept as unresolved stay unresolved, whatever
// tools the Agent has now, and need NotFound: ReturnErrorToModel again. The calls
// it rejected stay rejected with the same answer, and need
// Arguments: ReturnErrorToModel again.
func (e toolExecutor) prepareBatch(calls []items.FunctionCall, state *runState, paused *pendingBatch) ([]preparedCall, error) {
	replay := paused != nil
	if len(calls) == 0 {
		return nil, fmt.Errorf("agents: %w: tool step has no calls", ErrInvalidStep)
	}
	if len(calls) > maxToolCallsPerResponse {
		return nil, fmt.Errorf("agents: %w: %d function calls in one response, limit %d",
			tool.ErrLimitExceeded, len(calls), maxToolCallsPerResponse)
	}
	// Every replayed call has its paused state: the batch is replayed from
	// paused itself.
	if replay && len(calls) != len(paused.calls) {
		return nil, fmt.Errorf("agents: %w: the replayed batch has %d call(s) and the paused batch %d", ErrInvalidRunState, len(calls), len(paused.calls))
	}

	prepared := make([]preparedCall, 0, len(calls))
	seen := make(map[string]struct{}, len(calls))
	resolved := 0
	for i, c := range calls {
		if !replay {
			if err := state.checkCall(c); err != nil {
				return nil, err
			}
		}
		if _, dup := seen[c.ID]; dup {
			return nil, fmt.Errorf("agents: %w: call ID %q appears twice in one response",
				ErrDuplicateToolCall, errfmt.Truncate(c.ID, errfmt.MaxKindInError))
		}
		seen[c.ID] = struct{}{}

		p := preparedCall{call: c, toolType: tool.TypeFunction}
		var err error
		target, found := resolveTool(e.agent, c.Name)
		var pc pendingCall
		if replay {
			pc = paused.calls[i]
		}
		if pc.status == callRejected {
			// The paused Run answered this call; the answer stands, whatever
			// tools the Agent has now.
			if e.policy.Arguments != ReturnErrorToModel {
				return nil, fmt.Errorf("agents: %w: call %q was rejected before the pause",
					tool.ErrArguments, errfmt.Truncate(c.ID, errfmt.MaxKindInError))
			}
			// It keeps the tool type it had when it was rejected.
			p.toolType = pc.toolType
			p.rejection = pc.rejection
			prepared = append(prepared, p)
			continue
		}
		if !found ||
			!replay && state.isDisabled(c.Name) ||
			pc.status == callUnresolved {
			if err := e.notFoundError(c); err != nil {
				return nil, err
			}
			p.unresolved = true
			prepared = append(prepared, p)
			continue
		}
		p.toolType = target.toolType()
		if fnTool := target.function; fnTool != nil {
			p.approval, p.guards = fnTool.Approval(), fnTool.Guards()
			p.invoke, err = fnTool.Prepare(c.Arguments)
			if err == nil && fnTool.Timeout() > 0 {
				p.invoke = tool.WithDeadline(p.invoke, fnTool.Timeout())
				p.timeout = fnTool.Timeout()
			}
			if err == nil {
				p.invoke = withCallInfo(p.invoke, callctx.Info{CallID: c.ID, Execution: state.execInfo(state.current)})
			}
		} else {
			at := target.agentTool
			p.approval, p.guards = agentimpl.AgentToolApproval(at), agentimpl.AgentToolGuards(at)
			p.invoke, err = e.prepareAgentTool(at, c, state)
		}
		if err != nil {
			var ae *tool.ArgumentsError
			if errors.As(err, &ae) {
				ae.CallID, ae.Tool = c.ID, c.Name
				if e.policy.Arguments != ReturnErrorToModel {
					return nil, ae
				}
				p.invoke, p.timeout, p.rejection = nil, 0, toolArgumentsRejection(c, ae)
				prepared = append(prepared, p)
				continue
			}
			return nil, fmt.Errorf("agents: tool %q (call %q): %w", c.Name, errfmt.Truncate(c.ID, errfmt.MaxKindInError), err)
		}
		prepared = append(prepared, p)
		resolved++
	}

	if replay {
		return prepared, nil
	}
	if resolved > 0 {
		if err := state.budget.reserveToolCalls(resolved); err != nil {
			return nil, err
		}
	}
	for _, p := range prepared {
		state.acceptCall(p.call)
	}
	return prepared, nil
}

// prepareAgentTool validates an AgentTool call's arguments and the depth
// limit, and returns the invocation that runs the nested execution.
func (e toolExecutor) prepareAgentTool(t *agent.AgentTool, c items.FunctionCall, state *runState) (tool.Invocation, error) {
	input, err := agentimpl.DecodeAgentToolArguments(c.Arguments)
	if err != nil {
		return nil, err
	}
	if state.depth+1 > state.budget.maxDepth {
		return nil, fmt.Errorf("%w: agent tool %q would run at depth %d, limit %d",
			ErrAgentToolDepthExceeded, t.Name(), state.depth+1, state.budget.maxDepth)
	}
	call := items.CloneCall(c)
	return func(ctx context.Context) (tool.Outcome, error) {
		return e.runner.invokeAgentTool(ctx, state, t, call, input)
	}, nil
}

// invokeAgentTool runs t's target in a nested execution of parent's Run and
// converts its final output into a tool outcome, through t's output
// extractor if it has one. Run-level limits and cancellation are returned as
// fatal errors; any other nested failure is a handler failure wrapping
// ErrAgentToolFailed, subject to the failure policy.
func (r *executor) invokeAgentTool(ctx context.Context, parent *runState, t *agent.AgentTool, call items.FunctionCall, input string) (tool.Outcome, error) {
	target := t.Target()
	if target == nil {
		return tool.Outcome{}, fmt.Errorf("%w: agent tool %q targets an unbound agent ref", agent.ErrInvalidAgentTool, t.Name())
	}
	maxTurns := agentimpl.AgentToolMaxTurns(t)
	if maxTurns == 0 {
		maxTurns = DefaultMaxTurns
	}
	child := newChildRunState(parent, call.ID, target, input, maxTurns)
	res, err := r.runLoop(ctx, child, r.runSingleTurn, r.runTools)
	if err != nil {
		if isFatalToolError(ctx, err) {
			return tool.Outcome{}, err
		}
		// execute names the tool and call when it wraps the handler error.
		herr := fmt.Errorf("%w: %w", ErrAgentToolFailed, err)
		if le := (*turnLimitError)(nil); errors.As(err, &le) && le.state == child {
			// The child's own limit, not one a deeper execution raised.
			herr = &agentToolLimitError{err: herr}
		}
		return tool.Outcome{HandlerErr: herr}, nil
	}
	if agentimpl.AgentToolExtractor(t) != nil {
		return extractAgentToolOutput(ctx, parent, t, call, res)
	}
	var out string
	if res.LastAgent.OutputType() != nil {
		out, err = encodeStructuredAgentToolOutput(t.Name(), res.FinalOutput)
	} else {
		out, err = encodeAgentToolOutput(t.Name(), res.FinalOutput)
	}
	if err != nil {
		return tool.Outcome{}, err
	}
	return tool.Outcome{Output: out}, nil
}

// executeEach runs the prepared calls sequentially, in order, on the
// caller's goroutine, and passes each result to onResult as soon as its call
// returns, before the next call starts. Cancellation is checked before each
// call and after each handler returns, and is always fatal. Each handler
// runs at most once. An onResult error stops execution and is returned
// unchanged.
func (e toolExecutor) executeEach(ctx context.Context, prepared []preparedCall, state *runState, onResult func(items.FunctionResult) error) error {
	for _, p := range prepared {
		id := errfmt.Truncate(p.call.ID, errfmt.MaxKindInError)
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("agents: run cancelled before tool call %q: %w", id, err)
		}
		if p.skipped() {
			if err := onResult(p.skipResult()); err != nil {
				return err
			}
			continue
		}
		if err := state.fireToolStart(ctx, p.call, p.toolType); err != nil {
			return err
		}
		outcome, fatal := p.invoke(ctx)
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("agents: run cancelled during tool call %q: %w", id, err)
		}
		res, err := e.settle(p, outcome, fatal)
		if err != nil {
			return err
		}
		if err := e.finish(ctx, state, p, res, onResult); err != nil {
			return err
		}
	}
	return nil
}

// ownLimit reports whether herr is an AgentTool call's own limit: the
// LimitExceeded class. It looks at the direct handler error of an AgentTool
// call only, never through a chain.
func (e toolExecutor) ownLimit(p preparedCall, herr error) bool {
	_, ok := herr.(*agentToolLimitError)
	return p.toolType == tool.TypeAgent && ok
}

// settle classifies the outcome of a call: a fatal error or a handler error
// the policy does not report as a result fails the execution; anything else
// becomes the call's result. Both execution paths use it.
func (e toolExecutor) settle(p preparedCall, outcome tool.Outcome, fatal error) (items.FunctionResult, error) {
	call := p.call
	id := errfmt.Truncate(call.ID, errfmt.MaxKindInError)
	switch herr := outcome.HandlerErr; {
	case outcome.TimedOut && e.policy.LimitExceeded == AbortExecution:
		return items.FunctionResult{}, &tool.TimeoutError{Tool: call.Name, CallID: call.ID, Timeout: p.timeout}
	case outcome.TimedOut:
		return items.FunctionResult{CallID: call.ID, Output: tool.TimeoutOutput, IsError: true}, nil
	case fatal != nil:
		return items.FunctionResult{}, fmt.Errorf("agents: tool call %q: %w", id, fatal)
	case herr == nil:
		return items.FunctionResult{CallID: call.ID, Output: outcome.Output, Content: outcome.Content}, nil
	case e.ownLimit(p, herr) && e.policy.LimitExceeded == ReturnErrorToModel:
		return items.FunctionResult{CallID: call.ID, Output: agentToolLimitOutput, IsError: true}, nil
	case !e.ownLimit(p, herr) && e.policy.Execution == ReturnErrorToModel:
		return items.FunctionResult{CallID: call.ID, Output: toolErrorOutput, IsError: true}, nil
	default:
		return items.FunctionResult{}, fmt.Errorf("agents: %w: tool %q (call %q): %w", tool.ErrExecution, call.Name, id, herr)
	}
}

// finish fires the tool end hooks for a call's result and then passes the
// result to onResult.
func (e toolExecutor) finish(ctx context.Context, state *runState, p preparedCall,
	res items.FunctionResult, onResult func(items.FunctionResult) error) error {
	res, err := e.checkOutputGuardrails(ctx, state, p, res)
	if err != nil {
		return err
	}
	if err := state.fireToolEnd(ctx, p.call, p.toolType, res); err != nil {
		return err
	}
	return onResult(res)
}

// runsConcurrently reports whether a prepared batch takes the concurrent
// path: the limit allows more than one handler at a time, and the batch has
// at least two calls, at least one of them a function tool call. Any other
// batch runs through executeEach and starts no goroutine.
func (e toolExecutor) runsConcurrently(prepared []preparedCall, limit int) bool {
	// Unresolved and rejected calls run nothing, so only the others count.
	resolved, functions := 0, 0
	for _, p := range prepared {
		if p.skipped() {
			continue
		}
		resolved++
		if !p.onRunGoroutine() {
			functions++
		}
	}
	return limit >= 2 && resolved >= 2 && functions > 0
}

// toolBatch is the shared state of one concurrent batch. results is written
// at distinct indexes by the goroutine that ran each call and read only
// after the join; the first failure is guarded by mu.
type toolBatch struct {
	exec     toolExecutor
	prepared []preparedCall
	results  []items.FunctionResult
	cancel   context.CancelCauseFunc

	mu   sync.Mutex
	fail error
}

// failed records err as the batch's failure if it is the first one and
// cancels the batch context, so that running calls see the cancellation and
// pending ones do not start.
func (b *toolBatch) failed(err error) {
	b.mu.Lock()
	if b.fail == nil {
		b.fail = err
	}
	b.mu.Unlock()
	b.cancel(err)
}

// firstFailure returns the failure recorded first, or nil.
func (b *toolBatch) firstFailure() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.fail
}

// settle records the outcome of call i as its result, or as the batch's
// failure, by toolExecutor.settle.
func (b *toolBatch) settle(i int, outcome tool.Outcome, fatal error) {
	res, err := b.exec.settle(b.prepared[i], outcome, fatal)
	if err != nil {
		b.failed(err)
		return
	}
	b.results[i] = res
}

// work is the body of one pool goroutine: it takes function tool calls from
// queue, in call order, until the queue is empty or the batch context is
// done.
func (b *toolBatch) work(ctx context.Context, queue <-chan int, wg *sync.WaitGroup) {
	defer wg.Done()
	for i := range queue {
		if ctx.Err() != nil {
			return
		}
		outcome, fatal := invokeRecovered(ctx, b.prepared[i].invoke)
		b.settle(i, outcome, fatal)
	}
}

// invokeRecovered runs a function tool invocation on a pool goroutine and
// turns a panic outside the handler (argument decoding or output encoding)
// into a handler error, as callHandler does for the handler itself. The
// application cannot recover a panic on a goroutine it did not start.
func invokeRecovered(ctx context.Context, invoke tool.Invocation) (outcome tool.Outcome, fatal error) {
	defer func() {
		if r := recover(); r != nil {
			outcome, fatal = tool.Outcome{HandlerErr: fmt.Errorf("tool call panicked: %v", r)}, nil
		}
	}()
	return invoke(ctx)
}

// executeConcurrent runs a prepared batch with its function tool handlers on
// min(limit, function tool calls) goroutines, while the AgentTool calls run
// one at a time, in call order, on the caller's goroutine. hooks.Hooks and
// onResult run only on the caller's goroutine: tool start fires for every
// function tool call, in call order, before the pool starts, and for each
// AgentTool immediately before its nested execution; tool end and onResult
// follow in call order once every call has finished.
//
// The first failure in time cancels the context the other calls see. After
// the join, cancellation of ctx wins, then that first failure; in both cases
// no tool end hook fires and onResult is not called. Every goroutine has
// returned before executeConcurrent does, on every exit path.
func (e toolExecutor) executeConcurrent(ctx context.Context, prepared []preparedCall, state *runState,
	limit int, onResult func(items.FunctionResult) error) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("agents: run cancelled before tool call %q: %w",
			errfmt.Truncate(prepared[0].call.ID, errfmt.MaxKindInError), err)
	}
	functions := 0
	for _, p := range prepared {
		if p.onRunGoroutine() || p.skipped() {
			continue
		}
		functions++
		if err := state.fireToolStart(ctx, p.call, tool.TypeFunction); err != nil {
			return err
		}
	}

	bctx, cancel := context.WithCancelCause(ctx)
	batch := &toolBatch{exec: e, prepared: prepared, results: make([]items.FunctionResult, len(prepared)), cancel: cancel}
	queue := make(chan int, functions)
	for i, p := range prepared {
		if p.skipped() {
			batch.results[i] = p.skipResult()
		} else if !p.onRunGoroutine() {
			queue <- i
		}
	}
	close(queue)

	var wg sync.WaitGroup
	defer func() {
		cancel(nil)
		wg.Wait()
	}()
	for range min(limit, functions) {
		wg.Add(1)
		go batch.work(bctx, queue, &wg)
	}

	for i, p := range prepared {
		if !p.onRunGoroutine() || p.skipped() {
			continue
		}
		if bctx.Err() != nil {
			break
		}
		if err := state.fireToolStart(ctx, p.call, tool.TypeAgent); err != nil {
			batch.failed(err)
			break
		}
		outcome, fatal := p.invoke(bctx)
		batch.settle(i, outcome, fatal)
	}
	wg.Wait()

	if err := ctx.Err(); err != nil {
		return fmt.Errorf("agents: run cancelled during concurrent tool calls: %w", err)
	}
	if err := batch.firstFailure(); err != nil {
		return err
	}
	for i, p := range prepared {
		if p.skipped() {
			if err := onResult(batch.results[i]); err != nil {
				return err
			}
			continue
		}
		if err := e.finish(ctx, state, p, batch.results[i], onResult); err != nil {
			return err
		}
	}
	return nil
}

// withCallInfo makes invoke run its handler with info in its context
// ([tool.CallInfoFromContext]).
func withCallInfo(invoke tool.Invocation, info callctx.Info) tool.Invocation {
	return func(ctx context.Context) (tool.Outcome, error) {
		return invoke(callctx.With(ctx, info))
	}
}
