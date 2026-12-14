package runner

import (
	"context"
	"fmt"
	"slices"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/agentimpl"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// stepFunc executes one model turn against state. toolsFunc executes the
// tool calls of a continue step. Both are seams that let the loop be tested
// with controlled transitions.
type (
	stepFunc  func(ctx context.Context, state *runState) (stepResult, error)
	toolsFunc func(ctx context.Context, state *runState, step stepResult) (toolsOutcome, error)
)

// toolsOutcome reports whether the current Agent's tool use behavior made a
// result of the batch the final output, and its final text.
type toolsOutcome struct {
	final  bool
	output string
}

// run drives the execution loop using the real turn and tool implementations.
func (r *executor) run(ctx context.Context, state *runState) (*agent.Result, error) {
	res, err := r.runLoop(ctx, state, r.runSingleTurn, r.runTools)
	return res, withRunUsage(err, state)
}

// runLoop owns transition dispatch and
// result construction for one execution: the root of a Run, or a nested
// AgentTool execution re-entering it with a child state.
func (r *executor) runLoop(ctx context.Context, state *runState, step stepFunc, tools toolsFunc) (*agent.Result, error) {
	if !state.inputChecked {
		if err := r.checkInput(ctx, state); err != nil {
			return nil, err
		}
	}
	// A resumed execution first replays the tool batch it paused before.
	var replay *stepResult
	if p := state.resume; p != nil {
		replay = &stepResult{kind: stepContinue, calls: p.functionCalls(), items: p.items, responseID: p.responseID}
	}
	for {
		var res stepResult
		if replay != nil {
			res, replay = *replay, nil
			if err := cancelled(ctx, "before the resumed batch"); err != nil {
				state.resume.release()
				return nil, err
			}
		} else {
			if err := cancelled(ctx, "before model invocation"); err != nil {
				return nil, err
			}
			var err error
			res, err = step(ctx, state)
			if err != nil {
				if retry, rerr := r.retryInvalidOutput(state, res, err); rerr != nil {
					return nil, rerr
				} else if retry {
					continue
				}
				if handled, ok, herr := r.handleStepError(ctx, state, res, err); ok {
					return handled, herr
				}
				return nil, err
			}
			if err := validateStep(res); err != nil {
				return nil, err
			}
		}
		switch res.kind {
		case stepCompleted:
			return r.completedResult(state, res)
		case stepContinue:
			out, err := tools(ctx, state, res)
			if err != nil {
				// This execution's own claim error stays visible next to a
				// cancellation, joined with it. Only the error claimResume
				// returned qualifies, not one that merely wraps the sentinel,
				// such as a handler's error from a Resume of its own.
				if ce, ok := err.(*resumeClaimError); ok {
					return nil, ce.withContext(ctx)
				}
				if cerr := cancelled(ctx, "during tool processing"); cerr != nil {
					return nil, cerr
				}
				return nil, err
			}
			if !out.final {
				continue
			}
			// The final output comes from a tool result: no model call and
			// no turn. The batch's response still expects its tool results,
			// so the Run reports no response ID.
			done, err := state.complete(ctx, out.output, []items.Item{{Kind: items.ItemAssistant, Text: out.output}})
			if err != nil {
				if handled, ok, herr := r.handleStepError(ctx, state, done, err); ok {
					return handled, herr
				}
				return nil, err
			}
			return r.completedResult(state, done)
		case stepHandoff:
			from := state.current
			if err := state.runHandoffCallback(ctx, res); err != nil {
				return nil, err
			}
			if err := state.applyHandoff(res); err != nil {
				if cerr := cancelled(ctx, "during handoff"); cerr != nil {
					return nil, cerr
				}
				return nil, err
			}
			if err := state.fireHandoff(ctx, from, *res.handoffCall); err != nil {
				return nil, err
			}
			if err := state.runInputFilter(ctx, from, res.handoff); err != nil {
				return nil, err
			}
		default:
			// Unreachable: validateStep rejects every other kind.
			return nil, fmt.Errorf("agents: %w: unhandled transition %s", ErrInvalidStep, res.kind)
		}
	}
}

// completedResult builds the result of an execution from its completed step.
func (r *executor) completedResult(state *runState, res stepResult) (*agent.Result, error) {
	b := state.budget
	if (len(state.current.OutputGuardrails()) > 0 || len(state.runOutputGuards) > 0) && !res.outputChecked {
		// A controlled step must not bypass output guardrails.
		return nil, fmt.Errorf("agents: %w: completed step skipped the agent's output guardrails", ErrInvalidStep)
	}
	value := res.value
	if value == nil {
		if state.current.OutputType() != nil {
			// A controlled step must not bypass structured validation.
			return nil, fmt.Errorf("agents: %w: completed step of an agent with an output type carries no value", ErrInvalidStep)
		}
		value = res.output
	}
	final := items.Item{Kind: items.ItemAssistant, Text: res.output}
	if res.final != nil {
		final = items.Clone([]items.Item{*res.final})[0]
	}
	return agentimpl.NewResult(agent.Result{
		FinalOutput:      res.output,
		FinalItem:        &final,
		FinalOutputValue: value,
		AgentID:          state.current.ID(),
		RunID:            state.runID,
		Turns:            b.turns,
		RootTurns:        state.turn,
		OutputRetries:    state.outputRetries,
		Usage:            b.usage,
		LastAgent:        state.current,
		Guardrails:       state.guardrailReport(),
		LastResponseID:   res.responseID,
	}, state.items, state.inputIndex)
}

// cancelled returns the Run's cancellation error for phase (such as "during
// handoff") if ctx is done, and nil otherwise.
func cancelled(ctx context.Context, phase string) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("agents: run cancelled %s: %w", phase, err)
	}
	return nil
}

// checkInput evaluates the starting Agent's blocking input guardrails once,
// before the execution's first model invocation is admitted, and leaves its
// parallel ones for runSingleTurn. Guardrail evaluation consumes no turn.
func (r *executor) checkInput(ctx context.Context, state *runState) error {
	state.inputChecked = true
	ag := state.current
	if len(ag.InputGuardrails()) == 0 && len(state.runInputGuards) == 0 {
		return nil
	}
	if err := cancelled(ctx, "before input guardrails"); err != nil {
		return err
	}
	outcomes, err := evaluateGuardrails(ctx, guardrail.KindInput, ag.ID(), inputChecks(ag, state.runInputGuards, state.input, state.inputParts, false),
		func(rec guardrailRecord, gerr error) error {
			return state.reportGuardrail(ctx, guardrail.KindInput, false, nil, rec, gerr)
		})
	if cerr := cancelled(ctx, "during input guardrails"); cerr != nil {
		return cerr
	}
	if err != nil {
		return err
	}
	state.inputOutcomes = append(state.inputOutcomes, outcomes...)
	state.pendingParallel = inputChecks(ag, state.runInputGuards, state.input, state.inputParts, true)
	return nil
}

// parallelGuardrails evaluates parallel input guardrails on one goroutine
// while the Run goroutine performs the first model invocation.
type parallelGuardrails struct {
	// modelCtx is the context of the overlapped model invocation; a
	// tripwire or failure cancels it.
	modelCtx    context.Context
	cancelModel context.CancelFunc
	cancel      context.CancelFunc // guardrail context
	done        chan struct{}
	outcomes    []guardrail.Outcome
	// records are the evaluations, reported after the join.
	records []guardrailRecord
	err     error
}

func startParallelGuardrails(ctx context.Context, agentID runinfo.AgentID, checks []guardrailCheck) *parallelGuardrails {
	gctx, cancel := context.WithCancel(ctx)
	mctx, cancelModel := context.WithCancel(ctx)
	p := &parallelGuardrails{modelCtx: mctx, cancelModel: cancelModel, cancel: cancel, done: make(chan struct{})}
	go func() {
		defer close(p.done)
		p.outcomes, p.err = evaluateGuardrails(gctx, guardrail.KindInput, agentID, checks, func(rec guardrailRecord, gerr error) error {
			p.records = append(p.records, rec)
			return gerr
		})
		if p.err != nil {
			cancelModel()
		}
	}()
	return p
}

// wait joins the guardrail goroutine and returns its outcome and the
// records of the evaluations it made.
func (p *parallelGuardrails) wait() ([]guardrail.Outcome, []guardrailRecord, error) {
	<-p.done
	return p.outcomes, p.records, p.err
}

// stop cancels and joins the guardrail goroutine and releases both
// contexts. It is deferred on every exit path and safe after wait.
func (p *parallelGuardrails) stop() {
	p.cancel()
	<-p.done
	p.cancelModel()
}

// runSingleTurn performs one model invocation and interprets its response.
// It charges a turn immediately before Generate and does not execute tools.
func (r *executor) runSingleTurn(ctx context.Context, state *runState) (stepResult, error) {
	if err := cancelled(ctx, "before model invocation"); err != nil {
		return stepResult{}, err
	}
	if state.current == nil {
		return stepResult{}, fmt.Errorf("agents: %w: cannot prepare model request without current agent", ErrInvalidStep)
	}
	if !state.agentStarted {
		state.agentStarted = true
		if err := state.fireAgentStart(ctx); err != nil {
			return stepResult{}, err
		}
	}
	// Instructions are resolved while the request is prepared: a failure
	// charges no turn and calls nothing.
	instructions, err := state.resolveInstructions(ctx)
	if err != nil {
		return stepResult{}, err
	}
	// Enablement is decided per request too; calls in the response are
	// resolved against the operations this request offers.
	if err := state.resolveEnabled(ctx); err != nil {
		return stepResult{}, err
	}
	req, err := r.filterModelInput(ctx, state, state.modelRequest(instructions))
	if err != nil {
		return stepResult{}, err
	}
	if err := cancelled(ctx, "before model invocation"); err != nil {
		return stepResult{}, err
	}
	if err := state.budget.admitModelTurn(state); err != nil {
		return stepResult{recoverable: err}, err
	}
	// Model hooks run outside the window of the parallel guardrail
	// goroutine: start before it is started, end after it is joined.
	if err := state.fireLLMStart(ctx, req); err != nil {
		return stepResult{}, err
	}

	// Parallel input guardrails overlap only this, the first model
	// invocation; they are joined before anything from it is used.
	genCtx := ctx
	var par *parallelGuardrails
	if checks := state.pendingParallel; checks != nil {
		state.pendingParallel = nil
		par = startParallelGuardrails(ctx, state.current.ID(), checks)
		defer par.stop()
		genCtx = par.modelCtx
	}

	resp, err := r.generate(genCtx, state, req)
	if err == errStreamClosed {
		return stepResult{}, err
	}
	if par != nil {
		outcomes, records, gerr := par.wait()
		if cerr := cancelled(ctx, "after model invocation"); cerr != nil {
			return stepResult{}, cerr
		}
		// The evaluations are reported on the Run's goroutine, in order; a
		// tripwire or failure is the last of them.
		for _, rec := range records {
			var recErr error
			if rec.verdict == hooks.GuardrailTripped || rec.verdict == hooks.GuardrailFailed {
				recErr = gerr
			}
			if herr := state.reportGuardrail(ctx, guardrail.KindInput, true, nil, rec, recErr); herr != nil && recErr == nil {
				return stepResult{}, herr
			}
		}
		if gerr != nil {
			// A tripwire or guardrail failure outranks the model's outcome,
			// including an error caused by cancelling the invocation.
			return stepResult{}, gerr
		}
		state.inputOutcomes = append(state.inputOutcomes, outcomes...)
	}
	if cerr := cancelled(ctx, "after model invocation"); cerr != nil {
		return stepResult{}, cerr
	}
	if err != nil {
		return stepResult{}, err
	}
	if err := state.fireLLMEnd(ctx, resp); err != nil {
		return stepResult{}, err
	}

	turn, err := model.Interpret(resp)
	if err != nil {
		return stepResult{}, err
	}
	if len(turn.Calls) > 0 {
		res, err := classifyCalls(state, turn)
		res.responseID = resp.ID
		return res, err
	}
	// A refused answer ends the execution before validation, guardrails,
	// and the Agent-end hook, and leaves nothing in history.
	if turn.Refusal {
		re := &RefusalError{Refusal: turn.Final}
		return stepResult{recoverable: re}, re
	}
	// The accepted answer is recorded with the response's reasoning and
	// provider items, in response order.
	res, err := state.complete(ctx, turn.Final, turn.Items)
	res.responseID = resp.ID
	// Only a rejection by the output type of the model's own answer can be
	// retried; the response's outputs are kept to be recorded with it.
	if fe, ok := err.(*output.Error); ok {
		res.rejected, res.items = fe, turn.Items
	}
	return res, err
}

// complete accepts text as the current Agent's final answer and records
// items, the answer's history items in order, with their item events. It is
// shared by a model's final answer and a final output taken from a tool
// result, so both pass the same steps in the same order.
func (s *runState) complete(ctx context.Context, text string, list []items.Item) (stepResult, error) {
	ag := s.current
	// Structured validation precedes recording, so a rejected answer leaves
	// no history item and no item event; a corrective retry records the
	// response's items itself.
	value, err := acceptOutput(ag.OutputType(), text, ag.ID())
	if err != nil {
		return stepResult{recoverable: err}, err
	}
	// Output guardrails follow validation and precede recording, so a
	// rejected answer leaves no item, no event, and nothing to commit.
	if len(ag.OutputGuardrails()) > 0 || len(s.runOutputGuards) > 0 {
		outcomes, err := evaluateGuardrails(ctx, guardrail.KindOutput, ag.ID(), outputChecks(ag, s.runOutputGuards, text),
			func(rec guardrailRecord, gerr error) error {
				return s.reportGuardrail(ctx, guardrail.KindOutput, false, nil, rec, gerr)
			})
		if cerr := cancelled(ctx, "during output guardrails"); cerr != nil {
			return stepResult{}, cerr
		}
		if err != nil {
			return stepResult{}, err
		}
		s.outputOutcomes = append(s.outputOutcomes, outcomes...)
	}
	if err := s.fireAgentEnd(ctx, text); err != nil {
		return stepResult{}, err
	}
	var final *items.Item
	for _, it := range list {
		if err := s.appendItem(it); err != nil {
			return stepResult{}, err
		}
		if err := s.emitItem(outputEventName(it), it, ""); err != nil {
			return stepResult{}, err
		}
		if it.Kind == items.ItemAssistant {
			final = &it
		}
	}
	return stepResult{kind: stepCompleted, output: text, final: final, value: value, outputChecked: true}, nil
}

// acceptOutput validates a final answer produced by agentID against t. A nil
// t means plain text: the text itself is the value. Otherwise it returns a
// fresh decoded value or an *output.Error.
func acceptOutput(t *output.Type, text string, agentID runinfo.AgentID) (any, error) {
	if t == nil {
		return text, nil
	}
	return t.Decode(text, agentID)
}

// generate performs the model invocation of one turn. The root execution of
// a streaming Run uses the provider's streaming capability when it has one,
// forwarding deltas as RawModelEvents; everything else calls Generate.
// Errors are wrapped as provider failures (or model.ErrInvalidStream);
// errStreamClosed reports that the consumer stopped.
func (r *executor) generate(ctx context.Context, state *runState, req model.Request) (model.Response, error) {
	resp, err := r.invokeWithRetry(ctx, state, req)
	if err != nil {
		return model.Response{}, err
	}
	// Usage is validated and counted before hooks and interpretation see
	// the response, on the Run's goroutine.
	if err := state.budget.addUsage(resp.Usage); err != nil {
		return model.Response{}, err
	}
	return resp, nil
}

// invokeModel calls the provider, streaming when generate's rules say so.
// delivered is set once a stream event of this call reached the consumer.
func (r *executor) invokeModel(ctx context.Context, state *runState, req model.Request, delivered *bool) (model.Response, error) {
	if sp, ok := r.provider.(model.StreamingProvider); ok && state.emit != nil {
		agentID := state.current.ID()
		resp, stopped, err := model.Consume(sp.GenerateStream(ctx, req), func(ev model.StreamEvent) bool {
			*delivered = true
			return state.emitEvent(RawModelEvent{AgentID: agentID, Event: ev}) == nil
		})
		if stopped {
			return model.Response{}, errStreamClosed
		}
		return resp, err
	}
	resp, err := r.provider.Generate(ctx, req)
	if err != nil {
		return model.Response{}, fmt.Errorf("agents: model provider failed: %w", err)
	}
	return resp, nil
}

// runTools validates the step's whole call batch, records the model's
// outputs, executes the calls, and records their results in call order.
// Then it consults the current Agent's tool use behavior, which may make a
// result the final output.
func (r *executor) runTools(ctx context.Context, state *runState, step stepResult) (toolsOutcome, error) {
	exec := toolExecutor{
		agent:  state.current,
		policy: r.toolErrors,
		runner: r,
	}
	replay := state.resume
	state.resume = nil
	prepared, err := exec.prepareBatch(step.calls, state, replay)
	if err != nil {
		if replay != nil {
			replay.release()
			return toolsOutcome{}, fmt.Errorf("agents: %w: the paused batch no longer fits the agent: %w", ErrInvalidRunState, err)
		}
		return toolsOutcome{}, err
	}
	rejected := map[string]string{} // call ID -> rejection reason, for rejected calls
	if replay == nil {
		needs, err := exec.needsApproval(ctx, prepared, state)
		if err != nil {
			return toolsOutcome{}, err
		}
		if slices.Contains(needs, true) {
			return toolsOutcome{}, r.pause(state, step, prepared, needs)
		}
	} else {
		if err := r.claimResume(ctx, state, replay, prepared); err != nil {
			return toolsOutcome{}, err
		}
		prepared = replay.rejectDenied(prepared, rejected)
	}
	prepared, err = exec.checkInputGuardrails(ctx, prepared, state, rejected)
	if err != nil {
		return toolsOutcome{}, err
	}
	types, err := state.recordStepItems(step, fixedToolTypes(prepared))
	if err != nil {
		return toolsOutcome{}, err
	}
	calls := make(map[string]items.FunctionCall, len(step.calls))
	for _, c := range step.calls {
		calls[c.ID] = c
	}
	results := make([]agent.ToolCallResult, 0, len(step.calls))
	record := func(res items.FunctionResult) error {
		it := items.Item{Kind: items.ItemToolResult, ToolResult: &res}
		if err := state.appendItem(it); err != nil {
			return err
		}
		results = append(results, agent.ToolCallResult{Call: calls[res.CallID], Result: res, ToolType: types[res.CallID]})
		return state.emitItem(ItemEventToolOutput, it, types[res.CallID])
	}
	// Rejected calls get their result in call order, between the results of
	// the calls that ran; they fire no tool hooks.
	next := 0
	flushRejected := func(until string) error {
		for ; next < len(step.calls) && step.calls[next].ID != until; next++ {
			id := step.calls[next].ID
			reason, ok := rejected[id]
			if !ok {
				continue
			}
			if err := record(items.FunctionResult{CallID: id, Output: rejectionOutput(reason), IsError: true}); err != nil {
				return err
			}
		}
		next++ // the call named by until
		return nil
	}
	ordered := func(res items.FunctionResult) error {
		if err := flushRejected(res.CallID); err != nil {
			return err
		}
		return record(res)
	}
	if exec.runsConcurrently(prepared, r.toolConcurrency) {
		err = exec.executeConcurrent(ctx, prepared, state, r.toolConcurrency, ordered)
	} else {
		err = exec.executeEach(ctx, prepared, state, ordered)
	}
	if err == nil {
		err = flushRejected("")
	}
	if err != nil {
		return toolsOutcome{}, err
	}
	state.markToolsUsed()
	// Results are recorded in call order by both execution paths.
	output, final, err := state.decideToolUse(ctx, results)
	return toolsOutcome{final: final, output: output}, err
}

// outputEventName names the item event of a recorded model output other than
// a function call: reasoning and provider items have their own events, and
// assistant text and refusals are message output.
func outputEventName(it items.Item) ItemEventName {
	switch it.Kind {
	case items.ItemReasoning:
		return ItemEventReasoning
	case items.ItemProvider:
		return ItemEventProviderItem
	default:
		return ItemEventMessageOutput
	}
}

// classifyCalls splits a tool turn's calls into tool calls (function tools
// and AgentTools) and handoff requests using the current Agent's handoffs
// enabled for the request. A response with exactly one
// handoff call and nothing else is a handoff; one with several handoffs, or a
// handoff mixed with tool calls, is rejected before anything executes. Names
// matching no handoff are left to the tool executor, which rejects unknown
// tools.
func classifyCalls(state *runState, turn model.Turn) (stepResult, error) {
	ag := state.current
	var (
		h       agent.HandoffView
		hc      *items.FunctionCall
		matched int
	)
	for i := range turn.Calls {
		if found, ok := ag.Handoff(turn.Calls[i].Name); ok && !state.isDisabled(found.Name()) {
			matched++
			h, hc = found, &turn.Calls[i]
		}
	}
	switch {
	case matched == 0:
		return stepResult{kind: stepContinue, calls: turn.Calls, items: turn.Items}, nil
	case len(turn.Calls) > 1:
		return stepResult{}, fmt.Errorf("agents: %w: response has %d handoff call(s) and %d tool call(s); exactly one handoff and no other calls is allowed",
			agent.ErrAmbiguousHandoff, matched, len(turn.Calls)-matched)
	}
	args, err := h.DecodeArgs(hc)
	if err != nil {
		return stepResult{}, err
	}
	return stepResult{kind: stepHandoff, items: turn.Items, handoffCall: hc, handoff: h, handoffArgs: args}, nil
}

// pause ends the execution before a batch that needs approval. The batch is
// validated and charged but nothing of it has run or been recorded; the
// state holds it. Only the root execution can pause: the agent graph check
// keeps approval policies out of nested executions.
func (r *executor) pause(state *runState, step stepResult, prepared []preparedCall, needs []bool) error {
	if state.depth > 0 {
		return fmt.Errorf("agents: %w: a nested execution cannot pause", ErrUnsupportedApproval)
	}
	ie := state.interrupt(step, prepared, needs)
	for _, req := range ie.Pending {
		// A consumer that stops at an approval request still gets the pause:
		// the Run is already stopped here, so the state stays resumable and
		// RunStream.Result reports it next to ErrStreamClosed.
		if state.emitEvent(ApprovalRequestedEvent{AgentID: state.current.ID(), Request: tool.CloneApprovalRequest(req)}) != nil {
			break
		}
	}
	return ie
}

// rejectDenied returns the replayed calls that still run: those the
// application did not reject. Each rejected call's reason is added to
// rejected.
func (p *pendingBatch) rejectDenied(prepared []preparedCall, rejected map[string]string) []preparedCall {
	var run []preparedCall
	for i, c := range prepared {
		if pc := p.calls[i]; pc.status == callNeedsApproval && pc.decision != nil && !pc.decision.approved {
			rejected[c.call.ID] = pc.decision.reason
			continue
		}
		run = append(run, c)
	}
	return run
}

// recordStepItems records and emits the items of a tool step, then anchors
// the response chain at the step's response. It returns the tool type of
// each call by call ID.
func (s *runState) recordStepItems(step stepResult, fixed map[string]tool.Type) (map[string]tool.Type, error) {
	types := make(map[string]tool.Type, len(step.calls))
	for _, it := range step.items {
		if err := s.appendItem(it); err != nil {
			return nil, err
		}
		var err error
		if it.Kind == items.ItemToolCall {
			tt, ok := fixed[it.ToolCall.ID]
			if !ok {
				tt = s.toolType(it.ToolCall.Name)
			}
			types[it.ToolCall.ID] = tt
			err = s.emitItem(ItemEventToolCalled, it, tt)
		} else {
			err = s.emitItem(outputEventName(it), it, "")
		}
		if err != nil {
			return nil, err
		}
	}
	s.anchor(step.responseID)
	return types, nil
}

// fixedToolTypes returns the tool type to report for the calls of prepared
// whose type is not the current Agent's to decide: an unresolved call is
// reported as a function tool, and a rejected call keeps the type it had
// when it was rejected. It is nil when there are none.
func fixedToolTypes(prepared []preparedCall) map[string]tool.Type {
	var out map[string]tool.Type
	for _, p := range prepared {
		var tt tool.Type
		switch {
		case p.unresolved:
			tt = tool.TypeFunction
		case p.rejection != "":
			tt = p.toolType()
		default:
			continue
		}
		if out == nil {
			out = make(map[string]tool.Type)
		}
		out[p.call.ID] = tt
	}
	return out
}
