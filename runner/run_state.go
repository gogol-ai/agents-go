package runner

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/gogol-ai/agents-go/internal/jsonobject"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/tool"
)

// runState is the mutable state of a single execution: the root execution
// of a Run, or one nested AgentTool execution within it.
//
// A runState is created by each Run call (the root) or AgentTool invocation
// (a child), owned exclusively by that call, and never stored on a Runner or
// Agent. It is not serialized. A child never references its parent's items.
type runState struct {
	// outputRetries counts the corrective re-prompts the root execution has
	// made after a rejected structured answer (WithInvalidFinalOutputRetries).
	outputRetries int
	// current is the Agent executing the next turn. It starts as the Run's
	// Agent and changes only when a handoff is accepted.
	current *agent.Agent
	items   []items.Item
	// inputIndex is the position of this execution's user item in items:
	// 0, or the length of the history placed before it.
	inputIndex int
	// turn counts model invocations started in this execution.
	turn int
	// maxTurns is this execution's local model-invocation limit.
	maxTurns int
	// budget is shared by the root execution and all of its nested
	// executions. Runner.Run always sets it for the root.
	budget *executionBudget
	// depth is 0 for the root execution and parent.depth+1 for a child.
	depth int
	// parentCallID is the AgentTool call that created a child, reported to
	// hooks; it is empty for the root.
	parentCallID string
	// runID is the Run's ID, shared by every execution of the Run.
	runID runinfo.RunID
	// execID is this execution's ID: "" for the root, derived from the
	// parent's ID and parentCallID for a child.
	execID runinfo.ExecutionID
	// parentExecID is the parent's execID for a child, reported to hooks;
	// it is empty for the root and for a child of the root.
	parentExecID runinfo.ExecutionID
	// invocations records every accepted tool call ID in this execution.
	invocations map[string]*invocationRecord
	// emit delivers stream events. It is set only on the root state of a
	// streaming Run; nested executions and non-streaming Runs leave it nil,
	// which makes every emission a no-op.
	emit func(StreamEvent) bool

	// input is this execution's new input text, and inputParts its content
	// parts (root executions only), checked by input guardrails.
	input      string
	inputParts []items.ContentPart
	// inputChecked is set once the starting Agent's input guardrails were
	// started; pendingParallel holds its parallel ones until the first
	// model invocation.
	inputChecked    bool
	pendingParallel []guardrailCheck
	// inputOutcomes and outputOutcomes record guardrails that passed.
	inputOutcomes  []guardrail.Outcome
	outputOutcomes []guardrail.Outcome

	// runHooks are the Runner's lifecycle hooks, shared by the root and all
	// nested executions of a Run. agentStarted reports that the current
	// Agent's activation already fired its start hooks; a handoff resets it.
	runHooks []hooks.Hooks
	// runInputGuards and runOutputGuards are the Runner's guardrails, set
	// only on the root execution; nested executions never evaluate them.
	runInputGuards  []*guardrail.Input
	runOutputGuards []*guardrail.Output
	// modelOverride replaces every Agent's model when not empty, and
	// runSettings, when set, overrides the Agent's settings
	// (OverrideModel, OverrideModelSettings). Nested executions inherit both.
	modelOverride string
	runSettings   *model.Settings
	agentStarted  bool

	// defaults are the Runner's default model settings, shared read-only by
	// the root and all nested executions of a Run.
	defaults *model.Settings
	// toolsUsed holds the Agents that had a tool batch executed in this
	// execution; a forced tool choice no longer applies to them.
	toolsUsed map[*agent.Agent]struct{}
	// disabled holds the names of the current Agent's operations disabled
	// for the latest request, or nil when none is. Calls in the response to
	// that request are resolved against it.
	disabled map[string]struct{}

	// chained reports that this execution's requests continue from its
	// latest response with an ID. chainID is that response's ID, or the
	// Run's starting previous response, and chainBase the index of the first
	// item after its outputs; requests carry s.items[chainBase:] and name
	// chainID. Both are zero until the first anchor. chainNested is the Runner's WithResponseChaining,
	// inherited by nested executions.
	chained     bool
	chainNested bool
	chainID     string
	chainBase   int

	// resume is the paused batch a resumed execution replays before its
	// first model call: the batch was validated and charged before the
	// pause, and its decisions are in place. runTools consumes it.
	resume *pendingBatch

	// viewed reports that a handoff input filter ran in this execution.
	// Requests then carry viewPrefix, the filter's result, followed by
	// s.items[viewFrom:], until chaining resumes. The recorded items are
	// never changed by a filter.
	viewed     bool
	viewPrefix []items.Item
	viewFrom   int
}

// anchor records that the provider now holds the history up to the outputs
// of the response with id, which were just appended. It does nothing when
// the execution is not chained or the response had no ID, so the outputs of
// an ID-less response are sent with the next request.
func (s *runState) anchor(id string) {
	if s.chained && id != "" {
		s.chainID, s.chainBase = id, len(s.items)
	}
}

// guardrailReport returns the outcomes of the guardrails that passed, or nil
// when none ran.
func (s *runState) guardrailReport() *guardrail.Report {
	if len(s.inputOutcomes) == 0 && len(s.outputOutcomes) == 0 {
		return nil
	}
	return &guardrail.Report{Input: slices.Clone(s.inputOutcomes), Output: slices.Clone(s.outputOutcomes)}
}

// emitEvent delivers ev if this state streams. It returns errStreamClosed
// when the consumer stopped; callers must then stop the Run.
func (s *runState) emitEvent(ev StreamEvent) error {
	if s.emit == nil || s.emit(ev) {
		return nil
	}
	return errStreamClosed
}

// emitItem delivers an independent copy of it as an item event.
func (s *runState) emitItem(name ItemEventName, it items.Item, tt tool.Type) error {
	if s.emit == nil {
		return nil
	}
	return s.emitEvent(ItemEvent{AgentID: s.current.ID(), Name: name, Item: items.Clone([]items.Item{it})[0], ToolType: tt})
}

// toolType returns the kind of the current Agent's tool named name; a name
// it has no tool for counts as a function tool.
func (s *runState) toolType(name string) tool.Type {
	t, _ := resolveTool(s.current, name)
	return t.toolType()
}

// invocationRecord is the Run-scoped identity of an accepted tool call.
type invocationRecord struct {
	name      string
	arguments json.RawMessage
	completed bool
}

// newRunState initializes state for agent with exactly one user Item made
// of input and parts. parts must be validated and owned by the state; the
// item gets content only when there are parts.
func newRunState(ag *agent.Agent, input string, parts ...items.ContentPart) *runState {
	user := items.Item{Kind: items.ItemUser, Text: input}
	if len(parts) > 0 {
		user.Content = &items.UserContent{Parts: parts}
	} else {
		parts = nil
	}
	return &runState{
		current:    ag,
		items:      []items.Item{user},
		input:      input,
		inputParts: parts,
	}
}

// newRootRunState initializes the root execution of a Run with a fresh
// budget built from config. [Runner.newRootState] adds the Runner's hooks
// and default settings.
func newRootRunState(ag *agent.Agent, input string, config RunConfig, parts ...items.ContentPart) *runState {
	s := newRunState(ag, input, parts...)
	s.budget = newExecutionBudget(config)
	s.maxTurns = config.MaxTurns
	s.runID = runinfo.RunID(newRandomID())
	return s
}

// prependHistory puts loaded Session history (an independent, validated
// snapshot) before a fresh root state's user input and makes registry its
// call registry (every loaded call accepted and completed, so loaded IDs
// cannot be reused). It returns the index of the first item this Run adds.
func (s *runState) prependHistory(loaded []items.Item, registry map[string]*invocationRecord) int {
	list := make([]items.Item, 0, len(loaded)+len(s.items))
	list = append(list, loaded...)
	s.items = append(list, s.items...)
	if len(registry) > 0 {
		s.invocations = registry
	}
	s.inputIndex = len(loaded)
	return len(loaded)
}

// newChildRunState initializes a nested execution for an AgentTool call: its
// own history holding only its text input (never content parts), its own call registry and turn count, the
// parent's budget, and depth parent.depth+1.
func newChildRunState(parent *runState, callID string, target *agent.Agent, input string, maxTurns int) *runState {
	s := newRunState(target, input)
	s.budget = parent.budget
	s.runHooks = parent.runHooks
	s.defaults = parent.defaults
	s.modelOverride, s.runSettings = parent.modelOverride, parent.runSettings
	s.chained, s.chainNested = parent.chainNested, parent.chainNested
	s.depth = parent.depth + 1
	s.parentCallID = callID
	s.runID = parent.runID
	s.execID = childExecutionID(parent.execID, callID)
	s.parentExecID = parent.execID
	s.maxTurns = maxTurns
	return s
}

// checkCall reports whether call may be accepted: its ID must be non-empty
// and not already used in this Run.
func (s *runState) checkCall(call items.FunctionCall) error {
	if call.ID == "" {
		return fmt.Errorf("agents: %w: function call has no call ID", model.ErrInvalidResponse)
	}
	rec, ok := s.invocations[call.ID]
	if !ok {
		return nil
	}
	if rec.name != call.Name || !jsonobject.SameJSON(rec.arguments, call.Arguments) {
		return fmt.Errorf("agents: %w: call ID %q reused with a different tool or arguments",
			ErrDuplicateToolCall, errfmt.Truncate(call.ID, errfmt.MaxKindInError))
	}
	return fmt.Errorf("agents: %w: call ID %q was already used in this run",
		ErrDuplicateToolCall, errfmt.Truncate(call.ID, errfmt.MaxKindInError))
}

// acceptCall registers a checked call.
func (s *runState) acceptCall(call items.FunctionCall) {
	if s.invocations == nil {
		s.invocations = make(map[string]*invocationRecord)
	}
	s.invocations[call.ID] = &invocationRecord{name: call.Name, arguments: bytes.Clone(call.Arguments)}
}

// appendItem adds an item to the history after validating it. A tool result
// must reference an accepted call that has no result yet.
func (s *runState) appendItem(it items.Item) error {
	if err := validateItem(it); err != nil {
		return err
	}
	if it.Kind == items.ItemToolResult {
		rec, ok := s.invocations[it.ToolResult.CallID]
		if !ok || rec.completed {
			return fmt.Errorf("agents: %w: tool result does not match a pending call", ErrInvalidStep)
		}
		rec.completed = true
	}
	s.items = append(s.items, it)
	return nil
}

// modelRequest builds a request from the current Agent's configuration and
// independent copies of the history and tool schemas. The order is function
// tools, then AgentTools, then handoffs, each in registration order.
func (s *runState) modelRequest(instructions string) model.Request {
	req := model.Request{
		Model:              cmp.Or(s.modelOverride, s.current.Model()),
		Instructions:       instructions,
		Items:              s.requestItems(),
		Output:             s.current.OutputType().ModelSchema(),
		PreviousResponseID: s.chainID,
	}
	// The view's settings are already a deep copy the request may own; a
	// merge shares values with the Runner's settings, so only a merged
	// result is copied again.
	req.Settings = s.current.Settings()
	if s.defaults != nil || s.runSettings != nil {
		settings := req.Settings
		if s.defaults != nil {
			settings = model.MergeSettings(*s.defaults, settings)
		}
		if s.runSettings != nil {
			settings = model.MergeSettings(settings, *s.runSettings)
		}
		req.Settings = model.CloneSettings(settings)
	}
	tools, agentTools, handoffs := s.current.Tools(), s.current.AgentTools(), s.current.Handoffs()
	if n := len(tools) + len(agentTools) + len(handoffs) - len(s.disabled); n > 0 {
		req.Tools = make([]model.ToolDefinition, 0, n)
		for _, t := range tools {
			if s.isDisabled(t.Name()) {
				continue
			}
			req.Tools = append(req.Tools, model.ToolDefinition{
				Name:        t.Name(),
				Description: t.Description(),
				Parameters:  bytes.Clone(t.Schema()),
				Native:      t.NativeForm(),
			})
		}
		for _, t := range agentTools {
			if s.isDisabled(t.Name()) {
				continue
			}
			req.Tools = append(req.Tools, model.ToolDefinition{
				Name:        t.Name(),
				Description: t.Description(),
				Parameters:  t.Parameters(),
			})
		}
		for _, h := range handoffs {
			if s.isDisabled(h.Name()) {
				continue
			}
			req.Tools = append(req.Tools, model.ToolDefinition{
				Name:        h.Name(),
				Description: h.Description(),
				Parameters:  h.Parameters(),
			})
		}
	}
	req.HostedTools = s.current.HostedTools()
	// A tool choice needs operations or hosted tools to choose from, and a
	// forced one applies only until the Agent has used tools in this
	// execution. A hosted tool call is not such a use: the SDK runs nothing.
	_, used := s.toolsUsed[s.current]
	if c := req.Settings.ToolChoice; c.Mode() == model.ToolChoiceModeTool && s.isDisabled(c.Name()) {
		// A named choice of an operation disabled for this request is
		// dropped, like a forced choice once tools were used.
		req.Settings.ToolChoice = model.ToolChoice{}
	}
	if (req.Tools == nil && req.HostedTools == nil) || (used && req.Settings.ToolChoice.Forced()) {
		req.Settings.ToolChoice = model.ToolChoice{}
	}
	return req
}

// markToolsUsed records that the current Agent had a tool batch executed.
func (s *runState) markToolsUsed() {
	if s.toolsUsed == nil {
		s.toolsUsed = make(map[*agent.Agent]struct{})
	}
	s.toolsUsed[s.current] = struct{}{}
}

// validateAgentGraph walks every Agent reachable from start through
// handoffs and AgentTools. It fails with ErrInvalidHandoff for an unresolved
// handoff target, ErrInvalidAgentTool for an unresolved AgentTool target, and
// ErrUnsupportedHostedTool for a hosted tool provider does not support.
// Cycles terminate through the visited set.
func validateAgentGraph(start *agent.Agent, provider model.Provider) error {
	return validateGraph(start, provider, "")
}

// validateGraph is validateAgentGraph for a Run whose model override, when
// not empty, replaces every Agent's model.
func validateGraph(start *agent.Agent, provider model.Provider, modelName string) error {
	visited := map[*agent.Agent]struct{}{start: {}}
	queue := []*agent.Agent{start}
	// visit enqueues the target of operation name of a, or fails with
	// sentinel if its ref is unbound.
	visit := func(a *agent.Agent, sentinel error, kind, name string, next *agent.Agent, targetName string) error {
		if next == nil {
			return fmt.Errorf("agents: %w: %s %q of agent %q targets unbound agent ref %q",
				sentinel, kind, name, errfmt.Truncate(a.Name(), errfmt.MaxKindInError), errfmt.Truncate(targetName, errfmt.MaxKindInError))
		}
		if _, seen := visited[next]; !seen {
			visited[next] = struct{}{}
			queue = append(queue, next)
		}
		return nil
	}
	for len(queue) > 0 {
		a := queue[0]
		queue = queue[1:]
		// With a routing provider, each Agent is checked against the
		// provider that will serve its model.
		serving, err := checkRoute(provider, a, modelName)
		if err != nil {
			return err
		}
		if err := checkHostedTools(serving, a); err != nil {
			return err
		}
		if err := checkToolContent(serving, a); err != nil {
			return err
		}
		for _, h := range a.Handoffs() {
			if err := visit(a, agent.ErrInvalidHandoff, "handoff", h.Name(), h.Target(), h.TargetName()); err != nil {
				return err
			}
		}
		for _, t := range a.AgentTools() {
			if err := visit(a, agent.ErrInvalidAgentTool, "agent tool", t.Name(), t.Target(), t.TargetName()); err != nil {
				return err
			}
		}
	}
	return checkNestedApprovals(visited)
}

// applyHandoff records an accepted handoff step and switches the current
// Agent: it registers the call ID, resolves the target, appends the step's
// items followed by a transfer result correlated with the call, and only
// then changes state.current.
func (s *runState) applyHandoff(step stepResult) error {
	call := *step.handoffCall
	if err := s.checkCall(call); err != nil {
		return err
	}
	target := step.handoff.Target()
	if target == nil {
		return fmt.Errorf("agents: %w: handoff %q targets an unbound agent ref", agent.ErrInvalidHandoff, step.handoff.Name())
	}
	s.acceptCall(call)
	for _, it := range step.items {
		if err := s.appendItem(it); err != nil {
			return err
		}
		name := outputEventName(it)
		if it.Kind == items.ItemToolCall {
			name = ItemEventHandoffRequested
		}
		if err := s.emitItem(name, it, ""); err != nil {
			return err
		}
	}
	s.anchor(step.responseID)
	record := items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: call.ID, Output: transferRecord(target.Name())}}
	if err := s.appendItem(record); err != nil {
		return err
	}
	if err := s.emitItem(ItemEventHandoffOccurred, record, ""); err != nil {
		return err
	}
	s.current = target
	s.agentStarted = false
	return s.emitEvent(AgentUpdatedEvent{Agent: target})
}

// transferRecord returns the handoff result {"assistant":"<name>"}, without
// HTML escaping, so the model sees the name as written.
func transferRecord(name string) string {
	// A struct with one string field always encodes: invalid UTF-8 is
	// replaced, not rejected.
	out, _ := encodeJSON(struct {
		Assistant string `json:"assistant"`
	}{name})
	return string(out)
}

// encodeJSON encodes v without HTML escaping and without the encoder's
// trailing newline, so model-visible text keeps characters such as <, >,
// and & as written.
func encodeJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}
