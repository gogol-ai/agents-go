// Package runner executes Agents: the agent loop, tool execution, limits,
// streaming, Sessions, approvals, and resumable Runs. Its documentation
// describes the execution semantics of the engine; the module's README
// holds the map of the packages, and each package documents its own
// contracts.
//
// An Agent ([agent.Agent], built with [agent.New]) is an immutable,
// declarative configuration: a name, an identity, a model identifier,
// instructions, and optional function tools ([tool.Function]), hosted tools
// ([model.HostedTool]), handoffs ([agent.Handoff]), agents as tools
// ([agent.AgentTool]), a structured output type ([output.Type]), and
// guardrails ([guardrail.Input], [guardrail.Output]). A [Runner], built with
// [New], executes it with a [model.Provider] (package
// github.com/gogol-ai/agents-go/openai provides two). Call [Runner.Run] with
// an [items.Message], which may carry images and files besides its text:
//
//	r, err := runner.New(runner.WithProvider(provider))
//	result, err := r.Run(ctx, ag, items.UserMessage("Hello"))
//
// A Runner is explicit: there is no global default Runner, and Agents never
// reference the Runner that executes them. One Runner may be shared by many
// goroutines; each Run has independent state.
//
// # Packages
//
// The core is split into layers, and a package imports only packages of lower
// layers (a test checks this): items, schema, and runinfo; guardrail; session and
// model; tool and output; hooks; agent, the Agent configuration and the
// result of a Run; and this package, the Runner with its options, streams,
// and [RunState]. The packages openai, mcp, guardrail/checks, tracing,
// localtools, sqlsession, and sessiontest build on the core and are
// never imported by it.
//
// Behavior configured outside this package is documented where it is
// declared: dynamic instructions, handoffs, agents as tools, tool-use
// behaviors, and run history in package agent ([agent.InstructionsFunc],
// [agent.Handoff], [agent.AgentTool], [agent.ToolUseBehavior],
// [agent.Result]); enabling operations, tool results, and tool guardrails in
// package tool; structured outputs in package output; guardrails and their
// evaluation in package guardrail; lifecycle hooks in package hooks; model
// settings, tool choice, retry, usage, hosted tools, native tool forms, and
// routing in package model; conversation items, content parts, and
// annotations in package items; generated schemas in package schema; and
// tracing, MCP servers, ready-made checks, local action tools, and provider
// support in packages tracing, mcp, guardrail/checks, localtools, and openai.
//
// # Execution model
//
// A Run validates its arguments first. Before its first model call, every
// Agent it can reach through handoffs and AgentTools is checked: handoff
// targets must be bound ([agent.ErrInvalidHandoff]), the provider serving
// each Agent's model must support its tools that return content
// ([ErrUnsupportedToolContent]), and approval policies must not sit inside a
// nested execution ([ErrUnsupportedApproval]; a policy on the AgentTool call
// itself is allowed). Every model must have a route ([model.ErrNoRoute],
// naming the Agent) and its provider must support the Agent's hosted tools
// ([ErrUnsupportedHostedTool]); these two are checked also before
// guardrails, hooks, and any Session load.
//
// Each model invocation starts one turn immediately before
// [model.Provider.Generate]. For every request the instructions are resolved
// and the enablement functions called, then the model input filter runs, the
// turn is charged, the LLM start hooks fire, and the provider is called. A
// failing instructions or enablement function fails the execution before the
// turn is charged: enablement failures are an [*IsEnabledError] matching
// [ErrIsEnabledFailed] that names the operation, and later functions are not
// called. A disabled operation is left out of the request, and a call to it is
// handled like a call to a tool the request did not offer.
//
// A response with function calls is a tool turn: its text, refusal,
// reasoning, and provider outputs are recorded before the calls run. A
// response without function calls must hold exactly one final message, a text
// or a refusal, and may hold reasoning and provider items; a response with
// only reasoning or provider items is invalid. A final text completes the
// execution and is recorded together with the response's other items only
// once it has passed output-type validation and output guardrails. A final
// refusal ends the execution with a [*RefusalError] matching
// [ErrModelRefusal]: nothing from that turn is recorded, checked by
// guardrails, reported to the Agent end hook, or committed. Outputs of a kind
// the SDK does not define fail with [model.ErrUnsupportedAction] and nothing
// executes. A response with invalid usage fails before any of its tool calls
// runs.
//
// A message ([items.UserMessage], passed to [Runner.Run] or
// [Runner.RunStreamed]) is validated with the other
// arguments, before any Session access, hook, guardrail, or model call; an
// invalid part fails with [ErrInvalidInput], whose message names the part by
// index but never its URL, file ID, filename, or bytes. Its parts are copied
// before the call returns, including for streaming Runs. The message becomes
// the execution's user [items.Item] with the parts in [items.Item.Content],
// after its Text; parts are replayed on every later request, reach Agents
// taken over by handoff through history, and are stored in Sessions. An
// AgentTool's nested execution receives only its text input.
//
// Failures inside a nested AgentTool execution (an invalid model response, a
// provider error, a refusal, a rejected handoff, an instructions, enablement,
// handoff, or output extractor failure, a guardrail tripwire, a structured
// output rejection, a tool failure the nested execution does not absorb) are
// an [ErrAgentToolFailed] wrapping the cause, handled by the Runner's
// [ToolErrorPolicy] (Execution) like a tool handler error. Shared limits, hook
// failures, and root cancellation always fail the root Run. Cancellation of
// the Run's context takes precedence over any callback's error.
//
// # Tool execution
//
// The function calls of a response are validated as a whole batch (call IDs,
// tool names, arguments against the tool's schema and Go input type) and
// charged before any handler runs; the calls then execute in order, on the
// caller's goroutine, and the calls and their results are sent to the model
// on the next turn. A valid batch runs even on the last model turn; the next
// model invocation then fails at the applicable turn limit, unless the
// Agent's tool use behavior ends the Run with a result of that batch. Per
// model response the SDK accepts at most 16 function calls, 64 KiB of
// arguments per call, and 1 MiB of serialized output per call.
//
// [WithToolErrorPolicy] decides, per class of failure, whether a failing call
// aborts the execution that made it ([AbortExecution]; in the root
// execution that fails the Run) or is answered with an error result the
// model sees ([ReturnErrorToModel]): a call to a tool the request did not
// offer (NotFound, [ErrToolNotFound]), rejected arguments (Arguments,
// [*tool.ArgumentsError]), a handler error (Execution; the result never
// carries the handler's error text), and a call that ran out of its own
// limit, a timeout or an AgentTool's turn limit (LimitExceeded). The
// default, [DefaultToolErrorPolicy], aborts on everything but LimitExceeded.
// Protocol violations of the model (malformed calls, reused call IDs, too
// many calls) and unserializable outputs always abort the execution;
// shared limits, hook failures, and cancellation always fail the whole Run.
// Handlers are never retried. Arguments in which an object, at any depth,
// repeats a key are rejected as invalid JSON ([tool.ArgumentsInvalidJSON])
// before the schema is consulted, so the schema and the handler never see
// different copies of a key; the same holds for AgentTool arguments, typed
// handoff input, and structured final answers ([output.ReasonInvalidJSON]).
//
// [tool.WithTimeout] limits each call of a function tool, reported as a
// result or a failure as the policy's LimitExceeded action says, whatever the
// Execution action; tool output guardrails do not run on a timeout result.
// Timeouts are cooperative: the SDK starts no goroutine to abandon a handler,
// so one that ignores its context delays the Run until it returns. A
// cancelled Run stays a cancellation. In a concurrent batch each call has its
// own deadline, and a timeout reported as a result does not cancel the other
// calls.
//
// [WithToolConcurrency] lets the function tool handlers of one response run
// at the same time; AgentTool calls keep running one at a time, in call
// order, on the Run's goroutine, and nested executions never overlap each
// other. Whatever order the calls finish in, their results are recorded,
// delivered as stream events, and sent to the model in call order, and only
// after every call of the batch has finished. The first failure in time that
// fails the Run (a handler error not reported as a result, an unserializable
// or oversized output, or a limit, hook failure, or cancellation in a nested
// execution) cancels the context the other calls see; calls not yet started
// do not start, the batch waits for every started call to return, and the
// Run fails with that first failure, wrapped as in sequential execution; no
// result of the batch is recorded. Which of the other handlers ran, and how
// far, depends on timing. Cancellation of the Run's own context takes
// precedence over any call's failure. A panic on a handler's
// goroutine outside the handler itself, for example in a custom JSON encoder
// of its output, is treated as that handler's failure; in sequential
// execution such a panic propagates to the caller of Run.
//
// After a batch the Agent's [agent.ToolUseBehavior] decides whether the
// results go to the model or one of them becomes the final output. The whole
// batch always runs and is recorded first, so "first" means first in call
// order, also in a concurrent batch. A final output from a tool must satisfy
// the output type (or the Run fails with a [*output.Error]), passes the
// output guardrails and the Agent end hooks like a model's answer, is recorded, streamed, and committed as an assistant item without a
// provider ID, and consumes no turn. After a handoff the destination's
// behavior applies, and in a nested execution the target's.
//
// Tools may have side effects. Validation before execution avoids running a
// batch that is known to be invalid, but execution is not transactional: a
// successful side effect is not rolled back if the Run later fails, and the
// SDK does not guarantee exactly-once execution across process failures. A
// handler reads its call's Run ID, execution ID, and call ID with
// [tool.CallInfoFromContext]; [tool.CallInfo.Key] combines them into an
// idempotency key.
//
// # Limits
//
// The root execution is limited by [WithMaxTurns]. Each AgentTool invocation
// has its own local turn limit ([agent.WithAgentToolMaxTurns]), and handoffs
// keep the counter of their execution. The root Run and all nested
// executions share one budget: every started model invocation, at any depth,
// counts against [WithMaxTotalTurns] (default the root MaxTurns; no turns are
// reserved for callers), and every function tool and AgentTool call against
// [WithMaxToolCalls] when its batch is accepted (handoffs do not count).
// [agent.Result.Turns] counts the whole tree and [agent.Result.RootTurns] only
// the root; on success 0 <= RootTurns <= Turns <= MaxTotalTurns. Optional
// limits, off by default, bound the duration ([WithMaxDuration]; pauses for
// approval do not count), the provider calls including the Runner's retries,
// which no turn limit bounds ([WithMaxModelAttempts]), and the reported token
// usage ([WithMaxTotalTokens], or [OverrideMaxTotalTokens] for one Run;
// checked after the turn and attempt limits and before the model hooks).
// [WithMaxAgentToolDepth] bounds AgentTool nesting.
//
// Shared total, tool-call, and depth limits always fail the root Run.
// Child-local turn exhaustion produces a generic, correlated tool error
// result by default: it is the AgentTool call's LimitExceeded class, so
// LimitExceeded: [AbortExecution] aborts the calling execution. Any other
// failure that aborts a nested execution reaches its caller as an
// [ErrAgentToolFailed] under the caller's Execution action. Invalid
// AgentTool arguments fail with a [*tool.ArgumentsError].
//
// [WithRecoveryHandler] turns the root execution's turn exhaustion,
// refusal, or rejected final answer into a final output, which completes the
// Run like a model's answer, charges no turn, and is reported in
// [agent.Result.Recovered]. The handler tells these causes apart with
// [errors.Is] and [errors.As]; no other error reaches it. A declining
// handler leaves the original error, and a failing one gives a
// [*RecoveryHandlerError] that still matches it. The handler runs at most
// once per Run: an error while its output is accepted, such as that output
// failing the output type, fails the Run and reaches no handler. It never
// retries or re-prompts, and never sees failures in nested executions.
// [WithInvalidFinalOutputRetries] instead asks the model to answer again: the
// rejected answer and a message that names the reason (never a value) enter
// the history, the next turn is an ordinary one, bounded by the turn,
// attempt, and duration limits, and [agent.Result.OutputRetries] counts them.
//
// # Model requests
//
// The effective [model.Settings] of a request are the Runner's defaults
// ([WithDefaultModelSettings], which also reach nested AgentTool executions),
// overridden field by field by the current Agent's
// ([agent.WithModelSettings]), and in turn by a Run's
// [OverrideModelSettings]; Extra and ExtraHeaders merge by key. They travel
// in [model.Request.Settings] as an independent copy and follow the current
// Agent across handoffs. A [model.Retry] policy makes the Runner retry failed
// calls within one turn: no turn is charged for a retry, the LLM start hook
// fires once, and the end hook and usage come from the successful attempt.
// Without a policy in the effective settings the Runner applies
// [model.DefaultRetry] (2 retries, 0.5–8 s); a zero [model.Retry] disables
// retrying. It is the only retry of a model call: the OpenAI providers never
// retry one themselves.
//
// [WithModelInputFilter] reshapes every request just before it is sent,
// without changing what is recorded. [WithResponseChaining], or an
// [items.Message] with PreviousResponseID (such as an earlier
// [agent.Result.LastResponseID]), makes requests name the latest response
// that had an ID and carry only the items accepted after its outputs; a
// response without an ID leaves the anchor where it was, so its outputs
// travel with the next request. Chaining continues across handoffs, and each
// nested execution chains within its own history, starting unchained. Both
// need a [model.ResponseChainingProvider] that reports support
// ([ErrInvalidConfig] for the option, [ErrInvalidInput] for the message,
// before the Session is loaded); a [model.MultiProvider] reports none.
// Chaining changes only what requests carry: history, item events, Sessions,
// guardrails, budgets, usage, and results are the same, hooks see the shorter
// request, and a provider that no longer has the referenced response fails
// the Run like any provider error.
//
// # Streaming
//
// [Runner.RunStreamed], with or without [WithSession], validates its
// arguments at once and returns a [RunStream]; the Run executes while
// [RunStream.Events] is ranged over, on the consumer's goroutine:
//
//	stream, err := r.RunStreamed(ctx, ag, input)
//	for ev := range stream.Events() {
//		// switch ev.(type) { case runner.RawModelEvent: ... }
//	}
//	result, err := stream.Result()
//
// Events are [AgentUpdatedEvent] (the starting Agent, then each handoff
// destination), [RawModelEvent] (provisional deltas, never fabricated),
// [ItemEvent] (accepted items), [ApprovalRequestedEvent], and a final
// [RunFinishedEvent]. Each item or Agent event is delivered right after its
// transition was applied, in history order; tool events follow validation of
// the whole batch, and rejected responses produce none. On a final turn the
// reasoning and provider item events are delivered with the message output
// event only once the answer was accepted, and a refusal produces no item
// event. The provider's completed response is authoritative, so a streaming
// Run yields the same result as Run for the same completed responses.
// AgentTool calls appear as tool events; nested executions are not streamed.
//
// The Run advances only when the loop body returns: at most one event is in
// flight and no goroutine is started. Breaking out of the loop stops the Run
// ([ErrStreamClosed]); tool side effects already performed are not rolled
// back. Cancellation through ctx is immediate. A stream that runs to its end
// has exactly one terminal outcome, carried by the RunFinishedEvent and
// returned by Result. With a Session, the commit happens after the final item
// event and before the RunFinishedEvent.
//
// Guardrails do not filter the stream, so a service that streams to end users
// picks a mode. Provisional streaming forwards [RawModelEvent] text deltas:
// the lowest latency, but deltas may come before parallel input guardrails or
// any output guardrail have passed and cannot be taken back. Validated
// streaming forwards only [ItemEvent] values with [ItemEventMessageOutput]: the
// final answer's event is delivered only after validation and the output
// guardrails. Assistant text that accompanies tool calls passed the input
// guardrails but not the output guardrails; to send nothing but the checked
// answer, send [agent.Result.FinalOutput] from [RunStream.Result].
// Example_validatedStreaming shows the difference.
//
// # Sessions
//
// [WithSession] makes a Run or Resume continue a conversation stored in a
// [session.Session] across separate Runs; without it, a Run never uses one.
// The Session is passed per call, as a [RunOption], and never held by a
// Runner or an Agent:
//
//	result, err := r.Run(ctx, ag, items.UserMessage("Hello"), runner.WithSession(sess))
//
// A state paused by a Session-backed Run is resumed with WithSession again.
// [session.Memory] is in memory, package sqlsession stores conversations in
// PostgreSQL or SQLite, and other stores implement the contract on
// [session.Session].
//
// A Session-backed Run commits the input and every root-level item it
// produced in one write conditioned on the loaded version, and only after the
// final result is accepted (see [WithSession]). A failed,
// cancelled, or paused Run writes nothing, not even the calls and results of
// tools that already ran. Load, commit, conflict, and invalid-history errors
// ([ErrSessionLoad], [ErrSessionCommit], [session.ErrConflict],
// [session.ErrInvalidHistory]) never match provider, tool, or budget errors.
// Of several Runs that loaded the same version, at most one commit succeeds;
// clearing or removing items also invalidates in-flight Runs. A Session
// stores history; it does not coordinate execution: the version check runs at
// the commit, after the tools ran, so two Runs on one conversation can both
// perform their side effects before one gets the conflict. Where that
// matters, take a lock or lease for the conversation before the Run, and make
// such tools idempotent. [WithSessionLimit] and [WithSessionInputFilter]
// change only what a Run starts from, never what is stored; an
// [items.Message].History continues a conversation without a Session.
//
// # Approvals and resumable Runs
//
// A function tool or an AgentTool can need approval before it runs
// ([tool.WithNeedsApproval], [agent.WithAgentToolNeedsApproval]). The
// [tool.ApprovalPolicy] runs once per call, after the batch was validated and
// charged and before any call of it runs, in call order, on the Run's
// goroutine; a failing or panicking policy fails the Run with an
// [*tool.ApprovalCheckError]. If any call of a batch needs approval, no call
// of the batch runs and the Run returns a nil result and an
// [*InterruptedError] with the pending [tool.ApprovalRequest] values and a
// [RunState]; a streaming Run emits an [ApprovalRequestedEvent] per pending
// call. Decide each call with [RunState.Approve] or [RunState.Reject] (the
// reason is shown to the model) and continue with [Runner.Resume] or its
// streaming and Session variants, which run the paused batch: rejected calls
// get an error result without their handler, tool guardrails, or tool hooks.
// A pause consumes no turn, the tool-call budget is charged once, and the
// counters carry over to the resuming Runner's limits; a state whose time or
// reserved tool calls exceed them fails before anything runs. Resume with a
// compatible configuration (the same tools under the same names, with the
// same approval intent): the SDK checks the Agents by name and each pending
// call's tool name, kind, and arguments, but not the approval policies,
// handlers, or guardrails, which are the current ones.
//
// A RunState is trusted input that carries the approvals and the Run's whole
// history (see [RunState]). Resuming consumes the value, but only that value:
// two copies decoded from the same JSON would both resume and both run the
// approved calls. Every Run has a Run ID ([RunState.RunID],
// [agent.Result.RunID], [runinfo.ExecutionInfo]) that it keeps across pauses, and
// every pause a pause ID ([RunState.PauseID]) shared by all copies of its
// state. To resume a stored state at most once, give every Runner that may
// resume it a claim function ([WithResumeClaim]) over one store shared by all
// workers. Make
// tools with external side effects idempotent too ([tool.CallInfo.Key]),
// since a worker can still fail after a tool ran and before it recorded that.
//
// # Results, usage, and errors
//
// [agent.Result.Usage] is the sum over every model response of the Run: all
// root turns, every Agent reached by handoff, and every nested AgentTool
// execution, including one whose failure the caller absorbed as a tool error
// result. Usage is per Run: it starts at zero, is never stored in a Session,
// is the same with and without streaming or a Session, and limits execution
// only under [WithMaxTotalTokens]; a [*SessionCommitError] carries it in its
// Result. A failed Run returns no result and no items, but [UsageFromError]
// returns the usage it had counted. The Runner's errors are wrapped to carry
// it, so match them with errors.Is and errors.As; only [*InterruptedError]
// and [*SessionCommitError] are returned as themselves.
//
// # Per-Run options
//
// Every Run and Resume method takes trailing [RunOption] values that override part
// of the Runner's configuration for that call only: [OverrideModel] replaces
// the model of every Agent the Run executes, after handoffs and in nested
// executions; [OverrideProvider] serves the Run's model calls from another
// provider; [OverrideModelSettings] adds a settings layer above the Agent's;
// [OverrideMaxTurns] replaces the root turn limit; [OverrideMaxTotalTokens]
// replaces the token limit; and [AddRunHooks] adds hooks for the Run. Options
// never change the Runner, so concurrent Runs may use different ones. A nil,
// repeated, or invalid option fails the call with [ErrInvalidRunOption]
// before any I/O. A [RunState] does not record the options of the call that
// paused, so pass them again to Resume.
//
// # Concurrency and ownership
//
// Agents, function tools, handoffs, AgentTools, and Runners are immutable
// after construction and safe for concurrent use; an agent.Ref binds once and
// is read atomically. A model.Provider shared by concurrent Runs must itself
// be safe for concurrent calls, or be wrapped by the application; the Runner
// does not serialize them. Tool handlers, Sessions, guardrails, and hook
// callbacks shared by concurrent Runs must likewise be safe for concurrent
// use; session.Memory is. Providers, handlers, and Sessions stay owned by the
// application and are never closed by the SDK.
//
// By default Runs execute synchronously on the caller's goroutine, and
// streaming Runs inside the consumer's iteration. Two opt-in features
// introduce concurrency. An execution with parallel input guardrails
// ([guardrail.WithParallel]) starts exactly one goroutine to evaluate them
// and joins it on every exit path. A Runner with [WithToolConcurrency] above
// 1 starts, per batch, at most as many goroutines as the smaller of the limit
// and its function tool calls, and joins all of them before the results are
// recorded and before the Run returns; the handlers of one response may then
// overlap, two calls of the same tool included. The context is passed to the
// provider, guardrails, and hooks unchanged, and to tool handlers unchanged
// except in a concurrent batch, where it is also cancelled when the batch
// fails. All must honor cancellation in blocking calls, since the SDK cannot
// stop code that ignores it, and a handler that ignores it delays the end of
// its batch.
//
// # Current limitations
//
// The following are not implemented. The sections above, and the packages
// they link to, describe what is.
//
// Agents and handoffs: AgentTool input is a single text field (no structured
// or multimodal input), nested AgentTool executions never run concurrently
// and are not streamed to the parent, and an AgentTool answer carries no
// annotations unless its output extractor adds them. Approval policies
// inside a nested execution fail the Run with [ErrUnsupportedApproval].
// Handoff input filters are per handoff (no Runner-wide one), and there is no
// nested handoff history, history mapper, or recommended handoff prompt
// prefix. Generated Agent IDs are random; use [agent.WithID] for an ID that
// is stable across processes.
//
// Tools: tool timeouts are cooperative (a handler that ignores its context is
// not abandoned); the tool concurrency limit is Runner-wide only, not per
// Agent or per tool; tool use behavior is set per Agent only, not per Runner
// or Run, and a batch always runs all its calls before it is decided; tool
// error results use fixed messages, with no formatter; tool guardrails apply
// to function tools and AgentTools only, not to handoffs or hosted tools. A
// hosted tool cannot be forced by name with a tool choice, the reset of a
// forced tool choice cannot be turned off, and hosted tool results and
// provider items have no typed views.
//
// Outputs and streaming: structured outputs need an object at the schema
// root; there are no handlers for run errors other than turn exhaustion,
// refusals, and invalid final output; streams carry no events for single
// annotations, parse no partial JSON, and cannot be cancelled "after the
// current turn".
//
// Limits and usage: the token limit bounds reported usage only, with no
// estimate or reservation before a call, no cost in money, and no limit per
// Agent or across Runs; nothing reports whether a Run's usage is complete.
// The response discarded by a tripped parallel input guardrail is counted in
// usage but reaches no hook.
//
// State and Sessions: a [RunState] exists only at an approval pause (no
// general checkpoints, so a nested execution that runs again after a resume
// produces new calls); the SDK ships no claim store, leases, or
// takeover for [WithResumeClaim], and a Run ID cannot be
// supplied by the application. A resume does not detect a changed handler,
// schema, guardrail, or approval policy under the same tool name and kind,
// and keeps no configuration version of its own. A failed Run returns no
// items. Sessions have
// no history compaction and no limits applied inside storage:
// [WithSessionLimit] and [WithSessionInputFilter] shape what a Run starts
// from, never what is stored.
//
// Providers and content: there is no fallback between providers
// ([model.MultiProvider] routes by model name only), no response chaining
// through a routing provider, no provider-side conversation objects (only
// response chaining), no file uploads (parts reference existing provider
// file IDs), no translation of items between providers, no audio input, and
// no text interleaved between content parts. Model settings cannot be
// computed dynamically (they can be set per Run with
// [OverrideModelSettings]); [model.Settings] has no provider-specific typed
// fields (the openai package builds them into Extra). Native client-side
// tool forms (shell, apply-patch, custom) are supported by the openai
// package only, and cannot be combined with response chaining. Model outputs
// of any kind other than text, function call, reasoning, refusal, and
// provider item are rejected with [model.ErrUnsupportedAction] and never
// executed.
//
// Lifecycle hooks are observe-only (they cannot rewrite requests, skip tools,
// or veto handoffs) and cover no Session events. Generated schemas cannot be
// customized beyond the `jsonschema` tag keys; write the schema by hand with
// [tool.FunctionOf] or [output.TypeOf] instead.
package runner
