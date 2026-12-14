// Package agent declares the Agent configuration: the immutable [Agent]
// built with [New] and its options, [AgentTool] (another Agent offered as a
// tool, built with [NewAgentTool]), [Handoff] (a transfer of the same Run to
// another Agent, built with [HandoffTo]), the late-binding [Ref], dynamic
// instructions ([InstructionsFunc]), the [ToolUseBehavior] that decides what
// happens after a tool batch, and the callbacks and inputs of handoffs and
// AgentTool output extractors. It also holds the outcome of a Run, [Result],
// read with [FinalOutputAs], and the errors of the configuration: [ErrInvalid],
// [ErrInvalidAgentTool], [ErrInvalidHandoff], [ErrAmbiguousHandoff], and the
// errors of its callbacks ([InstructionsError], [HandoffError],
// [ToolUseBehaviorError], [AgentToolOutputError]).
//
// The package is declarative: it validates configuration at construction
// and never runs an Agent. Invoking callbacks, preparing their arguments,
// recovering panics, cancellation, timing, tracing, and turning failures
// into the Run's errors belong to the execution engine in package runner
// (runner.Runner). The public accessors, such as [Agent.Tools] and
// [Agent.Handoffs], let callers inspect the Agent's configuration. The
// runner also uses internal functions for executing that configuration.
//
// Application API.
package agent
