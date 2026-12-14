// Package output declares structured final answers: a [Type] pairs a Go type
// with the JSON Schema that describes it, validates a final answer against
// both, and decodes it into a fresh value. It also owns the errors of that
// contract: [ErrInvalidType] for an invalid definition and the [*Error]
// rejection matching [ErrInvalidFinal].
//
// The package holds the contract only. Registering a Type on an Agent
// (`agent.WithOutputType`) and reading a Run's decoded value
// (`agent.FinalOutputAs`) belong to package agent; deciding when a final
// answer is validated, retrying a rejected answer, and handing it to an
// invalid-final-output handler belong to the execution engine in package
// runner; what a Run guarantees about it is described below.
//
// # In a Run
//
// Every model request of an Agent with a Type carries its schema. Providers
// may map it to a native structured-output feature, but the SDK does not rely
// on that: the final answer arrives as ordinary text and is validated by the
// Type; text that accompanies tool calls is not validated. A rejected answer's
// turn stays counted (runner.WithInvalidFinalOutputRetries lets the root
// execution ask again). The Type that applies is that of the Agent producing
// the final answer, so it follows handoffs.
//
// An AgentTool whose nested execution ends in a structured Agent returns the
// validated JSON object itself as the tool result; a nested validation failure
// is a nested failure (runner.ErrAgentToolFailed) handled by the Runner's tool
// failure policy. Streaming Runs forward raw text deltas unparsed and emit the
// final message item only after validation. Session-backed Runs persist the
// raw text only after validation; loaded history is not re-validated.
//
// Dependencies: output imports model (for the provider-facing schema and the
// invalid-response sentinel), run (for the Agent ID of a rejection), schema
// (to generate a schema from a Go type) and the JSON Schema validator, and
// never agent or runner.
//
// Application API.
package output
