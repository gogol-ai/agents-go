package tool

// Type distinguishes Function from AgentTool calls in tool events. It is
// immutable; the empty Type is not one of the constants.
type Type string

// Tool types.
const (
	// TypeFunction marks a Function call or result.
	TypeFunction Type = "function"
	// TypeAgent marks an AgentTool call or result.
	TypeAgent Type = "agent"
)
