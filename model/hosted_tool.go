package model

import (
	"bytes"
	"encoding/json"

	"github.com/gogol-ai/agents-go/items"
)

// HostedTool declares a tool that a model provider's service runs itself,
// such as a hosted web search. Register hosted tools with WithHostedTools.
//
// A hosted tool is a provider's own definition: the SDK interprets neither
// Type nor Config, never executes the tool, and learns about its use only
// from the provider items ([items.ProviderItem]) the provider returns. Provider
// packages offer constructors for the tools of their service.
//
// A Run fails with ErrUnsupportedHostedTool before its first model call
// unless the Runner's provider reports support for every hosted tool of
// every Agent the Run can reach (see [HostedToolProvider]).
//
// Config may hold credentials the provider's service needs, for example the
// authorization of a remote server. It is part of every [Request] of
// the Agent, so model hooks see it; the SDK never writes it to history, a
// Session, stream events, results, or error messages.
//
// Config is shared by plain copies of the struct; the Runner registers and
// delivers copies made by [CloneHostedTool]. Concurrency: not concurrent-safe
// (plain data). The zero value has no provider or type and is invalid, see
// [HostedToolProblem].
//
// A hosted call is not a tool call of the Run: it fires no tool hooks, passes
// no guardrails, does not count against the tool-call budget, and does not end
// a turn. The tokens it used are part of the response's [Usage].
type HostedTool struct {
	// Provider names the provider whose service runs the tool, for example
	// "openai". Required.
	Provider string
	// Type is the provider-specific tool type, for example "web_search".
	// Required.
	Type string
	// Config is the provider's definition of the tool as a JSON object, or
	// empty when the tool needs none.
	Config json.RawMessage
}

// HostedToolProblem describes what makes t invalid, or returns "" when t is
// valid. The description never includes the configuration. It does not modify
// or keep t and is safe for concurrent use. The zero HostedTool is invalid.
func HostedToolProblem(t HostedTool) string {
	switch {
	case t.Provider == "":
		return "has no provider"
	case t.Type == "":
		return "has no type"
	case len(bytes.TrimSpace(t.Config)) > 0 && !items.IsJSONObject(t.Config):
		return "has a configuration that is not a JSON object"
	}
	return ""
}

// CloneHostedTool returns t with its own copy of the configuration bytes.
// A configuration without content (empty or only white space) becomes nil.
func CloneHostedTool(t HostedTool) HostedTool {
	if len(bytes.TrimSpace(t.Config)) == 0 {
		t.Config = nil
	} else {
		t.Config = bytes.Clone(t.Config)
	}
	return t
}

// CloneHostedTools returns an independent copy of ts, including each
// configuration, or nil when ts is empty. It does not modify ts.
func CloneHostedTools(ts []HostedTool) []HostedTool {
	if len(ts) == 0 {
		return nil
	}
	out := make([]HostedTool, len(ts))
	for i, t := range ts {
		out[i] = CloneHostedTool(t)
	}
	return out
}

// HostedToolProvider is a [Provider] that can offer hosted tools
// ([HostedTool]) to the model.
//
// SupportsHostedTool reports whether the provider sends tool to its service
// with every request that carries it in [Request.HostedTools]. It must
// be cheap and free of side effects, and must give the same answer for the
// same tool: the SDK calls it once per hosted tool before a Run's first
// model call. A provider that does not implement this interface supports no
// hosted tool. A wrapping provider that changes requests must report what
// it actually sends, not forward the wrapped provider's answer unchanged.
// The method must be safe for concurrent calls; the category of the interface
// is conditionally safe, on the implementation.
//
// With a routing provider ([Router]) the SDK asks the provider that
// serves the Agent's model, not the router.
//
// A provider must return every hosted tool output that needs the
// application, such as an approval request, under a kind the SDK does not
// define, as for any other action (see [Provider]).
type HostedToolProvider interface {
	Provider
	SupportsHostedTool(fnTool HostedTool) bool
}
