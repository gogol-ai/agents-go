package model

import "bytes"

// NativeForm is a hint that a provider may offer a function tool in the
// provider's own wire form instead of as a function, for example OpenAI's
// apply_patch tool. Set it with [tool.WithNativeForm].
//
// The function form stays the complete contract: the tool's name, schema,
// and handler define what runs. A provider that does not recognize the hint
// offers the tool as an ordinary function, so one Agent works on every
// provider. A provider that does recognize it maps the native call items of
// its service onto calls of the same tool ([items.FunctionCall.Native] carries the
// original item), so approvals, guardrails, budgets, hooks, and concurrency
// apply unchanged.
//
// Config is shared by plain copies of the struct; [CloneNativeForm] copies it.
// A tool's native form is copied when it is built and every time it is read,
// and a provider receives its own copy in [ToolDefinition.Native].
// Concurrency: not concurrent-safe (plain data). The zero value names no
// provider or type and is not a form.
//
// Examples are the Responses API's apply_patch, shell, and custom
// tools. A Session that drops the native data of a call still works, because
// the provider then replays the function form.
type NativeForm struct {
	// Provider names the provider that understands the form, for example
	// "openai".
	Provider string
	// Type is the provider-specific form, for example "apply_patch".
	Type string
	// Config is optional configuration for the form as a JSON value, set
	// with [tool.WithNativeFormConfig]. The SDK never interprets it; the provider
	// that recognizes the form reads it.
	Config []byte
}

// CloneNativeForm returns an independent copy of n, including its
// configuration, or nil when n is nil. It does not modify n.
func CloneNativeForm(n *NativeForm) *NativeForm {
	if n == nil {
		return nil
	}
	c := *n
	c.Config = bytes.Clone(n.Config)
	return &c
}
