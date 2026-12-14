package items

import (
	"bytes"
	"encoding/json"
)

// FunctionCall is a model request to call a function tool.
//
// Arguments and Native are shared by plain copies of the struct;
// [CloneCall] copies both. Concurrency: not concurrent-safe (plain data).
// The zero value has no ID or Name, so an item that carries it fails
// [ShapeError].
type FunctionCall struct {
	// ID identifies the call within the Run. It must not be empty or reused.
	ID string
	// Name is the tool's name.
	Name string
	// Arguments is the JSON argument object.
	Arguments json.RawMessage
	// Native is the provider's original call item when the call arrived in a
	// native form (tool.WithNativeForm), or nil. The SDK keeps it with the call
	// and never interprets or executes from it: execution uses Name and
	// Arguments.
	Native *NativeCall
}

// CloneCall returns c with its own copy of the argument bytes and of the
// native call, including its data. It does not modify c.
func CloneCall(c FunctionCall) FunctionCall {
	c.Arguments = bytes.Clone(c.Arguments)
	if c.Native != nil {
		n := *c.Native
		n.Data = bytes.Clone(n.Data)
		c.Native = &n
	}
	return c
}

// NativeCall is a provider's original call item for a function call that
// arrived in a native form. The SDK keeps it in history, events, copies of
// the call, serialized runner.RunState values and Sessions, and never interprets it.
//
// Data is shared by plain copies; [CloneCall] copies it. Concurrency: not
// concurrent-safe (plain data). The zero value is not valid, see
// [NativeCallValid].
type NativeCall struct {
	// Provider and Type name the form, as in model.NativeForm. Both are
	// required.
	Provider string
	Type     string
	// Data is the provider's item as a JSON value (the provider replays it
	// byte for byte within a Run; a RunState JSON round trip keeps an equal
	// JSON value, see runner.RunState.MarshalJSON). Required.
	Data []byte
}

// NativeCallValid reports whether n names its form and holds valid JSON.
// It does not modify or keep n.
func NativeCallValid(n NativeCall) bool {
	return n.Provider != "" && n.Type != "" && len(bytes.TrimSpace(n.Data)) > 0 && json.Valid(n.Data)
}
