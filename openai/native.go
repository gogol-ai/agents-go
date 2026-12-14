package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// nativeType describes one native tool form of the Responses API that this
// provider can offer for a function tool carrying the matching hint
// ([tool.WithNativeForm] with this provider's name).
type nativeType struct {
	// name is the hint's type.
	name string
	// perName marks a form a request may declare for several tools: the
	// request's natives map is keyed by type and tool name, and the response
	// item names its tool.
	perName bool
	// declare builds the tool entry from the tool's definition, for a form
	// whose declaration depends on it. It replaces declaration.
	declare func(t model.ToolDefinition) (any, error)
	// declaration is the tool entry sent in place of the function.
	declaration any
	// itemType is the output item type the model answers with.
	itemType string
	// convertCall maps such an item to a call of the named tool.
	convertCall func(raw json.RawMessage, id, fnTool string) (model.Output, error)
	// output builds the input item that answers a call of this form, given
	// the call's original item. An error fails the request; it never quotes
	// content.
	output func(r *items.FunctionResult, call json.RawMessage) (any, error)
}

// nativeTypes lists the native forms by hint type. A hint of another
// provider or of a type not listed here is ignored: the tool is sent as a
// function.
var nativeTypes = map[string]nativeType{
	NativeApplyPatch: {
		name: NativeApplyPatch, declaration: map[string]string{"type": "apply_patch"},
		itemType: "apply_patch_call", convertCall: convertApplyPatchCall, output: plainOutput(applyPatchOutput),
	},
	NativeShell: {
		name: NativeShell, declaration: map[string]any{"type": "shell", "environment": map[string]string{"type": "local"}},
		itemType: "shell_call", convertCall: convertShellCall, output: plainOutput(shellOutput),
	},
	NativeCustom: {
		name: NativeCustom, perName: true, declare: customDeclaration,
		itemType: "custom_tool_call", convertCall: convertCustomCall, output: customOutput,
	},
}

// plainOutput adapts an output builder that cannot fail.
func plainOutput(f func(r *items.FunctionResult) any) func(*items.FunctionResult, json.RawMessage) (any, error) {
	return func(r *items.FunctionResult, _ json.RawMessage) (any, error) { return f(r), nil }
}

// nativeTools maps each native form type of the request to the name of the
// tool that carries it. Two tools of one type, a native tool together with
// response chaining (the provider cannot tell from the items it is given
// which earlier calls were native), and a tool choice that names a native
// tool fail the request.
func nativeTools(req model.Request) (map[string]string, error) {
	var natives map[string]string
	for _, t := range req.Tools {
		if t.Native == nil || t.Native.Provider != providerName {
			continue
		}
		nt, known := nativeTypes[t.Native.Type]
		if !known {
			continue
		}
		if natives == nil {
			natives = map[string]string{}
		}
		key := nativeKey(nt, t.Name)
		if _, dup := natives[key]; dup {
			return nil, fmt.Errorf("openai: %w: two tools use the native %s form", ErrInvalidRequest, t.Native.Type)
		}
		natives[key] = t.Name
	}
	if len(natives) > 0 {
		if req.PreviousResponseID != "" {
			return nil, fmt.Errorf("openai: %w: native tool forms cannot be combined with response chaining", ErrInvalidRequest)
		}
		if c := req.Settings.ToolChoice; c.Mode() == model.ToolChoiceModeTool {
			for _, name := range natives {
				if c.Name() == name {
					return nil, fmt.Errorf("openai: %w: a tool sent in its native form cannot be chosen by name", ErrInvalidRequest)
				}
			}
		}
	}
	return natives, nil
}

// nativeKey is the key of a tool in the natives map: the form's type, and
// for a form several tools may use, the tool's name as well.
func nativeKey(nt nativeType, fnTool string) string {
	if nt.perName {
		return nt.name + "/" + fnTool
	}
	return nt.name
}

// nativeTypeOfKey returns the native form a natives key belongs to.
func nativeTypeOfKey(key string) nativeType {
	typ, _, _ := strings.Cut(key, "/")
	return nativeTypes[typ]
}

// nativeTypeOf returns the native form in which the request sends the tool
// with this name.
func nativeTypeOf(natives map[string]string, name string) (nativeType, bool) {
	for key, n := range natives {
		if n == name {
			return nativeTypeOfKey(key), true
		}
	}
	return nativeType{}, false
}

// nativeCallOutput builds the output of a native call item: a call of tool
// with args as its function form arguments, keeping the compacted item for
// replay. label names the item in errors, which never quote it.
func nativeCallOutput(raw json.RawMessage, id, callID, fnTool, typ, label string, args any) (model.Output, error) {
	b, err := json.Marshal(args)
	if err != nil {
		return model.Output{}, fmt.Errorf("%s call is malformed", label)
	}
	var data bytes.Buffer
	if err := json.Compact(&data, raw); err != nil {
		return model.Output{}, fmt.Errorf("%s call is malformed", label)
	}
	call := items.FunctionCall{ID: callID, Name: fnTool, Arguments: b,
		Native: &items.NativeCall{Provider: providerName, Type: typ, Data: data.Bytes()}}
	return model.Output{Kind: model.OutputFunctionCall, ID: id, ToolCall: &call}, nil
}
