package openai

import (
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/applypatch"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// NativeApplyPatch is the native form type of the Responses API's
// apply_patch tool, for [tool.WithNativeForm] with this provider's name
// ("openai").
const NativeApplyPatch = "apply_patch"

// ApplyPatchTool returns an apply-patch function tool
// ([applypatch.Tool]) that the Responses provider offers to the model in the
// API's native apply_patch form, which models are trained on: the model
// answers with apply_patch_call items holding V4A diffs, and the tool runs
// them through the same validation, approval, and guardrails as the function
// form. Other providers, and the Chat Completions provider, offer it as an
// ordinary function tool. Native forms cannot be combined with response
// chaining. opts is not modified or retained; an invalid root or option
// fails as [applypatch.Tool] does. The tool is as concurrent-safe as
// [applypatch.Tool]'s.
func ApplyPatchTool(root string, opts ...applypatch.Option) (*tool.Function, error) {
	opts = append(opts[:len(opts):len(opts)], applypatch.WithToolOptions(tool.WithNativeForm(providerName, NativeApplyPatch)))
	return applypatch.Tool(root, opts...)
}

type wireApplyPatchOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Status string `json:"status"`
	Output string `json:"output"`
}

// applyPatchOutput builds the apply_patch_call_output item for a tool
// result: failed when the tool reported an error, with the tool's fixed
// reason (it never contains file content), completed otherwise.
func applyPatchOutput(r *items.FunctionResult) any {
	out := wireApplyPatchOutput{Type: "apply_patch_call_output", CallID: r.CallID, Status: "completed", Output: "The patch was applied."}
	var res applypatch.Result
	switch {
	case r.IsError:
		out.Status, out.Output = "failed", "The tool failed."
	case json.Unmarshal([]byte(r.Output), &res) == nil && res.Error != "":
		out.Status, out.Output = "failed", res.Error
	}
	return out
}

// convertApplyPatchCall maps an apply_patch_call item to a call of the tool
// that was declared natively. The item must carry a call ID and an operation
// with a known type and a path; errors never quote content.
func convertApplyPatchCall(raw json.RawMessage, id, fnTool string) (model.Output, error) {
	var item struct {
		CallID    string `json:"call_id"`
		Operation struct {
			Type string `json:"type"`
			Path string `json:"path"`
			Diff string `json:"diff"`
		} `json:"operation"`
	}
	if err := json.Unmarshal(raw, &item); err != nil {
		return model.Output{}, fmt.Errorf("apply_patch call is malformed")
	}
	op := item.Operation
	switch {
	case item.CallID == "":
		return model.Output{}, fmt.Errorf("apply_patch call has no call ID")
	case op.Type != applypatch.OpCreate && op.Type != applypatch.OpUpdate && op.Type != applypatch.OpDelete:
		return model.Output{}, fmt.Errorf("apply_patch call has an unsupported operation type")
	case op.Path == "":
		return model.Output{}, fmt.Errorf("apply_patch call has no path")
	}
	return nativeCallOutput(raw, id, item.CallID, fnTool, NativeApplyPatch, "apply_patch", applypatch.Input{Operations: []applypatch.Operation{{Type: op.Type, Path: op.Path, Diff: op.Diff}}})
}
