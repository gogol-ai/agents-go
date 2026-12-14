package openai

import (
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/shell"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// NativeShell is the native form type of the Responses API's shell tool,
// for [tool.WithNativeForm] with this provider's name ("openai").
const NativeShell = "shell"

// ShellTool returns a shell function tool ([shell.Tool]) in shell-string
// mode ("/bin/sh -c", override with [shell.WithShell]) that the Responses
// provider offers to the model in the API's native shell form: the model
// answers with shell_call items holding command strings, and each call's
// result goes back as a shell_call_output with one entry per command. Other
// providers, and the Chat Completions provider, offer it as an ordinary
// function tool. Native forms cannot be combined with response chaining.
//
// The tool is not a sandbox, and in shell-string mode its allow and deny
// lists only see the first word of each command, so they are advisory;
// approval, required by default, is the control that matters. opts is not
// modified or retained; an invalid root or option fails as [shell.Tool] does.
// The tool is as concurrent-safe as [shell.Tool]'s.
func ShellTool(root string, opts ...shell.Option) (*tool.Function, error) {
	all := append([]shell.Option{shell.WithShell("/bin/sh")}, opts...)
	all = append(all, shell.WithToolOptions(tool.WithNativeForm(providerName, NativeShell)))
	return shell.Tool(root, all...)
}

type wireShellEntry struct {
	Stdout  string           `json:"stdout"`
	Stderr  string           `json:"stderr"`
	Outcome wireShellOutcome `json:"outcome"`
}

type wireShellOutcome struct {
	Type     string `json:"type"`
	ExitCode *int   `json:"exit_code,omitempty"`
}

type wireShellOutput struct {
	Type   string           `json:"type"`
	CallID string           `json:"call_id"`
	Output []wireShellEntry `json:"output"`
}

func shellEntry(r shell.Result) wireShellEntry {
	e := wireShellEntry{Stdout: r.Stdout, Stderr: r.Stderr}
	if r.TimedOut {
		e.Outcome = wireShellOutcome{Type: "timeout"}
		return e
	}
	code := r.ExitCode
	e.Outcome = wireShellOutcome{Type: "exit", ExitCode: &code}
	return e
}

// failedEntry reports a refusal or a failed call: a fixed message and a
// non-zero exit code.
func failedEntry(msg string) wireShellEntry {
	code := 1
	return wireShellEntry{Stderr: msg, Outcome: wireShellOutcome{Type: "exit", ExitCode: &code}}
}

// shellOutput builds the shell_call_output item for a tool result: one entry
// per command that ran, or one failure entry. It contains only what the tool
// reported.
func shellOutput(r *items.FunctionResult) any {
	out := wireShellOutput{Type: "shell_call_output", CallID: r.CallID}
	var res shell.Result
	switch {
	case r.IsError || json.Unmarshal([]byte(r.Output), &res) != nil:
		out.Output = []wireShellEntry{failedEntry("The tool failed.")}
	case len(res.Results) > 0:
		for _, e := range res.Results {
			if e.Error != "" {
				out.Output = append(out.Output, failedEntry(e.Error))
				continue
			}
			out.Output = append(out.Output, shellEntry(e))
		}
	case res.Error != "":
		out.Output = []wireShellEntry{failedEntry(res.Error)}
	default:
		out.Output = []wireShellEntry{shellEntry(res)}
	}
	return out
}

// convertShellCall maps a shell_call item to a call of the tool declared
// natively. The item must carry a call ID and at least one command; errors
// never quote a command.
func convertShellCall(raw json.RawMessage, id, fnTool string) (model.Output, error) {
	var item struct {
		CallID string `json:"call_id"`
		Action struct {
			Commands  []string `json:"commands"`
			TimeoutMS int      `json:"timeout_ms"`
		} `json:"action"`
	}
	if err := json.Unmarshal(raw, &item); err != nil {
		return model.Output{}, fmt.Errorf("shell call is malformed")
	}
	switch {
	case item.CallID == "":
		return model.Output{}, fmt.Errorf("shell call has no call ID")
	case len(item.Action.Commands) == 0:
		return model.Output{}, fmt.Errorf("shell call has no commands")
	}
	args := map[string]any{"commands": item.Action.Commands}
	if item.Action.TimeoutMS > 0 {
		args["timeout_ms"] = item.Action.TimeoutMS
	}
	return nativeCallOutput(raw, id, item.CallID, fnTool, NativeShell, "shell", args)
}
