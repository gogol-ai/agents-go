package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// NativeCustom is the native form type of the Responses API's custom tools,
// for [tool.WithNativeFormConfig] with this provider's name ("openai").
const NativeCustom = "custom"

// CustomOption customizes [CustomTool]. Options copy what they are given and
// act only during the call; a nil option or one that rejects its argument
// makes CustomTool return an error.
type CustomOption func(*customConfig) error

type customConfig struct {
	format map[string]string
	note   string
	extra  []tool.Option
}

// CustomText is the default format: the input is free text.
func CustomText() CustomOption {
	return func(c *customConfig) error {
		c.format = map[string]string{"type": "text"}
		c.note = ""
		return nil
	}
}

// CustomRegex constrains the input to a regular expression (the API's
// "regex" syntax). The model, not the SDK, enforces it: the handler gets the
// text as the model produced it and must validate it.
func CustomRegex(pattern string) CustomOption { return CustomGrammar("regex", pattern) }

// CustomGrammar constrains the input to a grammar; syntax is "lark" or
// "regex". The model, not the SDK, enforces it: the handler gets the text as
// the model produced it and must validate it. Providers that offer the tool
// as a function see the grammar only in the tool's description.
func CustomGrammar(syntax, definition string) CustomOption {
	return func(c *customConfig) error {
		if syntax != "lark" && syntax != "regex" {
			return errors.New("openai: the custom tool grammar syntax must be lark or regex")
		}
		if definition == "" {
			return errors.New("openai: the custom tool grammar definition is empty")
		}
		c.format = map[string]string{"type": "grammar", "syntax": syntax, "definition": definition}
		c.note = fmt.Sprintf("\n\nThe input must follow this %s grammar:\n%s", syntax, definition)
		return nil
	}
}

// CustomToolOptions passes options such as an approval policy or guardrails
// to the underlying function tool. Do not pass a native form here. The slice
// is copied; the options themselves are shared with the tool, so policies
// and guardrails in them must be safe for the tool's concurrent calls.
func CustomToolOptions(opts ...tool.Option) CustomOption {
	opts = slices.Clone(opts)
	return func(c *customConfig) error { c.extra = append(c.extra, opts...); return nil }
}

type customInput struct {
	Input string `json:"input"`
}

var customSchema = json.RawMessage(`{"type":"object","properties":{"input":{"type":"string","description":"The input text."}},` +
	`"required":["input"],"additionalProperties":false}`)

// CustomTool returns a tool whose input is free-form text and whose result is
// plain text, which the Responses provider offers to the model in the API's
// native custom form (optionally constrained by a format): the model answers
// with custom_tool_call items and the result goes back as a
// custom_tool_call_output holding fn's text. Other providers, and the Chat
// Completions provider, offer it as an ordinary function whose only argument
// is the input text. Several custom tools may be used in one request. Native
// forms cannot be combined with response chaining.
//
// The input is untrusted text produced by a model: fn must validate it. The
// tool needs no approval unless given a policy through [CustomToolOptions].
//
// fn is retained and called by the Run with the context of the tool call,
// possibly from several goroutines at once (parallel tool calls), so it must
// be concurrent-safe; a nil fn, a nil option, or an empty description is an
// error (not a sentinel). The returned tool is immutable, shares nothing
// with the arguments but fn, and is concurrent-safe as far as fn is. opts is
// not modified.
func CustomTool(name, description string, fn func(ctx context.Context, input string) (string, error), opts ...CustomOption) (*tool.Function, error) {
	if fn == nil {
		return nil, errors.New("openai: the custom tool function is nil")
	}
	cfg := customConfig{format: map[string]string{"type": "text"}}
	for i, o := range opts {
		if o == nil {
			return nil, fmt.Errorf("openai: custom tool option %d is nil", i)
		}
		if err := o(&cfg); err != nil {
			return nil, err
		}
	}
	if description == "" {
		return nil, errors.New("openai: the custom tool description is empty")
	}
	conf, err := json.Marshal(map[string]any{"description": description, "format": cfg.format})
	if err != nil { // cannot happen for these types
		return nil, err
	}
	all := append([]tool.Option{tool.WithNativeFormConfig(providerName, NativeCustom, conf)}, cfg.extra...)
	return tool.FunctionOf(name, description+cfg.note, customSchema,
		func(ctx context.Context, in customInput) (tool.PlainText, error) {
			out, err := fn(ctx, in.Input)
			return tool.PlainText(out), err
		}, all...)
}

// customDeclaration builds the custom tool entry from the tool's hint.
func customDeclaration(t model.ToolDefinition) (any, error) {
	var conf struct {
		Description string          `json:"description"`
		Format      json.RawMessage `json:"format"`
	}
	if t.Native == nil || json.Unmarshal(t.Native.Config, &conf) != nil || conf.Description == "" || len(conf.Format) == 0 {
		return nil, fmt.Errorf("openai: %w: a custom tool needs a description and a format in its native form", ErrInvalidRequest)
	}
	return struct {
		Type        string          `json:"type"`
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Format      json.RawMessage `json:"format"`
	}{"custom", t.Name, conf.Description, conf.Format}, nil
}

type wireCustomOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

// customOutput builds the custom_tool_call_output item: the result's text,
// including the text of an error result.
func customOutput(r *items.FunctionResult, _ json.RawMessage) (any, error) {
	return wireCustomOutput{Type: "custom_tool_call_output", CallID: r.CallID, Output: r.Output}, nil
}

// convertCustomCall maps a custom_tool_call item to a call of the tool
// declared natively with the item's name. Errors never quote the input.
func convertCustomCall(raw json.RawMessage, id, fnTool string) (model.Output, error) {
	var item struct {
		CallID string `json:"call_id"`
		Input  string `json:"input"`
	}
	if err := json.Unmarshal(raw, &item); err != nil {
		return model.Output{}, fmt.Errorf("custom tool call is malformed")
	}
	if item.CallID == "" {
		return model.Output{}, fmt.Errorf("custom tool call has no call ID")
	}
	return nativeCallOutput(raw, id, item.CallID, fnTool, NativeCustom, "custom tool", customInput{Input: item.Input})
}
