package tool

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/model"
)

// WithNativeForm marks a function tool as offerable in a provider's native
// form. An empty provider or type, or the option given twice, fails
// construction with [ErrInvalidTool]. Each tool built with the option gets its
// own [model.NativeForm].
func WithNativeForm(provider, formType string) Option {
	return func(c *config) error {
		switch {
		case provider == "" || formType == "":
			return fmt.Errorf("agents: %w: a native form needs a provider and a type", ErrInvalidTool)
		case c.native != nil:
			return fmt.Errorf("agents: %w: the native form is set twice", ErrInvalidTool)
		}
		c.native = &model.NativeForm{Provider: provider, Type: formType}
		return nil
	}
}

// WithNativeFormConfig is [WithNativeForm] with configuration for the
// provider: raw must be valid JSON (nil is not). It is copied when the option is
// created, so the caller may reuse raw afterwards. The SDK never interprets it, and a provider reads its own copy in
// [model.ToolDefinition.Native].
func WithNativeFormConfig(provider, formType string, raw []byte) Option {
	raw = bytes.Clone(raw)
	return func(c *config) error {
		if !json.Valid(raw) {
			return fmt.Errorf("agents: %w: the native form configuration is not valid JSON", ErrInvalidTool)
		}
		if err := WithNativeForm(provider, formType)(c); err != nil {
			return err
		}
		c.native.Config = bytes.Clone(raw)
		return nil
	}
}
