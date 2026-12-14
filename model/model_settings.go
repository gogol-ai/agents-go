package model

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"strings"

	"github.com/gogol-ai/agents-go/internal/errfmt"
)

// Settings tunes how a model generates. Every field is optional: a nil
// pointer, the zero [ToolChoice], and an absent Extra key mean that the
// provider's default applies. Use [Ptr] to set a field, including to an
// explicit zero:
//
//	model.Settings{Temperature: model.Ptr(0.0), MaxOutputTokens: model.Ptr(500)}
//
// Register settings on an Agent with WithModelSettings and defaults on a
// Runner with WithDefaultModelSettings. For every model request the
// Runner's defaults are overridden, field by field, by the fields the
// current Agent sets; Extra merges by key with the Agent's value winning.
// The result is delivered in [Request.Settings].
//
// Settings are hints. The SDK passes them to the [Provider] and never
// checks that a response obeys them, and it knows no provider's limits: a
// provider documents which settings it honors and which values it accepts.
//
// Ownership: Settings is a plain struct that refers to memory by pointer, map
// and slice-like values: the *float64, *int and *bool fields, Extra and its
// raw values, ExtraHeaders, and Retry. Assigning a Settings shares all of
// them with the original, so changing
// *s.Temperature or an Extra value through one copy changes the other. The
// SDK therefore copies deeply with [CloneSettings] wherever it keeps or
// delivers settings: WithModelSettings, WithDefaultModelSettings, per-run
// settings, and [Request.Settings] each hold an independent copy, and
// changing the value an application passed in, or the Request.Settings a
// provider received, affects none of the others. The one thing never copied
// is the function [Retry.ShouldRetry]. Concurrency: not concurrent-safe
// (plain data). The zero value is valid and means no settings; see
// [ValidateSettings] for what an invalid one is.
type Settings struct {
	// Temperature is the sampling temperature. Must be finite and >= 0.
	Temperature *float64
	// TopP is the nucleus sampling probability mass. Must be finite and >= 0.
	TopP *float64
	// FrequencyPenalty penalizes tokens by their frequency so far. Must be
	// finite.
	FrequencyPenalty *float64
	// PresencePenalty penalizes tokens that already appeared. Must be finite.
	PresencePenalty *float64
	// MaxOutputTokens limits the tokens of one model response. Must be >= 1.
	MaxOutputTokens *int
	// ToolChoice controls whether and which operation the model must call.
	// See [ToolChoice] for when the SDK drops it from a request.
	ToolChoice ToolChoice
	// ParallelToolCalls allows or forbids several calls in one response.
	ParallelToolCalls *bool
	// Extra holds provider-specific settings by key, each a valid JSON
	// value. The SDK only validates, merges, and copies them. Keys must not
	// be empty.
	Extra map[string]json.RawMessage
	// ExtraHeaders are HTTP headers a provider adds to this request, by
	// name. Names must be valid HTTP tokens and values must not contain
	// CR, LF, or NUL. They merge by key like Extra. A provider that does not
	// speak HTTP ignores them; one may reject headers it sets itself.
	ExtraHeaders map[string]string
	// Retry is the policy under which the Runner retries failed model calls
	// (see [Retry]); when no layer sets it, the Runner applies
	// [DefaultRetry], and a zero Retry disables retrying. A layer that sets
	// it replaces the policy of the layers below as a whole. It is
	// delivered with the request as set (nil when no layer set it).
	Retry *Retry
}

// Ptr returns a pointer to a new variable holding a copy of v, for setting
// optional [Settings] fields. Every call returns a distinct pointer; it never
// returns nil. It is safe for concurrent use.
func Ptr[T any](v T) *T { return &v }

// ToolChoiceMode is the kind of a [ToolChoice]. It is immutable; the zero
// value is [ToolChoiceModeUnset].
type ToolChoiceMode string

const (
	// ToolChoiceModeUnset means no tool choice: the provider's default.
	ToolChoiceModeUnset ToolChoiceMode = ""
	// ToolChoiceModeAuto lets the model decide whether to call an operation.
	ToolChoiceModeAuto ToolChoiceMode = "auto"
	// ToolChoiceModeRequired makes the model call some operation.
	ToolChoiceModeRequired ToolChoiceMode = "required"
	// ToolChoiceModeNone forbids calling operations.
	ToolChoiceModeNone ToolChoiceMode = "none"
	// ToolChoiceModeTool makes the model call the operation [ToolChoice.Name].
	ToolChoiceModeTool ToolChoiceMode = "tool"
)

// ToolChoice tells the model whether it must call an operation (a function
// tool, AgentTool, or handoff) and which. The zero value is unset.
//
// A forced choice ([ToolChoiceRequired] or [ToolChoiceTool]) applies to an
// Agent's requests only until a tool batch requested by that Agent has been
// executed in the current execution; its later requests in that execution
// carry no tool choice, so a forced choice cannot loop until the turn limit.
// A handoff destination and each nested AgentTool execution start afresh.
// [ToolChoiceAuto] and [ToolChoiceNone] are never dropped for that reason.
// Only a function tool batch resets a forced choice; hosted tool calls do
// not. A request that offers neither operations nor hosted tools carries no
// tool choice at all, and a named choice of an operation disabled for a
// request is dropped for that request.
//
// ToolChoice is immutable and comparable with ==; its fields are unexported,
// so a value can only be built by the variables and functions here. Concurrency
// category: immutable. The zero value is the unset choice, which is valid.
type ToolChoice struct {
	mode ToolChoiceMode
	name string
}

var (
	// ToolChoiceAuto lets the model decide whether to call an operation.
	ToolChoiceAuto = ToolChoice{mode: ToolChoiceModeAuto}
	// ToolChoiceRequired makes the model call some operation. It resets
	// after tool use; see [ToolChoice].
	ToolChoiceRequired = ToolChoice{mode: ToolChoiceModeRequired}
	// ToolChoiceNone forbids calling operations.
	ToolChoiceNone = ToolChoice{mode: ToolChoiceModeNone}
)

// ToolChoiceTool makes the model call the operation with the given
// model-visible name (an empty name is accepted here and rejected by
// [ValidateSettings]): a function tool, an AgentTool, or a handoff (by
// default "transfer_to_<snake_case_agent_name>"). agent.New rejects a name
// that is not one of the Agent's operations, and Runner defaults cannot name
// a tool. It names operations only, never a hosted tool. It resets after
// tool use; see [ToolChoice].
func ToolChoiceTool(name string) ToolChoice {
	return ToolChoice{mode: ToolChoiceModeTool, name: name}
}

// Mode reports the kind of the choice.
func (c ToolChoice) Mode() ToolChoiceMode { return c.mode }

// Name is the operation name of a [ToolChoiceModeTool] choice, and empty
// otherwise.
func (c ToolChoice) Name() string { return c.name }

// Forced reports whether the choice makes the model call an operation.
func (c ToolChoice) Forced() bool {
	return c.mode == ToolChoiceModeRequired || c.mode == ToolChoiceModeTool
}

// ValidateSettings checks everything that does not depend on an Agent's
// operations. Errors wrap [ErrInvalidSettings]; the zero Settings is valid.
// It only reads s and keeps nothing, and is safe for concurrent use as long as
// nobody modifies s meanwhile. Messages never include header values or Extra
// values.
func ValidateSettings(s Settings) error {
	floats := []struct {
		name        string
		v           *float64
		nonNegative bool
	}{
		{"temperature", s.Temperature, true},
		{"top-p", s.TopP, true},
		{"frequency penalty", s.FrequencyPenalty, false},
		{"presence penalty", s.PresencePenalty, false},
	}
	for _, f := range floats {
		if f.v == nil {
			continue
		}
		if math.IsNaN(*f.v) || math.IsInf(*f.v, 0) {
			return fmt.Errorf("%w: %s must be finite", ErrInvalidSettings, f.name)
		}
		if f.nonNegative && *f.v < 0 {
			return fmt.Errorf("%w: %s must not be negative", ErrInvalidSettings, f.name)
		}
	}
	if s.MaxOutputTokens != nil && *s.MaxOutputTokens < 1 {
		return fmt.Errorf("%w: max output tokens must be at least 1, got %d", ErrInvalidSettings, *s.MaxOutputTokens)
	}
	switch s.ToolChoice.mode {
	case ToolChoiceModeUnset, ToolChoiceModeAuto, ToolChoiceModeRequired, ToolChoiceModeNone:
	case ToolChoiceModeTool:
		if s.ToolChoice.name == "" {
			return fmt.Errorf("%w: tool choice names no operation", ErrInvalidSettings)
		}
	default:
		return fmt.Errorf("%w: unknown tool choice mode", ErrInvalidSettings)
	}
	for k, v := range s.Extra {
		if k == "" {
			return fmt.Errorf("%w: extra key must not be empty", ErrInvalidSettings)
		}
		if !json.Valid(v) {
			return fmt.Errorf("%w: extra value %q is not valid JSON", ErrInvalidSettings, errfmt.Truncate(k, errfmt.MaxKindInError))
		}
	}
	for k, v := range s.ExtraHeaders {
		if !validHeaderName(k) {
			return fmt.Errorf("%w: extra header name %q is not a valid HTTP token", ErrInvalidSettings, errfmt.Truncate(k, errfmt.MaxKindInError))
		}
		if strings.ContainsAny(v, "\r\n\x00") {
			return fmt.Errorf("%w: extra header %q has a value with CR, LF, or NUL", ErrInvalidSettings, errfmt.Truncate(k, errfmt.MaxKindInError))
		}
	}
	if s.Retry != nil {
		if err := s.Retry.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// validHeaderName reports whether name is a non-empty HTTP token (RFC 9110
// tchar).
func validHeaderName(name string) bool {
	if name == "" {
		return false
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9':
		case strings.IndexByte("!#$%&'*+-.^_`|~", c) >= 0:
		default:
			return false
		}
	}
	return true
}

// CloneSettings returns a deep, independent copy of s: the pointed-to
// numbers and booleans, every Extra value (the map and the bytes of each
// json.RawMessage), ExtraHeaders, and the Retry struct are copied, so
// modifying the result changes nothing in s and vice versa. Nil stays nil.
// The one thing shared is the function value [Retry.ShouldRetry], which cannot
// be copied. Empty non-nil maps stay non-nil. It is safe for concurrent use as
// long as nobody modifies s meanwhile.
func CloneSettings(s Settings) Settings {
	s.Temperature = clonePtr(s.Temperature)
	s.TopP = clonePtr(s.TopP)
	s.FrequencyPenalty = clonePtr(s.FrequencyPenalty)
	s.PresencePenalty = clonePtr(s.PresencePenalty)
	s.MaxOutputTokens = clonePtr(s.MaxOutputTokens)
	s.ParallelToolCalls = clonePtr(s.ParallelToolCalls)
	if s.Extra != nil {
		extra := make(map[string]json.RawMessage, len(s.Extra))
		for k, v := range s.Extra {
			extra[k] = bytes.Clone(v)
		}
		s.Extra = extra
	}
	s.ExtraHeaders = maps.Clone(s.ExtraHeaders)
	if s.Retry != nil {
		r := *s.Retry
		s.Retry = &r
	}
	return s
}

// clonePtr returns a pointer to a shallow copy of *p, or nil for nil.
func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

// MergeSettings returns base overridden by every field override sets; Extra
// and ExtraHeaders merge by key, and Retry is replaced as a whole. It does not
// modify base or override. The result is NOT isolated: it shares pointers,
// Retry, and Extra values with its arguments, and its Extra and ExtraHeaders
// maps are new only when both arguments have entries (otherwise it is the
// map of the argument that has them). Callers that hand the result out pass
// it through [CloneSettings] first, as the SDK does. It is safe for
// concurrent use as long as nobody modifies its arguments meanwhile.
func MergeSettings(base, override Settings) Settings {
	out := base
	out.Temperature = cmp.Or(override.Temperature, base.Temperature)
	out.TopP = cmp.Or(override.TopP, base.TopP)
	out.FrequencyPenalty = cmp.Or(override.FrequencyPenalty, base.FrequencyPenalty)
	out.PresencePenalty = cmp.Or(override.PresencePenalty, base.PresencePenalty)
	out.MaxOutputTokens = cmp.Or(override.MaxOutputTokens, base.MaxOutputTokens)
	out.ToolChoice = cmp.Or(override.ToolChoice, base.ToolChoice)
	out.ParallelToolCalls = cmp.Or(override.ParallelToolCalls, base.ParallelToolCalls)
	switch {
	case len(override.Extra) == 0:
	case len(base.Extra) == 0:
		out.Extra = override.Extra
	default:
		out.Extra = maps.Clone(base.Extra)
		maps.Copy(out.Extra, override.Extra)
	}
	switch {
	case len(override.ExtraHeaders) == 0:
	case len(base.ExtraHeaders) == 0:
		out.ExtraHeaders = override.ExtraHeaders
	default:
		out.ExtraHeaders = maps.Clone(base.ExtraHeaders)
		maps.Copy(out.ExtraHeaders, override.ExtraHeaders)
	}
	out.Retry = cmp.Or(override.Retry, base.Retry)
	return out
}
