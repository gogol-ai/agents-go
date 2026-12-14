package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"slices"

	"github.com/gogol-ai/agents-go/model"
)

// ReasoningEffort is how much a reasoning model reasons. Values the
// constants do not list are sent unchanged.
// It is an immutable string.
type ReasoningEffort string

// Reasoning efforts.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXHigh   ReasoningEffort = "xhigh"
)

// ReasoningSummary asks for a summary of the model's reasoning.
// It is an immutable string.
type ReasoningSummary string

// Reasoning summary kinds.
const (
	ReasoningSummaryAuto     ReasoningSummary = "auto"
	ReasoningSummaryConcise  ReasoningSummary = "concise"
	ReasoningSummaryDetailed ReasoningSummary = "detailed"
)

// Verbosity is how long the model's answers are.
// It is an immutable string.
type Verbosity string

// Verbosity levels.
const (
	VerbosityLow    Verbosity = "low"
	VerbosityMedium Verbosity = "medium"
	VerbosityHigh   Verbosity = "high"
)

// Truncation is how the API handles input longer than the model's context.
// It is an immutable string.
type Truncation string

// Truncation strategies.
const (
	TruncationAuto     Truncation = "auto"
	TruncationDisabled Truncation = "disabled"
)

// ServiceTier selects the processing tier.
// It is an immutable string.
type ServiceTier string

// Service tiers.
const (
	ServiceTierAuto     ServiceTier = "auto"
	ServiceTierDefault  ServiceTier = "default"
	ServiceTierFlex     ServiceTier = "flex"
	ServiceTierPriority ServiceTier = "priority"
)

// IncludeReasoningEncryptedContent asks the API to return encrypted
// reasoning content, which a provider replays when [Settings.Store] is false.
const IncludeReasoningEncryptedContent = "reasoning.encrypted_content"

// Include values that make the API return the results of hosted tools
// inside their provider items. The provider adds none on its own: they
// enlarge responses and the history that is replayed.
const (
	// IncludeWebSearchSources returns the sources of a web search call.
	IncludeWebSearchSources = "web_search_call.action.sources"
	// IncludeFileSearchResults returns the results of a file search call.
	IncludeFileSearchResults = "file_search_call.results"
	// IncludeCodeInterpreterOutputs returns the outputs of a code
	// interpreter call.
	IncludeCodeInterpreterOutputs = "code_interpreter_call.outputs"
)

// Extra keys of [model.Settings.Extra] that the provider maps itself.
// [Settings.Extra] produces them; they can also be set directly.
const (
	KeyReasoningEffort  = "reasoning_effort"  // string → reasoning.effort
	KeyReasoningSummary = "reasoning_summary" // string → reasoning.summary
	KeyVerbosity        = "verbosity"         // string → text.verbosity
	KeyTruncation       = "truncation"        // string
	KeyStore            = "store"             // bool
	KeyMetadata         = "metadata"          // object of strings
	KeyInclude          = "include"           // array of strings
	KeyPromptCacheKey   = "prompt_cache_key"  // string
	KeyServiceTier      = "service_tier"      // string
	KeySafetyIdentifier = "safety_identifier" // string
)

// Settings are OpenAI-specific model settings. They travel to the provider
// in [model.Settings.Extra], one key per setting (see the Key*
// constants), so Runner defaults and Agent settings merge setting by
// setting like other Extra values. Zero fields are not set.
//
//	settings := openai.Settings{ReasoningEffort: openai.ReasoningEffortLow}.Apply(
//		model.Settings{MaxOutputTokens: model.Ptr(2000)})
//	ag, err := agent.New("Planner", agent.WithModel("gpt-5-mini"),
//		agent.WithModelSettings(settings))
//
// An Extra value of JSON null unsets a setting, so an Agent can clear a
// Runner default: Extra[openai.KeyStore] = json.RawMessage("null").
//
// Settings is a plain value; its zero value is valid and sets nothing.
// Concurrency: not concurrent-safe for writes: Metadata, Include, and the
// Store pointer are the caller's, read only by Extra and Apply, which may run
// from several goroutines as long as nobody modifies them meanwhile.
type Settings struct {
	ReasoningEffort  ReasoningEffort
	ReasoningSummary ReasoningSummary
	Verbosity        Verbosity
	Truncation       Truncation
	// Store sets whether the API stores the response. With store false,
	// replaying reasoning on later requests needs Include to contain
	// [IncludeReasoningEncryptedContent], which the provider does not add
	// on its own.
	Store            *bool
	Metadata         map[string]string
	Include          []string
	PromptCacheKey   string
	ServiceTier      ServiceTier
	SafetyIdentifier string
}

// Extra returns the settings as Extra entries, or nil when none is set. The
// map and its values are new and belong to the caller; Metadata, Include,
// and Store are encoded during the call, not retained, and not modified.
func (s Settings) Extra() map[string]json.RawMessage {
	out := map[string]json.RawMessage{}
	str := func(k, v string) {
		if v != "" {
			out[k] = mustJSON(v)
		}
	}
	str(KeyReasoningEffort, string(s.ReasoningEffort))
	str(KeyReasoningSummary, string(s.ReasoningSummary))
	str(KeyVerbosity, string(s.Verbosity))
	str(KeyTruncation, string(s.Truncation))
	str(KeyPromptCacheKey, s.PromptCacheKey)
	str(KeyServiceTier, string(s.ServiceTier))
	str(KeySafetyIdentifier, s.SafetyIdentifier)
	if s.Store != nil {
		out[KeyStore] = mustJSON(*s.Store)
	}
	if s.Metadata != nil {
		out[KeyMetadata] = mustJSON(s.Metadata)
	}
	if s.Include != nil {
		out[KeyInclude] = mustJSON(s.Include)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// Apply returns a copy of base whose Extra also holds these settings,
// replacing entries with the same keys. base is not modified, and the result
// shares nothing with base or with s: the pointers, ExtraHeaders, Retry, and
// the Extra map and its values are copied (see [model.CloneSettings]), so
// either side may be modified afterwards.
func (s Settings) Apply(base model.Settings) model.Settings {
	base = model.CloneSettings(base)
	extra := s.Extra()
	if len(extra) == 0 && base.Extra == nil {
		return base
	}
	merged := make(map[string]json.RawMessage, len(base.Extra)+len(extra))
	for k, v := range base.Extra {
		merged[k] = v // base is already a private copy
	}
	maps.Copy(merged, extra)
	base.Extra = merged
	return base
}

func mustJSON(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err) // strings, bools, string maps, and string slices always marshal
	}
	return b
}

// extraDest is where a typed setting goes in one API's request: a field of
// the body (obj ""), or of its "text" or "reasoning" object. unsupported
// marks a setting the API has no field for.
type extraDest struct {
	obj, field  string
	unsupported bool
}

// extraTable describes how one API takes Extra entries: the request fields
// the provider sets itself or does not support (reserved), and where each
// typed setting goes. A typed setting without an entry is a top-level field
// of its own name.
type extraTable struct {
	reserved map[string]bool
	dest     map[string]extraDest
}

// responsesExtra is the table of the Responses API.
var responsesExtra = extraTable{
	reserved: map[string]bool{
		"model": true, "input": true, "instructions": true, "tools": true, "tool_choice": true,
		"parallel_tool_calls": true, "temperature": true, "top_p": true, "max_output_tokens": true,
		"text": true, "reasoning": true, "stream": true,
		"previous_response_id": true, "conversation": true, "background": true,
	},
	dest: map[string]extraDest{
		KeyReasoningEffort:  {obj: "reasoning", field: "effort"},
		KeyReasoningSummary: {obj: "reasoning", field: "summary"},
		KeyVerbosity:        {obj: "text", field: "verbosity"},
	},
}

// chatExtra is the table of the Chat Completions API. max_tokens is not
// reserved: it is how a server without max_completion_tokens gets a limit.
var chatExtra = extraTable{
	reserved: map[string]bool{
		"model": true, "messages": true, "tools": true, "tool_choice": true,
		"parallel_tool_calls": true, "temperature": true, "top_p": true,
		"frequency_penalty": true, "presence_penalty": true, "max_completion_tokens": true,
		"response_format": true, "stream": true, "stream_options": true, "n": true,
		"functions": true, "function_call": true,
	},
	dest: map[string]extraDest{
		KeyReasoningSummary: {unsupported: true},
		KeyTruncation:       {unsupported: true},
		KeyInclude:          {unsupported: true},
	},
}

type extraKind int

const (
	extraString extraKind = iota
	extraBool
	extraStringMap
	extraStringList
)

// knownKeys maps each typed setting to its JSON type.
var knownKeys = map[string]extraKind{
	KeyReasoningEffort: extraString, KeyReasoningSummary: extraString, KeyVerbosity: extraString,
	KeyTruncation: extraString, KeyPromptCacheKey: extraString, KeyServiceTier: extraString,
	KeySafetyIdentifier: extraString, KeyStore: extraBool, KeyMetadata: extraStringMap,
	KeyInclude: extraStringList,
}

// applyExtra maps Extra entries into the request by table: typed settings
// to their fields, other keys to top-level fields. objs holds the body's
// nested objects by name ("text", "reasoning"); a table only names objects
// its caller passes. A null value unsets a setting and is skipped before
// any other check but the reserved one.
func applyExtra(table extraTable, extra map[string]json.RawMessage, body map[string]json.RawMessage, objs map[string]map[string]json.RawMessage) error {
	for _, k := range slices.Sorted(maps.Keys(extra)) {
		v := bytes.TrimSpace(extra[k])
		if table.reserved[k] {
			return fmt.Errorf("openai: %w: extra key %q is set by the provider", ErrUnsupportedSetting, truncate(k, maxInError))
		}
		if bytes.Equal(v, []byte("null")) {
			continue
		}
		kind, known := knownKeys[k]
		if !known {
			body[k] = bytes.Clone(v)
			continue
		}
		dest, ok := table.dest[k]
		if dest.unsupported {
			return fmt.Errorf("openai: %w: extra key %q has no field in this API", ErrUnsupportedSetting, k)
		}
		var err error
		switch kind {
		case extraString:
			var s string
			err = json.Unmarshal(v, &s)
		case extraBool:
			var b bool
			err = json.Unmarshal(v, &b)
		case extraStringMap:
			var m map[string]string
			err = json.Unmarshal(v, &m)
			if err == nil && m == nil {
				err = fmt.Errorf("not an object")
			}
		case extraStringList:
			var l []string
			err = json.Unmarshal(v, &l)
			if err == nil && l == nil {
				err = fmt.Errorf("not an array")
			}
		}
		if err != nil {
			return fmt.Errorf("openai: %w: extra key %q has a value of the wrong type", ErrUnsupportedSetting, k)
		}
		if !ok {
			dest = extraDest{field: k}
		}
		target := body
		if dest.obj != "" {
			target = objs[dest.obj]
		}
		target[dest.field] = bytes.Clone(v)
	}
	return nil
}
