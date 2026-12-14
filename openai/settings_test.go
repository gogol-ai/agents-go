package openai

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

func TestSettingsExtra(t *testing.T) {
	if (Settings{}).Extra() != nil {
		t.Fatal("empty settings must give nil Extra")
	}
	s := Settings{
		ReasoningEffort:  ReasoningEffortLow,
		ReasoningSummary: ReasoningSummaryAuto,
		Verbosity:        VerbosityHigh,
		Truncation:       TruncationAuto,
		Store:            model.Ptr(false),
		Metadata:         map[string]string{"team": "a"},
		Include:          []string{IncludeReasoningEncryptedContent},
		PromptCacheKey:   "k1",
		ServiceTier:      ServiceTierFlex,
		SafetyIdentifier: "user-hash",
	}
	got := mustBuild(t, model.Request{Model: "m", Settings: s.Apply(model.Settings{})})
	assertJSON(t, got, `{"model":"m","input":[],
		"reasoning":{"effort":"low","summary":"auto"},
		"text":{"verbosity":"high"},
		"truncation":"auto","store":false,"metadata":{"team":"a"},
		"include":["reasoning.encrypted_content"],"prompt_cache_key":"k1",
		"service_tier":"flex","safety_identifier":"user-hash"}`)
}

func TestSettingsApplyDoesNotModifyBase(t *testing.T) {
	base := model.Settings{Extra: map[string]json.RawMessage{"top_logprobs": json.RawMessage("2")}}
	out := Settings{Verbosity: VerbosityLow}.Apply(base)
	if len(base.Extra) != 1 || len(out.Extra) != 2 {
		t.Fatalf("base %v, out %v", base.Extra, out.Extra)
	}
	out.Extra["top_logprobs"][0] = '9'
	if string(base.Extra["top_logprobs"]) != "2" {
		t.Fatal("Apply shares Extra values with base")
	}
}

func TestVerbosityWithOutputSchema(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m",
		Output:   &model.OutputSchema{Name: "o", Schema: json.RawMessage(`{"type":"object"}`)},
		Settings: Settings{Verbosity: VerbosityLow}.Apply(model.Settings{})})
	assertJSON(t, field(t, got, "text"), `{"verbosity":"low","format":{"type":"json_schema","name":"o","schema":{"type":"object"},"strict":false}}`)
}

func TestExtraNullUnsets(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Settings: model.Settings{
		Extra: map[string]json.RawMessage{KeyStore: json.RawMessage("null"), "top_logprobs": json.RawMessage(" null ")}}})
	if field(t, got, "store") != nil || field(t, got, "top_logprobs") != nil {
		t.Fatalf("null was sent: %s", got)
	}
}

func TestExtraPassThrough(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Settings: model.Settings{
		Extra: map[string]json.RawMessage{"max_tool_calls": json.RawMessage("3"), "prompt": json.RawMessage(`{"id":"pmpt_1"}`)}}})
	assertJSON(t, field(t, got, "max_tool_calls"), `3`)
	assertJSON(t, field(t, got, "prompt"), `{"id":"pmpt_1"}`)
}

func TestExtraRejections(t *testing.T) {
	cases := map[string]string{
		"input":                `[]`,
		"text":                 `{}`,
		"stream":               `true`,
		"previous_response_id": `"resp_1"`,
		KeyStore:               `"no"`,
		KeyReasoningEffort:     `1`,
		KeyMetadata:            `{"a":1}`,
		KeyInclude:             `"x"`,
	}
	for k, v := range cases {
		t.Run(k, func(t *testing.T) {
			_, _, err := buildRequest(model.Request{Model: "m", Settings: model.Settings{
				Extra: map[string]json.RawMessage{k: json.RawMessage(v)}}}, false)
			if !errors.Is(err, ErrUnsupportedSetting) {
				t.Fatalf("got %v", err)
			}
		})
	}
}

// TestAgentOverridesOneOpenAISetting runs a real Runner: the Runner sets
// reasoning effort and verbosity, the Agent only verbosity.
func TestAgentOverridesOneOpenAISetting(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	r, err := runner.New(runner.WithProvider(p), runner.WithDefaultModelSettings(
		Settings{ReasoningEffort: ReasoningEffortHigh, Verbosity: VerbosityHigh}.Apply(model.Settings{})))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("A", agent.WithModel("m"),
		agent.WithModelSettings(Settings{Verbosity: VerbosityLow}.Apply(model.Settings{})))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(context.Background(), ag, items.UserMessage("hi")); err != nil {
		t.Fatal(err)
	}
	body := rec.body(0)
	assertJSON(t, field(t, body, "reasoning"), `{"effort":"high"}`)
	assertJSON(t, field(t, body, "text"), `{"verbosity":"low"}`)
}
