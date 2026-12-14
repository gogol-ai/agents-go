package model_test

import (
	"errors"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

func TestValidateExtraHeadersAndRetry(t *testing.T) {
	bad := map[string]model.Settings{
		"empty name":       {ExtraHeaders: map[string]string{"": "v"}},
		"space in name":    {ExtraHeaders: map[string]string{"X Trace": "v"}},
		"colon in name":    {ExtraHeaders: map[string]string{"X:Trace": "v"}},
		"newline in value": {ExtraHeaders: map[string]string{"X-Trace": "a\nb"}},
		"CR in value":      {ExtraHeaders: map[string]string{"X-Trace": "a\rb"}},
		"NUL in value":     {ExtraHeaders: map[string]string{"X-Trace": "a\x00b"}},
		"negative retries": {Retry: &model.Retry{MaxRetries: -1}},
		"negative backoff": {Retry: &model.Retry{MaxBackoff: -1}},
		"zero initial":     {Retry: &model.Retry{MaxRetries: 1, MaxBackoff: time.Second}},
		"inverted bounds":  {Retry: &model.Retry{MaxRetries: 2, InitialBackoff: time.Second, MaxBackoff: 100 * time.Millisecond}},
	}
	for name, s := range bad {
		if err := model.ValidateSettings(s); !errors.Is(err, model.ErrInvalidSettings) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	good := []model.Settings{
		{ExtraHeaders: map[string]string{"X-Trace_ID.v1": "a b; c=d", "Accept-Language": ""}},
		{Retry: &model.Retry{}},
		{Retry: &model.Retry{MaxRetries: 3, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond}},
	}
	for i, s := range good {
		if err := model.ValidateSettings(s); err != nil {
			t.Errorf("good %d: %v", i, err)
		}
	}
}

func TestCloneExtraHeadersAndRetry(t *testing.T) {
	s := model.Settings{ExtraHeaders: map[string]string{"X-A": "1"}, Retry: &model.Retry{MaxRetries: 1, InitialBackoff: 1, MaxBackoff: 1}}
	c := model.CloneSettings(s)
	c.ExtraHeaders["X-A"] = "2"
	c.Retry.MaxRetries = 5
	if s.ExtraHeaders["X-A"] != "1" || s.Retry.MaxRetries != 1 {
		t.Fatalf("clone shares state: %+v", s)
	}
}

func TestMergeExtraHeadersAndRetry(t *testing.T) {
	three := &model.Retry{MaxRetries: 3, InitialBackoff: 1, MaxBackoff: 1}
	zero := &model.Retry{}
	base := model.Settings{ExtraHeaders: map[string]string{"A": "base", "B": "base"}, Retry: three}
	agent := model.Settings{ExtraHeaders: map[string]string{"B": "agent", "C": "agent"}, Retry: zero}
	got := model.MergeSettings(base, agent)
	if got.ExtraHeaders["A"] != "base" || got.ExtraHeaders["B"] != "agent" || got.ExtraHeaders["C"] != "agent" || got.Retry != zero {
		t.Fatalf("merge = %+v", got)
	}
	if base.ExtraHeaders["B"] != "base" {
		t.Fatal("merge changed its base")
	}
	if got := model.MergeSettings(base, model.Settings{}); got.Retry != three || got.ExtraHeaders["A"] != "base" {
		t.Fatalf("empty override = %+v", got)
	}
}
