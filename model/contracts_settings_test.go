package model_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

func fullSettings() model.Settings {
	return model.Settings{
		Temperature:       model.Ptr(0.5),
		TopP:              model.Ptr(0.9),
		FrequencyPenalty:  model.Ptr(0.1),
		PresencePenalty:   model.Ptr(0.2),
		MaxOutputTokens:   model.Ptr(100),
		ToolChoice:        model.ToolChoiceTool("lookup"),
		ParallelToolCalls: model.Ptr(true),
		Extra:             map[string]json.RawMessage{"a": json.RawMessage(`{"x":1}`)},
		ExtraHeaders:      map[string]string{"X-A": "1"},
		Retry:             &model.Retry{MaxRetries: 2, InitialBackoff: time.Second, MaxBackoff: time.Minute},
	}
}

// scribble changes every nested value reachable from s.
func scribble(s *model.Settings) {
	*s.Temperature = 9
	*s.TopP = 9
	*s.FrequencyPenalty = 9
	*s.PresencePenalty = 9
	*s.MaxOutputTokens = 9
	*s.ParallelToolCalls = false
	s.Extra["a"][2] = 'X'
	s.Extra["b"] = json.RawMessage(`1`)
	s.ExtraHeaders["X-A"] = "changed"
	s.ExtraHeaders["X-B"] = "new"
	s.Retry.MaxRetries = 99
	s.Retry.InitialBackoff = 1
}

func retryEq(a, b *model.Retry) bool {
	return a.MaxRetries == b.MaxRetries && a.InitialBackoff == b.InitialBackoff && a.MaxBackoff == b.MaxBackoff
}

func sameSettings(a, b model.Settings) bool {
	a.Retry, b.Retry = nil, nil // compared separately: func fields are not comparable
	return reflect.DeepEqual(a, b)
}

// CloneSettings isolates every pointer, map, and raw message, in both
// directions.
func TestCloneSettingsIsolatesNestedValues(t *testing.T) {
	orig := fullSettings()
	cp := model.CloneSettings(orig)
	scribble(&cp)
	want := fullSettings()
	if !sameSettings(orig, want) || !retryEq(orig.Retry, want.Retry) {
		t.Fatalf("changing the copy changed the original: %+v %+v", orig, *orig.Retry)
	}

	cp = model.CloneSettings(orig)
	scribble(&orig)
	if !sameSettings(cp, want) || !retryEq(cp.Retry, want.Retry) {
		t.Fatalf("changing the original changed the copy: %+v %+v", cp, *cp.Retry)
	}

	// Nil stays nil, and a zero Settings clones to a zero Settings.
	z := model.CloneSettings(model.Settings{})
	if z.Temperature != nil || z.Extra != nil || z.ExtraHeaders != nil || z.Retry != nil || z.ToolChoice != (model.ToolChoice{}) {
		t.Fatalf("clone of zero = %+v", z)
	}
	// ShouldRetry is the one thing that is shared: it is a func value.
	called := false
	r := model.Settings{Retry: &model.Retry{ShouldRetry: func(context.Context, model.RetryInput) bool { called = true; return true }}}
	model.CloneSettings(r).Retry.ShouldRetry(context.Background(), model.RetryInput{})
	if !called {
		t.Fatal("ShouldRetry was not carried over")
	}
}

// MergeSettings does not modify its arguments, and the SDK pattern
// CloneSettings(MergeSettings(...)) isolates the result from both.
func TestMergeSettingsContract(t *testing.T) {
	base, over := fullSettings(), model.Settings{
		Temperature:  model.Ptr(0.0),
		Extra:        map[string]json.RawMessage{"c": json.RawMessage(`2`)},
		ExtraHeaders: map[string]string{"X-C": "3"},
	}
	merged := model.MergeSettings(base, over)
	if len(base.Extra) != 1 || len(base.ExtraHeaders) != 1 || *base.Temperature != 0.5 {
		t.Fatalf("MergeSettings modified base: %+v", base)
	}
	if len(over.Extra) != 1 || len(over.ExtraHeaders) != 1 {
		t.Fatalf("MergeSettings modified override: %+v", over)
	}
	if len(merged.Extra) != 2 || len(merged.ExtraHeaders) != 2 || *merged.Temperature != 0 {
		t.Fatalf("merged = %+v", merged)
	}
	// Documented: the plain result shares pointers and Extra values.
	if merged.TopP != base.TopP || merged.Retry != base.Retry {
		t.Fatal("MergeSettings is documented to share pointers with its arguments")
	}
	// Documented: when only one side has a map the result is that map.
	only := model.MergeSettings(model.Settings{}, over)
	only.Extra["z"] = json.RawMessage(`0`)
	if _, ok := over.Extra["z"]; !ok {
		t.Fatal("documented sharing of the single Extra map is gone")
	}

	base2, over2 := fullSettings(), over
	merged2 := model.CloneSettings(model.MergeSettings(base2, over2))
	scribble(&merged2)
	if !sameSettings(base2, fullSettings()) || !retryEq(base2.Retry, fullSettings().Retry) || over2.Temperature == merged2.Temperature {
		t.Fatalf("the cloned merge result aliases its arguments")
	}
}

// Zero values and nil arguments of the settings API.
func TestSettingsZeroAndNil(t *testing.T) {
	if err := model.ValidateSettings(model.Settings{}); err != nil {
		t.Fatalf("zero Settings invalid: %v", err)
	}
	if err := (&model.Retry{}).Validate(); err != nil {
		t.Fatalf("zero Retry invalid: %v", err)
	}
	if err := model.ValidateSettings(model.Settings{Retry: nil}); err != nil {
		t.Fatal(err)
	}
	var zero model.ToolChoice
	if zero != (model.ToolChoice{}) || zero.Mode() != model.ToolChoiceModeUnset || zero.Forced() {
		t.Fatal("zero ToolChoice must be the unset choice")
	}
	// ToolChoice is comparable and immutable.
	names := []string{"a", "a", "b"}
	if model.ToolChoiceTool(names[0]) != model.ToolChoiceTool(names[1]) || model.ToolChoiceTool(names[0]) == model.ToolChoiceTool(names[2]) {
		t.Fatal("ToolChoice comparison")
	}
	if err := model.ValidateSettings(model.Settings{ToolChoice: model.ToolChoiceTool("")}); !errors.Is(err, model.ErrInvalidSettings) {
		t.Fatalf("empty tool name: %v", err)
	}
	if p := model.Ptr(1); p == model.Ptr(1) || *p != 1 {
		t.Fatal("Ptr must return a distinct pointer to the value")
	}
	// Documented panics: nil receivers of the pointer-receiver methods.
	mustPanic(t, "(*Retry)(nil).Validate", func() { _ = (*model.Retry)(nil).Validate() })
	mustPanic(t, "(*Usage)(nil).Add", func() { (*model.Usage)(nil).Add(model.Usage{}) })
}

func mustPanic(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", what)
		}
	}()
	fn()
}

// Validation errors match ErrInvalidSettings (also through wrapping) and
// ErrInvalidResponse for usage, and never contain header or extra values.
func TestSettingsErrorTargets(t *testing.T) {
	for name, s := range map[string]model.Settings{
		"nan":        {Temperature: model.Ptr(nanValue())},
		"top p":      {TopP: model.Ptr(-1.0)},
		"max tokens": {MaxOutputTokens: model.Ptr(0)},
		"extra":      {Extra: map[string]json.RawMessage{"k": json.RawMessage(`{`)}},
		"retry":      {Retry: &model.Retry{MaxRetries: -1}},
	} {
		err := model.ValidateSettings(s)
		if !errors.Is(fmt.Errorf("wrap: %w", err), model.ErrInvalidSettings) {
			t.Errorf("%s: %v", name, err)
		}
	}
	err := model.ValidateSettings(model.Settings{ExtraHeaders: map[string]string{"X-Secret": "tok\nen-1234"}})
	if err == nil || !errors.Is(err, model.ErrInvalidSettings) || containsAny(err.Error(), "tok", "1234") {
		t.Fatalf("header value leaked or no error: %v", err)
	}
	if err := (model.Usage{InputTokens: -1}).Validate(); !errors.Is(err, model.ErrInvalidResponse) {
		t.Fatalf("usage: %v", err)
	}
}

func nanValue() float64 { var z float64; return z / z }

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		for i := 0; i+len(sub) <= len(s); i++ {
			if s[i:i+len(sub)] == sub {
				return true
			}
		}
	}
	return false
}

// The functions on Settings are stateless: concurrent use on a shared,
// unmodified value is safe.
func TestSettingsConcurrentReadOnly(t *testing.T) {
	shared := fullSettings()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				cp := model.CloneSettings(shared)
				if err := model.ValidateSettings(cp); err != nil {
					t.Error(err)
				}
				m := model.CloneSettings(model.MergeSettings(shared, cp))
				scribble(&m) // own copy
			}
		}()
	}
	wg.Wait()
}
