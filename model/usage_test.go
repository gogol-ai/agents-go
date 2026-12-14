package model

import (
	"errors"
	"math"
	"testing"
)

func TestUsageAdd(t *testing.T) {
	var u Usage
	u.Add(Usage{InputTokens: 100, OutputTokens: 20, CachedInputTokens: 60, ReasoningTokens: 5})
	if u != (Usage{InputTokens: 100, OutputTokens: 20, TotalTokens: 120, CachedInputTokens: 60, ReasoningTokens: 5}) {
		t.Fatalf("total default: %+v", u)
	}
	u.Add(Usage{InputTokens: 100, OutputTokens: 20, TotalTokens: 130})
	if u.TotalTokens != 250 || u.InputTokens != 200 || u.OutputTokens != 40 {
		t.Fatalf("reported total: %+v", u)
	}
	u.Add(Usage{InputTokens: math.MaxInt64, OutputTokens: math.MaxInt64})
	if u.InputTokens != math.MaxInt64 || u.OutputTokens != math.MaxInt64 || u.TotalTokens != math.MaxInt64 {
		t.Fatalf("saturation: %+v", u)
	}
}

func TestUsageValidate(t *testing.T) {
	for _, u := range []Usage{{InputTokens: -1}, {OutputTokens: -1}, {TotalTokens: -1}, {CachedInputTokens: -1}, {ReasoningTokens: -1}} {
		if err := u.Validate(); !errors.Is(err, ErrInvalidResponse) {
			t.Errorf("%+v: err = %v", u, err)
		}
	}
	if err := (Usage{}).Validate(); err != nil {
		t.Fatal(err)
	}
}
