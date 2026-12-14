package model

import (
	"fmt"
	"math"
)

// Usage is the token consumption reported by a [Provider]: of one
// model invocation in [Response.Usage], and of a whole Run in
// agent.Result.Usage.
//
// CachedInputTokens are a part of InputTokens and ReasoningTokens a part of
// OutputTokens; they are informational and never added to TotalTokens.
//
// Usage is plain data without pointers; copying it copies everything. It is
// not concurrent-safe: [Usage.Add] modifies it, so concurrent accumulation
// needs external synchronization. The zero value is valid and means no usage.
//
// A Run's usage is the sum of accounted usage and may be incomplete: a
// response that reported no usage or invalid usage, a provider call that
// failed or was cut off, and retries inside a provider contribute nothing, and
// nothing in the value says so.
type Usage struct {
	// InputTokens counts the tokens sent to the model.
	InputTokens int64
	// OutputTokens counts the tokens the model generated.
	OutputTokens int64
	// TotalTokens is the provider's total. A response that leaves it zero
	// is counted as InputTokens + OutputTokens.
	TotalTokens int64
	// CachedInputTokens counts input tokens served from a provider cache.
	CachedInputTokens int64
	// ReasoningTokens counts output tokens spent on reasoning.
	ReasoningTokens int64
}

// Validate rejects negative counts with an error matching
// [ErrInvalidResponse]. The zero Usage is valid.
func (u Usage) Validate() error {
	if u.InputTokens < 0 || u.OutputTokens < 0 || u.TotalTokens < 0 || u.CachedInputTokens < 0 || u.ReasoningTokens < 0 {
		return fmt.Errorf("agents: %w: usage has a negative token count", ErrInvalidResponse)
	}
	return nil
}

// Add accumulates one response's valid usage, saturating instead of
// overflowing. Add modifies *u, and r is not changed; calling it on a nil
// *Usage panics. A negative count in r is not checked (see [Usage.Validate]).
func (u *Usage) Add(r Usage) {
	total := r.TotalTokens
	if total == 0 {
		total = saturatingAdd(r.InputTokens, r.OutputTokens)
	}
	u.InputTokens = saturatingAdd(u.InputTokens, r.InputTokens)
	u.OutputTokens = saturatingAdd(u.OutputTokens, r.OutputTokens)
	u.TotalTokens = saturatingAdd(u.TotalTokens, total)
	u.CachedInputTokens = saturatingAdd(u.CachedInputTokens, r.CachedInputTokens)
	u.ReasoningTokens = saturatingAdd(u.ReasoningTokens, r.ReasoningTokens)
}

// saturatingAdd adds non-negative a and b, capping at math.MaxInt64.
func saturatingAdd(a, b int64) int64 {
	if a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}
