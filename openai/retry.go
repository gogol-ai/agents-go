package openai

import (
	"context"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// retryPolicy is how the transport retries moderation checks. Model calls of
// [ResponsesProvider] and [ChatCompletionsProvider] are never retried here;
// the Runner owns their retries ([model.Retry]), so each of them is one
// http.Client.Do call.
//
// A call is retried when it fails with a connection error or with HTTP
// status 408, 409, 429, or 5xx, unless the response's x-should-retry header
// says otherwise ("true" or "false" overrides the status rule). Before retry
// n (counting from 0) the transport waits min(maxBackoff, initialBackoff·2ⁿ),
// shortened by up to 25% at random. When the response asks for a delay with
// retry-after-ms or Retry-After (seconds or an HTTP date) of at most 60
// seconds, that delay is used instead; a longer request ends retrying and
// returns the error.
//
// A call is retried only until the API accepted it with a success status: a
// failure while reading a success response is final. Waiting ends at once
// when the context is done.
type retryPolicy struct {
	maxRetries     int
	initialBackoff time.Duration
	maxBackoff     time.Duration
}

// defaultRetry is the policy of moderation checks: 2
// retries, 0.5 s initial backoff, 8 s maximum, as in OpenAI's official
// clients.
var defaultRetry = retryPolicy{maxRetries: 2, initialBackoff: 500 * time.Millisecond, maxBackoff: 8 * time.Second}

// maxRetryAfter is the longest server-requested delay the transport waits,
// and the longest after which an [*APIError] still reports itself retryable.
const maxRetryAfter = 60 * time.Second

// backoff returns the delay before retry n (from 0), before jitter.
func (p retryPolicy) backoff(n int) time.Duration {
	d := p.initialBackoff
	for range n {
		if d >= p.maxBackoff/2 {
			return p.maxBackoff
		}
		d *= 2
	}
	return min(d, p.maxBackoff)
}

// jittered shortens d by up to 25%, using r in [0, 1).
func jittered(d time.Duration, r float64) time.Duration {
	return d - time.Duration(float64(d)*0.25*r)
}

// retryableStatus reports whether a response with this status and header
// may be retried.
func retryableStatus(status int, h http.Header) bool {
	switch strings.ToLower(strings.TrimSpace(h.Get("x-should-retry"))) {
	case "true":
		return true
	case "false":
		return false
	}
	return status == http.StatusRequestTimeout || status == http.StatusConflict ||
		status == http.StatusTooManyRequests || status >= 500
}

// retryAfter reads a server-requested delay. ok is false when the header
// asks for none or is invalid.
func retryAfter(h http.Header, now time.Time) (d time.Duration, ok bool) {
	if v := strings.TrimSpace(h.Get("retry-after-ms")); v != "" {
		if ms, err := strconv.ParseFloat(v, 64); err == nil && ms >= 0 && !math.IsInf(ms, 0) {
			// Clamp before converting: a huge value would overflow
			// time.Duration (negative on amd64) and look like no delay.
			if ms > float64(maxRetryAfter.Milliseconds())*10 {
				return maxRetryAfter * 10, true
			}
			return time.Duration(ms * float64(time.Millisecond)), true
		}
	}
	v := strings.TrimSpace(h.Get("Retry-After"))
	if v == "" {
		return 0, false
	}
	if s, err := strconv.ParseFloat(v, 64); err == nil {
		if s < 0 || math.IsInf(s, 0) || math.IsNaN(s) {
			return 0, false
		}
		if s > maxRetryAfter.Seconds()*10 {
			return maxRetryAfter * 10, true
		}
		return time.Duration(s * float64(time.Second)), true
	}
	if t, err := http.ParseTime(v); err == nil {
		return max(t.Sub(now), 0), true
	}
	return 0, false
}

// sleepContext waits d on the caller's goroutine, ending early when ctx is
// done.
func sleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
