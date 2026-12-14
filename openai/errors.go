package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

// Errors of this package. Every error returned by the provider supports
// [errors.Is] and [errors.As], also through wrapping; errors of the Run
// itself are reported by package runner, which wraps provider errors. The
// sentinels are read-only: applications compare against them and must not
// reassign them.
var (
	// ErrInvalidConfig reports an invalid option of [NewResponsesProvider]
	// or [NewChatCompletionsProvider].
	ErrInvalidConfig = errors.New("invalid provider configuration")

	// ErrInvalidRequest reports a model request the provider cannot express,
	// for example one without a model.
	ErrInvalidRequest = errors.New("invalid request")

	// ErrUnsupportedSetting reports a model setting the provider cannot send:
	// a setting the provider's API does not have, a reserved
	// [model.Settings.Extra] key, or an Extra value of the wrong JSON
	// type. It is reported before any HTTP request is made.
	ErrUnsupportedSetting = errors.New("unsupported setting")

	// ErrInvalidResponse reports a response the provider cannot map, such as
	// an undecodable body, a message mixing text and refusal parts, or a
	// stream that ended before the response completed. It matches
	// [model.ErrInvalidResponse].
	ErrInvalidResponse = fmt.Errorf("invalid response: %w", model.ErrInvalidResponse)

	// ErrIncompleteResponse reports a response the API marked incomplete. It
	// is delivered as an [*IncompleteError].
	ErrIncompleteResponse = errors.New("incomplete response")

	// ErrAPI matches every [*APIError].
	ErrAPI = errors.New("API error")
)

// maxInError bounds how much of an API-supplied identifier is echoed into an
// error message.
const maxInError = 64

// IncompleteError is the error of a response that the API stopped before it
// was complete, for example at the output token limit. An incomplete
// response is never returned as a final answer. Match it with errors.As, or
// with errors.Is against [ErrIncompleteResponse]. It is immutable once
// returned; its zero value is a valid error with no reason.
type IncompleteError struct {
	// Reason is the API's reason: for the Responses API, for example
	// "max_output_tokens" or "content_filter"; for the Chat Completions
	// API, its finish reason, "length" or "content_filter". It may be
	// empty.
	Reason string
}

func (e *IncompleteError) Error() string {
	if e.Reason == "" {
		return "openai: " + ErrIncompleteResponse.Error()
	}
	return "openai: " + ErrIncompleteResponse.Error() + ": " + truncate(e.Reason, maxInError)
}

// Unwrap returns [ErrIncompleteResponse].
func (e *IncompleteError) Unwrap() error { return ErrIncompleteResponse }

// APIError is an error reported by the API: a non-success HTTP status, a
// failed response, or an error event in a stream.
//
// Its Error method prints the status, type, code, parameter name, and request
// ID only. The API's message may quote the request, so it is available in
// Message and never printed.
//
// Match it with errors.As, or with errors.Is against [ErrAPI], which any
// APIError matches. It is immutable once returned and safe to read from any
// goroutine. Retryable and RetryAfter reflect the response the provider
// received; on an APIError built by hand they report false.
type APIError struct {
	// StatusCode is the HTTP status, or 0 for a failed response or a stream
	// error event delivered with a success status.
	StatusCode int
	// Type is the API's error type, for example "invalid_request_error".
	Type string
	// Code is the API's error code, for example "rate_limit_exceeded".
	Code string
	// Param names the request parameter the error is about, if any.
	Param string
	// Message is the API's human-readable message. It is never part of
	// Error().
	Message string
	// RequestID is the value of the x-request-id response header, if any.
	RequestID string

	// retryable and retryAfter are set from the HTTP response: whether a
	// retry may succeed, and the delay the server requested, if any
	// (hasRetryAfter).
	retryable     bool
	retryAfter    time.Duration
	hasRetryAfter bool
}

// Retryable reports whether a retry may succeed: true for status 408, 409,
// 429, or 5xx, or as an x-should-retry header says, but not when the server
// asks to wait longer than a minute. The provider never retries a model call
// itself; the Runner's [model.Retry] uses this method to decide. A
// connection failure before any response is reported by an error that also
// reports itself retryable, so a Runner-level policy retries it too.
func (e *APIError) Retryable() bool { return e.retryable }

// RetryAfter returns the delay the server requested with a Retry-After or
// retry-after-ms header, if any.
func (e *APIError) RetryAfter() (time.Duration, bool) { return e.retryAfter, e.hasRetryAfter }

// connError is a connection failure before any response. It reports
// itself retryable.
type connError struct{ err error }

func (e *connError) Error() string   { return e.err.Error() }
func (e *connError) Unwrap() error   { return e.err }
func (e *connError) Retryable() bool { return true }

func (e *APIError) Error() string {
	var b bytes.Buffer
	b.WriteString("openai: API error")
	sep := ": "
	add := func(k, v string) {
		if v == "" {
			return
		}
		b.WriteString(sep + k + " " + truncate(v, maxInError))
		sep = ", "
	}
	if e.StatusCode != 0 {
		add("status", strconv.Itoa(e.StatusCode))
	}
	add("type", e.Type)
	add("code", e.Code)
	add("param", e.Param)
	add("request", e.RequestID)
	return b.String()
}

// Unwrap returns [ErrAPI].
func (e *APIError) Unwrap() error { return ErrAPI }

// wireError is the API's error object.
type wireError struct {
	Message string     `json:"message"`
	Type    flexString `json:"type"`
	Param   flexString `json:"param"`
	Code    flexString `json:"code"`
}

func (w *wireError) apiError(status int, requestID string) *APIError {
	if w == nil {
		return &APIError{StatusCode: status, RequestID: requestID}
	}
	return &APIError{
		StatusCode: status,
		Type:       string(w.Type),
		Code:       string(w.Code),
		Param:      string(w.Param),
		Message:    w.Message,
		RequestID:  requestID,
	}
}

// flexString decodes a JSON string, number, or null into a string.
type flexString string

func (f *flexString) UnmarshalJSON(b []byte) error {
	t := bytes.TrimSpace(b)
	switch {
	case bytes.Equal(t, []byte("null")):
		*f = ""
	case len(t) > 0 && t[0] == '"':
		var s string
		if err := json.Unmarshal(t, &s); err != nil {
			return err
		}
		*f = flexString(s)
	default:
		var n json.Number
		if err := json.Unmarshal(t, &n); err != nil {
			return err
		}
		*f = flexString(n.String())
	}
	return nil
}

// decodeAPIError builds the error of a non-success HTTP response. The body
// is decoded as {"error": {...}} or as a bare error object; anything else,
// such as an HTML page from a proxy, leaves the fields empty and is never
// echoed.
func decodeAPIError(status int, header http.Header, body []byte) *APIError {
	reqID := header.Get("x-request-id")
	var wrapped struct {
		Error *wireError `json:"error"`
	}
	if err := json.Unmarshal(body, &wrapped); err == nil && wrapped.Error != nil {
		return wrapped.Error.apiError(status, reqID)
	}
	var bare wireError
	if err := json.Unmarshal(body, &bare); err == nil {
		return bare.apiError(status, reqID)
	}
	return &APIError{StatusCode: status, RequestID: reqID}
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
