package mcp

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// ErrUnauthorized matches (with errors.Is) the [*HTTPError] of a 401 answer.
var ErrUnauthorized = errors.New("mcp: unauthorized")

// HTTPError is a non-success HTTP status from an MCP server. Find it in an
// error with errors.As; a 401 also matches [ErrUnauthorized] with
// errors.Is. It is immutable once returned.
type HTTPError struct {
	StatusCode int
	// Body is the start of the response body, at most 512 bytes.
	Body string
	// WWWAuthenticate is the header of a 401 answer, which carries the
	// challenge (for example the OAuth resource metadata URL) an
	// application needs to obtain a token.
	WWWAuthenticate string
}

func (e *HTTPError) Error() string {
	if e.Body == "" {
		return fmt.Sprintf("mcp: http %d", e.StatusCode)
	}
	return fmt.Sprintf("mcp: http %d: %s", e.StatusCode, e.Body)
}

// Is reports whether target is [ErrUnauthorized] and the status is 401.
func (e *HTTPError) Is(target error) bool {
	return target == ErrUnauthorized && e.StatusCode == http.StatusUnauthorized
}

// httpError reads the start of the body of a non-success response.
func httpError(resp *http.Response) *HTTPError {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
	return &HTTPError{StatusCode: resp.StatusCode, Body: strings.TrimSpace(string(body)),
		WWWAuthenticate: resp.Header.Get("WWW-Authenticate")}
}

// TokenSource supplies the bearer token of an HTTP request. It is called
// before every request with rejected empty, and once more after a 401 with
// the token the server rejected, so a source can refresh it; the request is
// repeated once if the source then returns a different, non-empty token.
// It is called on the goroutine of the request, with that request's
// context, and may be called from several goroutines at once, so it must be
// concurrent-safe; it should cache tokens itself. A token
// replaces any Authorization header set with [WithHeader]; an empty token
// sends none.
type TokenSource func(ctx context.Context, rejected string) (string, error)

// httpConfig is the configuration of the HTTP transport.
type httpConfig struct {
	client  *http.Client
	headers http.Header
	token   TokenSource
}

// HTTPOption configures [NewHTTPTransport].
type HTTPOption func(*httpConfig)

// WithHTTPClient sets the http.Client. The default is http.DefaultClient,
// also for a nil c. The client is shared, not copied: the application owns
// it, keeps it open, and must not change its fields while the transport is
// in use. The transport's safety for concurrent use depends on it being
// safe, as http.Client is. An application with its own authentication
// (OAuth, mTLS, signed requests) supplies a client whose Transport adds it.
func WithHTTPClient(c *http.Client) HTTPOption { return func(t *httpConfig) { t.client = c } }

// WithHeader adds a header (for example Authorization) to every request.
// The strings are copied; headers of the same key accumulate.
func WithHeader(key, value string) HTTPOption {
	return func(t *httpConfig) { t.headers.Add(key, value) }
}

// WithTokenSource sets the bearer token source; see [TokenSource]. A 401
// that the source cannot fix is an [*HTTPError] matching [ErrUnauthorized];
// an error from src fails the request and is returned wrapped, so errors.Is
// and errors.As reach it. A nil src means no token source.
func WithTokenSource(src TokenSource) HTTPOption { return func(t *httpConfig) { t.token = src } }

func newHTTPConfig(opts []HTTPOption) httpConfig {
	c := httpConfig{client: http.DefaultClient, headers: http.Header{}}
	for _, o := range opts {
		o(&c)
	}
	if c.client == nil {
		c.client = http.DefaultClient
	}
	return c
}

// do sends one request with the configured headers and token. prepare may
// set more headers. The caller closes the response.
func (c *httpConfig) do(ctx context.Context, method, url string, body []byte, prepare func(*http.Request)) (*http.Response, error) {
	var token string
	for attempt := 0; ; attempt++ {
		if c.token != nil && attempt == 0 {
			var err error
			if token, err = c.token(ctx, ""); err != nil {
				return nil, fmt.Errorf("token source: %w", err)
			}
		}
		var rd io.Reader
		if body != nil {
			rd = bytes.NewReader(body)
		}
		req, err := http.NewRequestWithContext(ctx, method, url, rd)
		if err != nil {
			return nil, err
		}
		for k, v := range c.headers {
			req.Header[k] = append([]string(nil), v...)
		}
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if prepare != nil {
			prepare(req)
		}
		resp, err := c.client.Do(req)
		if err != nil || resp.StatusCode != http.StatusUnauthorized || c.token == nil || attempt > 0 {
			return resp, err
		}
		fresh, terr := c.token(ctx, token)
		if terr != nil {
			_ = resp.Body.Close()
			return nil, fmt.Errorf("token source: %w", terr)
		}
		if fresh == "" || fresh == token {
			return resp, nil
		}
		_ = resp.Body.Close()
		token = fresh
	}
}
