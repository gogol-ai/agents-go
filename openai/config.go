package openai

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"net/textproto"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/gogol-ai/agents-go/internal/buildinfo"
	"github.com/gogol-ai/agents-go/model"
)

// DefaultBaseURL is the base URL used when no [WithBaseURL] is given.
const DefaultBaseURL = "https://api.openai.com/v1"

// userAgent is the User-Agent header: "agents-go/<version>", or "agents-go"
// when the program does not know the SDK's version.
var userAgent = func() string {
	if v := buildinfo.Version(); v != "" {
		return "agents-go/" + v
	}
	return "agents-go"
}()

// Limits on bodies read from the API.
const (
	maxResponseBytes = 256 << 20
	maxErrorBytes    = 1 << 20
)

// config is the configuration shared by the providers of this package.
type config struct {
	apiKey  string
	baseURL string
	org     string
	project string
	client  *http.Client
	headers http.Header
	retry   retryPolicy

	// Test seams.
	now    func() time.Time
	sleep  func(context.Context, time.Duration) error
	jitter func() float64
}

// transport sends calls to the API: headers, error classification, body
// limits, and, for the calls no Runner retries, retries. Both providers use
// it, so their behavior for errors is the same.
type transport struct {
	config
}

// Option configures a provider of this package. The same options build a
// [ResponsesProvider], a [ChatCompletionsProvider], and a [ModerationCheck]
// ([WithModerationClient]). The constructors apply options in order, once,
// and copy what they are given except where an option says it shares it; an
// option does nothing after the constructor returns and may be reused for
// several constructors. A nil Option, and an option that rejects its
// argument, make the constructor fail with an error matching
// [ErrInvalidConfig].
type Option func(*config) error

// WithAPIKey sets the API key sent as a bearer token. It is required unless
// [WithBaseURL] is used. The provider never reads the key from the
// environment.
func WithAPIKey(key string) Option {
	return func(p *config) error {
		if strings.TrimSpace(key) == "" {
			return errConfig("API key must not be empty")
		}
		p.apiKey = key
		return nil
	}
}

// WithBaseURL sets the API base URL, by default [DefaultBaseURL]. Requests go
// to <base>/responses or <base>/chat/completions. A custom base URL, for example of a proxy or a
// compatible server, makes the API key optional.
func WithBaseURL(base string) Option {
	return func(p *config) error {
		u, err := url.Parse(base)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return errConfig("base URL must be an absolute http or https URL")
		}
		if u.RawQuery != "" || u.Fragment != "" {
			return errConfig("base URL must not have a query or fragment")
		}
		p.baseURL = strings.TrimRight(base, "/")
		return nil
	}
}

// WithHTTPClient sets the HTTP client, by default [http.DefaultClient]. The
// client is shared, not copied: it remains owned by the application, which
// keeps it usable for as long as the provider is, and must not modify it
// while requests are in flight. The provider calls it from several
// goroutines at once, as http.Client allows; a custom RoundTripper must
// therefore be concurrent-safe. A nil client fails with [ErrInvalidConfig].
func WithHTTPClient(c *http.Client) Option {
	return func(p *config) error {
		if c == nil {
			return errConfig("HTTP client must not be nil")
		}
		p.client = c
		return nil
	}
}

// WithOrganization sets the OpenAI-Organization header.
func WithOrganization(org string) Option {
	return func(p *config) error {
		p.org = org
		return nil
	}
}

// WithProject sets the OpenAI-Project header.
func WithProject(project string) Option {
	return func(p *config) error {
		p.project = project
		return nil
	}
}

// reservedHeaders are set by the provider itself.
var reservedHeaders = []string{"Authorization", "Content-Type", "Accept", "Openai-Organization", "Openai-Project"}

// WithHeader adds a header to every request. It may be given more than
// once; values of the same name accumulate. The strings are copied, and every
// request gets its own copy of the header values. Authorization, Content-Type,
// Accept, OpenAI-Organization, and OpenAI-Project are set by the provider
// and rejected here; User-Agent may be replaced.
func WithHeader(name, value string) Option {
	return func(p *config) error {
		canon := textproto.CanonicalMIMEHeaderKey(strings.TrimSpace(name))
		if canon == "" || strings.ContainsAny(canon, " \t\r\n:") || strings.ContainsAny(value, "\r\n") {
			return errConfig("invalid header")
		}
		if slices.Contains(reservedHeaders, canon) {
			return errConfig("header " + canon + " is set by the provider")
		}
		p.headers.Add(canon, value)
		return nil
	}
}

// newTransport applies opts to the defaults and performs the checks every
// provider needs.
func newTransport(opts []Option) (transport, error) {
	c := config{
		baseURL: DefaultBaseURL,
		client:  http.DefaultClient,
		headers: http.Header{},
		retry:   defaultRetry,
		now:     time.Now,
		sleep:   sleepContext,
		jitter:  rand.Float64,
	}
	for _, opt := range opts {
		if opt == nil {
			return transport{}, errConfig("nil option")
		}
		if err := opt(&c); err != nil {
			return transport{}, err
		}
	}
	if c.apiKey == "" && c.baseURL == DefaultBaseURL {
		return transport{}, errConfig("an API key is required for the default base URL")
	}
	return transport{c}, nil
}

func errConfig(reason string) error {
	return fmt.Errorf("openai: %w: %s", ErrInvalidConfig, reason)
}

// send performs the call to path (relative to the base URL) under the
// transport's retry policy. For a streamed call it returns the
// open success response, which the caller closes; otherwise it returns the
// success body.
func (p *transport) send(ctx context.Context, path string, body []byte, stream bool) (*http.Response, []byte, error) {
	return p.sendCall(ctx, path, body, stream, callOptions{})
}

// callOptions are the per-request parts of a call: whether it is a single
// HTTP attempt (a model call, which the Runner retries), and extra headers.
type callOptions struct {
	singleAttempt bool
	headers       map[string]string
}

// requestCallOptions derives the call options of a model request: always a
// single attempt, since retrying model calls is the Runner's job. A
// header the provider sets itself fails the call before any HTTP request;
// the error names the header, never its value.
func requestCallOptions(req model.Request) (callOptions, error) {
	for name := range req.Settings.ExtraHeaders {
		canon := textproto.CanonicalMIMEHeaderKey(name)
		if slices.Contains(reservedHeaders, canon) || canon == "Content-Length" || canon == "Host" {
			return callOptions{}, fmt.Errorf("openai: %w: extra header %s is set by the provider", ErrInvalidRequest, canon)
		}
	}
	return callOptions{singleAttempt: true, headers: req.Settings.ExtraHeaders}, nil
}

// sendCall is send with per-request options.
func (p *transport) sendCall(ctx context.Context, path string, body []byte, stream bool, opts callOptions) (*http.Response, []byte, error) {
	maxRetries := p.retry.maxRetries
	if opts.singleAttempt {
		maxRetries = 0
	}
	for attempt := 0; ; attempt++ {
		resp, data, wait, retry, err := p.attempt(ctx, path, body, stream, opts.headers)
		if err == nil {
			return resp, data, nil
		}
		if !retry || attempt >= maxRetries || ctx.Err() != nil {
			return nil, nil, err
		}
		if wait < 0 {
			wait = jittered(p.retry.backoff(attempt), p.jitter())
		}
		if serr := p.sleep(ctx, wait); serr != nil {
			return nil, nil, fmt.Errorf("openai: waiting to retry: %w", serr)
		}
	}
}

// attempt makes one http.Client.Do call. wait is the server-requested delay, or
// negative when the policy's backoff applies; retry reports whether the
// failure may be retried. The classification is also recorded in the
// returned [*APIError] for the Runner's [model.Retry].
func (p *transport) attempt(ctx context.Context, path string, body []byte, stream bool, extra map[string]string) (resp *http.Response, data []byte, wait time.Duration, retry bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return nil, nil, 0, false, fmt.Errorf("openai: %w: %v", ErrInvalidRequest, err)
	}
	p.setHeaders(req.Header, stream)
	for name, value := range extra {
		req.Header.Set(name, value)
	}

	resp, err = p.client.Do(req)
	if err != nil {
		failure := fmt.Errorf("openai: request failed: %w", err)
		if ctx.Err() != nil {
			return nil, nil, -1, false, failure
		}
		return nil, nil, -1, true, &connError{err: failure}
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBytes))
		_ = resp.Body.Close()
		apiErr := decodeAPIError(resp.StatusCode, resp.Header, raw)
		apiErr.retryable = retryableStatus(resp.StatusCode, resp.Header)
		requested, hasRequested := retryAfter(resp.Header, p.now())
		apiErr.retryAfter, apiErr.hasRetryAfter = requested, hasRequested
		if !apiErr.retryable {
			return nil, nil, 0, false, apiErr
		}
		wait = -1
		if d, ok := requested, hasRequested; ok {
			if d > maxRetryAfter {
				apiErr.retryable = false
				return nil, nil, 0, false, apiErr
			}
			wait = d
		}
		return nil, nil, wait, true, apiErr
	}
	if stream {
		return resp, nil, 0, false, nil
	}
	respBody := resp.Body
	defer func() { _ = respBody.Close() }()
	data, err = io.ReadAll(io.LimitReader(respBody, maxResponseBytes+1))
	if err != nil {
		// Not retried: the server accepted the request and may have run
		// (and billed, and stored) the whole generation already.
		return nil, nil, 0, false, fmt.Errorf("openai: reading response: %w", err)
	}
	if len(data) > maxResponseBytes {
		return nil, nil, 0, false, fmt.Errorf("openai: %w: response body is too large", ErrInvalidResponse)
	}
	return resp, data, 0, false, nil // headers only: the body is read and closed
}

func (p *transport) setHeaders(h http.Header, stream bool) {
	h.Set("User-Agent", userAgent)
	for k, vs := range p.headers {
		h[k] = append([]string(nil), vs...)
	}
	h.Set("Content-Type", "application/json")
	if stream {
		h.Set("Accept", "text/event-stream")
	} else {
		h.Set("Accept", "application/json")
	}
	if p.apiKey != "" {
		h.Set("Authorization", "Bearer "+p.apiKey)
	}
	if p.org != "" {
		h.Set("OpenAI-Organization", p.org)
	}
	if p.project != "" {
		h.Set("OpenAI-Project", p.project)
	}
}
