package openai

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// runnerRetry is a Runner retry policy in a request's settings.
var runnerRetry = model.Settings{Retry: &model.Retry{MaxRetries: 2, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond}}

func TestAPIErrorRetryable(t *testing.T) {
	hdr := func(kv ...string) http.Header {
		h := http.Header{}
		for i := 0; i < len(kv); i += 2 {
			h.Set(kv[i], kv[i+1])
		}
		return h
	}
	cases := []struct {
		status    int
		header    http.Header
		retryable bool
		after     time.Duration
	}{
		{400, nil, false, 0},
		{408, nil, true, 0},
		{409, nil, true, 0},
		{429, hdr("Retry-After", "2"), true, 2 * time.Second},
		{429, hdr("retry-after-ms", "250"), true, 250 * time.Millisecond},
		{500, nil, true, 0},
		{503, hdr("x-should-retry", "false"), false, 0},
		{400, hdr("x-should-retry", "true"), true, 0},
		{429, hdr("Retry-After", "120"), false, 120 * time.Second},
	}
	for _, c := range cases {
		p, rec, _ := statusServer(t, c.header, c.status)
		_, err := p.Generate(context.Background(), model.Request{Model: "m", Settings: runnerRetry})
		var ae *APIError
		if !errors.As(err, &ae) || ae.StatusCode != c.status || rec.calls() != 1 {
			t.Fatalf("%d: err = %v after %d calls", c.status, err, rec.calls())
		}
		after, ok := ae.RetryAfter()
		if ae.Retryable() != c.retryable || after != c.after || ok != (c.after > 0) {
			t.Errorf("%d %v: retryable %v, after %v %v", c.status, c.header, ae.Retryable(), after, ok)
		}
	}
}

func TestConnectionErrorRetryable(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	srv.Close()
	p, _ := newTestProvider(t, srv)
	_, err := p.Generate(context.Background(), model.Request{Model: "m", Settings: runnerRetry})
	var r interface{ Retryable() bool }
	if err == nil || !errors.As(err, &r) || !r.Retryable() {
		t.Fatalf("err = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = p.Generate(ctx, model.Request{Model: "m", Settings: runnerRetry})
	if err == nil || errors.As(err, &r) {
		t.Fatalf("cancelled: err = %v", err)
	}
}

func TestExtraHeaders(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv, WithHeader("X-Tenant", "default"), WithHeader("X-Static", "s"))
	with := model.Request{Model: "m", Settings: model.Settings{ExtraHeaders: map[string]string{"x-tenant": "a", "X-Trace": "t"}}}
	if _, err := p.Generate(context.Background(), with); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Generate(context.Background(), model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	h0, h1 := rec.header(0), rec.header(1)
	if h0.Get("X-Tenant") != "a" || len(h0.Values("X-Tenant")) != 1 || h0.Get("X-Trace") != "t" || h0.Get("X-Static") != "s" {
		t.Fatalf("first: %v", h0)
	}
	if h1.Get("X-Tenant") != "default" || h1.Get("X-Trace") != "" {
		t.Fatalf("second: %v", h1)
	}
}

func TestReservedExtraHeaders(t *testing.T) {
	srv, rec := serveJSON(t, "text.json", "chat_text.json")
	p, _ := newTestProvider(t, srv)
	c, _ := newChatTestProvider(t, srv)
	for _, name := range []string{"Authorization", "content-type", "Accept", "OpenAI-Organization", "openai-project", "Content-Length", "Host"} {
		req := model.Request{Model: "m", Settings: model.Settings{ExtraHeaders: map[string]string{name: "secret-value"}}}
		_, err := p.Generate(context.Background(), req)
		_, cerr := c.Generate(context.Background(), req)
		var serr error
		for _, e := range c.GenerateStream(context.Background(), req) {
			serr = e
		}
		for _, e := range []error{err, cerr, serr} {
			if !errors.Is(e, ErrInvalidRequest) || strings.Contains(e.Error(), "secret-value") ||
				!strings.Contains(strings.ToLower(e.Error()), strings.ToLower(name)) {
				t.Errorf("%s: err = %v", name, e)
			}
		}
	}
	if rec.calls() != 0 {
		t.Fatalf("%d HTTP requests", rec.calls())
	}
}

func TestChatExtraHeadersAndSingleAttempt(t *testing.T) {
	ok := fixture(t, "chat_text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n == 0 {
			w.WriteHeader(503)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(ok)
	})
	c, _ := newChatTestProvider(t, srv)
	req := model.Request{Model: "m", Settings: runnerRetry}
	req.Settings.ExtraHeaders = map[string]string{"X-Tenant": "a"}
	_, err := c.Generate(context.Background(), req)
	var ae *APIError
	if !errors.As(err, &ae) || !ae.Retryable() || rec.calls() != 1 || rec.header(0).Get("X-Tenant") != "a" {
		t.Fatalf("err = %v after %d calls", err, rec.calls())
	}
}

func TestRunnerRetriesThroughProvider(t *testing.T) {
	p, rec, _ := statusServer(t, nil, 503)
	r, err := runner.New(runner.WithProvider(p), runner.WithDefaultModelSettings(runnerRetry))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("hi"))
	if err != nil || res.FinalOutput == "" || res.Turns != 1 || rec.calls() != 2 {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, rec.calls())
	}
}

// TestRunnerRetryBudgetOverHTTP runs a real provider against a server that
// always answers 503 and checks how many requests the Runner's retry policy
// (the default one unless set) and its attempt limit allow, for both
// providers, streaming and not.
func TestRunnerRetryBudgetOverHTTP(t *testing.T) {
	type provider interface {
		model.Provider
		model.StreamingProvider
	}
	providers := []struct {
		name string
		new  func(t *testing.T, srv *httptest.Server) provider
	}{
		{"responses", func(t *testing.T, srv *httptest.Server) provider { p, _ := newTestProvider(t, srv); return p }},
		{"chat", func(t *testing.T, srv *httptest.Server) provider { p, _ := newChatTestProvider(t, srv); return p }},
	}
	cases := []struct {
		name     string
		opts     []runner.Option
		requests int
		budget   bool // the attempt limit ends the Run
	}{
		{"default policy", nil, 3, false},
		{"one attempt", []runner.Option{runner.WithMaxModelAttempts(1)}, 1, true},
		{"two attempts", []runner.Option{runner.WithMaxModelAttempts(2)}, 2, true},
		{"limit above policy", []runner.Option{runner.WithMaxModelAttempts(5)}, 3, false},
		{"retrying disabled", []runner.Option{runner.WithDefaultModelSettings(model.Settings{Retry: &model.Retry{}})}, 1, false},
	}
	for _, pc := range providers {
		for _, c := range cases {
			for _, streamed := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/stream=%v", pc.name, c.name, streamed), func(t *testing.T) {
					t.Parallel() // the default policy really waits, up to 1.5 s
					srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
						w.Header().Set("Content-Type", "application/json")
						w.WriteHeader(http.StatusServiceUnavailable)
						_, _ = w.Write([]byte(`{"error":{"message":"busy","type":"server_error","code":"busy"}}`))
					})
					r, err := runner.New(append([]runner.Option{runner.WithProvider(pc.new(t, srv))}, c.opts...)...)
					if err != nil {
						t.Fatal(err)
					}
					ag, err := agent.New("a", agent.WithModel("m"))
					if err != nil {
						t.Fatal(err)
					}
					if streamed {
						stream, serr := r.RunStreamed(context.Background(), ag, items.UserMessage("hi"))
						if serr != nil {
							t.Fatal(serr)
						}
						for range stream.Events() {
						}
						_, err = stream.Result()
					} else {
						_, err = r.Run(context.Background(), ag, items.UserMessage("hi"))
					}
					var ae *APIError
					if !errors.As(err, &ae) || ae.StatusCode != http.StatusServiceUnavailable {
						t.Fatalf("err = %v, want the APIError", err)
					}
					if got := errors.Is(err, runner.ErrModelAttemptsExceeded); got != c.budget {
						t.Fatalf("err = %v, attempt limit reported = %v, want %v", err, got, c.budget)
					}
					if rec.calls() != c.requests {
						t.Fatalf("%d HTTP requests, want %d", rec.calls(), c.requests)
					}
				})
			}
		}
	}
}
