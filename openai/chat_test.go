package openai

import (
	"context"
	"errors"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

// newChatTestProvider builds a Chat Completions provider for srv whose
// waits return at once and are recorded, and whose jitter is zero.
func newChatTestProvider(t *testing.T, srv *httptest.Server, opts ...Option) (*ChatCompletionsProvider, *sleeps) {
	t.Helper()
	all := append([]Option{WithBaseURL(srv.URL + "/v1"), WithAPIKey("test-key"), WithHTTPClient(srv.Client())}, opts...)
	p, err := NewChatCompletionsProvider(all...)
	if err != nil {
		t.Fatal(err)
	}
	s := &sleeps{}
	p.sleep = func(ctx context.Context, d time.Duration) error {
		s.mu.Lock()
		s.d = append(s.d, d)
		s.mu.Unlock()
		return ctx.Err()
	}
	p.jitter = func() float64 { return 0 }
	return p, s
}

func TestNewChatCompletionsProviderOptions(t *testing.T) {
	cases := []struct {
		name string
		opts []Option
		ok   bool
	}{
		{"missing API key", nil, false},
		{"API key", []Option{WithAPIKey("k")}, true},
		{"custom endpoint without a key", []Option{WithBaseURL("http://localhost:8080/v1")}, true},
		{"nil option", []Option{WithAPIKey("k"), nil}, false},
		{"reserved header", []Option{WithAPIKey("k"), WithHeader("Authorization", "x")}, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p, err := NewChatCompletionsProvider(c.opts...)
			if c.ok {
				if err != nil || p == nil {
					t.Fatalf("got %v", err)
				}
				return
			}
			if !errors.Is(err, ErrInvalidConfig) || p != nil {
				t.Fatalf("got %v, %v; want ErrInvalidConfig", p, err)
			}
		})
	}
}

func TestChatCustomEndpointWithoutKey(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "from-env")
	srv, rec := serveJSON(t, "chat_text.json")
	p, err := NewChatCompletionsProvider(WithBaseURL(srv.URL+"/v1"), WithHTTPClient(srv.Client()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Generate(context.Background(), model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	if h := rec.header(0).Get("Authorization"); h != "" {
		t.Fatalf("custom endpoint without a key sent Authorization %q", h)
	}
	if rec.paths[0] != "/v1/chat/completions" {
		t.Fatalf("path %q", rec.paths[0])
	}
}

func TestOneOptionListBuildsBothProviders(t *testing.T) {
	srvR, recR := serveJSON(t, "text.json")
	srvC, recC := serveJSON(t, "chat_text.json")
	opts := func(srv *httptest.Server) []Option {
		return []Option{WithBaseURL(srv.URL + "/v1"), WithAPIKey("k1"), WithHTTPClient(srv.Client()),
			WithOrganization("org_1"), WithProject("proj_1"), WithHeader("X-Trace", "abc")}
	}
	r, err := NewResponsesProvider(opts(srvR)...)
	if err != nil {
		t.Fatal(err)
	}
	c, err := NewChatCompletionsProvider(opts(srvC)...)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if _, err := r.Generate(ctx, model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Generate(ctx, model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	hr, hc := recR.header(0), recC.header(0)
	for _, k := range []string{"Authorization", "Openai-Organization", "Openai-Project", "X-Trace", "User-Agent", "Content-Type", "Accept"} {
		if hr.Get(k) == "" || hr.Get(k) != hc.Get(k) {
			t.Fatalf("header %s: responses %q, chat %q", k, hr.Get(k), hc.Get(k))
		}
	}
	if recR.paths[0] != "/v1/responses" || recC.paths[0] != "/v1/chat/completions" {
		t.Fatalf("paths %q %q", recR.paths[0], recC.paths[0])
	}
}

func TestChatProviderOffersNoHostedToolsOrChaining(t *testing.T) {
	var p any = &ChatCompletionsProvider{}
	if _, ok := p.(model.HostedToolProvider); ok {
		t.Fatal("implements HostedToolProvider")
	}
	if _, ok := p.(model.ResponseChainingProvider); ok {
		t.Fatal("implements ResponseChainingProvider")
	}
}
