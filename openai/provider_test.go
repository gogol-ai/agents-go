package openai

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/model"
)

func TestNewResponsesProviderOptions(t *testing.T) {
	cases := []struct {
		name string
		opts []Option
		ok   bool
	}{
		{"missing API key", nil, false},
		{"empty API key", []Option{WithAPIKey(" ")}, false},
		{"API key", []Option{WithAPIKey("k")}, true},
		{"custom endpoint without a key", []Option{WithBaseURL("http://localhost:8080/v1")}, true},
		{"relative base URL", []Option{WithAPIKey("k"), WithBaseURL("/v1")}, false},
		{"ftp base URL", []Option{WithAPIKey("k"), WithBaseURL("ftp://x/v1")}, false},
		{"base URL with query", []Option{WithAPIKey("k"), WithBaseURL("https://x/v1?a=b")}, false},
		{"nil HTTP client", []Option{WithAPIKey("k"), WithHTTPClient(nil)}, false},
		{"nil option", []Option{WithAPIKey("k"), nil}, false},
		{"reserved header", []Option{WithAPIKey("k"), WithHeader("authorization", "x")}, false},
		{"reserved project header", []Option{WithAPIKey("k"), WithHeader("OpenAI-Project", "x")}, false},
		{"header with newline", []Option{WithAPIKey("k"), WithHeader("X-A", "a\nb")}, false},
		{"custom header", []Option{WithAPIKey("k"), WithHeader("X-Trace", "1"), WithHeader("User-Agent", "app")}, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p, err := NewResponsesProvider(c.opts...)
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

func TestEnvironmentIsIgnored(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "from-env")
	t.Setenv("OPENAI_BASE_URL", "http://env.invalid")
	if _, err := NewResponsesProvider(); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("environment key was used: %v", err)
	}
	srv, rec := serveJSON(t, "text.json")
	p, err := NewResponsesProvider(WithBaseURL(srv.URL), WithHTTPClient(srv.Client()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Generate(context.Background(), model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	if h := rec.header(0).Get("Authorization"); h != "" {
		t.Fatalf("custom endpoint without a key sent Authorization %q", h)
	}
}

func TestRequestHeaders(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv, WithOrganization("org_1"), WithProject("proj_1"),
		WithHeader("X-Trace", "abc"), WithHeader("User-Agent", "my-app"))
	if _, err := p.Generate(context.Background(), model.Request{Model: "m"}); err != nil {
		t.Fatal(err)
	}
	h := rec.header(0)
	want := map[string]string{
		"Authorization":       "Bearer test-key",
		"Content-Type":        "application/json",
		"Accept":              "application/json",
		"Openai-Organization": "org_1",
		"Openai-Project":      "proj_1",
		"X-Trace":             "abc",
		"User-Agent":          "my-app",
	}
	for k, v := range want {
		if got := h.Get(k); got != v {
			t.Errorf("header %s = %q, want %q", k, got, v)
		}
	}
	if rec.paths[0] != "/v1/responses" {
		t.Fatalf("path %q", rec.paths[0])
	}
}

func TestAPIErrorFields(t *testing.T) {
	h := http.Header{}
	h.Set("x-request-id", "req_123")
	e := decodeAPIError(400, h, []byte(`{"error":{"message":"Invalid value for 'input': SECRET","type":"invalid_request_error","param":"input","code":"invalid_value"}}`))
	if e.StatusCode != 400 || e.Type != "invalid_request_error" || e.Code != "invalid_value" || e.Param != "input" || e.RequestID != "req_123" {
		t.Fatalf("fields %+v", e)
	}
	if !strings.Contains(e.Message, "SECRET") {
		t.Fatal("message not kept")
	}
	msg := e.Error()
	if strings.Contains(msg, "SECRET") || strings.Contains(msg, "Invalid value") {
		t.Fatalf("message leaked: %s", msg)
	}
	for _, s := range []string{"400", "invalid_request_error", "invalid_value", "param input", "req_123"} {
		if !strings.Contains(msg, s) {
			t.Errorf("Error() %q lacks %q", msg, s)
		}
	}
	var err error = e
	var target *APIError
	if !errors.As(err, &target) || !errors.Is(err, ErrAPI) {
		t.Fatal("errors.As/Is")
	}
}

func TestAPIErrorBodies(t *testing.T) {
	cases := []struct {
		name, body, code string
	}{
		{"bare object", `{"message":"m","type":"t","code":"c"}`, "c"},
		{"numeric code", `{"error":{"message":"m","code":429}}`, "429"},
		{"null code", `{"error":{"message":"m","code":null}}`, ""},
		{"html", `<html><body>Bad gateway SECRET</body></html>`, ""},
		{"empty", ``, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			e := decodeAPIError(502, http.Header{}, []byte(c.body))
			if e.Code != c.code || e.StatusCode != 502 {
				t.Fatalf("got %+v", e)
			}
			if strings.Contains(e.Error(), "SECRET") || strings.Contains(e.Message, "SECRET") {
				t.Fatal("body echoed")
			}
		})
	}
}

func TestIncompleteError(t *testing.T) {
	var err error = &IncompleteError{Reason: "max_output_tokens"}
	var ie *IncompleteError
	if !errors.Is(err, ErrIncompleteResponse) || !errors.As(err, &ie) || !strings.Contains(err.Error(), "max_output_tokens") {
		t.Fatalf("got %v", err)
	}
	if !errors.Is(ErrInvalidResponse, model.ErrInvalidResponse) {
		t.Fatal("ErrInvalidResponse must match model.ErrInvalidResponse")
	}
}
