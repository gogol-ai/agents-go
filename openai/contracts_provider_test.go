package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// bothProviders serves both APIs from one server, answering a streamed call
// with the stream fixtures and the others with the JSON fixtures.
func bothProviders(t *testing.T, onCall func(w http.ResponseWriter, r *http.Request, stream bool) bool) map[string]model.StreamingProvider {
	t.Helper()
	fixtures := map[string][2][]byte{
		"/v1/responses":        {fixture(t, "text.json"), fixture(t, "stream_text.sse")},
		"/v1/chat/completions": {fixture(t, "chat_text.json"), fixture(t, "chat_stream_text.sse")},
	}
	srv, _ := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		stream := strings.Contains(r.Header.Get("Accept"), "event-stream")
		if onCall != nil && onCall(w, r, stream) {
			return
		}
		f := fixtures[r.URL.Path]
		if stream {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write(f[1])
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(f[0])
	})
	opts := []Option{WithBaseURL(srv.URL + "/v1"), WithAPIKey("k"), WithHTTPClient(srv.Client())}
	rp, err := NewResponsesProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	cp, err := NewChatCompletionsProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	return map[string]model.StreamingProvider{"responses": rp, "chat": cp}
}

func contractRequest() model.Request {
	return model.Request{
		Model:        "m",
		Instructions: "be brief",
		Items:        []items.Item{userItem("hi")},
		Tools: []model.ToolDefinition{{Name: "t", Description: "d",
			Parameters: json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`)}},
		Settings: model.Settings{
			Temperature:  model.Ptr(0.2),
			Extra:        map[string]json.RawMessage{"top_logprobs": json.RawMessage("2"), "metadata": json.RawMessage(`{"a":"b"}`)},
			ExtraHeaders: map[string]string{"X-Req": "1"},
			Retry:        &model.Retry{MaxRetries: 1, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond},
		},
	}
}

func TestContractProvidersDoNotModifyRequests(t *testing.T) {
	for name, p := range bothProviders(t, nil) {
		t.Run(name, func(t *testing.T) {
			req := contractRequest()
			if _, err := p.Generate(context.Background(), req); err != nil {
				t.Fatal(err)
			}
			for _, err := range p.GenerateStream(context.Background(), req) {
				if err != nil {
					t.Fatal(err)
				}
			}
			if !reflect.DeepEqual(req, contractRequest()) {
				t.Fatalf("a provider modified the request:\n got %+v", req)
			}
			// The response belongs to the caller: changing one does not
			// affect the next.
			r1, err := p.Generate(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			want, _ := json.Marshal(r1)
			*r1.Output[0].Text = "scribbled"
			r1.Output = nil
			r2, _ := p.Generate(context.Background(), req)
			if got, _ := json.Marshal(r2); string(got) != string(want) {
				t.Fatalf("second response differs:\n got %s\nwant %s", got, want)
			}
		})
	}
}

func TestContractProvidersConcurrentUse(t *testing.T) {
	for name, p := range bothProviders(t, nil) {
		t.Run(name, func(t *testing.T) {
			var wg sync.WaitGroup
			for g := range 8 {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := range 5 {
						req := contractRequest()
						req.Instructions = fmt.Sprint("g", g, "i", i)
						if _, err := p.Generate(context.Background(), req); err != nil {
							t.Errorf("Generate: %v", err)
							return
						}
						completed := false
						for ev, err := range p.GenerateStream(context.Background(), req) {
							if err != nil {
								t.Errorf("GenerateStream: %v", err)
								return
							}
							completed = completed || ev.Kind == model.StreamCompleted
						}
						if !completed {
							t.Error("no completed event")
						}
					}
				}()
			}
			wg.Wait()
		})
	}
	assertNoProviderGoroutines(t)
}

func TestContractProviderErrorsMatchThroughWrapping(t *testing.T) {
	status := 0
	body := ""
	var mu sync.Mutex
	providers := bothProviders(t, func(w http.ResponseWriter, _ *http.Request, _ bool) bool {
		mu.Lock()
		defer mu.Unlock()
		if status == 0 {
			return false
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
		return true
	})
	set := func(s int, b string) { mu.Lock(); status, body = s, b; mu.Unlock() }
	for name, p := range providers {
		t.Run(name, func(t *testing.T) {
			set(429, `{"error":{"type":"rate_limit","code":"rate_limit_exceeded","message":"slow down"}}`)
			_, err := p.Generate(context.Background(), contractRequest())
			wrapped := fmt.Errorf("run: %w", err)
			var ae *APIError
			if !errors.As(wrapped, &ae) || ae.StatusCode != 429 || ae.Code != "rate_limit_exceeded" || !errors.Is(wrapped, ErrAPI) || !ae.Retryable() {
				t.Fatalf("429: %v", err)
			}
			for _, serr := range p.GenerateStream(context.Background(), contractRequest()) {
				if !errors.Is(serr, ErrAPI) {
					t.Fatalf("stream 429: %v", serr)
				}
			}
			set(400, `{"error":{"message":"bad","type":"invalid_request_error"}}`)
			_, err = p.Generate(context.Background(), contractRequest())
			if !errors.As(err, &ae) || ae.Retryable() {
				t.Fatalf("400: %v", err)
			}

			set(0, "")
			bad := contractRequest()
			bad.Model = ""
			if _, err := p.Generate(context.Background(), bad); !errors.Is(err, ErrInvalidRequest) {
				t.Errorf("no model: %v", err)
			}
			bad = contractRequest()
			bad.Settings.Extra = map[string]json.RawMessage{"model": json.RawMessage(`"x"`)}
			if _, err := p.Generate(context.Background(), bad); !errors.Is(err, ErrUnsupportedSetting) {
				t.Errorf("reserved extra: %v", err)
			}
			bad = contractRequest()
			bad.Settings.ExtraHeaders = map[string]string{"Authorization": "x"}
			if _, err := p.Generate(context.Background(), bad); !errors.Is(err, ErrInvalidRequest) {
				t.Errorf("reserved header: %v", err)
			}

			set(200, `{not json`)
			_, err = p.Generate(context.Background(), contractRequest())
			if !errors.Is(err, ErrInvalidResponse) || !errors.Is(err, model.ErrInvalidResponse) {
				t.Errorf("garbled response: %v", err)
			}
			set(0, "")
		})
	}
}

func TestContractIncompleteResponse(t *testing.T) {
	srv, _ := serveJSON(t, "incomplete.json")
	p, _ := newTestProvider(t, srv)
	_, err := p.Generate(context.Background(), contractRequest())
	var ie *IncompleteError
	if !errors.As(fmt.Errorf("w: %w", err), &ie) || !errors.Is(err, ErrIncompleteResponse) || ie.Reason == "" {
		t.Fatalf("incomplete: %v", err)
	}
}

func TestContractProvidersHonorContext(t *testing.T) {
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	providers := bothProviders(t, func(w http.ResponseWriter, r *http.Request, _ bool) bool {
		select {
		case <-r.Context().Done():
		case <-release:
		}
		return true
	})
	for name, p := range providers {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
			defer cancel()
			start := time.Now()
			_, err := p.Generate(ctx, contractRequest())
			if !errors.Is(err, context.DeadlineExceeded) || time.Since(start) > 5*time.Second {
				t.Fatalf("Generate = %v after %v", err, time.Since(start))
			}
			dead, cancel2 := context.WithCancel(context.Background())
			cancel2()
			var got error
			for _, err := range p.GenerateStream(dead, contractRequest()) {
				got = err
			}
			if !errors.Is(got, context.Canceled) {
				t.Fatalf("GenerateStream = %v", got)
			}
		})
	}
	assertNoProviderGoroutines(t)
}

func TestContractModerationCheck(t *testing.T) {
	s := newModerationServer(t, 200, flaggedBody)
	m := newModeration(t, s)

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 5 {
				fs, err := m.Scan(context.Background(), "some text")
				if err != nil || len(fs) == 0 {
					t.Errorf("Scan = %v, %v", fs, err)
					return
				}
				fs[0].Kind = "scribbled" // the caller's slice
			}
		}()
	}
	wg.Wait()
	fs, _ := m.Scan(context.Background(), "some text")
	if len(fs) == 0 || fs[0].Kind == "scribbled" {
		t.Fatalf("findings are shared: %v", fs)
	}

	calls := s.calls.Load()
	dead, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Scan(dead, "text"); !errors.Is(err, context.Canceled) {
		t.Fatalf("Scan with a done context = %v", err)
	}
	if fs, err := m.Scan(context.Background(), ""); fs != nil || err != nil {
		t.Fatalf("empty text = %v, %v", fs, err)
	}
	if s.calls.Load() != calls {
		t.Fatal("a request was made for a done context or empty text")
	}

	bad := newModerationServer(t, 500, `{"error":{"message":"down","type":"server_error"}}`)
	_, err := newModeration(t, bad).Scan(context.Background(), "x")
	var ae *APIError
	if !errors.As(fmt.Errorf("w: %w", err), &ae) || !errors.Is(err, ErrAPI) {
		t.Fatalf("API failure = %v", err)
	}

	// Constructor errors.
	if _, err := NewModerationCheck("bad name!"); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("bad name: %v", err)
	}
	for name, opt := range map[string]ModerationOption{
		"nil option":  nil,
		"empty model": WithModerationModel(""),
		"threshold":   WithCategoryThreshold("violence", 2),
		"categories":  WithCategories(),
		"client":      WithModerationClient(WithHTTPClient(nil)),
	} {
		_, err := NewModerationCheck("ok", WithModerationClient(WithAPIKey("k")), opt)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if m.Name() != "moderation" {
		t.Errorf("Name = %q", m.Name())
	}
}
