package openai

import (
	"context"
	"errors"
	"net"
	"net/http"
	"reflect"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

func TestBackoffSequence(t *testing.T) {
	p := defaultRetry
	want := []time.Duration{500 * time.Millisecond, time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 8 * time.Second}
	for n, w := range want {
		if got := p.backoff(n); got != w {
			t.Errorf("backoff(%d) = %v, want %v", n, got, w)
		}
	}
	if got := (retryPolicy{maxRetries: 1, initialBackoff: time.Second, maxBackoff: time.Second}).backoff(100); got != time.Second {
		t.Fatalf("large n: %v", got)
	}
	if jittered(time.Second, 0) != time.Second || jittered(time.Second, 0.999) < 750*time.Millisecond {
		t.Fatal("jitter out of range")
	}
}

func TestRetryableStatus(t *testing.T) {
	for _, s := range []int{408, 409, 429, 500, 502, 503, 504} {
		if !retryableStatus(s, http.Header{}) {
			t.Errorf("%d should be retryable", s)
		}
	}
	for _, s := range []int{400, 401, 403, 404, 422} {
		if retryableStatus(s, http.Header{}) {
			t.Errorf("%d should not be retryable", s)
		}
	}
	h := http.Header{}
	h.Set("x-should-retry", "false")
	if retryableStatus(503, h) {
		t.Fatal("x-should-retry false ignored")
	}
	h.Set("x-should-retry", "true")
	if !retryableStatus(400, h) {
		t.Fatal("x-should-retry true ignored")
	}
}

func TestRetryAfterHeaders(t *testing.T) {
	now := time.Date(2026, 11, 22, 12, 0, 0, 0, time.UTC)
	cases := []struct {
		name, key, value string
		want             time.Duration
		ok               bool
	}{
		{"ms", "retry-after-ms", "250", 250 * time.Millisecond, true},
		{"seconds", "Retry-After", "2", 2 * time.Second, true},
		{"fractional", "Retry-After", "1.5", 1500 * time.Millisecond, true},
		{"date", "Retry-After", now.Add(3 * time.Second).Format(http.TimeFormat), 3 * time.Second, true},
		{"past date", "Retry-After", now.Add(-time.Hour).Format(http.TimeFormat), 0, true},
		{"negative", "Retry-After", "-1", 0, false},
		{"garbage", "Retry-After", "soon", 0, false},
		{"huge", "Retry-After", "1e30", 10 * maxRetryAfter, true},
		{"huge ms", "retry-after-ms", "1e13", 10 * maxRetryAfter, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := http.Header{}
			h.Set(c.key, c.value)
			got, ok := retryAfter(h, now)
			if got != c.want || ok != c.ok {
				t.Fatalf("got %v %v, want %v %v", got, ok, c.want, c.ok)
			}
		})
	}
}

// statusServer answers with the given statuses in order, then the text
// fixture.
func statusServer(t *testing.T, header http.Header, statuses ...int) (*ResponsesProvider, *recorder, *sleeps) {
	t.Helper()
	ok := fixture(t, "text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n < len(statuses) {
			for k, v := range header {
				w.Header()[k] = v
			}
			w.WriteHeader(statuses[n])
			_, _ = w.Write([]byte(`{"error":{"message":"busy","type":"server_error","code":"busy"}}`))
			return
		}
		_, _ = w.Write(ok)
	})
	p, s := newTestProvider(t, srv)
	return p, rec, s
}

// sendOnce calls the transport as moderation does: under
// its own retry policy, not as a model call.
func sendOnce(p *ResponsesProvider, ctx context.Context) error {
	_, _, err := p.send(ctx, "/responses", []byte(`{}`), false)
	return err
}

func TestModelCallIsOneRequest(t *testing.T) {
	for _, settings := range []model.Settings{{}, runnerRetry} {
		p, rec, s := statusServer(t, nil, 503, 503)
		_, err := p.Generate(context.Background(), model.Request{Model: "m", Settings: settings})
		var ae *APIError
		if !errors.As(err, &ae) || !ae.Retryable() || rec.calls() != 1 || len(s.all()) != 0 {
			t.Fatalf("settings %+v: %v after %d calls", settings, err, rec.calls())
		}
		p, rec, _ = statusServer(t, nil, 503, 503)
		for _, err := range p.GenerateStream(context.Background(), model.Request{Model: "m", Settings: settings}) {
			if err == nil {
				t.Fatal("stream: no error")
			}
		}
		if rec.calls() != 1 {
			t.Fatalf("stream: %d calls", rec.calls())
		}
	}
}

func TestModelConnectionErrorIsOneRequest(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		hj, _ := w.(http.Hijacker)
		conn, _, _ := hj.Hijack()
		_ = conn.Close()
	})
	p, s := newTestProvider(t, srv)
	_, err := p.Generate(context.Background(), model.Request{Model: "m"})
	var r interface{ Retryable() bool }
	if !errors.As(err, &r) || !r.Retryable() || rec.calls() != 1 || len(s.all()) != 0 {
		t.Fatalf("got %v after %d calls", err, rec.calls())
	}
}

func TestTransportRateLimitedThenSuccess(t *testing.T) {
	h := http.Header{}
	h.Set("Retry-After", "1")
	p, rec, s := statusServer(t, h, 429)
	if err := sendOnce(p, context.Background()); err != nil {
		t.Fatal(err)
	}
	if rec.calls() != 2 || !reflect.DeepEqual(s.all(), []time.Duration{time.Second}) {
		t.Fatalf("calls %d, waits %v", rec.calls(), s.all())
	}
}

func TestTransportRetriesExhausted(t *testing.T) {
	p, rec, s := statusServer(t, nil, 503, 503, 503, 503)
	err := sendOnce(p, context.Background())
	var ae *APIError
	if !errors.As(err, &ae) || ae.StatusCode != 503 {
		t.Fatalf("got %v", err)
	}
	if rec.calls() != 3 || !reflect.DeepEqual(s.all(), []time.Duration{500 * time.Millisecond, time.Second}) {
		t.Fatalf("calls %d, waits %v", rec.calls(), s.all())
	}
}

func TestTransportNotRetryable(t *testing.T) {
	p, rec, s := statusServer(t, nil, 400)
	if err := sendOnce(p, context.Background()); err == nil {
		t.Fatal("no error")
	}
	if rec.calls() != 1 || len(s.all()) != 0 {
		t.Fatalf("calls %d, waits %v", rec.calls(), s.all())
	}
}

func TestTransportRetryAfterTooLongStops(t *testing.T) {
	h := http.Header{}
	h.Set("Retry-After", "120")
	p, rec, _ := statusServer(t, h, 429)
	err := sendOnce(p, context.Background())
	var ae *APIError
	if !errors.As(err, &ae) || ae.Retryable() || rec.calls() != 1 {
		t.Fatalf("got %v after %d calls", err, rec.calls())
	}
}

func TestTransportConnectionErrorRetried(t *testing.T) {
	ok := fixture(t, "text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n == 0 {
			// Drop the connection without a response.
			hj, _ := w.(http.Hijacker)
			conn, _, _ := hj.Hijack()
			_ = conn.Close()
			return
		}
		_, _ = w.Write(ok)
	})
	p, s := newTestProvider(t, srv)
	if err := sendOnce(p, context.Background()); err != nil {
		t.Fatal(err)
	}
	if rec.calls() != 2 || len(s.all()) != 1 {
		t.Fatalf("calls %d waits %v", rec.calls(), s.all())
	}
}

func TestTransportConnectionRefusedExhausts(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	_ = l.Close()
	p, err := NewResponsesProvider(WithBaseURL("http://" + addr + "/v1"))
	if err != nil {
		t.Fatal(err)
	}
	var waits int
	p.sleep = func(ctx context.Context, d time.Duration) error { waits++; return nil }
	if err := sendOnce(p, context.Background()); err == nil || waits != defaultRetry.maxRetries {
		t.Fatalf("got %v, %d waits", err, waits)
	}
}

func TestTransportCancelledWhileWaiting(t *testing.T) {
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) { w.WriteHeader(503) })
	p, _ := newTestProvider(t, srv)
	p.retry = retryPolicy{maxRetries: 5, initialBackoff: time.Hour, maxBackoff: time.Hour}
	p.sleep = sleepContext // the real wait
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		for rec.calls() == 0 {
			time.Sleep(time.Millisecond)
		}
		time.Sleep(10 * time.Millisecond)
		cancel()
	}()
	start := time.Now()
	err := sendOnce(p, ctx)
	if !errors.Is(err, context.Canceled) || time.Since(start) > 5*time.Second {
		t.Fatalf("got %v after %v", err, time.Since(start))
	}
	if rec.calls() != 1 {
		t.Fatalf("%d attempts", rec.calls())
	}
	assertNoProviderGoroutines(t)
}

func TestSleepContext(t *testing.T) {
	if err := sleepContext(context.Background(), time.Millisecond); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := sleepContext(ctx, time.Hour); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestBrokenSuccessBodyIsNotRetried(t *testing.T) {
	ok := fixture(t, "text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n == 0 {
			// Promise more than is sent, then drop the connection.
			w.Header().Set("Content-Length", "100000")
			_, _ = w.Write([]byte(`{"id":`))
			if hj, ok := w.(http.Hijacker); ok {
				if c, _, err := hj.Hijack(); err == nil {
					_ = c.Close()
				}
			}
			return
		}
		_, _ = w.Write(ok)
	})
	p, _ := newTestProvider(t, srv)
	if err := sendOnce(p, context.Background()); err == nil || rec.calls() != 1 {
		t.Fatalf("got %v after %d calls", err, rec.calls())
	}
}
