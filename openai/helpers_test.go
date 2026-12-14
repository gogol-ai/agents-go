package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

// recorder keeps what a test server received.
type recorder struct {
	mu      sync.Mutex
	bodies  [][]byte
	headers []http.Header
	paths   []string
}

func (r *recorder) calls() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.bodies)
}

func (r *recorder) body(i int) []byte {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.bodies[i]
}

func (r *recorder) header(i int) http.Header {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.headers[i]
}

// testServer serves handle for every request, passing the 0-based call
// number, and records the requests.
func testServer(t *testing.T, handle func(w http.ResponseWriter, r *http.Request, n int)) (*httptest.Server, *recorder) {
	t.Helper()
	rec := &recorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		rec.mu.Lock()
		n := len(rec.bodies)
		rec.bodies = append(rec.bodies, b)
		rec.headers = append(rec.headers, r.Header.Clone())
		rec.paths = append(rec.paths, r.URL.Path)
		rec.mu.Unlock()
		handle(w, r, n)
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

// serveJSON answers every call with the fixtures in order (the last repeats).
func serveJSON(t *testing.T, names ...string) (*httptest.Server, *recorder) {
	t.Helper()
	bodies := make([][]byte, len(names))
	for i, n := range names {
		bodies[i] = fixture(t, n)
	}
	return testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(bodies[min(n, len(bodies)-1)])
	})
}

// sleeps records the waits of a provider's fake sleep.
type sleeps struct {
	mu sync.Mutex
	d  []time.Duration
}

func (s *sleeps) all() []time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]time.Duration(nil), s.d...)
}

// newTestProvider builds a provider for srv whose waits return at once and
// are recorded, and whose jitter is zero.
func newTestProvider(t *testing.T, srv *httptest.Server, opts ...Option) (*ResponsesProvider, *sleeps) {
	t.Helper()
	all := append([]Option{WithBaseURL(srv.URL + "/v1"), WithAPIKey("test-key"), WithHTTPClient(srv.Client())}, opts...)
	p, err := NewResponsesProvider(all...)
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

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// assertJSON fails unless got and want are equal JSON values.
func assertJSON(t *testing.T, got []byte, want string) {
	t.Helper()
	var g, w any
	if err := json.Unmarshal(got, &g); err != nil {
		t.Fatalf("got invalid JSON %s: %v", got, err)
	}
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatalf("want invalid JSON %s: %v", want, err)
	}
	if !reflect.DeepEqual(g, w) {
		t.Fatalf("JSON mismatch\n got: %s\nwant: %s", got, want)
	}
}

// field decodes one top-level field of a JSON object.
func field(t *testing.T, body []byte, key string) json.RawMessage {
	t.Helper()
	var m map[string]json.RawMessage
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatal(err)
	}
	return m[key]
}

const pkgPrefix = "github.com/gogol-ai/agents-go/openai."

// assertNoProviderGoroutines fails if a goroutine started by this package's
// non-test code is alive.
func assertNoProviderGoroutines(t *testing.T) {
	t.Helper()
	var bad []string
	for range 1000 {
		buf := make([]byte, 1<<20)
		bad = bad[:0]
		for _, g := range strings.Split(string(buf[:runtime.Stack(buf, true)]), "\n\n") {
			if strings.Contains(g, "created by "+pkgPrefix) && !strings.Contains(g, "created by "+pkgPrefix+"Test") {
				bad = append(bad, g)
			}
		}
		if len(bad) == 0 {
			return
		}
		runtime.Gosched()
	}
	t.Fatalf("goroutines started by the provider are still running:\n%s", strings.Join(bad, "\n\n"))
}
