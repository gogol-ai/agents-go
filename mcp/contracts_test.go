package mcp_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/mcp"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// jsonServer is a Streamable HTTP server answering with JSON that counts
// session deletions and the headers it received.
type jsonServer struct {
	*httptest.Server
	deletes atomic.Int32
	mu      sync.Mutex
	headers []http.Header
}

func newJSONServer(t *testing.T, status int) *jsonServer {
	t.Helper()
	s := &jsonServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			s.deletes.Add(1)
			return
		}
		s.mu.Lock()
		s.headers = append(s.headers, r.Header.Clone())
		s.mu.Unlock()
		if status != 0 {
			http.Error(w, "refused", status)
			return
		}
		var m struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&m)
		if len(m.ID) == 0 {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		res, rerr := handle(m.Method, m.Params)
		w.Header().Set("Mcp-Session-Id", "s1")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(respond(m.ID, res, rerr))
	}))
	t.Cleanup(s.Close)
	return s
}

// allTransports connects a Client over each built-in transport to a fake
// server answering like handle.
func allTransports(t *testing.T) map[string]func() *mcp.Client {
	t.Helper()
	return map[string]func() *mcp.Client{
		"stdio": func() *mcp.Client {
			c, err := mcp.Connect(context.Background(), pipeServer(t))
			if err != nil {
				t.Fatal(err)
			}
			return c
		},
		"http": func() *mcp.Client {
			srv := newJSONServer(t, 0)
			c, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL))
			if err != nil {
				t.Fatal(err)
			}
			return c
		},
	}
}

func TestContractClientConcurrentUse(t *testing.T) {
	for name, mk := range allTransports(t) {
		t.Run(name, func(t *testing.T) {
			c := mk()
			defer func() { _ = c.Close() }()
			ctx := context.Background()
			var wg sync.WaitGroup
			for g := 0; g < 8; g++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := 0; i < 10; i++ {
						path := fmt.Sprintf("/g%d", g*100+i)
						res, err := c.CallTool(ctx, "read.file", map[string]any{"path": path})
						if err != nil || res.Text() != "contents of "+path {
							t.Errorf("CallTool %s: %v %v", path, res, err)
							return
						}
						if tools, err := c.ListTools(ctx); err != nil || len(tools) != 4 {
							t.Errorf("ListTools: %d %v", len(tools), err)
							return
						}
						if _, err := c.ReadResource(ctx, "file:///a"); err != nil {
							t.Errorf("ReadResource: %v", err)
							return
						}
					}
				}()
			}
			wg.Wait()
			_ = c.ServerName // set by Connect, read-only afterwards
		})
	}
}

func TestContractResultsBelongToTheCaller(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()

	first, err := c.ListTools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := json.Marshal(first)
	for i := range first {
		first[i].Name = "mutated"
		for j := range first[i].InputSchema {
			first[i].InputSchema[j] = 'X'
		}
	}
	second, err := c.ListTools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := json.Marshal(second); string(got) != string(want) {
		t.Fatalf("ListTools after the caller modified an earlier result:\n got %s\nwant %s", got, want)
	}

	args := map[string]any{"nested": map[string]any{"list": []any{"a", "b"}}}
	before, _ := json.Marshal(args)
	r1, err := c.CallTool(ctx, "data", args)
	if err != nil {
		t.Fatal(err)
	}
	if after, _ := json.Marshal(args); string(after) != string(before) {
		t.Fatalf("CallTool modified args: %s", after)
	}
	if string(r1.StructuredContent) != `{"n":1}` {
		t.Fatalf("structured content %s", r1.StructuredContent)
	}
	for i := range r1.StructuredContent {
		r1.StructuredContent[i] = 'X'
	}
	r1.Content = append(r1.Content, mcp.Content{Type: "text", Text: "extra"})
	r2, err := c.CallTool(ctx, "data", nil)
	if err != nil {
		t.Fatal(err)
	}
	if string(r2.StructuredContent) != `{"n":1}` || len(r2.Content) != 0 {
		t.Fatalf("second result affected by the first: %+v", r2)
	}
	if (&mcp.CallResult{}).Text() != "" {
		t.Error("zero CallResult.Text is not empty")
	}
}

func TestContractCallToolArgsMayBeChangedAfterReturn(t *testing.T) {
	// The echo tool returns the arguments exactly as sent.
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	inner := map[string]any{"k": "v1"}
	res, err := c.CallTool(ctx, "echo", map[string]any{"inner": inner})
	if err != nil || res.Text() != `{"inner":{"k":"v1"}}` {
		t.Fatalf("%v %v", res, err)
	}
	inner["k"] = "v2"
	res, err = c.CallTool(ctx, "echo", map[string]any{"inner": inner})
	if err != nil || res.Text() != `{"inner":{"k":"v2"}}` {
		t.Fatalf("%v %v", res, err)
	}
}

func TestContractCloseIsIdempotentAndEndsCalls(t *testing.T) {
	for name, mk := range allTransports(t) {
		t.Run(name, func(t *testing.T) {
			c := mk()
			if err := c.Close(); err != nil {
				t.Fatalf("first Close: %v", err)
			}
			var wg sync.WaitGroup
			for i := 0; i < 4; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					if err := c.Close(); err != nil {
						t.Errorf("repeated Close: %v", err)
					}
				}()
			}
			wg.Wait()
			_, err := c.ListTools(context.Background())
			if !errors.Is(err, mcp.ErrClosed) {
				t.Fatalf("ListTools after Close = %v, want ErrClosed", err)
			}
			_, err = c.CallTool(context.Background(), "echo", nil)
			if !errors.Is(err, mcp.ErrClosed) {
				t.Fatalf("CallTool after Close = %v, want ErrClosed", err)
			}
		})
	}
	noMCPGoroutines(t)
}

func TestContractHTTPCloseEndsSessionOnce(t *testing.T) {
	srv := newJSONServer(t, 0)
	c, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_ = c.Close()
	_ = c.Close()
	if n := srv.deletes.Load(); n != 1 {
		t.Fatalf("session ended %d times, want 1", n)
	}
}

func TestContractTransportCloseIsIdempotent(t *testing.T) {
	st := pipeServer(t)
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Request(context.Background(), "ping", nil); !errors.Is(err, mcp.ErrClosed) {
		t.Fatalf("Request after Close = %v", err)
	}
	if err := st.Notify(context.Background(), "x", nil); err == nil {
		t.Fatal("Notify after Close succeeded")
	}
	ht := mcp.NewHTTPTransport("http://127.0.0.1:1")
	if err := ht.Close(); err != nil {
		t.Fatal(err)
	}
	if err := ht.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := ht.Request(context.Background(), "ping", nil); !errors.Is(err, mcp.ErrClosed) {
		t.Fatalf("HTTP Request after Close = %v", err)
	}
}

func TestContractConnectOwnsTheTransport(t *testing.T) {
	ctx := context.Background()
	if _, err := mcp.Connect(ctx, nil); err == nil {
		t.Fatal("Connect(nil) succeeded")
	}
	// A failed handshake closes the transport.
	var closes atomic.Int32
	srv := newJSONServer(t, http.StatusInternalServerError)
	tr := countingTransport{mcp.NewHTTPTransport(srv.URL), &closes}
	if _, err := mcp.Connect(ctx, tr); err == nil {
		t.Fatal("want handshake error")
	}
	if closes.Load() != 1 {
		t.Fatalf("transport closed %d times, want 1", closes.Load())
	}
	// The context bounds the handshake only.
	hctx, cancel := context.WithCancel(ctx)
	c, err := mcp.Connect(hctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	cancel()
	if _, err := c.ListTools(ctx); err != nil {
		t.Fatalf("Client unusable after the Connect context ended: %v", err)
	}
	// A canceled Connect context matches ctx.Err().
	dead, cancel2 := context.WithCancel(ctx)
	cancel2()
	c2, err := mcp.Connect(dead, pipeServer(t))
	if err == nil {
		_ = c2.Close() // keep the leak checks of later tests clean
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Connect with a canceled context = %v", err)
	}
}

func TestContractNilOptionsPanic(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	for name, f := range map[string]func(){
		"Tools":            func() { _, _ = mcp.Tools(ctx, c, nil) },
		"NewHTTPTransport": func() { mcp.NewHTTPTransport("http://127.0.0.1:1", nil) },
		"NewManager": func() {
			_, _ = mcp.NewManager([]mcp.ServerConfig{failServer("a", nil)}, nil)
		},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s with a nil option did not panic", name)
				}
			}()
			f()
		}()
	}
	// nil values of option arguments that document a meaning.
	if _, err := mcp.Tools(ctx, c, mcp.WithToolFilter(nil)); err != nil {
		t.Errorf("WithToolFilter(nil): %v", err)
	}
	if _, err := mcp.Tools(ctx, c, mcp.WithApproval(nil)); err == nil {
		t.Error("WithApproval(nil) did not fail")
	}
}

func TestContractErrorsMatchThroughWrapping(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	_, err = c.ReadResource(ctx, "file:///missing")
	wrapped := fmt.Errorf("layer: %w", fmt.Errorf("another: %w", err))
	var re *mcp.RPCError
	if !errors.As(wrapped, &re) || re.Code != -32002 {
		t.Fatalf("RPCError not found in %v", wrapped)
	}
	if errors.Is(wrapped, mcp.ErrUnauthorized) {
		t.Error("an RPCError matches ErrUnauthorized")
	}

	// 401 over HTTP: *HTTPError, matching ErrUnauthorized only for 401.
	for status, wantAuth := range map[int]bool{http.StatusUnauthorized: true, http.StatusForbidden: false, http.StatusInternalServerError: false} {
		srv := newJSONServer(t, status)
		_, err := mcp.Connect(ctx, mcp.NewHTTPTransport(srv.URL))
		err = fmt.Errorf("wrapped: %w", err)
		var he *mcp.HTTPError
		if !errors.As(err, &he) || he.StatusCode != status {
			t.Fatalf("status %d: HTTPError not found in %v", status, err)
		}
		if errors.Is(err, mcp.ErrUnauthorized) != wantAuth {
			t.Errorf("status %d: Is(ErrUnauthorized) = %v", status, !wantAuth)
		}
	}

	// A token source's own error is reachable.
	boom := errors.New("token store down")
	srv := newJSONServer(t, 0)
	_, err = mcp.Connect(ctx, mcp.NewHTTPTransport(srv.URL,
		mcp.WithTokenSource(func(context.Context, string) (string, error) { return "", boom })))
	if !errors.Is(err, boom) {
		t.Fatalf("token source error lost: %v", err)
	}

	// A closed stdio transport reports ErrClosed through the Client.
	_ = c.Close()
	if _, err := c.GetPrompt(ctx, "greet", nil); !errors.Is(err, mcp.ErrClosed) {
		t.Fatalf("GetPrompt on a closed Client = %v", err)
	}
}

func TestContractHTTPRequestHonorsContext(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var m struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&m)
		if m.Method == "tools/list" {
			select {
			case <-release:
			case <-r.Context().Done():
			}
			return
		}
		if len(m.ID) == 0 {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		res, rerr := handle(m.Method, m.Params)
		_, _ = w.Write(respond(m.ID, res, rerr))
	}))
	defer srv.Close()
	defer close(release)
	c, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := c.ListTools(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("ListTools = %v, want DeadlineExceeded", err)
	}
	canceled, cancel2 := context.WithCancel(context.Background())
	cancel2()
	if _, err := c.ListTools(canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("ListTools = %v, want Canceled", err)
	}
}

// headerMutator is a RoundTripper that changes the header values of every
// request it sees, as a misbehaving middleware might.
type headerMutator struct{ seen chan string }

func (h headerMutator) RoundTrip(r *http.Request) (*http.Response, error) {
	h.seen <- r.Header.Get("X-Static")
	for k := range r.Header {
		for i := range r.Header[k] {
			r.Header[k][i] = "mutated"
		}
	}
	return http.DefaultTransport.RoundTrip(r)
}

func TestContractHTTPOptionsAreNotAliased(t *testing.T) {
	srv := newJSONServer(t, 0)
	seen := make(chan string, 16)
	tr := mcp.NewHTTPTransport(srv.URL, mcp.WithHeader("X-Static", "kept"),
		mcp.WithHTTPClient(&http.Client{Transport: headerMutator{seen}}))
	c, err := mcp.Connect(context.Background(), tr)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		if _, err := c.ListTools(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	_ = c.Close()
	close(seen)
	for v := range seen {
		if v != "kept" {
			t.Fatalf("a request carried X-Static = %q: a transport's header mutation leaked into the configuration", v)
		}
	}
}

func TestContractNilHTTPClientIsTheDefault(t *testing.T) {
	srv := newJSONServer(t, 0)
	c, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL, mcp.WithHTTPClient(nil)))
	if err != nil {
		t.Fatal(err)
	}
	_ = c.Close()
}

func TestContractManager(t *testing.T) {
	ctx := context.Background()
	var closes atomic.Int32
	opts := []mcp.ToolOption{mcp.WithNamePrefix("a_"), mcp.WithAllowedTools("echo")}
	cfg := okServer(t, "a", &closes, opts...)
	servers := []mcp.ServerConfig{cfg, failServer("bad", errors.New("nope"))}
	m, err := mcp.NewManager(servers)
	if err != nil {
		t.Fatal(err)
	}
	// The caller's slices are copied by NewManager.
	cfg.ToolOptions[0] = mcp.WithNamePrefix("changed_")
	servers[0].Name = "renamed"
	if err := m.Connect(ctx); err != nil {
		t.Fatal(err)
	}
	tools, err := m.Tools(ctx)
	if err != nil || toolNames(tools) != "a_echo" {
		t.Fatalf("tools %s, %v", toolNames(tools), err)
	}

	// Returned slices belong to the caller.
	act := m.Active()
	act[0] = "scribbled"
	if got := m.Active(); len(got) != 1 || got[0] != "a" {
		t.Fatalf("Active = %v", got)
	}
	fails := m.Failed()
	fails[0].Name = "scribbled"
	if got := m.Failed(); len(got) != 1 || got[0].Name != "bad" {
		t.Fatalf("Failed = %v", got)
	}
	if m.Client("a") == nil || m.Client("bad") != nil || m.Client("unknown") != nil {
		t.Fatal("Client lookup")
	}

	// Concurrent use of every method, including Close.
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 5; j++ {
				_ = m.Active()
				_ = m.Failed()
				_ = m.Client("a")
				if _, err := m.Tools(ctx); err != nil && !errors.Is(err, mcp.ErrManagerClosed) {
					t.Errorf("Tools: %v", err)
				}
			}
		}()
	}
	wg.Wait()

	// Close is idempotent and concurrent-safe; the clients close once.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := m.Close(); err != nil {
				t.Errorf("Close: %v", err)
			}
		}()
	}
	wg.Wait()
	if closes.Load() != 1 {
		t.Fatalf("client transport closed %d times, want 1", closes.Load())
	}
	for name, err := range map[string]error{
		"Connect":   m.Connect(ctx),
		"Reconnect": m.Reconnect(ctx, false),
		"Tools":     func() error { _, err := m.Tools(ctx); return err }(),
	} {
		if !errors.Is(err, mcp.ErrManagerClosed) {
			t.Errorf("%s after Close = %v, want ErrManagerClosed", name, err)
		}
	}
	if m.Client("a") != nil || len(m.Active()) != 0 {
		t.Error("a closed Manager still hands out clients")
	}
}

func TestContractManagerErrorsAndEmpty(t *testing.T) {
	ctx := context.Background()
	empty, err := mcp.NewManager(nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := empty.Connect(ctx); err != nil {
		t.Fatal(err)
	}
	if tools, err := empty.Tools(ctx); err != nil || len(tools) != 0 {
		t.Fatalf("%v %v", tools, err)
	}
	_ = empty.Close()

	boom := errors.New("transport factory failed")
	m, _ := mcp.NewManager([]mcp.ServerConfig{failServer("a", boom)})
	_ = m.Connect(ctx)
	if f := m.Failed(); len(f) != 1 || !errors.Is(f[0].Err, boom) {
		t.Fatalf("Failed = %v", f)
	}
	strict, _ := mcp.NewManager([]mcp.ServerConfig{failServer("a", boom)}, mcp.WithStrict())
	err = strict.Connect(ctx)
	if !errors.Is(err, boom) || !strings.Contains(err.Error(), `"a"`) {
		t.Fatalf("strict Connect = %v", err)
	}
	dead, cancel := context.WithCancel(ctx)
	cancel()
	m2, _ := mcp.NewManager([]mcp.ServerConfig{failServer("a", boom)})
	if err := m2.Connect(dead); !errors.Is(err, context.Canceled) {
		t.Fatalf("Connect with a canceled context = %v", err)
	}
}

func TestContractToolsConcurrentCalls(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			tools, err := mcp.Tools(ctx, c, mcp.WithAllowedTools("echo"))
			if err != nil || len(tools) != 1 {
				t.Errorf("Tools: %v %v", tools, err)
			}
		}()
	}
	wg.Wait()
}

func TestContractToolOptionsCopyTheirNames(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	allowed := []string{"echo"}
	only := mcp.WithAllowedTools(allowed...)
	gated := []string{"boom"}
	approve := mcp.WithApprovalFor(tool.RequireApproval(), gated...)
	allowed[0], gated[0] = "data", "echo"
	tools, err := mcp.Tools(ctx, c, only, approve)
	if err != nil || toolNames(tools) != "echo" {
		t.Fatalf("tools %s, %v", toolNames(tools), err)
	}
	// echo must run without approval: the later change to the slice does not gate it.
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(tools...))
	call := items.FunctionCall{ID: "1", Name: "echo", Arguments: json.RawMessage(`{}`)}
	r, _ := runner.New(runner.WithProvider(echoProvider{calls: []items.FunctionCall{call}}))
	if _, err := r.Run(ctx, ag, items.UserMessage("go")); err != nil {
		t.Fatalf("echo was gated: %v", err)
	}
}

// A Request or Notify whose context is already done fails with ctx.Err()
// and sends nothing, every time: no choice among ready select cases may let
// the message out.
func TestContractDoneContextSendsNothing(t *testing.T) {
	cr, sw := io.Pipe() // server -> client, never written
	sr, cw := io.Pipe() // client -> server
	var sent atomic.Int64
	read := make(chan struct{})
	go func() {
		defer close(read)
		n, _ := io.Copy(io.Discard, sr)
		sent.Add(n)
	}()
	tr := mcp.NewStreamTransport(cr, cw)
	dead, cancel := context.WithCancel(context.Background())
	cancel()
	for range 200 {
		if _, err := tr.Request(dead, "ping", nil); !errors.Is(err, context.Canceled) {
			t.Fatalf("Request = %v, want context.Canceled", err)
		}
		if err := tr.Notify(dead, "notifications/ping", nil); !errors.Is(err, context.Canceled) {
			t.Fatalf("Notify = %v, want context.Canceled", err)
		}
	}
	_ = sw.Close() // ends the transport's read loop, which Close joins
	_ = tr.Close()
	<-read
	if n := sent.Load(); n != 0 {
		t.Fatalf("%d bytes sent with a done context", n)
	}
}
