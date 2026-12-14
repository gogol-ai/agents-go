package mcp_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/mcp"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// handle answers one JSON-RPC method for the fake servers.
func handle(method string, params json.RawMessage) (any, *mcp.RPCError) {
	switch method {
	case "initialize":
		return map[string]any{"protocolVersion": mcp.ProtocolVersion,
			"serverInfo": map[string]any{"name": "fake", "version": "1"}}, nil
	case "tools/list":
		var p struct{ Cursor string }
		_ = json.Unmarshal(params, &p)
		if p.Cursor == "" {
			return map[string]any{"nextCursor": "2", "tools": []any{map[string]any{
				"name": "read.file", "description": "Read a file",
				"inputSchema": map[string]any{"type": "object", "required": []string{"path"},
					"properties": map[string]any{"path": map[string]any{"type": "string"}}}}}}, nil
		}
		return map[string]any{"tools": []any{
			map[string]any{"name": "boom", "inputSchema": map[string]any{"type": "object"}},
			map[string]any{"name": "data", "inputSchema": map[string]any{"type": "object"}},
			map[string]any{"name": "echo", "inputSchema": map[string]any{"type": "object"}}}}, nil
	case "tools/call":
		var p struct {
			Name      string
			Arguments map[string]any
		}
		_ = json.Unmarshal(params, &p)
		var raw struct{ Arguments json.RawMessage }
		_ = json.Unmarshal(params, &raw)
		switch p.Name {
		case "read.file":
			return map[string]any{"content": []any{map[string]any{"type": "text", "text": "contents of " + fmt.Sprint(p.Arguments["path"])}}}, nil
		case "boom":
			return map[string]any{"isError": true, "content": []any{map[string]any{"type": "text", "text": "disk on fire"}}}, nil
		case "data":
			return map[string]any{"content": []any{}, "structuredContent": map[string]any{"n": 1}}, nil
		case "echo":
			return map[string]any{"content": []any{map[string]any{"type": "text", "text": string(raw.Arguments)}}}, nil
		}
		return nil, &mcp.RPCError{Code: -32602, Message: "unknown tool"}
	}
	return handleExtra(method, params)
}

func respond(id json.RawMessage, res any, rerr *mcp.RPCError) []byte {
	m := map[string]any{"jsonrpc": "2.0", "id": json.RawMessage(id)}
	if rerr != nil {
		m["error"] = rerr
	} else {
		m["result"] = res
	}
	b, _ := json.Marshal(m)
	return b
}

// pipeServer runs a fake stdio server and returns the client side transport.
func pipeServer(t *testing.T) *mcp.StreamTransport {
	cr, sw := io.Pipe() // server -> client
	sr, cw := io.Pipe() // client -> server
	go func() {
		defer func() { _ = sw.Close() }()
		sc := bufio.NewScanner(sr)
		sc.Buffer(nil, 1<<20)
		for sc.Scan() {
			var m struct {
				ID     json.RawMessage `json:"id"`
				Method string          `json:"method"`
				Params json.RawMessage `json:"params"`
			}
			if json.Unmarshal(sc.Bytes(), &m) != nil || len(m.ID) == 0 {
				continue
			}
			res, rerr := handle(m.Method, m.Params)
			_, _ = sw.Write(append(respond(m.ID, res, rerr), '\n'))
		}
	}()
	return mcp.NewStreamTransport(cr, cw)
}

func TestStdioClientAndTools(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	if c.ServerName != "fake" {
		t.Errorf("server name %q", c.ServerName)
	}
	tools, err := mcp.Tools(ctx, c, mcp.WithNamePrefix("fs."))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, tl := range tools {
		names = append(names, tl.Name())
	}
	if got := strings.Join(names, ","); got != "fs_read_file,fs_boom,fs_data,fs_echo" {
		t.Fatalf("names %s", got)
	}
	only, err := mcp.Tools(ctx, c, mcp.WithAllowedTools("boom"))
	if err != nil || len(only) != 1 || only[0].Name() != "boom" {
		t.Fatalf("filter: %v %v", only, err)
	}
}

// echoProvider calls each tool in turn, then answers with their outputs.
type echoProvider struct{ calls []items.FunctionCall }

func (p echoProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	var results []string
	for _, it := range req.Items {
		if it.Kind == items.ItemToolResult {
			results = append(results, it.ToolResult.Output)
		}
	}
	if len(results) < len(p.calls) {
		c := p.calls[len(results)]
		return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall, ToolCall: &c}}}, nil
	}
	s := strings.Join(results, "|")
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}}}, nil
}

func TestRunThroughMCPTools(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	tools, err := mcp.Tools(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(tools...))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(echoProvider{calls: []items.FunctionCall{
		{ID: "1", Name: "read_file", Arguments: json.RawMessage(`{"path":"/x"}`)},
		{ID: "2", Name: "boom", Arguments: json.RawMessage(`{}`)},
		{ID: "3", Name: "data", Arguments: json.RawMessage(`{}`)},
		{ID: "4", Name: "echo", Arguments: json.RawMessage(`{"id":1234567890123456789}`)},
	}}))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(ctx, ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	want := `"contents of /x"|"error: disk on fire"|"{\"n\":1}"|"{\"id\":1234567890123456789}"`
	if res.FinalOutput != want {
		t.Fatalf("got %s\nwant %s", res.FinalOutput, want)
	}
}

func TestRequestCancelAndClose(t *testing.T) {
	cr, sw := io.Pipe()
	sr, cw := io.Pipe()
	go func() { _, _ = io.Copy(io.Discard, sr) }() // a server that never answers
	tr := mcp.NewStreamTransport(cr, cw)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := tr.Request(ctx, "x", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	// Server hangs up: Close returns and later requests fail.
	_ = sw.Close()
	if err := tr.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := tr.Request(context.Background(), "x", nil); !errors.Is(err, mcp.ErrClosed) {
		t.Fatalf("err %v", err)
	}
}

func TestHTTPTransport(t *testing.T) {
	for _, sse := range []bool{false, true} {
		var sessionSeen, deleted bool
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodDelete {
				deleted = r.Header.Get("Mcp-Session-Id") == "s1"
				return
			}
			if r.Header.Get("Authorization") != "Bearer k" {
				http.Error(w, "no", http.StatusUnauthorized)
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
			if m.Method != "initialize" {
				sessionSeen = r.Header.Get("Mcp-Session-Id") == "s1" &&
					r.Header.Get("MCP-Protocol-Version") == mcp.ProtocolVersion
			}
			res, rerr := handle(m.Method, m.Params)
			w.Header().Set("Mcp-Session-Id", "s1")
			body := respond(m.ID, res, rerr)
			if sse {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprintf(w, "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\ndata: %s\n\n", body)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(body)
		}))
		ctx := context.Background()
		c, err := mcp.Connect(ctx, mcp.NewHTTPTransport(srv.URL, mcp.WithHeader("Authorization", "Bearer k")))
		if err != nil {
			t.Fatalf("sse=%v: %v", sse, err)
		}
		res, err := c.CallTool(ctx, "read.file", map[string]any{"path": "/y"})
		if err != nil || res.Text() != "contents of /y" {
			t.Fatalf("sse=%v: %v %v", sse, res, err)
		}
		_, err = c.CallTool(ctx, "nope", nil)
		var re *mcp.RPCError
		if !errors.As(err, &re) || re.Code != -32602 {
			t.Fatalf("want RPCError, got %v", err)
		}
		_ = c.Close()
		if !sessionSeen || !deleted {
			t.Errorf("sse=%v session headers: seen=%v deleted=%v", sse, sessionSeen, deleted)
		}
		srv.Close()
	}
	// Failed handshake.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "no", http.StatusUnauthorized) }))
	defer srv.Close()
	if _, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL)); err == nil {
		t.Fatal("want error")
	}
}

func TestNameCollision(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	// "read.file" and "boom" collapse to one name via the prefix-less filter below.
	_, err = mcp.Tools(ctx, c, mcp.WithToolFilter(func(mcp.Tool) bool { return true }), mcp.WithNamePrefix(strings.Repeat("p", 64)))
	if err == nil {
		t.Fatal("want collision after truncation")
	}
}

func TestStdioOversizedLineClosesTransport(t *testing.T) {
	cr, sw := io.Pipe()
	sr, cw := io.Pipe()
	go func() { _, _ = io.Copy(io.Discard, sr) }()
	go func() {
		// A server that dumps more than the message limit without a newline.
		chunk := bytes.Repeat([]byte("x"), 1<<20)
		for i := 0; i < 40; i++ {
			if _, err := sw.Write(chunk); err != nil {
				return
			}
		}
	}()
	tr := mcp.NewStreamTransport(cr, cw)
	defer func() { _ = sw.Close(); _ = tr.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if _, err := tr.Request(ctx, "x", nil); !errors.Is(err, mcp.ErrMessageTooLarge) {
		t.Fatalf("err %v", err)
	}
}

func TestStdioWriteHonorsContext(t *testing.T) {
	cr, sw := io.Pipe()
	_, cw := io.Pipe() // a server that never reads its stdin
	tr := mcp.NewStreamTransport(cr, cw)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	if _, err := tr.Request(ctx, "x", map[string]any{"big": strings.Repeat("a", 1<<20)}); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	// The next request waits for its turn with its own context too.
	ctx2, cancel2 := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel2()
	if _, err := tr.Request(ctx2, "y", nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	_ = sw.Close()
	done := make(chan struct{})
	go func() { _ = tr.Close(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Close hangs on a blocked write")
	}
}

func TestHTTPSessionExpiry(t *testing.T) {
	var mu sync.Mutex
	sess, inits, deletes := 0, 0, 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if r.Method == http.MethodDelete {
			deletes++
			return
		}
		var m struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		_ = json.NewDecoder(r.Body).Decode(&m)
		if m.Method == "initialize" {
			inits++
			sess++
		} else if got := r.Header.Get("Mcp-Session-Id"); got != fmt.Sprint(sess) {
			http.Error(w, "unknown session", http.StatusNotFound)
			return
		}
		if len(m.ID) == 0 {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		res, rerr := handle(m.Method, m.Params)
		w.Header().Set("Mcp-Session-Id", fmt.Sprint(sess))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(respond(m.ID, res, rerr))
	}))
	defer srv.Close()
	ctx := context.Background()
	tr := mcp.NewHTTPTransport(srv.URL)
	c, err := mcp.Connect(ctx, tr)
	if err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	sess++ // the server restarts and forgets session 1
	mu.Unlock()
	res, err := c.CallTool(ctx, "read.file", map[string]any{"path": "/z"})
	if err != nil || res.Text() != "contents of /z" {
		t.Fatalf("%v %v", res, err)
	}
	if inits != 2 {
		t.Fatalf("initialize ran %d times, want 2", inits)
	}
	_ = c.Close()
	if deletes != 1 {
		t.Fatalf("deletes = %d", deletes)
	}
	if _, err := tr.Request(ctx, "tools/list", nil); !errors.Is(err, mcp.ErrClosed) {
		t.Fatalf("after Close: %v", err)
	}
}
