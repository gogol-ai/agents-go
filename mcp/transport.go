// Package mcp connects an agent.Agent to Model Context Protocol servers and
// exposes their tools as [tool.Function]s. It is a separate package so
// the core stays free of protocol code, and depends only on the standard
// library and the core.
//
//	tr, err := mcp.NewStdioCommand(exec.Command("my-mcp-server"))
//	client, err := mcp.Connect(ctx, tr)
//	defer client.Close()
//	tools, err := mcp.Tools(ctx, client, mcp.WithNamePrefix("fs_"))
//	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithTools(tools...))
//
// Two transports are built in: stdio (a subprocess, or any reader/writer
// pair) and Streamable HTTP. Any other, such as the HTTP+SSE transport of
// the 2024-11-05 revision, can implement [Transport].
//
// Besides tools, a [Client] lists and gets prompts, lists resources and
// resource templates, and reads resources. [Manager] connects several
// servers, reports individual failures, collects their tools, and
// closes them together. [WithApproval] and [WithApprovalFor] put MCP tools
// behind the core's approval policies.
//
// The HTTP transport authenticates with static headers ([WithHeader]) or a
// per-request token ([WithTokenSource]); an interactive OAuth flow is not
// built in. Applications that need one supply it through [WithHTTPClient]
// with their own http.RoundTripper, or through the token source.
//
// The stdio transport owns a reader goroutine and a writer for replies to
// server requests. Client messages are written on short-lived goroutines,
// so a blocked write never holds a caller past its context. Close joins all
// of these goroutines. Streamable HTTP answers requests sent on a reply
// stream on the caller's goroutine.
// The application owns the Client and must close it; a Run never does.
//
// The built-in transports answer server pings and return "method not found"
// for other server requests. Change notifications and the optional
// Streamable HTTP server stream are not supported.
package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"sync"
)

// Transport carries JSON-RPC 2.0 messages to one MCP server. It is an
// extension API: implement it for a transport that is not built in.
//
// Implementations must be safe for concurrent use, so that a [Client] and
// the tools built from it can share one. params is encoded before Request or
// Notify returns and is neither retained nor modified; the returned
// json.RawMessage belongs to the caller. A transport owns its connection:
// whoever creates it either passes it to [Connect], which takes ownership
// (closing it when the handshake fails), or closes it.
type Transport interface {
	// Request sends a request and returns the result of its response, or an
	// [*RPCError] when the server answered with an error. It returns when
	// ctx is done, with an error that matches ctx.Err() under errors.Is.
	// On a closed transport it fails with an error that matches [ErrClosed].
	Request(ctx context.Context, method string, params any) (json.RawMessage, error)
	// Notify sends a notification, honoring ctx like Request.
	Notify(ctx context.Context, method string, params any) error
	// Close releases the connection and what it started. It is safe to call
	// more than once and from several goroutines.
	Close() error
}

// RPCError is a JSON-RPC error returned by a server. Requests of a [Client]
// that the server answers with an error fail with an error wrapping an
// *RPCError, found with errors.As. It is a plain value, immutable once
// returned by this package. Its zero value is a valid error with code 0.
type RPCError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *RPCError) Error() string { return fmt.Sprintf("mcp: server error %d: %s", e.Code, e.Message) }

// ErrClosed is returned for requests on a closed transport. Errors of a
// request on a closed [Client], and of one in flight when the server hangs
// up cleanly or the transport is closed, match it with errors.Is.
var ErrClosed = errors.New("mcp: transport closed")

// ErrSessionExpired is returned over Streamable HTTP when the server answers
// 404 to a request that carried a session ID: the session is gone (for
// example after a server restart) and a new one must be initialized, which
// [Client] does by itself.
var ErrSessionExpired = errors.New("mcp: session expired")

// ErrMessageTooLarge is the transport's error after the server sent a
// message over maxMessageSize; the transport is closed.
var ErrMessageTooLarge = errors.New("mcp: message too large")

// maxMessageSize bounds one JSON-RPC message from the server (a stdio line,
// an HTTP body, or an SSE event).
const maxMessageSize = 32 << 20

type rpcMessage struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *RPCError       `json:"error,omitempty"`
}

func (m *rpcMessage) isResponse() bool { return m.Method == "" && len(m.ID) > 0 }

func marshalParams(params any) (json.RawMessage, error) {
	if params == nil {
		return nil, nil
	}
	return json.Marshal(params)
}

// ---- stdio ----

// StreamTransport speaks newline-delimited JSON-RPC over a reader and a
// writer, as MCP servers do on stdin/stdout.
//
// Concurrency: concurrent-safe. Request, Notify, and Close may be called
// from any goroutines. Messages are written one at a
// time and never interleave. It depends on the writer, which must tolerate
// Close being called while a Write is blocked (the pipe of an
// [exec.Cmd] does).
//
// Lifecycle: the zero value is not usable; create one with
// [NewStreamTransport] or [NewStdioCommand] and close it with Close, which
// is idempotent, returns nil, and joins every goroutine the transport
// started. A Request or Notify whose context is done returns ctx.Err()
// itself, and a canceled Request tells the server with a cancellation
// notification sent in the background. params is encoded before the call
// returns and the result belongs to the caller. After Close, or when the
// server hangs up, requests fail with an error matching [ErrClosed] (a
// server that sent an oversized line fails them with [ErrMessageTooLarge]).
type StreamTransport struct {
	w      io.WriteCloser
	closer func() error

	// wturn holds one token while a message is being written, so messages
	// never interleave; writers wait for it with their context. writers
	// joins the goroutines that do the blocking writes, and closing (closed
	// by Close, after closing w) releases everyone still waiting.
	wturn     chan struct{}
	writers   sync.WaitGroup
	closing   chan struct{}
	closeOnce sync.Once
	shutdown  bool // Close began; guarded by mu

	// replies lets the reader deliver responses even if the peer stalls
	// writes. Excess server requests are dropped when the queue is full.
	replies chan *rpcMessage

	mu      sync.Mutex
	nextID  int64
	pending map[string]chan *rpcMessage
	closed  bool
	done    chan struct{}
	err     error
}

// NewStreamTransport starts reading r and sends server replies to w on
// separate goroutines. Close closes w and joins them. r must end (EOF) once
// the peer sees w closed. The transport takes ownership of both: the application
// must not read from r or write to w afterwards, and closes the transport,
// not w. A nil r or w is a programming error that fails later, not an
// error here.
func NewStreamTransport(r io.Reader, w io.WriteCloser) *StreamTransport {
	t := &StreamTransport{w: w, pending: map[string]chan *rpcMessage{}, done: make(chan struct{}),
		wturn: make(chan struct{}, 1), closing: make(chan struct{}), replies: make(chan *rpcMessage, 32)}
	t.writers.Add(1)
	go t.writeServerReplies()
	go t.readLoop(r)
	return t
}

// NewStdioCommand starts cmd and speaks MCP over its stdin and stdout. Its
// stderr is left as the caller configured it. Close closes stdin, waits for
// the process to exit, and kills it if it does not. cmd must not have been
// started, and setting its Stdin or Stdout makes this fail; the transport
// owns cmd from here on, and a nil cmd panics. When the command cannot
// start, the error is returned and nothing is left running.
func NewStdioCommand(cmd *exec.Cmd) (*StreamTransport, error) {
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("mcp: start server: %w", err)
	}
	t := NewStreamTransport(out, in)
	t.closer = func() error {
		fin := make(chan struct{})
		go func() { _ = cmd.Wait(); close(fin) }()
		select {
		case <-fin:
		case <-closeTimeout():
			_ = cmd.Process.Kill()
			<-fin
		}
		return nil
	}
	return t, nil
}

func (t *StreamTransport) readLoop(r io.Reader) {
	defer close(t.done)
	br := bufio.NewReaderSize(r, 64<<10)
	var rerr error
	for {
		line, err := readLine(br, maxMessageSize)
		if len(bytes.TrimSpace(line)) > 0 {
			var m rpcMessage
			if json.Unmarshal(line, &m) == nil {
				t.dispatch(&m)
			}
		}
		if err != nil {
			rerr = err
			break
		}
	}
	if rerr == io.EOF {
		rerr = ErrClosed
	}
	t.mu.Lock()
	t.closed, t.err = true, rerr
	for id, ch := range t.pending {
		close(ch)
		delete(t.pending, id)
	}
	t.mu.Unlock()
}

// readLine reads one newline-terminated line of at most max bytes. A longer
// line fails with ErrMessageTooLarge before more than max bytes are buffered.
func readLine(br *bufio.Reader, max int) ([]byte, error) {
	var line []byte
	for {
		frag, err := br.ReadSlice('\n')
		if len(line)+len(frag) > max {
			return nil, fmt.Errorf("%w: a line exceeds %d bytes", ErrMessageTooLarge, max)
		}
		line = append(line, frag...)
		if err != bufio.ErrBufferFull {
			return line, err
		}
	}
}

func (t *StreamTransport) dispatch(m *rpcMessage) {
	switch {
	case m.isResponse():
		t.mu.Lock()
		ch := t.pending[string(m.ID)]
		delete(t.pending, string(m.ID))
		t.mu.Unlock()
		if ch != nil {
			ch <- m
		}
	case m.Method != "" && len(m.ID) > 0:
		select {
		case t.replies <- answerRequest(m):
		default:
		}
	}
}

// writeServerReplies sends queued replies without blocking the reader.
func (t *StreamTransport) writeServerReplies() {
	defer t.writers.Done()
	for {
		var reply *rpcMessage
		select {
		case reply = <-t.replies:
		case <-t.done:
			return
		case <-t.closing:
			return
		}
		b, err := json.Marshal(reply)
		if err != nil {
			continue
		}
		select {
		case t.wturn <- struct{}{}:
		case <-t.done:
			return
		case <-t.closing:
			return
		}
		_ = t.writeLine(b)
	}
}

// write sends m, giving up when ctx is done or the transport closes. A write
// that already started finishes in the background (or fails when Close
// closes w), so a message is never cut off.
func (t *StreamTransport) write(ctx context.Context, m *rpcMessage) error {
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	select {
	case t.wturn <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	case <-t.closing:
		return ErrClosed
	}
	res := make(chan error, 1)
	if !t.addWriter() {
		<-t.wturn
		return ErrClosed
	}
	go func() {
		defer t.writers.Done()
		res <- t.writeLine(b)
	}()
	select {
	case err := <-res:
		return err
	case <-ctx.Done():
		return ctx.Err()
	case <-t.closing:
		return ErrClosed
	}
}

// writeLine writes b and releases the turn held by the caller.
func (t *StreamTransport) writeLine(b []byte) error {
	defer func() { <-t.wturn }()
	_, err := t.w.Write(append(b, '\n'))
	return err
}

// addWriter counts a writer goroutine about to start, unless Close began.
func (t *StreamTransport) addWriter() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.shutdown {
		return false
	}
	t.writers.Add(1)
	return true
}

// writeAsync sends m without waiting, until Close.
func (t *StreamTransport) writeAsync(m *rpcMessage) {
	if !t.addWriter() {
		return
	}
	go func() {
		defer t.writers.Done()
		_ = t.write(context.Background(), m)
	}()
}

// Request implements [Transport].
func (t *StreamTransport) Request(ctx context.Context, method string, params any) (json.RawMessage, error) {
	// A done context fails the call outright: the selects below choose at
	// random among ready cases, so they alone could still send the request
	// and return the server's answer.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := marshalParams(params)
	if err != nil {
		return nil, err
	}
	ch := make(chan *rpcMessage, 1)
	t.mu.Lock()
	if t.closed {
		err := t.err
		t.mu.Unlock()
		if err == nil {
			err = ErrClosed
		}
		return nil, err
	}
	t.nextID++
	id := fmt.Sprint(t.nextID)
	t.pending[id] = ch
	t.mu.Unlock()
	forget := func() { t.mu.Lock(); delete(t.pending, id); t.mu.Unlock() }

	if err := t.write(ctx, &rpcMessage{JSONRPC: "2.0", ID: json.RawMessage(id), Method: method, Params: p}); err != nil {
		forget()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("mcp: write: %w", err)
	}
	select {
	case m, ok := <-ch:
		if !ok {
			t.mu.Lock()
			err := t.err
			t.mu.Unlock()
			return nil, err
		}
		if m.Error != nil {
			return nil, m.Error
		}
		return m.Result, nil
	case <-ctx.Done():
		forget()
		t.writeAsync(&rpcMessage{JSONRPC: "2.0", Method: "notifications/cancelled",
			Params: json.RawMessage(fmt.Sprintf(`{"requestId":%s,"reason":%q}`, id, ctx.Err().Error()))})
		return nil, ctx.Err()
	}
}

// Notify implements [Transport].
func (t *StreamTransport) Notify(ctx context.Context, method string, params any) error {
	if err := ctx.Err(); err != nil { // as in Request
		return err
	}
	p, err := marshalParams(params)
	if err != nil {
		return err
	}
	return t.write(ctx, &rpcMessage{JSONRPC: "2.0", Method: method, Params: p})
}

// Close implements [Transport].
func (t *StreamTransport) Close() error {
	t.mu.Lock()
	t.shutdown = true
	t.mu.Unlock()
	_ = t.w.Close() // fails writes blocked on a full pipe
	t.closeOnce.Do(func() { close(t.closing) })
	if t.closer != nil {
		_ = t.closer()
	}
	<-t.done
	t.writers.Wait()
	return nil
}
