package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
)

// HTTPTransport speaks MCP's Streamable HTTP transport: each message is a
// POST to one endpoint, answered with JSON or a server-sent event stream.
// Requests the server sends on a reply stream are answered
// on the calling goroutine with another POST. The optional GET stream for
// server messages outside a request is not supported; use stdio for
// servers that need it.
//
// Concurrency: conditionally safe. Request, Notify, and Close may be called
// from any goroutines, provided the http.Client and [TokenSource] are safe
// for concurrent use. Create it with
// [NewHTTPTransport]; the zero value is not usable. It starts no goroutines
// and holds no connection between calls: the http.Client stays owned by the
// application and is not closed.
//
// Cancellation: a Request or Notify whose context is done aborts the HTTP
// exchange and returns an error that matches ctx.Err() under errors.Is.
// Failures are [*HTTPError] for a non-success status, [ErrSessionExpired]
// for a lost session, [ErrMessageTooLarge] for an oversized event, and
// [ErrClosed] after Close, all found with errors.Is or errors.As through the
// wrapping of a [Client]. Params are encoded before the call returns, and
// the result belongs to the caller.
type HTTPTransport struct {
	httpConfig
	url string

	mu      sync.Mutex
	nextID  int64
	session string
	version string
	closed  bool
}

// NewHTTPTransport returns a transport for the MCP endpoint at url. The URL
// is not checked here: a bad one fails the first request. A nil option
// panics. No request is made until the transport is used.
func NewHTTPTransport(url string, opts ...HTTPOption) *HTTPTransport {
	return &HTTPTransport{httpConfig: newHTTPConfig(opts), url: url}
}

// post sends m. A 404 to a request with a session ID is ErrSessionExpired.
func (t *HTTPTransport) post(ctx context.Context, m *rpcMessage) (*http.Response, error) {
	b, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil, ErrClosed
	}
	sess, version := t.session, t.version
	t.mu.Unlock()
	resp, err := t.do(ctx, http.MethodPost, t.url, b, func(req *http.Request) {
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "application/json, text/event-stream")
		if sess != "" {
			req.Header.Set("Mcp-Session-Id", sess)
		}
		if version != "" {
			req.Header.Set("MCP-Protocol-Version", version)
		}
	})
	if err != nil {
		return nil, err
	}
	if resp.StatusCode == http.StatusNotFound && sess != "" {
		_ = resp.Body.Close()
		t.mu.Lock()
		if t.session == sess {
			t.session = ""
		}
		t.mu.Unlock()
		return nil, ErrSessionExpired
	}
	return resp, nil
}

func (t *HTTPTransport) setProtocolVersion(v string) {
	t.mu.Lock()
	t.version = v
	t.mu.Unlock()
}

// Request implements [Transport].
func (t *HTTPTransport) Request(ctx context.Context, method string, params any) (json.RawMessage, error) {
	p, err := marshalParams(params)
	if err != nil {
		return nil, err
	}
	t.mu.Lock()
	t.nextID++
	id := fmt.Sprint(t.nextID)
	t.mu.Unlock()
	resp, err := t.post(ctx, &rpcMessage{JSONRPC: "2.0", ID: json.RawMessage(id), Method: method, Params: p})
	if err != nil {
		return nil, fmt.Errorf("mcp: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode/100 != 2 {
		return nil, httpError(resp)
	}
	if s := resp.Header.Get("Mcp-Session-Id"); s != "" {
		t.mu.Lock()
		t.session = s
		t.mu.Unlock()
	}
	var m *rpcMessage
	if strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		m, err = readSSE(resp.Body, id, func(sr *rpcMessage) { t.answer(ctx, sr) })
	} else {
		m = &rpcMessage{}
		err = json.NewDecoder(io.LimitReader(resp.Body, maxMessageSize)).Decode(m)
	}
	if err != nil {
		return nil, fmt.Errorf("mcp: read response: %w", err)
	}
	if m.Error != nil {
		return nil, m.Error
	}
	return m.Result, nil
}

// answer responds to a server request found on a reply stream.
func (t *HTTPTransport) answer(ctx context.Context, m *rpcMessage) {
	resp, err := t.post(ctx, answerRequest(m))
	if err == nil {
		_ = resp.Body.Close()
	}
}

// readSSE returns the response with the given id from an event stream,
// passing server requests to onRequest as they arrive.
func readSSE(r io.Reader, id string, onRequest func(*rpcMessage)) (*rpcMessage, error) {
	var found *rpcMessage
	err := readEvents(r, func(_, data string) bool {
		var m rpcMessage
		if json.Unmarshal([]byte(data), &m) != nil {
			return true
		}
		switch {
		case m.isResponse() && string(m.ID) == id:
			found = &m
			return false
		case m.Method != "" && len(m.ID) > 0:
			onRequest(&m)
		}
		return true
	})
	if found != nil {
		return found, nil
	}
	if err != nil {
		return nil, err
	}
	return nil, io.ErrUnexpectedEOF
}

// readEvents parses a server-sent event stream, calling fn for each event
// with its type ("" for the default) and data until fn returns false or the
// stream ends. An event whose data exceeds maxMessageSize is an
// [ErrMessageTooLarge]. A final event without a blank line is delivered.
func readEvents(r io.Reader, fn func(event, data string) bool) error {
	br := bufio.NewReaderSize(r, 64<<10)
	var data []string
	var event string
	size := 0
	flush := func() bool {
		if len(data) == 0 {
			event = ""
			return true
		}
		ev, d := event, strings.Join(data, "\n")
		data, event, size = nil, "", 0
		return fn(ev, d)
	}
	for {
		line, err := readLine(br, maxMessageSize)
		text := strings.TrimRight(string(line), "\r\n")
		switch {
		case text == "" && len(line) > 0:
			if !flush() {
				return nil
			}
		case strings.HasPrefix(text, "data:"):
			v := strings.TrimPrefix(strings.TrimPrefix(text, "data:"), " ")
			if size += len(v); size > maxMessageSize {
				return fmt.Errorf("%w: an event exceeds %d bytes", ErrMessageTooLarge, maxMessageSize)
			}
			data = append(data, v)
		case strings.HasPrefix(text, "event:"):
			event = strings.TrimSpace(strings.TrimPrefix(text, "event:"))
		}
		if err != nil {
			if err == io.EOF {
				flush()
				return nil
			}
			return err
		}
	}
}

// Notify implements [Transport].
func (t *HTTPTransport) Notify(ctx context.Context, method string, params any) error {
	p, err := marshalParams(params)
	if err != nil {
		return err
	}
	resp, err := t.post(ctx, &rpcMessage{JSONRPC: "2.0", Method: method, Params: p})
	if err != nil {
		return fmt.Errorf("mcp: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode/100 != 2 {
		return httpError(resp)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
	return nil
}

// Close ends the server session, if the server opened one, waiting at most
// a few seconds for the server. Later requests fail with [ErrClosed]. Close
// is idempotent: only the first call talks to the server, and its error, if
// any, is not repeated. It does not close the http.Client.
func (t *HTTPTransport) Close() error {
	t.mu.Lock()
	s := t.session
	t.session, t.closed = "", true
	t.mu.Unlock()
	if s == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), httpCloseTimeout)
	defer cancel()
	resp, err := t.do(ctx, http.MethodDelete, t.url, nil, func(req *http.Request) {
		req.Header.Set("Mcp-Session-Id", s)
	})
	if err != nil {
		return fmt.Errorf("mcp: end session: %w", err)
	}
	_ = resp.Body.Close()
	// 405: the server does not let clients end sessions; 404: already gone.
	if resp.StatusCode/100 != 2 && resp.StatusCode != http.StatusMethodNotAllowed && resp.StatusCode != http.StatusNotFound {
		return fmt.Errorf("mcp: end session: http %d", resp.StatusCode)
	}
	return nil
}
