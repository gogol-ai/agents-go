package mcp

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"github.com/gogol-ai/agents-go/internal/buildinfo"
)

// ProtocolVersion is the MCP revision this client requests.
const ProtocolVersion = "2025-06-18"

// Tool is a tool a server offers. Values returned by [Client.ListTools]
// belong to the caller: the Client keeps no reference to them, and
// InputSchema may be modified freely. The type is plain data; its zero value
// is valid.
type Tool struct {
	Name        string          `json:"name"`
	Title       string          `json:"title,omitempty"`
	Description string          `json:"description,omitempty"`
	InputSchema json.RawMessage `json:"inputSchema"`
}

// Content is one piece of a tool result or prompt message.
// Type is "text", "image", "audio", "resource_link", or "resource";
// the other fields depend on it: Text for text, Data (base64) and MIMEType
// for image and audio, URI and Name for a link, Resource for an embedded
// resource. Content is plain data owned by whoever holds it (the Client keeps
// no reference to the values it returns); its zero value is valid.
type Content struct {
	Type     string            `json:"type"`
	Text     string            `json:"text,omitempty"`
	MIMEType string            `json:"mimeType,omitempty"`
	Data     string            `json:"data,omitempty"`
	URI      string            `json:"uri,omitempty"`
	Name     string            `json:"name,omitempty"`
	Resource *ResourceContents `json:"resource,omitempty"`
}

// CallResult is the result of a tool call. Each result returned by
// [Client.CallTool] is a fresh value, including its Content slice, the
// embedded resources, and StructuredContent, which the caller owns and may
// modify; the Client keeps no reference to it. The zero value is valid and
// empty.
type CallResult struct {
	Content           []Content       `json:"content"`
	StructuredContent json.RawMessage `json:"structuredContent,omitempty"`
	IsError           bool            `json:"isError,omitempty"`
}

// Text joins the text content of the result with newlines. Non-text content
// (images, audio, resources) is described by a short placeholder, never
// inlined. A nil receiver panics.
func (r *CallResult) Text() string {
	var out string
	for i, c := range r.Content {
		if i > 0 {
			out += "\n"
		}
		if c.Type == "text" {
			out += c.Text
		} else {
			out += "[" + c.Type + " content omitted]"
		}
	}
	return out
}

// Client is an initialized MCP session with one server. Create it with
// [Connect]; the zero value is not usable.
//
// Concurrency: conditionally safe, on its [Transport]: with the built-in
// transports, all methods may be called from any goroutines. Methods
// return values the caller owns and keep no reference to their arguments
// after returning.
//
// Lifecycle: the application owns the Client and closes it with
// [Client.Close], which closes the transport; a Run never does. Each method
// that talks to the server blocks until the answer arrives or ctx is done,
// then returns an error that matches ctx.Err() under errors.Is; the request
// is abandoned and a cancellation is sent to the server where the transport
// can. An error the server answers with is found with errors.As on
// [*RPCError]; a transport failure matches [ErrClosed], [ErrMessageTooLarge]
// or, over HTTP, [*HTTPError] (and [ErrUnauthorized] for a 401). Clients are
// not single-use.
type Client struct {
	t Transport
	// ServerName and ServerVersion come from the server's initialize answer.
	// They are set by Connect and never modified afterwards, so they may be
	// read from any goroutine.
	ServerName, ServerVersion string

	// reinit serializes a new handshake after the server expired the
	// session; gen counts handshakes so concurrent callers redo it once.
	reinit sync.Mutex
	gen    int
}

// Connect performs the MCP initialize handshake over t and takes ownership
// of t: on failure it closes t (a nil t is an error). Close the returned
// Client when done, which closes t. ctx bounds the handshake only; it is not
// retained, and canceling it later does not affect the Client. A failure
// caused by ctx matches ctx.Err() under errors.Is.
//
// Over Streamable HTTP, a request the server answers with 404 because it
// no longer knows the session ([ErrSessionExpired]) makes the Client
// initialize a new session and send the request once more.
func Connect(ctx context.Context, t Transport) (*Client, error) {
	if t == nil {
		return nil, errors.New("mcp: nil transport")
	}
	name, version, err := handshake(ctx, t)
	if err != nil {
		_ = t.Close()
		return nil, err
	}
	return &Client{t: t, ServerName: name, ServerVersion: version}, nil
}

// handshake runs initialize and the initialized notification over t.
func handshake(ctx context.Context, t Transport) (name, version string, err error) {
	raw, err := t.Request(ctx, "initialize", map[string]any{
		"protocolVersion": ProtocolVersion,
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]any{"name": "agents-go", "version": cmp.Or(buildinfo.Version(), "0")},
	})
	if err != nil {
		return "", "", fmt.Errorf("mcp: initialize: %w", err)
	}
	var res struct {
		ProtocolVersion string `json:"protocolVersion"`
		ServerInfo      struct {
			Name    string `json:"name"`
			Version string `json:"version"`
		} `json:"serverInfo"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return "", "", fmt.Errorf("mcp: initialize: bad response: %w", err)
	}
	if h, ok := t.(*HTTPTransport); ok {
		h.setProtocolVersion(res.ProtocolVersion)
	}
	if err := t.Notify(ctx, "notifications/initialized", nil); err != nil {
		return "", "", fmt.Errorf("mcp: initialized: %w", err)
	}
	return res.ServerInfo.Name, res.ServerInfo.Version, nil
}

// request sends a request, and once more on a new session if the server
// expired the current one.
func (c *Client) request(ctx context.Context, method string, params any) (json.RawMessage, error) {
	c.reinit.Lock()
	gen := c.gen
	c.reinit.Unlock()
	raw, err := c.t.Request(ctx, method, params)
	if !errors.Is(err, ErrSessionExpired) {
		return raw, err
	}
	c.reinit.Lock()
	if c.gen == gen { // nobody renewed the session meanwhile
		if _, _, herr := handshake(ctx, c.t); herr != nil {
			c.reinit.Unlock()
			return nil, herr
		}
		c.gen++
	}
	c.reinit.Unlock()
	return c.t.Request(ctx, method, params)
}

// Close closes the transport and ends the session. Pending and later calls
// fail with an error matching [ErrClosed]. Close is idempotent, may be
// called from several goroutines, and returns the transport's close error.
func (c *Client) Close() error { return c.t.Close() }

// maxListPages bounds tool-list pagination against a server that loops.
const maxListPages = 100

// listAll follows the pagination cursors of a list method and decodes the
// items found under key.
func listAll[T any](ctx context.Context, c *Client, method, key string) ([]T, error) {
	var all []T
	cursor := ""
	for page := 0; page < maxListPages; page++ {
		var params any
		if cursor != "" {
			params = map[string]any{"cursor": cursor}
		}
		raw, err := c.request(ctx, method, params)
		if err != nil {
			return nil, fmt.Errorf("mcp: %s: %w", method, err)
		}
		var res map[string]json.RawMessage
		if err := json.Unmarshal(raw, &res); err != nil {
			return nil, fmt.Errorf("mcp: %s: bad response: %w", method, err)
		}
		var list []T
		if v, ok := res[key]; ok {
			if err := json.Unmarshal(v, &list); err != nil {
				return nil, fmt.Errorf("mcp: %s: bad response: %w", method, err)
			}
		}
		all = append(all, list...)
		var next string
		if v, ok := res["nextCursor"]; ok {
			if err := json.Unmarshal(v, &next); err != nil {
				return nil, fmt.Errorf("mcp: %s: bad response: %w", method, err)
			}
		}
		if next == "" {
			return all, nil
		}
		cursor = next
	}
	return nil, fmt.Errorf("mcp: %s: more than %d pages", method, maxListPages)
}

// ListTools returns every tool of the server, following pagination. The
// slice and the tools in it belong to the caller.
func (c *Client) ListTools(ctx context.Context) ([]Tool, error) {
	return listAll[Tool](ctx, c, "tools/list", "tools")
}

// CallTool invokes a tool. A tool-level failure is a nil error with IsError
// set; only protocol and transport failures are errors. args is encoded
// before CallTool returns and is neither retained nor modified, so it, and
// the values nested in it, may be reused or changed afterwards; nil means
// no arguments. The result belongs to the caller.
func (c *Client) CallTool(ctx context.Context, name string, args map[string]any) (*CallResult, error) {
	if args == nil {
		args = map[string]any{}
	}
	return c.callToolRaw(ctx, name, args)
}

// callToolRaw calls a tool with arguments of any JSON object shape; the MCP
// tools pass raw values so numbers reach the server exactly as written.
func (c *Client) callToolRaw(ctx context.Context, name string, args any) (*CallResult, error) {
	raw, err := c.request(ctx, "tools/call", map[string]any{"name": name, "arguments": args})
	if err != nil {
		return nil, fmt.Errorf("mcp: tools/call %q: %w", name, err)
	}
	var res CallResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("mcp: tools/call %q: bad response: %w", name, err)
	}
	return &res, nil
}
