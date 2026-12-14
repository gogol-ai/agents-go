package mcp

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/gogol-ai/agents-go/tool"
)

// ErrManagerClosed is returned by a [Manager] used after Close.
var ErrManagerClosed = errors.New("mcp: manager closed")

// defaultConnectTimeout bounds one server's connection when the Manager has
// no other timeout.
const defaultConnectTimeout = 10 * time.Second

// ServerConfig describes one server of a [Manager].
type ServerConfig struct {
	// Name identifies the server in failures and errors; it must be unique
	// and non-empty. It is not added to tool names: use [WithNamePrefix]
	// in ToolOptions to keep the tools of several servers apart.
	Name string
	// Transport creates a fresh transport; it is called again on every
	// connection attempt, including [Manager.Reconnect]. The Client takes
	// ownership of the transport, closing it when the handshake fails.
	Transport func(ctx context.Context) (Transport, error)
	// ToolOptions filter, rename, and put approval on this server's tools
	// in [Manager.Tools].
	ToolOptions []ToolOption
}

// ServerFailure is a server that did not connect.
type ServerFailure struct {
	Name string
	Err  error
}

// ManagerOption configures [NewManager].
type ManagerOption func(*Manager)

// WithStrict makes [Manager.Connect] fail on the first server that does not
// connect, closing the ones already connected, instead of continuing with
// the rest.
func WithStrict() ManagerOption { return func(m *Manager) { m.strict = true } }

// WithConnectTimeout bounds each server's connection attempt (transport
// creation, handshake). The default is 10 seconds; a value of zero or less
// removes the bound beyond the caller's context.
func WithConnectTimeout(d time.Duration) ManagerOption {
	return func(m *Manager) { m.timeout = d }
}

// Manager connects several MCP servers, tolerates the failure of some, hands
// their tools to an Agent, and closes them together. It is safe for
// concurrent use and starts no goroutines of its own: servers connect one
// after another, in the order given, while the Manager is held, so Close
// waits for a connection attempt in progress (bounded by the connect timeout).
//
// The Manager owns the clients it connects. Closing it, or reconnecting
// everything, ends tools built from them: their calls fail with an error
// matching [ErrClosed]. Close it when done; it is idempotent, and a Run
// never closes it. The zero value is not usable; create one with
// [NewManager].
//
// Concurrency: conditionally safe: all methods may be called from any
// goroutines, provided the functions in the [ServerConfig]s and the
// options of the servers are. The Transport functions run with the Manager
// held, so they must not call its methods. Callers own the slices and maps
// returned by the Manager. The Manager owns the clients it hands out.
type Manager struct {
	servers []ServerConfig
	strict  bool
	timeout time.Duration

	mu      sync.Mutex
	clients map[string]*Client
	failed  map[string]error
	closed  bool
}

// NewManager validates the servers: names must be non-empty and unique and
// every Transport function set; a violation is an error (not a sentinel). An
// empty list is valid. The servers and their ToolOptions slices are copied.
// The caller may reuse or modify the slices. The functions inside them are
// shared. A nil option panics. No server is contacted until [Manager.Connect].
func NewManager(servers []ServerConfig, opts ...ManagerOption) (*Manager, error) {
	m := &Manager{servers: append([]ServerConfig(nil), servers...), timeout: defaultConnectTimeout,
		clients: map[string]*Client{}, failed: map[string]error{}}
	for i := range m.servers {
		m.servers[i].ToolOptions = append([]ToolOption(nil), m.servers[i].ToolOptions...)
	}
	seen := map[string]bool{}
	for i, s := range m.servers {
		switch {
		case s.Name == "":
			return nil, fmt.Errorf("mcp: server %d has no name", i)
		case seen[s.Name]:
			return nil, fmt.Errorf("mcp: duplicate server name %q", s.Name)
		case s.Transport == nil:
			return nil, fmt.Errorf("mcp: server %q has no transport", s.Name)
		}
		seen[s.Name] = true
	}
	for _, o := range opts {
		o(m)
	}
	return m, nil
}

// Connect connects every server that is not connected yet, in order. A server
// that fails is recorded (see [Manager.Failed]) and the others still connect,
// and Connect returns nil, unless [WithStrict] is set: then the first failure
// closes every connected server and is returned, wrapped with the server's
// name; the error then matches the server's own error under errors.Is and
// errors.As. A canceled ctx stops the attempt, closes the servers this call
// connected, and returns an error matching ctx.Err() in either mode. After
// Close it returns [ErrManagerClosed]. Connect blocks while servers
// connect, each bounded by the connect timeout.
func (m *Manager) Connect(ctx context.Context) error { return m.connect(ctx, false) }

// Reconnect retries the servers that failed to connect. With failedOnly
// false it first closes every connected client and then connects all
// servers again; tools built from the closed clients stop working, and
// [Manager.Tools] must be called again. Errors follow [Manager.Connect].
func (m *Manager) Reconnect(ctx context.Context, failedOnly bool) error {
	if !failedOnly {
		_ = m.closeClients() // a failing close does not stop the new connections
	}
	return m.connect(ctx, true)
}

func (m *Manager) connect(ctx context.Context, retry bool) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrManagerClosed
	}
	var started []string
	for _, s := range m.servers {
		if m.clients[s.Name] != nil {
			continue
		}
		if !retry && m.failed[s.Name] != nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return m.abort(started, err)
		}
		c, err := m.connectOne(ctx, s)
		if err != nil {
			if ctx.Err() != nil {
				return m.abort(started, ctx.Err())
			}
			m.failed[s.Name] = err
			if m.strict {
				return m.abort(started, fmt.Errorf("mcp: server %q: %w", s.Name, err))
			}
			continue
		}
		delete(m.failed, s.Name)
		m.clients[s.Name] = c
		started = append(started, s.Name)
	}
	return nil
}

// abort closes the servers this call connected and returns err.
func (m *Manager) abort(started []string, err error) error {
	for _, n := range started {
		_ = m.clients[n].Close()
		delete(m.clients, n)
	}
	return err
}

func (m *Manager) connectOne(ctx context.Context, s ServerConfig) (*Client, error) {
	if m.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, m.timeout)
		defer cancel()
	}
	t, err := s.Transport(ctx)
	if err != nil {
		return nil, err
	}
	if t == nil {
		return nil, errors.New("mcp: transport function returned nil")
	}
	return Connect(ctx, t)
}

// Active returns the names of the connected servers, in the order given. The
// slice is a copy.
func (m *Manager) Active() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []string
	for _, s := range m.servers {
		if m.clients[s.Name] != nil {
			out = append(out, s.Name)
		}
	}
	return out
}

// Failed returns the servers that did not connect, in the order given. The
// slice is a copy; each Err is the error of the last attempt and matches the
// server's own error under errors.Is and errors.As.
func (m *Manager) Failed() []ServerFailure {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []ServerFailure
	for _, s := range m.servers {
		if err := m.failed[s.Name]; err != nil {
			out = append(out, ServerFailure{Name: s.Name, Err: err})
		}
	}
	return out
}

// Client returns the connected client of the named server, for prompts,
// resources, or direct tool calls, or nil for an unknown or unconnected
// server, and after Close. The Manager closes it: the caller must not.
func (m *Manager) Client(name string) *Client {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.clients[name]
}

// Tools returns the function tools of every connected server, each server
// converted with its own ToolOptions, in server order. A server whose tools
// cannot be listed fails the call, naming it; two tools that end up with the
// same name, within a server or across servers, fail it too and report both
// servers. After Close it fails with [ErrManagerClosed]. ctx bounds the
// listing only. The slice belongs to the caller; the tools are bound to the
// clients connected now.
func (m *Manager) Tools(ctx context.Context) ([]*tool.Function, error) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, ErrManagerClosed
	}
	type entry struct {
		cfg ServerConfig
		c   *Client
	}
	var live []entry
	for _, s := range m.servers {
		if c := m.clients[s.Name]; c != nil {
			live = append(live, entry{s, c})
		}
	}
	m.mu.Unlock()
	var out []*tool.Function
	owner := map[string]string{}
	for _, e := range live {
		tools, err := Tools(ctx, e.c, e.cfg.ToolOptions...)
		if err != nil {
			return nil, fmt.Errorf("mcp: server %q: %w", e.cfg.Name, err)
		}
		for _, t := range tools {
			if prev, dup := owner[t.Name()]; dup {
				return nil, fmt.Errorf("mcp: servers %q and %q both offer a tool named %q; give one a name prefix", prev, e.cfg.Name, t.Name())
			}
			owner[t.Name()] = e.cfg.Name
		}
		out = append(out, tools...)
	}
	return out, nil
}

// Close closes every connected client and makes the Manager unusable. It
// returns the clients' close errors joined, and is safe to call twice and
// from several goroutines; later calls return nil. It waits for a connection
// attempt in progress.
func (m *Manager) Close() error {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	m.mu.Unlock()
	return m.closeClients()
}

// closeClients closes the connected clients.
func (m *Manager) closeClients() error {
	m.mu.Lock()
	var errs []error
	for _, s := range m.servers {
		if c := m.clients[s.Name]; c != nil {
			if err := c.Close(); err != nil {
				errs = append(errs, fmt.Errorf("mcp: close server %q: %w", s.Name, err))
			}
			delete(m.clients, s.Name)
		}
	}
	m.mu.Unlock()
	return errors.Join(errs...)
}
