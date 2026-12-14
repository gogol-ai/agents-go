package mcp_test

import (
	"context"
	"encoding/json"
	"errors"
	"sort"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/mcp"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// countingTransport counts Close calls of a wrapped transport.
type countingTransport struct {
	mcp.Transport
	closes *atomic.Int32
}

func (c countingTransport) Close() error { c.closes.Add(1); return c.Transport.Close() }

func okServer(t *testing.T, name string, closes *atomic.Int32, opts ...mcp.ToolOption) mcp.ServerConfig {
	return mcp.ServerConfig{Name: name, ToolOptions: opts,
		Transport: func(context.Context) (mcp.Transport, error) {
			return countingTransport{pipeServer(t), closes}, nil
		}}
}

func failServer(name string, err error) mcp.ServerConfig {
	return mcp.ServerConfig{Name: name, Transport: func(context.Context) (mcp.Transport, error) { return nil, err }}
}

func toolNames(tools []*tool.Function) string {
	var n []string
	for _, t := range tools {
		n = append(n, t.Name())
	}
	sort.Strings(n)
	return strings.Join(n, ",")
}

func TestManagerPartialFailure(t *testing.T) {
	ctx := context.Background()
	var closes atomic.Int32
	boom := errors.New("no such binary")
	m, err := mcp.NewManager([]mcp.ServerConfig{
		okServer(t, "a", &closes, mcp.WithNamePrefix("a_"), mcp.WithAllowedTools("boom", "echo")),
		failServer("broken", boom),
		okServer(t, "b", &closes, mcp.WithNamePrefix("b_"), mcp.WithAllowedTools("data")),
		{Name: "nilt", Transport: func(context.Context) (mcp.Transport, error) { return nil, nil }},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Connect(ctx); err != nil {
		t.Fatalf("non-strict Connect: %v", err)
	}
	if got := strings.Join(m.Active(), ","); got != "a,b" {
		t.Errorf("active %s", got)
	}
	f := m.Failed()
	if len(f) != 2 || f[0].Name != "broken" || !errors.Is(f[0].Err, boom) || f[1].Name != "nilt" {
		t.Errorf("failed %+v", f)
	}
	tools, err := m.Tools(ctx)
	if err != nil || toolNames(tools) != "a_boom,a_echo,b_data" {
		t.Fatalf("tools %s %v", toolNames(tools), err)
	}
	if m.Client("a") == nil || m.Client("broken") != nil {
		t.Error("Client lookup")
	}
	// Connect again does not retry failures nor reconnect live servers.
	if err := m.Connect(ctx); err != nil || len(m.Failed()) != 2 || len(m.Active()) != 2 {
		t.Errorf("second Connect: %v %v", err, m.Failed())
	}
	if err := m.Close(); err != nil || closes.Load() != 2 {
		t.Fatalf("Close: %v closes=%d", err, closes.Load())
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if err := m.Connect(ctx); !errors.Is(err, mcp.ErrManagerClosed) {
		t.Errorf("Connect after Close: %v", err)
	}
	if _, err := m.Tools(ctx); !errors.Is(err, mcp.ErrManagerClosed) {
		t.Errorf("Tools after Close: %v", err)
	}
	if err := m.Reconnect(ctx, false); !errors.Is(err, mcp.ErrManagerClosed) {
		t.Errorf("Reconnect after Close: %v", err)
	}
	noMCPGoroutines(t)
}

func TestManagerStrict(t *testing.T) {
	var closes atomic.Int32
	boom := errors.New("refused")
	m, err := mcp.NewManager([]mcp.ServerConfig{
		okServer(t, "a", &closes), failServer("bad", boom), okServer(t, "never", &closes),
	}, mcp.WithStrict())
	if err != nil {
		t.Fatal(err)
	}
	err = m.Connect(context.Background())
	if !errors.Is(err, boom) || !strings.Contains(err.Error(), `"bad"`) {
		t.Fatalf("err %v", err)
	}
	if len(m.Active()) != 0 || closes.Load() != 1 {
		t.Errorf("active %v closes %d: the server connected before the failure must be closed", m.Active(), closes.Load())
	}
	if f := m.Failed(); len(f) != 1 || f[0].Name != "bad" {
		t.Errorf("failed %+v", f)
	}
	_ = m.Close()
	noMCPGoroutines(t)
}

func TestManagerReconnect(t *testing.T) {
	ctx := context.Background()
	var closes atomic.Int32
	var attempts atomic.Int32
	flaky := mcp.ServerConfig{Name: "flaky", ToolOptions: []mcp.ToolOption{mcp.WithNamePrefix("f_")},
		Transport: func(context.Context) (mcp.Transport, error) {
			if attempts.Add(1) == 1 {
				return nil, errors.New("not yet")
			}
			return countingTransport{pipeServer(t), &closes}, nil
		}}
	m, err := mcp.NewManager([]mcp.ServerConfig{okServer(t, "a", &closes, mcp.WithNamePrefix("a_")), flaky})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Connect(ctx); err != nil || len(m.Failed()) != 1 {
		t.Fatalf("%v %v", err, m.Failed())
	}
	if err := m.Reconnect(ctx, true); err != nil {
		t.Fatal(err)
	}
	if len(m.Failed()) != 0 || strings.Join(m.Active(), ",") != "a,flaky" || closes.Load() != 0 {
		t.Fatalf("failed %v active %v closes %d", m.Failed(), m.Active(), closes.Load())
	}
	// Reconnect everything: the live clients are closed and replaced.
	if err := m.Reconnect(ctx, false); err != nil {
		t.Fatal(err)
	}
	if closes.Load() != 2 || len(m.Active()) != 2 {
		t.Fatalf("closes %d active %v", closes.Load(), m.Active())
	}
	_ = m.Close()
	if closes.Load() != 4 {
		t.Errorf("closes %d", closes.Load())
	}
	noMCPGoroutines(t)
}

func TestManagerTimeoutAndCancellation(t *testing.T) {
	var closes atomic.Int32
	hang := mcp.ServerConfig{Name: "hang", Transport: func(ctx context.Context) (mcp.Transport, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}
	m, err := mcp.NewManager([]mcp.ServerConfig{hang, okServer(t, "a", &closes)}, mcp.WithConnectTimeout(30*time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if f := m.Failed(); len(f) != 1 || !errors.Is(f[0].Err, context.DeadlineExceeded) || len(m.Active()) != 1 {
		t.Errorf("failed %+v active %v", f, m.Active())
	}
	_ = m.Close()

	// A canceled caller context is the Connect error in both modes, and
	// closes what this call connected.
	for _, strict := range []bool{false, true} {
		var opts []mcp.ManagerOption
		if strict {
			opts = append(opts, mcp.WithStrict())
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancelling := mcp.ServerConfig{Name: "c", Transport: func(context.Context) (mcp.Transport, error) {
			cancel()
			return nil, errors.New("late")
		}}
		var n atomic.Int32
		m, _ := mcp.NewManager([]mcp.ServerConfig{okServer(t, "a", &n), cancelling, okServer(t, "z", &n)}, opts...)
		if err := m.Connect(ctx); !errors.Is(err, context.Canceled) {
			t.Errorf("strict=%v: err %v", strict, err)
		}
		if len(m.Active()) != 0 || n.Load() != 1 || len(m.Failed()) != 0 {
			t.Errorf("strict=%v: active %v closes %d failed %v", strict, m.Active(), n.Load(), m.Failed())
		}
		_ = m.Close()
	}
	noMCPGoroutines(t)
}

func TestManagerToolErrors(t *testing.T) {
	ctx := context.Background()
	var closes atomic.Int32
	// Both servers offer "echo" without prefixes.
	m, _ := mcp.NewManager([]mcp.ServerConfig{okServer(t, "one", &closes), okServer(t, "two", &closes)})
	if err := m.Connect(ctx); err != nil {
		t.Fatal(err)
	}
	_, err := m.Tools(ctx)
	if err == nil || !strings.Contains(err.Error(), `"one"`) || !strings.Contains(err.Error(), `"two"`) {
		t.Fatalf("err %v", err)
	}
	// A server whose own conversion fails is named.
	m2, _ := mcp.NewManager([]mcp.ServerConfig{okServer(t, "p", &closes, mcp.WithApproval(nil))})
	_ = m2.Connect(ctx)
	if _, err := m2.Tools(ctx); err == nil || !strings.Contains(err.Error(), `"p"`) {
		t.Fatalf("err %v", err)
	}
	_ = m.Close()
	_ = m2.Close()
	noMCPGoroutines(t)
}

func TestNewManagerValidation(t *testing.T) {
	tr := func(context.Context) (mcp.Transport, error) { return nil, nil }
	tests := []struct {
		name    string
		servers []mcp.ServerConfig
	}{
		{"no name", []mcp.ServerConfig{{Transport: tr}}},
		{"duplicate", []mcp.ServerConfig{{Name: "a", Transport: tr}, {Name: "a", Transport: tr}}},
		{"no transport", []mcp.ServerConfig{{Name: "a"}}},
	}
	for _, tc := range tests {
		if _, err := mcp.NewManager(tc.servers); err == nil {
			t.Errorf("%s: want error", tc.name)
		}
	}
	if m, err := mcp.NewManager(nil); err != nil || m.Connect(context.Background()) != nil {
		t.Errorf("empty manager: %v", err)
	}
}

func TestManagerRunsAgentThroughTools(t *testing.T) {
	ctx := context.Background()
	var closes atomic.Int32
	m, _ := mcp.NewManager([]mcp.ServerConfig{
		okServer(t, "a", &closes, mcp.WithNamePrefix("a_")), okServer(t, "b", &closes, mcp.WithNamePrefix("b_"))})
	defer func() { _ = m.Close() }()
	if err := m.Connect(ctx); err != nil {
		t.Fatal(err)
	}
	tools, err := m.Tools(ctx)
	if err != nil {
		t.Fatal(err)
	}
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(tools...))
	r, _ := runner.New(runner.WithProvider(echoProvider{calls: []items.FunctionCall{
		{ID: "1", Name: "a_read_file", Arguments: json.RawMessage(`{"path":"/1"}`)},
		{ID: "2", Name: "b_read_file", Arguments: json.RawMessage(`{"path":"/2"}`)},
	}}))
	res, err := r.Run(ctx, ag, items.UserMessage("go"))
	if err != nil || res.FinalOutput != `"contents of /1"|"contents of /2"` {
		t.Fatalf("%q %v", res.FinalOutput, err)
	}
}
