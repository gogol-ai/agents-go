package mcp_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"

	"github.com/gogol-ai/agents-go/mcp"
	"github.com/gogol-ai/agents-go/tool"
)

func ExampleClient_GetPrompt() {
	ctx := context.Background()
	client, _ := mcp.Connect(ctx, pipeServer(nil))
	defer func() { _ = client.Close() }()

	prompts, _ := client.ListPrompts(ctx)
	fmt.Println(prompts[0].Name, prompts[0].Arguments[0].Name)

	p, _ := client.GetPrompt(ctx, "greet", map[string]string{"who": "Ada"})
	fmt.Println(p.Messages[0].Role, p.Messages[0].Content.Text)
	// Output:
	// greet who
	// user hello Ada
}

func ExampleClient_ReadResource() {
	ctx := context.Background()
	client, _ := mcp.Connect(ctx, pipeServer(nil))
	defer func() { _ = client.Close() }()

	resources, _ := client.ListResources(ctx)
	for _, r := range resources {
		fmt.Println(r.URI)
	}
	text, _ := client.ReadResource(ctx, "file:///a")
	fmt.Println(text.Contents[0].Text)
	bin, _ := client.ReadResource(ctx, "file:///bin")
	fmt.Printf("%x\n", bin.Contents[0].Blob)
	// Output:
	// file:///a
	// file:///b
	// A
	// 000102ff
}

func ExampleManager() {
	ctx := context.Background()
	var closes atomic.Int32
	m, _ := mcp.NewManager([]mcp.ServerConfig{
		okServer(nil, "files", &closes, mcp.WithNamePrefix("fs_"), mcp.WithAllowedTools("read.file")),
		failServer("offline", fmt.Errorf("connection refused")),
		okServer(nil, "misc", &closes, mcp.WithNamePrefix("misc_"), mcp.WithAllowedTools("echo")),
	})
	defer func() { _ = m.Close() }()

	_ = m.Connect(ctx) // a failing server does not stop the others
	fmt.Println("active:", m.Active())
	for _, f := range m.Failed() {
		fmt.Println("failed:", f.Name, f.Err)
	}
	tools, _ := m.Tools(ctx) // register them with agent.WithTools(tools...)
	fmt.Println(len(tools), "tools")
	// Output:
	// active: [files misc]
	// failed: offline connection refused
	// 2 tools
}

func ExampleWithApprovalFor() {
	ctx := context.Background()
	client, _ := mcp.Connect(ctx, pipeServer(nil))
	defer func() { _ = client.Close() }()

	// Calls to "boom" pause the Run for a decision; "echo" runs freely.
	tools, _ := mcp.Tools(ctx, client, mcp.WithApprovalFor(tool.RequireApproval(), "boom"))
	fmt.Println(len(tools), "tools, boom needs approval")
	// Output: 4 tools, boom needs approval
}

func ExampleWithTokenSource() {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer fresh" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","serverInfo":{"name":"secured"}}}`))
	}))
	defer srv.Close()

	// The source gets the token the server rejected, so it can refresh.
	token := "stale"
	src := func(_ context.Context, rejected string) (string, error) {
		if rejected != "" {
			token = "fresh"
		}
		return token, nil
	}
	tr := mcp.NewHTTPTransport(srv.URL, mcp.WithTokenSource(src))
	raw, err := tr.Request(context.Background(), "initialize", nil)
	fmt.Println(err, len(raw) > 0)
	// Output: <nil> true
}
