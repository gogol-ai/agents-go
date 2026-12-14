package mcp_test

import (
	"encoding/json"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/mcp"
)

// handleExtra answers prompts and resources for the fake servers.
func handleExtra(method string, params json.RawMessage) (any, *mcp.RPCError) {
	var p struct {
		Cursor    string
		Name, URI string
		Arguments map[string]string
	}
	_ = json.Unmarshal(params, &p)
	switch method {
	case "prompts/list":
		if p.Cursor == "" {
			return map[string]any{"nextCursor": "p2", "prompts": []any{map[string]any{
				"name": "greet", "description": "Greets",
				"arguments": []any{map[string]any{"name": "who", "required": true}}}}}, nil
		}
		return map[string]any{"prompts": []any{map[string]any{"name": "bye"}}}, nil
	case "prompts/get":
		if p.Name != "greet" {
			return nil, &mcp.RPCError{Code: -32602, Message: "unknown prompt"}
		}
		return map[string]any{"description": "d", "messages": []any{
			map[string]any{"role": "user", "content": map[string]any{"type": "text", "text": "hello " + p.Arguments["who"]}},
			map[string]any{"role": "assistant", "content": map[string]any{"type": "resource",
				"resource": map[string]any{"uri": "file:///a", "mimeType": "text/plain", "text": "A"}}}}}, nil
	case "resources/list":
		if p.Cursor == "" {
			return map[string]any{"nextCursor": "r2", "resources": []any{map[string]any{
				"uri": "file:///a", "name": "a", "mimeType": "text/plain", "size": 1}}}, nil
		}
		return map[string]any{"resources": []any{map[string]any{"uri": "file:///b", "name": "b"}}}, nil
	case "resources/templates/list":
		if p.Cursor == "" {
			return map[string]any{"nextCursor": "t2", "resourceTemplates": []any{map[string]any{
				"uriTemplate": "file:///{p}", "name": "files"}}}, nil
		}
		return map[string]any{"resourceTemplates": []any{map[string]any{"uriTemplate": "db:///{t}", "name": "db", "mimeType": "x/y"}}}, nil
	case "resources/read":
		switch p.URI {
		case "file:///a":
			return map[string]any{"contents": []any{map[string]any{"uri": p.URI, "mimeType": "text/plain", "text": "A"}}}, nil
		case "file:///bin":
			return map[string]any{"contents": []any{map[string]any{"uri": p.URI, "mimeType": "application/octet-stream", "blob": "AAEC/w=="}}}, nil
		}
		return nil, &mcp.RPCError{Code: -32002, Message: "resource not found"}
	}
	return nil, &mcp.RPCError{Code: -32601, Message: "no such method"}
}

// noMCPGoroutines fails the test if a goroutine started by the mcp package
// is still running after a grace period.
func noMCPGoroutines(t *testing.T) {
	t.Helper()
	var stacks string
	for i := 0; i < 100; i++ {
		buf := make([]byte, 1<<20)
		stacks = string(buf[:runtime.Stack(buf, true)])
		if !strings.Contains(stacks, "agents-go/mcp.") {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("mcp goroutines left:\n%s", stacks)
}
