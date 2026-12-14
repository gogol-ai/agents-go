package mcp_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/mcp"
)

func TestPromptsAndResources(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close(); noMCPGoroutines(t) }()

	prompts, err := c.ListPrompts(ctx)
	if err != nil || len(prompts) != 2 || prompts[0].Name != "greet" || !prompts[0].Arguments[0].Required || prompts[1].Name != "bye" {
		t.Fatalf("prompts: %+v %v", prompts, err)
	}
	pr, err := c.GetPrompt(ctx, "greet", map[string]string{"who": "bob"})
	if err != nil || len(pr.Messages) != 2 || pr.Messages[0].Content.Text != "hello bob" || pr.Description != "d" {
		t.Fatalf("prompt: %+v %v", pr, err)
	}
	if r := pr.Messages[1].Content.Resource; pr.Messages[1].Role != "assistant" || r == nil || r.Text != "A" || r.URI != "file:///a" {
		t.Fatalf("embedded resource: %+v", pr.Messages[1])
	}

	resources, err := c.ListResources(ctx)
	if err != nil || len(resources) != 2 || resources[0].Size == nil || *resources[0].Size != 1 || resources[1].Name != "b" {
		t.Fatalf("resources: %+v %v", resources, err)
	}
	templates, err := c.ListResourceTemplates(ctx)
	if err != nil || len(templates) != 2 || templates[0].URITemplate != "file:///{p}" || templates[1].MIMEType != "x/y" {
		t.Fatalf("templates: %+v %v", templates, err)
	}
}

func TestReadResourceAndErrors(t *testing.T) {
	ctx := context.Background()
	c, err := mcp.Connect(ctx, pipeServer(t))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()

	tests := []struct {
		name string
		run  func() error
		code int // RPC error code wanted, 0 for success
	}{
		{"text", func() error {
			r, err := c.ReadResource(ctx, "file:///a")
			if err == nil && (len(r.Contents) != 1 || r.Contents[0].Text != "A" || r.Contents[0].Blob != nil) {
				t.Errorf("text contents: %+v", r)
			}
			return err
		}, 0},
		{"blob", func() error {
			r, err := c.ReadResource(ctx, "file:///bin")
			if err == nil && (len(r.Contents) != 1 || !bytes.Equal(r.Contents[0].Blob, []byte{0, 1, 2, 255}) || r.Contents[0].Text != "") {
				t.Errorf("blob contents: %+v", r)
			}
			return err
		}, 0},
		{"missing resource", func() error { _, err := c.ReadResource(ctx, "file:///nope"); return err }, -32002},
		{"missing prompt", func() error { _, err := c.GetPrompt(ctx, "nope", nil); return err }, -32602},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.run()
			var re *mcp.RPCError
			switch {
			case tc.code == 0 && err != nil:
				t.Fatal(err)
			case tc.code != 0 && (!errors.As(err, &re) || re.Code != tc.code):
				t.Fatalf("want RPC code %d, got %v", tc.code, err)
			}
		})
	}
}

// fixedServer answers initialize, then every request with result; with
// result "" it answers nothing else.
func fixedServer(t *testing.T, result string) *mcp.StreamTransport {
	cr, sw := io.Pipe()
	sr, cw := io.Pipe()
	go func() {
		defer func() { _ = sw.Close() }()
		sc := bufio.NewScanner(sr)
		sc.Buffer(nil, 1<<20)
		for sc.Scan() {
			var m struct {
				ID     json.RawMessage `json:"id"`
				Method string          `json:"method"`
			}
			if json.Unmarshal(sc.Bytes(), &m) != nil || len(m.ID) == 0 {
				continue
			}
			var res any = json.RawMessage(result)
			if m.Method == "initialize" {
				res = map[string]any{"protocolVersion": mcp.ProtocolVersion}
			} else if result == "" {
				continue
			}
			_, _ = sw.Write(append(respond(m.ID, res, nil), '\n'))
		}
	}()
	return mcp.NewStreamTransport(cr, cw)
}

func TestListErrors(t *testing.T) {
	ctx := context.Background()
	tests := []struct {
		name, result string
	}{
		{"items not an array", `{"prompts":{"x":1}}`},
		{"cursor not a string", `{"prompts":[],"nextCursor":5}`},
		{"endless pages", `{"prompts":[],"nextCursor":"again"}`},
		{"result not an object", `[1]`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c, err := mcp.Connect(ctx, fixedServer(t, tc.result))
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = c.Close() }()
			if _, err := c.ListPrompts(ctx); err == nil {
				t.Fatal("want error")
			}
		})
	}
	// A page without the list key is an empty page.
	c, err := mcp.Connect(ctx, fixedServer(t, `{}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	if r, err := c.ListResources(ctx); err != nil || len(r) != 0 {
		t.Fatalf("%v %v", r, err)
	}
}

func TestListCancellation(t *testing.T) {
	c, err := mcp.Connect(context.Background(), fixedServer(t, ""))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := c.ListResources(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err %v", err)
	}
	_ = c.Close()
	noMCPGoroutines(t)
}
