package mcp_test

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/mcp"
)

type serverMessage struct {
	ID     json.RawMessage
	Method string
	Params json.RawMessage
	Result json.RawMessage
	Error  *mcp.RPCError
}

var serverRequests = []string{
	`{"jsonrpc":"2.0","id":"ping","method":"ping"}`,
	`{"jsonrpc":"2.0","id":"sample","method":"sampling/createMessage"}`,
}

func checkServerReplies(t *testing.T, ctx context.Context, replies <-chan serverMessage) {
	t.Helper()
	var ping, rejected bool
	for range serverRequests {
		select {
		case reply := <-replies:
			switch string(reply.ID) {
			case `"ping"`:
				ping = reply.Error == nil && string(reply.Result) == "{}"
			case `"sample"`:
				rejected = reply.Error != nil && reply.Error.Code == -32601
			}
		case <-ctx.Done():
			t.Fatal("timed out waiting for server replies")
		}
	}
	if !ping || !rejected {
		t.Errorf("server ping answered = %t, sampling rejected = %t", ping, rejected)
	}
}

func TestStdioServerRequests(t *testing.T) {
	fromServer, toClient := io.Pipe()
	fromClient, toServer := io.Pipe()
	tr := mcp.NewStreamTransport(fromServer, toServer)
	t.Cleanup(func() {
		_ = toClient.Close()
		_ = tr.Close()
	})
	replies := make(chan serverMessage, len(serverRequests))
	go func() {
		defer func() { _ = toClient.Close() }()
		scanner := bufio.NewScanner(fromClient)
		for scanner.Scan() {
			var m serverMessage
			if json.Unmarshal(scanner.Bytes(), &m) != nil {
				continue
			}
			switch {
			case m.Method == "" && len(m.ID) > 0:
				replies <- m
			case m.Method == "tools/call":
				// Stop reading the client's writes until after sending the tool
				// result. The client's reader still needs to deliver that result.
				for _, request := range serverRequests {
					_, _ = fmt.Fprintln(toClient, request)
				}
				_, _ = fmt.Fprintln(toClient, string(respond(m.ID, map[string]any{"content": []any{}}, nil)))
			case len(m.ID) > 0:
				result, err := handle(m.Method, m.Params)
				_, _ = fmt.Fprintln(toClient, string(respond(m.ID, result, err)))
			}
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	client, err := mcp.Connect(ctx, tr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := client.CallTool(ctx, "ask", nil); err != nil {
		t.Fatal(err)
	}
	checkServerReplies(t, ctx, replies)
	_ = client.Close()
	noMCPGoroutines(t)
}

func TestHTTPServerRequests(t *testing.T) {
	replies := make(chan serverMessage, len(serverRequests))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var m serverMessage
		if err := json.NewDecoder(r.Body).Decode(&m); err != nil {
			t.Errorf("decode message: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		switch {
		case m.Method == "" && len(m.ID) > 0:
			replies <- m
			w.WriteHeader(http.StatusAccepted)
		case len(m.ID) == 0:
			w.WriteHeader(http.StatusAccepted)
		case m.Method == "tools/call":
			w.Header().Set("Content-Type", "text/event-stream")
			for _, request := range serverRequests {
				_, _ = fmt.Fprintf(w, "data: %s\n\n", request)
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", respond(m.ID, map[string]any{"content": []any{}}, nil))
		default:
			result, err := handle(m.Method, m.Params)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(respond(m.ID, result, err))
		}
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	client, err := mcp.Connect(ctx, mcp.NewHTTPTransport(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = client.Close() }()
	if _, err := client.CallTool(ctx, "ask", nil); err != nil {
		t.Fatal(err)
	}
	checkServerReplies(t, ctx, replies)
}
