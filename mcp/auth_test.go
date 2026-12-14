package mcp_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/mcp"
)

// authServer accepts only the bearer token in *valid and records the
// Authorization headers it saw.
func authServer(t *testing.T, valid *string) (*httptest.Server, func() []string) {
	var mu sync.Mutex
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			return
		}
		mu.Lock()
		got := r.Header.Get("Authorization")
		seen = append(seen, got)
		ok := got == "Bearer "+*valid
		mu.Unlock()
		if !ok {
			w.Header().Set("WWW-Authenticate", `Bearer resource_metadata="https://rs.example/meta"`)
			http.Error(w, "unauthorized", http.StatusUnauthorized)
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
		res, rerr := handle(m.Method, m.Params)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(respond(m.ID, res, rerr))
	}))
	t.Cleanup(srv.Close)
	return srv, func() []string { mu.Lock(); defer mu.Unlock(); return append([]string(nil), seen...) }
}

func TestHTTPTokenSource(t *testing.T) {
	type call struct{ rejected string }
	tests := []struct {
		name    string
		valid   string
		source  func(calls *[]call) mcp.TokenSource
		wantErr func(error) bool
		wantTok []string // Authorization headers of the first requests
		nCalls  int      // token source calls during Connect
	}{
		{
			name: "valid token", valid: "a",
			source: func(calls *[]call) mcp.TokenSource {
				return func(_ context.Context, rej string) (string, error) {
					*calls = append(*calls, call{rej})
					return "a", nil
				}
			},
			wantTok: []string{"Bearer a"}, nCalls: 2, // initialize and initialized
		},
		{
			name: "refresh after 401", valid: "new",
			source: func(calls *[]call) mcp.TokenSource {
				return func(_ context.Context, rej string) (string, error) {
					*calls = append(*calls, call{rej})
					if rej == "old" {
						return "new", nil
					}
					if len(*calls) == 1 {
						return "old", nil
					}
					return "new", nil
				}
			},
			wantTok: []string{"Bearer old", "Bearer new"}, nCalls: 3,
		},
		{
			name: "same token again", valid: "other",
			source: func(calls *[]call) mcp.TokenSource {
				return func(_ context.Context, rej string) (string, error) {
					*calls = append(*calls, call{rej})
					return "bad", nil
				}
			},
			wantErr: func(err error) bool {
				var he *mcp.HTTPError
				return errors.Is(err, mcp.ErrUnauthorized) && errors.As(err, &he) &&
					he.WWWAuthenticate == `Bearer resource_metadata="https://rs.example/meta"`
			},
			wantTok: []string{"Bearer bad"}, nCalls: 2,
		},
		{
			name: "source fails", valid: "a",
			source: func(calls *[]call) mcp.TokenSource {
				return func(context.Context, string) (string, error) { return "", errors.New("vault down") }
			},
			wantErr: func(err error) bool { return err != nil && !errors.Is(err, mcp.ErrUnauthorized) },
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			valid := tc.valid
			srv, seen := authServer(t, &valid)
			var calls []call
			tr := mcp.NewHTTPTransport(srv.URL, mcp.WithTokenSource(tc.source(&calls)))
			c, err := mcp.Connect(context.Background(), tr)
			if tc.wantErr != nil {
				if err == nil || !tc.wantErr(err) {
					t.Fatalf("err %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			} else {
				defer func() { _ = c.Close() }()
			}
			got := seen()
			for i, w := range tc.wantTok {
				if i >= len(got) || got[i] != w {
					t.Errorf("headers %v, want prefix %v", got, tc.wantTok)
					break
				}
			}
			if tc.nCalls != 0 && len(calls) != tc.nCalls {
				t.Errorf("token source calls %v, want %d", calls, tc.nCalls)
			}
		})
	}
}

func TestHTTPStaticAuthFailure(t *testing.T) {
	valid := "k"
	srv, _ := authServer(t, &valid)
	_, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL, mcp.WithHeader("Authorization", "Bearer wrong")))
	var he *mcp.HTTPError
	if !errors.Is(err, mcp.ErrUnauthorized) || !errors.As(err, &he) || he.StatusCode != 401 || he.Body != "unauthorized" {
		t.Fatalf("err %v", err)
	}
	// A token replaces a static Authorization header.
	c, err := mcp.Connect(context.Background(), mcp.NewHTTPTransport(srv.URL, mcp.WithHeader("Authorization", "Bearer wrong"),
		mcp.WithTokenSource(func(context.Context, string) (string, error) { return "k", nil })))
	if err != nil {
		t.Fatal(err)
	}
	_ = c.Close()
}
