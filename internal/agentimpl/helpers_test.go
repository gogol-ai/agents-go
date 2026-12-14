package agentimpl

import (
	"context"
	"testing"
)

func mustAgent(t *testing.T, name string, opts ...Option) *Agent {
	t.Helper()
	a, err := New(name, opts...)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return a
}

func noopHandler(context.Context, map[string]any) (string, error) { return "ok", nil }
