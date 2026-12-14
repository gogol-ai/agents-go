package session_test

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/sessiontest"
)

// bytesSession stores items only in their session.EncodeItem form, so the
// contract kit checks that the codec keeps every field.
type bytesSession struct {
	mu      sync.Mutex
	rows    [][]byte
	version session.Version
}

func (s *bytesSession) Load(ctx context.Context) (session.History, error) {
	if err := ctx.Err(); err != nil {
		return session.History{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	list := make([]items.Item, len(s.rows))
	for i, row := range s.rows {
		it, err := session.DecodeItem(row)
		if err != nil {
			return session.History{}, fmt.Errorf("item %d: %w", i, err)
		}
		list[i] = it
	}
	return session.History{Items: list, Version: s.version}, nil
}

func (s *bytesSession) Append(ctx context.Context, expected session.Version, list []items.Item) (session.Version, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	rows := make([][]byte, len(list))
	for i, it := range list {
		row, err := session.EncodeItem(it)
		if err != nil {
			return 0, err
		}
		rows[i] = row
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if expected != s.version {
		return 0, fmt.Errorf("%w: stale version", session.ErrConflict)
	}
	if len(rows) == 0 {
		return s.version, nil
	}
	s.rows = append(s.rows, rows...)
	s.version++
	return s.version, nil
}

func (s *bytesSession) Clear(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rows = nil
	s.version++
	return nil
}

func TestSessionItemCodecContract(t *testing.T) {
	sessiontest.Run(t, func(*testing.T) session.Session { return &bytesSession{} })
}
