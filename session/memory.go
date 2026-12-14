package session

import (
	"context"
	"fmt"
	"sync"

	"github.com/gogol-ai/agents-go/items"
)

// Memory is an in-memory [Session] for tests, local development, and
// short-lived conversations. History lives only as long as the value.
//
// It is safe for concurrent use, has no dependencies, starts no goroutines,
// and implements [ItemRemover]. It copies Items on the way in and on
// the way out, so neither callers nor providers can change stored history.
// Append rejects items with missing or unrelated fields for their kind with
// [ErrInvalidHistory].
//
// The zero value is an empty Session ready to use. A Memory must not
// be copied after first use.
//
// Concurrency: concurrent-safe; every method takes one internal mutex, and
// the Runner's conditional Append is what makes a load, a run, and an append
// consistent. Ownership: every Item (pointers, slices, and byte slices
// included) is deep-copied by [items.Clone] on Append and on Load, and the
// item PopItem returns is no longer held by the Memory. Lifecycle: nothing
// to release and no Close; ctx is checked once at the start of each method,
// which never blocks beyond the mutex, so a cancelled ctx returns ctx.Err()
// unchanged (match it with [errors.Is]) without changing anything. A nil
// ctx panics.
type Memory struct {
	mu      sync.Mutex
	items   []items.Item
	version Version
}

// NewMemory returns an empty Memory. It never returns nil; it is the same as
// new(Memory).
func NewMemory() *Memory { return &Memory{} }

// Load implements [Session]. The history is a deep copy owned by the caller.
func (s *Memory) Load(ctx context.Context) (History, error) {
	if err := ctx.Err(); err != nil {
		return History{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return History{Items: items.Clone(s.items), Version: s.version}, nil
}

// Append implements [Session]. It stores deep copies of list (a nil or empty
// list stores nothing and returns the current version if expected is
// current), so the caller keeps ownership of list. An item that fails
// [items.ShapeError] fails the whole batch with an error matching
// [ErrInvalidHistory], a stale expected version with one matching
// [ErrConflict]; either way nothing is stored. Append does not check the
// relations between items (a result without its call).
func (s *Memory) Append(ctx context.Context, expected Version, list []items.Item) (Version, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	for i, it := range list {
		if reason := items.ShapeError(it); reason != "" {
			return 0, fmt.Errorf("agents: %w: item %d: %s", ErrInvalidHistory, i, reason)
		}
	}
	cp := items.Clone(list)
	s.mu.Lock()
	defer s.mu.Unlock()
	if expected != s.version {
		return 0, fmt.Errorf("agents: %w: expected version %d, current version %d", ErrConflict, expected, s.version)
	}
	if len(cp) == 0 {
		return s.version, nil
	}
	s.items = append(s.items, cp...)
	s.version++
	return s.version, nil
}

// Clear implements [Session]. The version advances even when the Memory was
// already empty.
func (s *Memory) Clear(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.items = nil
	s.version++
	return nil
}

// PopItem implements [ItemRemover]. The returned item is owned by the caller.
func (s *Memory) PopItem(ctx context.Context) (items.Item, bool, error) {
	if err := ctx.Err(); err != nil {
		return items.Item{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.items) == 0 {
		return items.Item{}, false, nil
	}
	last := s.items[len(s.items)-1]
	s.items[len(s.items)-1] = items.Item{}
	s.items = s.items[:len(s.items)-1]
	s.version++
	return last, true, nil
}

var (
	_ Session     = (*Memory)(nil)
	_ ItemRemover = (*Memory)(nil)
)
