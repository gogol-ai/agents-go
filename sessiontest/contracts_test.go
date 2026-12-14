package sessiontest

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// Run asks the factory for a new Session once per check, each time with the
// *testing.T of that check.
func TestRunCallsTheFactoryOncePerCheck(t *testing.T) {
	var (
		mu    sync.Mutex
		seen  = map[*testing.T]bool{}
		calls int
	)
	Run(t, func(tt *testing.T) session.Session {
		mu.Lock()
		defer mu.Unlock()
		calls++
		seen[tt] = true
		return session.NewMemory()
	})
	if calls != len(checks) || len(seen) != len(checks) {
		t.Errorf("%d factory calls with %d distinct *testing.T, want %d of each", calls, len(seen), len(checks))
	}
	if seen[t] {
		t.Error("the factory got the parent's *testing.T, not the check's")
	}
}

// A factory that hands out one Session for every check violates the
// "independent, empty Session" requirement, and the kit notices.
func TestSharedSessionBetweenChecksFails(t *testing.T) {
	shared := session.NewMemory()
	r := newRecorder()
	run(r, func(tester) session.Session { return shared })
	if len(r.failed) == 0 {
		t.Error("the kit passed a factory that reuses one Session")
	}
}

func TestPopItemRunsForAnItemRemover(t *testing.T) {
	r := newRecorder()
	run(r, func(tester) session.Session { return session.NewMemory() })
	if len(r.failed) != 0 || len(r.skips) != 0 {
		t.Errorf("failed %v, skipped %v; want every check to run and pass", r.failed, r.skips)
	}
}

// validating wraps a Session and rejects malformed items its own way.
type validating struct {
	session.Session
	err error // returned for a malformed item; also stops the Append
}

func (v validating) Append(ctx context.Context, expected session.Version, list []items.Item) (session.Version, error) {
	for _, it := range list {
		if it.Kind == items.ItemToolCall && it.ToolCall == nil {
			return 0, v.err
		}
	}
	return v.Session.Append(ctx, expected, list)
}

// A Session may validate on Append, but only with session.ErrInvalidHistory.
func TestAppendValidationAcceptsOnlyTheSentinel(t *testing.T) {
	good := newRecorder()
	run(good, func(tester) session.Session {
		return validating{session.NewMemory(), session.ErrInvalidHistory}
	})
	if _, bad := good.failed["AppendValidation"]; bad {
		t.Errorf("rejection with ErrInvalidHistory failed: %v", good.failed)
	}
	bad := newRecorder()
	run(bad, func(tester) session.Session {
		return validating{session.NewMemory(), errors.New("nope")}
	})
	if _, failed := bad.failed["AppendValidation"]; !failed {
		t.Error("a rejection that does not match session.ErrInvalidHistory passed")
	}
}
