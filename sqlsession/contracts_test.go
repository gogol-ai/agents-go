package sqlsession

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// driverError is the error type of the fake driver.
type driverError struct{ code int }

func (e *driverError) Error() string { return "driver failed" }

// failingConnector counts connection attempts and fails them with a
// *driverError. If hook is set it runs first, so that a test can end a
// context while the driver is working.
type failingConnector struct {
	connects atomic.Int64
	hook     func()
}

func (c *failingConnector) Connect(context.Context) (driver.Conn, error) {
	c.connects.Add(1)
	if c.hook != nil {
		c.hook()
	}
	return nil, &driverError{42}
}
func (c *failingConnector) Driver() driver.Driver { return noDriver{} }

func newFailingStore(t *testing.T, c *failingConnector) *Store {
	t.Helper()
	db := sql.OpenDB(c)
	t.Cleanup(func() { _ = db.Close() })
	s, err := NewStore(db, SQLite)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestDialectValues(t *testing.T) {
	if Postgres.String() != "postgres" || SQLite.String() != "sqlite" {
		t.Errorf("names: %q, %q", Postgres, SQLite)
	}
	var zero Dialect
	if zero.String() != "" {
		t.Errorf("zero Dialect = %q", zero)
	}
	if _, err := NewStore(sql.OpenDB(&failingConnector{}), zero); !errors.Is(err, ErrInvalidStore) {
		t.Errorf("zero Dialect accepted: %v", err)
	}
}

// Database errors keep the driver's error for errors.As and name the
// operation; no method panics or hides them.
func TestDriverErrorsAreReachable(t *testing.T) {
	c := &failingConnector{}
	store := newFailingStore(t, c)
	sess, err := store.Session("c")
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	ops := map[string]func() error{
		"load": func() error { _, err := sess.Load(ctx); return err },
		"append": func() error {
			_, err := sess.Append(ctx, 0, []items.Item{{Kind: items.ItemUser, Text: "x"}})
			return err
		},
		"clear":         func() error { return sess.Clear(ctx) },
		"pop item":      func() error { _, _, err := sess.PopItem(ctx); return err },
		"create schema": func() error { return store.CreateSchema(ctx) },
	}
	for name, op := range ops {
		err := op()
		var de *driverError
		if !errors.As(err, &de) || de.code != 42 {
			t.Errorf("%s: error %v does not reach the driver's error", name, err)
		}
		if err == nil || !strings.HasPrefix(err.Error(), "sqlsession: "+name) {
			t.Errorf("%s: error %q does not name the operation", name, err)
		}
		if errors.Is(err, session.ErrConflict) || errors.Is(err, context.Canceled) {
			t.Errorf("%s: error matches a sentinel it should not: %v", name, err)
		}
	}
}

// A done context is returned before the database is accessed; an invalid
// item is rejected before it too.
func TestNoDatabaseAccessForRejectedCalls(t *testing.T) {
	c := &failingConnector{}
	store := newFailingStore(t, c)
	sess, _ := store.Session("c")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := sess.Load(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("Load: %v", err)
	}
	if _, err := sess.Append(ctx, 0, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("Append: %v", err)
	}
	if err := sess.Clear(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("Clear: %v", err)
	}
	if _, _, err := sess.PopItem(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("PopItem: %v", err)
	}
	if err := store.CreateSchema(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("CreateSchema: %v", err)
	}
	_, err := sess.Append(context.Background(), 0, []items.Item{{Kind: items.ItemToolCall}})
	if !errors.Is(err, session.ErrInvalidHistory) {
		t.Errorf("malformed item: %v, want session.ErrInvalidHistory", err)
	}
	if n := c.connects.Load(); n != 0 {
		t.Errorf("%d database accesses, want none", n)
	}
}

// When the context ends while the driver is failing, the error matches both
// the context's error and the driver's.
func TestContextErrorAndDriverErrorBothMatch(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	c := &failingConnector{hook: cancel}
	store := newFailingStore(t, c)
	sess, _ := store.Session("c")
	_, err := sess.Load(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Load error %v does not match context.Canceled", err)
	}
	if de := new(driverError); !errors.As(err, &de) {
		t.Errorf("Load error %v lost the driver's error", err)
	}
}

// The Store and its Sessions are used from many goroutines; run with -race.
func TestConcurrentUseOfStoreAndSessions(t *testing.T) {
	c := &failingConnector{}
	store := newFailingStore(t, c)
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id := []string{"a", "b"}[i%2]
			sess, err := store.Session(id)
			if err != nil || sess.ID() != id {
				t.Errorf("Session(%q) = %v, %v", id, sess, err)
				return
			}
			if _, err := sess.Load(context.Background()); err == nil {
				t.Error("Load on a failing database succeeded")
			}
			_ = store.CreateSchema(context.Background())
		}()
	}
	wg.Wait()
}
