package sqlsession

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"math"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// Session is the [session.Session] of one conversation in a [Store]. It also
// implements [session.ItemRemover]. It is safe for concurrent use, also
// together with Sessions of the same conversation in other processes:
// every write is one transaction that locks the conversation's row first.
// It is created by [Store.Session], its zero value is not usable, it holds
// no resource and needs no Close, and it never closes the database.
// Items passed to Append and returned by Load are never shared with the
// Session or with other calls: both directions are copies, with everything
// reachable from the items.
type Session struct {
	store *Store
	id    string
}

var (
	_ session.Session     = (*Session)(nil)
	_ session.ItemRemover = (*Session)(nil)
)

// ID returns the conversation ID. It is immutable and the same for every
// Session of the conversation.
func (s *Session) ID() string { return s.id }

// Load implements [session.Session]. It reads the version and the items in
// one statement, so they always belong to one committed state. A
// conversation that was never written has no items and version 0. The
// history is built anew for the caller. A stored item that does not decode
// fails with an error that matches [session.ErrInvalidHistory]; a done
// context returns its error before the database is accessed.
func (s *Session) Load(ctx context.Context) (session.History, error) {
	const op = "load"
	if err := ctx.Err(); err != nil {
		return session.History{}, err
	}
	rows, err := s.store.db.QueryContext(ctx, s.store.q.load, s.id)
	if err != nil {
		return session.History{}, wrap(ctx, op, err)
	}
	defer func() { _ = rows.Close() }()
	var (
		h       session.History
		version int64
		data    sql.NullString
	)
	for rows.Next() {
		if err := rows.Scan(&version, &data); err != nil {
			return session.History{}, wrap(ctx, op, err)
		}
		h.Version = session.Version(version)
		if !data.Valid {
			continue // the conversation exists and holds no items
		}
		it, err := session.DecodeItem([]byte(data.String))
		if err != nil {
			return session.History{}, fmt.Errorf("sqlsession: %s: item %d: %w", op, len(h.Items), err)
		}
		h.Items = append(h.Items, it)
	}
	if err := rows.Err(); err != nil {
		return session.History{}, wrap(ctx, op, err)
	}
	return h, nil
}

// Append implements [session.Session]. Items with missing or unrelated fields
// for their kind are rejected with [session.ErrInvalidHistory] before
// the database is accessed. A stale expected version fails with an error
// that matches [session.ErrConflict] and changes nothing; an empty list
// changes nothing and returns expected after the same check. The items are
// encoded before the database is accessed and not retained.
func (s *Session) Append(ctx context.Context, expected session.Version, list []items.Item) (session.Version, error) {
	const op = "append"
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	rows := make([]string, len(list))
	for i, it := range list {
		data, err := session.EncodeItem(it)
		if err != nil {
			return 0, fmt.Errorf("sqlsession: %s: item %d: %w", op, i, err)
		}
		rows[i] = string(data)
	}
	var out session.Version
	err := s.write(ctx, op, func(tx *sql.Tx, version int64) (bool, error) {
		if session.Version(version) != expected {
			return false, fmt.Errorf("sqlsession: %w: expected version %d, current version %d",
				session.ErrConflict, expected, version)
		}
		out = session.Version(version)
		if len(rows) == 0 {
			return false, nil
		}
		var seq int64
		if err := tx.QueryRowContext(ctx, s.store.q.maxSeq, s.id).Scan(&seq); err != nil {
			return false, wrap(ctx, op, err)
		}
		for _, data := range rows {
			seq++
			if _, err := tx.ExecContext(ctx, s.store.q.insertItem, s.id, seq, data); err != nil {
				return false, wrap(ctx, op, err)
			}
		}
		next, err := s.bump(ctx, op, tx, version)
		out = next
		return err == nil, err
	})
	if err != nil {
		return 0, err
	}
	return out, nil
}

// Clear implements [session.Session]. The conversation's row is kept, so its
// version keeps increasing. Clearing an empty conversation succeeds.
func (s *Session) Clear(ctx context.Context) error {
	const op = "clear"
	if err := ctx.Err(); err != nil {
		return err
	}
	return s.write(ctx, op, func(tx *sql.Tx, version int64) (bool, error) {
		if _, err := tx.ExecContext(ctx, s.store.q.deleteItems, s.id); err != nil {
			return false, wrap(ctx, op, err)
		}
		_, err := s.bump(ctx, op, tx, version)
		return err == nil, err
	})
}

// PopItem implements [session.ItemRemover]: it removes and returns the last
// item, which belongs to the caller, or reports false for an empty
// conversation.
func (s *Session) PopItem(ctx context.Context) (items.Item, bool, error) {
	const op = "pop item"
	if err := ctx.Err(); err != nil {
		return items.Item{}, false, err
	}
	var (
		item  items.Item
		found bool
	)
	err := s.write(ctx, op, func(tx *sql.Tx, version int64) (bool, error) {
		var (
			seq  int64
			data string
		)
		err := tx.QueryRowContext(ctx, s.store.q.lastItem, s.id).Scan(&seq, &data)
		if errors.Is(err, sql.ErrNoRows) {
			return false, nil
		}
		if err != nil {
			return false, wrap(ctx, op, err)
		}
		it, err := session.DecodeItem([]byte(data))
		if err != nil {
			return false, fmt.Errorf("sqlsession: %s: last item: %w", op, err)
		}
		if _, err := tx.ExecContext(ctx, s.store.q.deleteItem, s.id, seq); err != nil {
			return false, wrap(ctx, op, err)
		}
		if _, err := s.bump(ctx, op, tx, version); err != nil {
			return false, err
		}
		item, found = it, true
		return true, nil
	})
	if err != nil {
		return items.Item{}, false, err
	}
	return item, found, nil
}

// write runs fn in a transaction that first locks the conversation's row,
// creating it at version 0 if needed, and passes fn the current version.
// The transaction commits only when fn reports a change; otherwise it rolls
// back, which also removes a row the lock just created.
func (s *Session) write(ctx context.Context, op string, fn func(tx *sql.Tx, version int64) (bool, error)) error {
	tx, err := s.store.db.BeginTx(ctx, nil)
	if err != nil {
		return wrap(ctx, op, err)
	}
	defer func() { _ = tx.Rollback() }()
	var version int64
	if err := tx.QueryRowContext(ctx, s.store.q.lock, s.id).Scan(&version); err != nil {
		return wrap(ctx, op, err)
	}
	changed, err := fn(tx, version)
	if err != nil || !changed {
		return err
	}
	if err := tx.Commit(); err != nil {
		return wrap(ctx, op+": commit (outcome unknown, Load to compare the version)", err)
	}
	return nil
}

// bump advances the conversation's version from version.
func (s *Session) bump(ctx context.Context, op string, tx *sql.Tx, version int64) (session.Version, error) {
	if version == math.MaxInt64 {
		return 0, fmt.Errorf("sqlsession: %s: version exhausted", op)
	}
	if _, err := tx.ExecContext(ctx, s.store.q.setVersion, version+1, s.id); err != nil {
		return 0, wrap(ctx, op, err)
	}
	return session.Version(version + 1), nil
}
