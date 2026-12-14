package sqlsession

import (
	"database/sql"
	"errors"
	"strings"
	"testing"
)

// db returns a *sql.DB that is never used: sql.Open with an unregistered
// driver fails, so build one without a driver lookup.
func testDB(t *testing.T) *sql.DB {
	t.Helper()
	return sql.OpenDB(noConnector{})
}

func TestNewStoreValidation(t *testing.T) {
	db := testDB(t)
	cases := map[string]struct {
		db      *sql.DB
		dialect Dialect
		opts    []Option
	}{
		"nil db":          {nil, SQLite, nil},
		"zero dialect":    {db, Dialect{}, nil},
		"nil option":      {db, SQLite, []Option{nil}},
		"empty prefix":    {db, SQLite, []Option{WithTablePrefix("")}},
		"uppercase":       {db, SQLite, []Option{WithTablePrefix("Chat_")}},
		"leading digit":   {db, SQLite, []Option{WithTablePrefix("1chat")}},
		"quote":           {db, SQLite, []Option{WithTablePrefix(`chat"`)}},
		"space":           {db, SQLite, []Option{WithTablePrefix("chat x")}},
		"semicolon":       {db, Postgres, []Option{WithTablePrefix("chat;drop")}},
		"33 characters":   {db, Postgres, []Option{WithTablePrefix("a" + strings.Repeat("b", 32))}},
		"non-ascii":       {db, Postgres, []Option{WithTablePrefix("chät")}},
		"dash":            {db, Postgres, []Option{WithTablePrefix("chat-")}},
		"trailing period": {db, Postgres, []Option{WithTablePrefix("chat.")}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			s, err := NewStore(tc.db, tc.dialect, tc.opts...)
			if !errors.Is(err, ErrInvalidStore) || s != nil {
				t.Fatalf("NewStore = %v, %v; want ErrInvalidStore", s, err)
			}
		})
	}
	for _, p := range []string{"a", "chat_", "a" + strings.Repeat("b", 31), "x1_2"} {
		if _, err := NewStore(db, Postgres, WithTablePrefix(p)); err != nil {
			t.Errorf("prefix %q: %v", p, err)
		}
	}
}

func TestSessionIDValidation(t *testing.T) {
	s, err := NewStore(testDB(t), SQLite)
	if err != nil {
		t.Fatal(err)
	}
	for name, id := range map[string]string{
		"empty":     "",
		"256 bytes": strings.Repeat("x", 256),
		"bad utf-8": "a\xffb",
		"nul":       "a\x00b",
	} {
		if sess, err := s.Session(id); !errors.Is(err, ErrInvalidStore) || sess != nil {
			t.Errorf("%s: Session = %v, %v; want ErrInvalidStore", name, sess, err)
		}
	}
	for _, id := range []string{"x", strings.Repeat("é", 127), "user:42/conv 7"} {
		sess, err := s.Session(id)
		if err != nil {
			t.Fatalf("Session(%q): %v", id, err)
		}
		if sess.ID() != id {
			t.Errorf("ID() = %q, want %q", sess.ID(), id)
		}
	}
}

func TestRenderedQueries(t *testing.T) {
	pg := renderQueries(Postgres, "chat_")
	if want := `INSERT INTO chat_session_items (session_id, seq, data) VALUES ($1, $2, $3)`; pg.insertItem != want {
		t.Errorf("postgres insertItem = %q, want %q", pg.insertItem, want)
	}
	if want := `UPDATE chat_sessions SET version = $1 WHERE id = $2`; pg.setVersion != want {
		t.Errorf("postgres setVersion = %q", pg.setVersion)
	}
	lite := renderQueries(SQLite, "agents_")
	if want := `DELETE FROM agents_session_items WHERE session_id = ? AND seq = ?`; lite.deleteItem != want {
		t.Errorf("sqlite deleteItem = %q", lite.deleteItem)
	}
	if want := `INSERT INTO agents_sessions (id, version) VALUES (?, 0) ON CONFLICT (id) DO UPDATE SET version = agents_sessions.version RETURNING version`; lite.lock != want {
		t.Errorf("sqlite lock = %q", lite.lock)
	}
	for _, tc := range []struct {
		q        queries
		numbered bool
	}{{pg, true}, {lite, false}} {
		q := tc.q
		all := append([]string{q.load, q.lock, q.maxSeq, q.insertItem, q.setVersion, q.deleteItems, q.lastItem, q.deleteItem}, q.schema...)
		for _, text := range all {
			if strings.Contains(text, "{") {
				t.Errorf("unrendered template in %q", text)
			}
			if tc.numbered && strings.Contains(text, "?") || !tc.numbered && strings.Contains(text, "$") {
				t.Errorf("wrong placeholder style in %q", text)
			}
		}
	}
}
