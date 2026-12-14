package drivertest

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	_ "github.com/jackc/pgx/v5/stdlib"
	_ "modernc.org/sqlite"

	"github.com/gogol-ai/agents-go/sqlsession"
)

// postgresEnv names the environment variable with the PostgreSQL DSN. The
// PostgreSQL backend is skipped when it is unset.
const postgresEnv = "SQLSESSION_POSTGRES_DSN"

var bg = context.Background()

// backend is one database a test runs against.
type backend struct {
	name    string
	dialect sqlsession.Dialect
	// open returns a database for the test, and a table prefix nobody else
	// uses in it. Tables are dropped when the test ends.
	open func(t *testing.T) (*sql.DB, string)
}

func backends() []backend {
	return []backend{
		{name: "sqlite", dialect: sqlsession.SQLite, open: openSQLite},
		{name: "postgres", dialect: sqlsession.Postgres, open: openPostgres},
	}
}

// forEach runs f once per backend as a subtest.
func forEach(t *testing.T, f func(t *testing.T, b backend)) {
	for _, b := range backends() {
		t.Run(b.name, func(t *testing.T) { f(t, b) })
	}
}

// openSQLite opens a new file database with the settings the package
// documentation recommends.
func openSQLite(t *testing.T) (*sql.DB, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "sessions.db")
	db, err := sql.Open("sqlite", "file:"+path+
		"?_pragma=busy_timeout(10000)&_pragma=journal_mode(WAL)&_pragma=foreign_keys(1)")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db, "t" + randomHex(t) + "_"
}

// openPostgres connects to the DSN in SQLSESSION_POSTGRES_DSN and drops the
// test's tables at the end.
func openPostgres(t *testing.T) (*sql.DB, string) {
	t.Helper()
	dsn := os.Getenv(postgresEnv)
	if dsn == "" {
		t.Skipf("%s is not set", postgresEnv)
	}
	db, err := sql.Open("pgx", dsn)
	if err != nil {
		t.Fatal(err)
	}
	prefix := "t" + randomHex(t) + "_"
	t.Cleanup(func() {
		_, _ = db.Exec(`DROP TABLE IF EXISTS ` + prefix + `session_items, ` + prefix + `sessions`)
		_ = db.Close()
	})
	return db, prefix
}

func randomHex(t *testing.T) string {
	t.Helper()
	b := make([]byte, 6)
	if _, err := rand.Read(b); err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(b)
}

// newStore opens b, builds a Store with a fresh prefix, and creates its
// schema.
func newStore(t *testing.T, b backend) (*sqlsession.Store, *sql.DB, string) {
	t.Helper()
	db, prefix := b.open(t)
	store := mustStore(t, db, b.dialect, prefix)
	if err := store.CreateSchema(bg); err != nil {
		t.Fatalf("CreateSchema: %v", err)
	}
	return store, db, prefix
}

func mustStore(t *testing.T, db *sql.DB, d sqlsession.Dialect, prefix string) *sqlsession.Store {
	t.Helper()
	store, err := sqlsession.NewStore(db, d, sqlsession.WithTablePrefix(prefix))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	return store
}

func mustSession(t *testing.T, store *sqlsession.Store, id string) *sqlsession.Session {
	t.Helper()
	s, err := store.Session(id)
	if err != nil {
		t.Fatalf("Session(%q): %v", id, err)
	}
	return s
}

// newID returns a conversation ID no other test uses.
func newID(t *testing.T) string { return "conv-" + randomHex(t) }
