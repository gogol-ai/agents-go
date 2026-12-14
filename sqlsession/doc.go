// Package sqlsession stores [session.Session] conversations in PostgreSQL or
// SQLite.
//
// It uses only database/sql. The application imports a driver, opens the
// *sql.DB, configures its pool, and closes it; a [Store] never does. For
// example, with PostgreSQL through pgx:
//
//	import _ "github.com/jackc/pgx/v5/stdlib"
//
//	db, err := sql.Open("pgx", dsn)
//	...
//	store, err := sqlsession.NewStore(db, sqlsession.Postgres)
//	...
//	if err := store.CreateSchema(ctx); err != nil { ... } // once, at start-up
//	session, err := store.Session("user-42/support")
//	...
//	result, err := r.Run(ctx, ag, items.UserMessage("Hello"), runner.WithSession(session))
//
// Every [session.Session] meets the whole Session contract, including
// [session.ItemRemover], and passes the sessiontest kit. Sessions of
// one conversation ID share one history across Store values and processes.
//
// # Schema
//
// [Store.CreateSchema] creates two tables (names shown with the default
// prefix, see [WithTablePrefix]):
//
//	CREATE TABLE agents_sessions (id TEXT PRIMARY KEY, version BIGINT NOT NULL);
//	CREATE TABLE agents_session_items (
//	    session_id TEXT NOT NULL REFERENCES agents_sessions (id) ON DELETE CASCADE,
//	    seq        BIGINT NOT NULL,
//	    data       TEXT NOT NULL,           -- session.EncodeItem
//	    PRIMARY KEY (session_id, seq));
//
// Applications that manage their schema with a migration tool can run the
// same statements there instead. Clearing a conversation keeps its row, so
// its version never repeats. Deleting the row outside the SDK deletes the
// conversation: its items go with it (in SQLite only when foreign keys are
// enabled), and its version starts again from 0.
//
// # Concurrency
//
// Every write is one transaction whose first statement locks the
// conversation's row, so concurrent writers, in one process or several,
// are ordered by the database, and a stale append fails with
// [session.ErrConflict]. A load is a single statement and always sees
// one committed state. The store never retries: busy or serialization
// errors from the driver are returned as they are.
//
// # SQLite
//
// SQLite 3.35 or later is required. Concurrent writers need a busy timeout,
// or SQLite fails them at once with SQLITE_BUSY; WAL mode lets loads run
// next to a writer. With modernc.org/sqlite, for example:
//
//	db, err := sql.Open("sqlite", "file:chat.db?_pragma=busy_timeout(10000)&_pragma=journal_mode(WAL)&_pragma=foreign_keys(1)")
//
// With github.com/mattn/go-sqlite3 the equivalent parameters are
// _busy_timeout=10000, _journal_mode=WAL, and _foreign_keys=1.
//
// # Errors
//
// Malformed items are rejected with [session.ErrInvalidHistory] before
// the database is accessed, and stored data that does not decode fails Load
// and PopItem with the same error, naming the item position only. Storage
// errors are wrapped with the operation's name and keep the driver's error
// for [errors.As]; when the context is done they also match its error.
//
// # Contracts
//
// Ownership. Append encodes every item before it touches the database and
// keeps nothing of the items or of the slice afterwards, so the caller may
// reuse or modify them, nested pointers, slices and json.RawMessage values
// included, as soon as the call returns. Load decodes a new history from the
// database on every call: the items, with everything reachable from them,
// belong to the caller, and no two calls share memory. The conversation ID is
// an immutable string.
//
// Concurrency. [Store], [Dialect] and [Option] values are immutable; a Store
// and every [Session] of it are concurrent-safe, and the database serializes
// writers (see above). Several Sessions for one ID, in one process or in
// several, are equivalent. The database/sql handle must itself be used as
// database/sql allows, which is concurrently.
//
// Zero values and nil. The zero [Dialect] is invalid and the zero Store and
// Session are not usable: build a Store with [NewStore] and a Session with
// [Store.Session]. A nil *sql.DB, a nil [Option], or a zero Dialect is an
// error from NewStore, never a panic. [Postgres] and [SQLite] are values to
// be used, not reassigned.
//
// Errors. [NewStore], [WithTablePrefix] and [Store.Session] return errors
// that match [ErrInvalidStore]. A stale version matches [session.ErrConflict];
// a malformed item matches [session.ErrInvalidHistory]; a database failure
// is wrapped around the driver's error, reachable with [errors.Is] and
// [errors.As] (for example to detect a unique-violation or busy error); a
// done context matches its error ([context.Canceled],
// [context.DeadlineExceeded]).
//
// Lifecycle and cancellation. A Store and its Sessions create and hold no
// resource: there is nothing to close, they start no goroutines, and the
// application closes the *sql.DB only when no Session is in use anymore.
// Every method returns the context's error without accessing the database
// when ctx is already done, and passes ctx to the driver otherwise; a write
// is one transaction that is rolled back when the call fails or is cancelled
// before the commit. A cancellation during the commit leaves the outcome
// unknown, which the error says: Load and compare the version.
package sqlsession
