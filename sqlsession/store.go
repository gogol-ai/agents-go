package sqlsession

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ErrInvalidStore reports an invalid store configuration or conversation ID.
var ErrInvalidStore = errors.New("sqlsession: invalid store configuration")

// Dialect selects the SQL dialect of a [Store]. Use [Postgres] or [SQLite];
// the zero Dialect is invalid. A Dialect is an immutable value, safe to share
// and to copy.
type Dialect struct {
	name string
	// numbered reports whether placeholders are $1, $2, ... instead of ?.
	numbered bool
}

var (
	// Postgres is the PostgreSQL dialect, for drivers such as
	// github.com/jackc/pgx/v5/stdlib or github.com/lib/pq.
	Postgres = Dialect{name: "postgres", numbered: true}
	// SQLite is the SQLite dialect (SQLite 3.35 or later), for drivers such
	// as modernc.org/sqlite or github.com/mattn/go-sqlite3.
	SQLite = Dialect{name: "sqlite"}
)

// String returns the dialect's name.
func (d Dialect) String() string { return d.name }

// DefaultTablePrefix is the table-name prefix of a [Store] built without
// [WithTablePrefix].
const DefaultTablePrefix = "agents_"

// Option configures a [Store]. A nil Option is an error from [NewStore].
type Option func(*config) error

type config struct {
	prefix string
}

var prefixPattern = regexp.MustCompile(`^[a-z][a-z0-9_]{0,31}$`)

// WithTablePrefix sets the prefix of the store's table names, which are
// <prefix>sessions and <prefix>session_items. The prefix must be 1 to 32
// characters: a lowercase ASCII letter followed by lowercase ASCII letters,
// digits, and underscores; an invalid prefix makes [NewStore] fail with an
// error that matches [ErrInvalidStore]. Stores with different prefixes over
// one database are independent.
func WithTablePrefix(prefix string) Option {
	return func(c *config) error {
		if !prefixPattern.MatchString(prefix) {
			return fmt.Errorf("%w: table prefix must match %s", ErrInvalidStore, prefixPattern)
		}
		c.prefix = prefix
		return nil
	}
}

// Store keeps the conversations of one pair of tables in a database. It is
// immutable and concurrent-safe; its zero value is not usable (use
// [NewStore]). It does not own db: the
// application opens it, configures it, and closes it when no Session of
// the store is used anymore.
type Store struct {
	db      *sql.DB
	dialect Dialect
	q       queries
}

// queries are the store's statements, rendered once for its dialect and
// tables. Table names are the only text spliced into them.
type queries struct {
	schema      []string
	load        string
	lock        string
	maxSeq      string
	insertItem  string
	setVersion  string
	deleteItems string
	lastItem    string
	deleteItem  string
}

// NewStore returns a Store over db in the given dialect. It does not access
// the database; call [Store.CreateSchema] once to create the tables. A nil
// db, a zero dialect, a nil option and an invalid option value are errors
// that match [ErrInvalidStore]. The Store keeps db and nothing else of its
// arguments.
func NewStore(db *sql.DB, dialect Dialect, opts ...Option) (*Store, error) {
	if db == nil {
		return nil, fmt.Errorf("%w: nil *sql.DB", ErrInvalidStore)
	}
	if dialect.name == "" {
		return nil, fmt.Errorf("%w: zero Dialect, use Postgres or SQLite", ErrInvalidStore)
	}
	cfg := config{prefix: DefaultTablePrefix}
	for _, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("%w: nil Option", ErrInvalidStore)
		}
		if err := opt(&cfg); err != nil {
			return nil, err
		}
	}
	return &Store{db: db, dialect: dialect, q: renderQueries(dialect, cfg.prefix)}, nil
}

func renderQueries(d Dialect, prefix string) queries {
	s, i := prefix+"sessions", prefix+"session_items"
	r := strings.NewReplacer("{S}", s, "{I}", i)
	q := func(text string) string {
		text = r.Replace(text)
		if !d.numbered {
			return text
		}
		var b strings.Builder
		n := 0
		for _, c := range text {
			if c == '?' {
				n++
				b.WriteString("$" + strconv.Itoa(n))
				continue
			}
			b.WriteRune(c)
		}
		return b.String()
	}
	return queries{
		schema: []string{
			q(`CREATE TABLE IF NOT EXISTS {S} (id TEXT PRIMARY KEY, version BIGINT NOT NULL)`),
			q(`CREATE TABLE IF NOT EXISTS {I} (` +
				`session_id TEXT NOT NULL REFERENCES {S} (id) ON DELETE CASCADE, ` +
				`seq BIGINT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (session_id, seq))`),
		},
		load: q(`SELECT s.version, i.data FROM {S} s LEFT JOIN {I} i ON i.session_id = s.id ` +
			`WHERE s.id = ? ORDER BY i.seq`),
		lock: q(`INSERT INTO {S} (id, version) VALUES (?, 0) ` +
			`ON CONFLICT (id) DO UPDATE SET version = {S}.version RETURNING version`),
		maxSeq:      q(`SELECT COALESCE(MAX(seq), 0) FROM {I} WHERE session_id = ?`),
		insertItem:  q(`INSERT INTO {I} (session_id, seq, data) VALUES (?, ?, ?)`),
		setVersion:  q(`UPDATE {S} SET version = ? WHERE id = ?`),
		deleteItems: q(`DELETE FROM {I} WHERE session_id = ?`),
		lastItem:    q(`SELECT seq, data FROM {I} WHERE session_id = ? ORDER BY seq DESC LIMIT 1`),
		deleteItem:  q(`DELETE FROM {I} WHERE session_id = ? AND seq = ?`),
	}
}

// CreateSchema creates the store's tables if they do not exist, in one
// transaction. Calling it again after it returned changes nothing. It is not
// safe to call concurrently on an empty database (PostgreSQL can fail one
// call with a catalog conflict): run it before the application starts
// serving, or serialize the calls. Session operations never create or alter the
// schema; before CreateSchema they fail with the database's error. It
// returns the context's error without accessing the database when ctx is
// done; database errors are wrapped around the driver's error.
func (s *Store) CreateSchema(ctx context.Context) error {
	const op = "create schema"
	if err := ctx.Err(); err != nil {
		return err
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return wrap(ctx, op, err)
	}
	defer func() { _ = tx.Rollback() }()
	for _, stmt := range s.q.schema {
		if _, err := tx.ExecContext(ctx, stmt); err != nil {
			return wrap(ctx, op, err)
		}
	}
	if err := tx.Commit(); err != nil {
		return wrap(ctx, op, err)
	}
	return nil
}

// maxIDBytes bounds a conversation ID.
const maxIDBytes = 255

// Session returns the Session of the conversation id. Sessions for the same
// id share one history, also across Store values and processes. The id must
// be 1 to 255 bytes of valid UTF-8 without NUL bytes; it is checked without
// database access, and an invalid id gives a nil Session and an error that
// matches [ErrInvalidStore]. The Session holds no resource: it may be
// created per request and dropped.
func (s *Store) Session(id string) (*Session, error) {
	switch {
	case id == "":
		return nil, fmt.Errorf("%w: empty conversation ID", ErrInvalidStore)
	case len(id) > maxIDBytes:
		return nil, fmt.Errorf("%w: conversation ID longer than %d bytes", ErrInvalidStore, maxIDBytes)
	case !utf8.ValidString(id):
		return nil, fmt.Errorf("%w: conversation ID is not valid UTF-8", ErrInvalidStore)
	case strings.IndexByte(id, 0) >= 0:
		return nil, fmt.Errorf("%w: conversation ID contains a NUL byte", ErrInvalidStore)
	}
	return &Session{store: s, id: id}, nil
}

// wrap returns a storage error for op. When ctx is done the error also
// matches ctx.Err(), because drivers report cancellation in their own types.
func wrap(ctx context.Context, op string, err error) error {
	if cerr := ctx.Err(); cerr != nil && !errors.Is(err, cerr) {
		return fmt.Errorf("sqlsession: %s: %w: %w", op, cerr, err)
	}
	return fmt.Errorf("sqlsession: %s: %w", op, err)
}
