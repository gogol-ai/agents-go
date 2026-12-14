package sqlsession_test

import (
	"context"
	"database/sql"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/sqlsession"
)

// The application opens the database with its own driver, for example
// _ "github.com/jackc/pgx/v5/stdlib" for PostgreSQL or
// _ "modernc.org/sqlite" for SQLite, creates the schema once, and passes a
// conversation's Session to runner.WithSession.
func Example() {
	ctx := context.Background()
	run := func(db *sql.DB, r *runner.Runner, ag *agent.Agent) {
		store, err := sqlsession.NewStore(db, sqlsession.Postgres)
		if err != nil {
			log.Fatal(err)
		}
		if err := store.CreateSchema(ctx); err != nil {
			log.Fatal(err)
		}
		sess, err := store.Session("user-42/support")
		if err != nil {
			log.Fatal(err)
		}
		if _, err := r.Run(ctx, ag, items.UserMessage("Hello"), runner.WithSession(sess)); err != nil {
			log.Fatal(err)
		}
		// A later Run, possibly in another process, continues the same
		// conversation through a Session with the same ID.
		if _, err := r.Run(ctx, ag, items.UserMessage("What did I say?"), runner.WithSession(sess)); err != nil {
			log.Fatal(err)
		}
	}
	_ = run
}
