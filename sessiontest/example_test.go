package sessiontest_test

import (
	"testing"

	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/sessiontest"
)

// Run the contract checks against your own Session implementation from a
// test. The factory returns an empty Session for a new conversation; here it
// is the in-memory one.
func ExampleRun() {
	var t *testing.T // supplied by the test function in real code
	_ = func() {
		sessiontest.Run(t, func(t *testing.T) session.Session {
			return session.NewMemory() // replace with your store, cleaned up via t.Cleanup
		})
	}
}
