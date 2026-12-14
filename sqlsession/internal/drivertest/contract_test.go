package drivertest

import (
	"testing"

	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/sessiontest"
)

// TestContract runs the Session contract kit on both dialects, with a fresh
// conversation in one shared database per factory call.
func TestContract(t *testing.T) {
	forEach(t, func(t *testing.T, b backend) {
		store, _, _ := newStore(t, b)
		sessiontest.Run(t, func(t *testing.T) session.Session {
			return mustSession(t, store, newID(t))
		})
	})
}
