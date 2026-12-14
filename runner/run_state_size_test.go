package runner

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/tool"
)

// TestRunStateSizeLimitIsSymmetric checks that the limit MarshalJSON
// enforces is the one UnmarshalJSON enforces, at the exact boundary: a state
// that marshals under a limit also loads under it.
func TestRunStateSizeLimitIsSymmetric(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	st := pausedRun(t, r, ag).State

	data, err := st.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	n := len(data)

	exact, err := st.marshalLimited(n)
	if err != nil || len(exact) != n {
		t.Fatalf("marshal at the limit: %d bytes, %v", len(exact), err)
	}
	var loaded RunState
	if err := loaded.unmarshalLimited(exact, n); err != nil {
		t.Fatalf("load at the limit: %v", err)
	}
	if got := loaded.Pending(); len(got) != 1 || got[0].CallID != "c1" {
		t.Fatalf("pending after load = %+v", got)
	}

	_, err = st.marshalLimited(n - 1)
	if !errors.Is(err, ErrRunStateTooLarge) || errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("marshal over the limit: %v (want ErrRunStateTooLarge only)", err)
	}
	if err := loaded.unmarshalLimited(exact, n-1); !errors.Is(err, ErrRunStateTooLarge) || !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("load over the limit: %v (want both sentinels)", err)
	}

	// A failed marshal leaves the state usable: it marshals again.
	if _, err := json.Marshal(st); err != nil {
		t.Fatalf("marshal after a refused one: %v", err)
	}
}

// TestRunStateUnmarshalRejectsDataOverMaxRunStateBytes checks the public
// limit without building a real state: only the length is inspected first.
func TestRunStateUnmarshalRejectsDataOverMaxRunStateBytes(t *testing.T) {
	if testing.Short() {
		t.Skip("allocates MaxRunStateBytes")
	}
	var st RunState
	err := st.UnmarshalJSON(make([]byte, MaxRunStateBytes+1))
	if !errors.Is(err, ErrRunStateTooLarge) || !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("err = %v", err)
	}
}
