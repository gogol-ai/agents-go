package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/tool"
)

// A JSON object that repeats a key must never reach a handler, a callback
// or a structured result: the schema validator sees the last value, while
// encoding/json decodes a repeated object into the same struct again.

type dupConfig struct {
	Danger bool `json:"danger,omitempty"`
	Safe   bool `json:"safe,omitempty"`
}

type dupArgs struct {
	Config dupConfig `json:"config"`
}

// dupSchema forbids danger: true.
const dupSchema = `{"type":"object","properties":{"config":{"type":"object",` +
	`"properties":{"danger":{"const":false},"safe":{"type":"boolean"}},"additionalProperties":false}},` +
	`"required":["config"],"additionalProperties":false}`

// dupBypass passes dupSchema by its last "config" and would decode to
// Danger: true.
const dupBypass = `{"config":{"danger":true},"config":{"safe":true}}`

var argumentModes = map[string][]Option{
	"fail":         nil,
	"return error": {returnArguments},
}

// checkDupCause checks that a cause names the repetition and no value.
func checkDupCause(t *testing.T, err error) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), "repeated") || strings.Contains(err.Error(), "true") {
		t.Errorf("cause = %v", err)
	}
}

func TestDuplicateKeysFunctionTool(t *testing.T) {
	for mode, opts := range argumentModes {
		t.Run(mode, func(t *testing.T) {
			var ran atomic.Int32
			fn, err := tool.FunctionOf("set", "set config", json.RawMessage(dupSchema),
				func(_ context.Context, in dupArgs) (string, error) {
					ran.Add(1)
					if in.Config.Danger {
						t.Error("handler received danger: true")
					}
					return "ok", nil
				})
			if err != nil {
				t.Fatal(err)
			}
			a := mustAgent(t, "A", agent.WithModel("m"), agent.WithTools(fn))
			fake := faketest.New(calls(call("1", "set", dupBypass)), text("done"))
			res, err := runWith(t, fake, a, "hi", opts...)
			if ran.Load() != 0 {
				t.Fatalf("handler ran %d times", ran.Load())
			}
			if opts == nil {
				var ae *tool.ArgumentsError
				if !errors.As(err, &ae) || ae.Reason != tool.ArgumentsInvalidJSON {
					t.Fatalf("err = %v, want an invalid-JSON ArgumentsError", err)
				}
				checkDupCause(t, ae.Err)
				return
			}
			if err != nil || res.FinalOutput != "done" {
				t.Fatalf("res = %v, err = %v", res, err)
			}
			got := notFoundResults(t, fake)
			if len(got) != 1 || !got[0].IsError || !strings.Contains(got[0].Output, "invalid JSON") {
				t.Fatalf("results %+v", got)
			}
			if strings.Contains(got[0].Output, "true") {
				t.Errorf("result repeats argument values: %s", got[0].Output)
			}
		})
	}
}

func TestDuplicateKeysAgentTool(t *testing.T) {
	for mode, opts := range argumentModes {
		t.Run(mode, func(t *testing.T) {
			child := mustAgent(t, "C", agent.WithModel("c"))
			a := mustAgent(t, "A", agent.WithModel("m"),
				agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
			fake := faketest.New(calls(call("1", "ask", `{"input":"benign","input":"other"}`)), text("done"))
			res, err := runWith(t, fake, a, "hi", opts...)
			if n := len(requestsFor(fake, "c")); n != 0 {
				t.Fatalf("child ran %d times", n)
			}
			if opts == nil {
				var ae *tool.ArgumentsError
				if !errors.As(err, &ae) || ae.Reason != tool.ArgumentsInvalidJSON {
					t.Fatalf("err = %v, want an invalid-JSON ArgumentsError", err)
				}
				checkDupCause(t, ae.Err)
				return
			}
			if err != nil || res.FinalOutput != "done" {
				t.Fatalf("res = %v, err = %v", res, err)
			}
			if got := notFoundResults(t, fake); len(got) != 1 || !got[0].IsError {
				t.Fatalf("results %+v", got)
			}
		})
	}
}

// A handoff's arguments are not tool arguments: a rejected input fails the
// Run in both modes.
func TestDuplicateKeysHandoffInput(t *testing.T) {
	for mode, opts := range argumentModes {
		t.Run(mode, func(t *testing.T) {
			var called atomic.Int32
			opt := agent.WithHandoffInputOf(json.RawMessage(dupSchema),
				func(_ context.Context, _ agent.HandoffCallbackInput, in dupArgs) error {
					called.Add(1)
					return nil
				})
			dest := mustAgent(t, "Dest", agent.WithModel("dest"))
			src := mustAgent(t, "Src", agent.WithModel("src"), agent.WithHandoffs(agent.HandoffTo(dest, opt)))
			fake := faketest.New(calls(call("1", "transfer_to_dest", dupBypass)), text("done"))
			_, err := runWith(t, fake, src, "hi", opts...)
			if !errors.Is(err, agent.ErrInvalidHandoff) {
				t.Fatalf("err = %v, want ErrInvalidHandoff", err)
			}
			if called.Load() != 0 || len(requestsFor(fake, "dest")) != 0 {
				t.Fatalf("callback ran %d times, destination requests %d", called.Load(), len(requestsFor(fake, "dest")))
			}
			if strings.Contains(err.Error(), "true") {
				t.Errorf("error repeats argument values: %v", err)
			}
		})
	}
}

// A structured answer is not tool arguments either: it is rejected as
// invalid JSON in both modes.
func TestDuplicateKeysStructuredOutput(t *testing.T) {
	for mode, opts := range argumentModes {
		t.Run(mode, func(t *testing.T) {
			ot, err := output.TypeOf[dupArgs](json.RawMessage(dupSchema))
			if err != nil {
				t.Fatal(err)
			}
			a := mustAgent(t, "S", agent.WithModel("m"), agent.WithOutputType(ot))
			fake := faketest.New(text(dupBypass))
			res, err := runWith(t, fake, a, "hi", opts...)
			var fe *output.Error
			if !errors.Is(err, output.ErrInvalidFinal) || !errors.As(err, &fe) || fe.Reason != output.ReasonInvalidJSON {
				t.Fatalf("res = %v, err = %v, want an invalid-JSON output error", res, err)
			}
			checkDupCause(t, fe.Err)
		})
	}
}

// A loaded state whose recorded call arguments differ from the pending
// call's (or its history item's) only by a repeated key is refused: the
// readers of the two copies could disagree about what was approved.
func TestDuplicateKeysInStateArguments(t *testing.T) {
	fnTool := logTool(t, &recorder{}, "t", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	r := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "t", `{"n":1}`))})))
	good, err := json.Marshal(pausedRun(t, r, ag).State)
	if err != nil {
		t.Fatal(err)
	}
	const args = `"arguments":{"n":1}`
	if n := strings.Count(string(good), args); n != 3 {
		t.Fatalf("the state holds the arguments %d times, want 3 (registry, call, item): %s", n, good)
	}
	// replaceNth replaces the nth (from 0) occurrence of args.
	replaceNth := func(n int) []byte {
		s := string(good)
		at := 0
		for range n {
			at += strings.Index(s[at:], args) + len(args)
		}
		at += strings.Index(s[at:], args)
		return []byte(s[:at] + `"arguments":{"n":7,"n":1}` + s[at+len(args):])
	}
	for i, where := range []string{"registry", "pending call", "pending item"} {
		var s RunState
		if err := s.UnmarshalJSON(replaceNth(i)); !errors.Is(err, ErrInvalidRunState) {
			t.Errorf("%s: err = %v, want ErrInvalidRunState", where, err)
		}
	}
	var ok RunState
	if err := ok.UnmarshalJSON(good); err != nil {
		t.Fatalf("the unmodified state must load: %v", err)
	}
}
