package runner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/internal/leakcheck"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

const (
	stressWorkers = 24
	stressRounds  = 8
)

// stressEntered carries the channel on which the blocking tool of one
// cancellation Run reports that it started.
type stressEntered struct{}

// The scenarios of TestSharedRunnerUnderConcurrentRuns, picked per worker and
// round by (worker+round) % stressScenarios.
const (
	scenarioPlain = iota
	scenarioStreamed
	scenarioEarlyExit
	scenarioSession
	scenarioCancel
	stressScenarios
)

// TestSharedRunnerUnderConcurrentRuns uses one Runner, Agent, and AgentTool
// from many goroutines at once, as the package documentation promises it can
// be, with concurrent tool execution, nested executions, streaming, early
// stream exits, Sessions, and cancellation of a concurrent batch. It is meant
// to run under -race, and it counts every handler and model call so that a
// scenario that silently stops running, or a tool that runs twice, fails.
func TestSharedRunnerUnderConcurrentRuns(t *testing.T) {
	var ids, pTool, cTool, childModel, entered, exited atomic.Int64
	child := mustAgent(t, "C", agent.WithModel("c"), agent.WithTools(countingTool(t, "c_tool", new(atomic.Int32))))
	slow, err := tool.FunctionOf("slow", "d", json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, _ map[string]any) (string, error) {
			entered.Add(1)
			defer exited.Add(1)
			ctx.Value(stressEntered{}).(chan struct{}) <- struct{}{}
			<-ctx.Done()
			return "", ctx.Err()
		})
	if err != nil {
		t.Fatal(err)
	}
	parent := mustAgent(t, "P", agent.WithModel("p"),
		agent.WithTools(
			mustFunc(t, "p_tool", func() { pTool.Add(1) }),
			mustFunc(t, "c_tool2", func() { cTool.Add(1) }),
			slow),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_c"))))

	provider := faketest.NewFunc(func(ctx context.Context, req model.Request) (model.Response, error) {
		if req.Model == "c" {
			childModel.Add(1)
			return faketest.TextResponse("answer"), nil
		}
		if n := len(req.Items); n > 0 && req.Items[n-1].Kind == items.ItemToolResult {
			return faketest.TextResponse("done"), nil
		}
		id := func(p string) string { return fmt.Sprintf("%s-%d", p, ids.Add(1)) }
		if req.Items[len(req.Items)-1].Text == "cancel" {
			// Two blocking calls, so the batch takes the concurrent path.
			return faketest.CallsResponse(
				items.FunctionCall{ID: id("s"), Name: "slow", Arguments: json.RawMessage(`{}`)},
				items.FunctionCall{ID: id("s"), Name: "slow", Arguments: json.RawMessage(`{}`)},
			), nil
		}
		return faketest.CallsResponse(
			items.FunctionCall{ID: id("a"), Name: "p_tool", Arguments: json.RawMessage(`{}`)},
			items.FunctionCall{ID: id("b"), Name: "ask_c", Arguments: json.RawMessage(`{"input":"q"}`)},
			items.FunctionCall{ID: id("c"), Name: "c_tool2", Arguments: json.RawMessage(`{}`)},
		), nil
	})
	runner := mustRunner(t, WithProvider(provider), WithToolConcurrency(4), WithMaxTotalTurns(10))

	// What the schedule below must produce: one full batch per plain,
	// streamed, and early-exit Run (a consumer that stops at the first tool
	// output leaves after the whole batch ran) and two per Session scenario;
	// a cancelled Run starts both blocking calls and nothing else.
	var batches, cancels, earlyExits int64
	for w := 0; w < stressWorkers; w++ {
		for i := 0; i < stressRounds; i++ {
			switch (w + i) % stressScenarios {
			case scenarioPlain, scenarioStreamed:
				batches++
			case scenarioEarlyExit:
				batches++
				earlyExits++
			case scenarioSession:
				batches += 2
			case scenarioCancel:
				cancels++
			}
		}
	}

	var wg sync.WaitGroup
	var failures atomic.Int64
	fail := func(format string, args ...any) {
		failures.Add(1)
		t.Errorf(format, args...)
	}
	for w := 0; w < stressWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			session := session.NewMemory()
			for i := 0; i < stressRounds; i++ {
				ctx := context.Background()
				switch (w + i) % stressScenarios {
				case scenarioPlain:
					if res, err := runner.Run(ctx, parent, items.UserMessage("go")); err != nil || res.FinalOutput != "done" {
						fail("plain: res=%v err=%v", res, err)
					}
				case scenarioStreamed:
					s, err := runner.RunStreamed(ctx, parent, items.UserMessage("go"))
					if err != nil {
						fail("stream: %v", err)
						continue
					}
					for range s.Events() {
					}
					if res, err := s.Result(); err != nil || res.FinalOutput != "done" {
						fail("stream: res=%v err=%v", res, err)
					}
				case scenarioEarlyExit: // the consumer leaves once the batch is executing
					s, err := runner.RunStreamed(ctx, parent, items.UserMessage("go"))
					if err != nil {
						fail("early: %v", err)
						continue
					}
					for ev := range s.Events() {
						if item, ok := ev.(ItemEvent); ok && item.Name == ItemEventToolOutput {
							break
						}
					}
					if _, err := s.Result(); !errors.Is(err, ErrStreamClosed) {
						fail("early: want ErrStreamClosed, got %v", err)
					}
				case scenarioSession: // Session of its own, two Runs
					for k := 0; k < 2; k++ {
						if res, err := runner.Run(ctx, parent, items.UserMessage("go"), WithSession(session)); err != nil || res.FinalOutput != "done" {
							fail("session: res=%v err=%v", res, err)
						}
					}
				case scenarioCancel: // cancelled once both blocking calls run
					cctx, cancel := context.WithCancel(ctx)
					started := make(chan struct{}, 2)
					rctx := context.WithValue(cctx, stressEntered{}, started)
					done := make(chan error, 1)
					go func() {
						_, err := runner.Run(rctx, parent, items.UserMessage("cancel"))
						done <- err
					}()
					startTimeout := time.After(30 * time.Second) // only guards against a hung test
				waitForStart:
					for range 2 {
						select {
						case <-started:
						case <-startTimeout:
							fail("cancel: the blocking calls did not start")
							break waitForStart
						}
					}
					cancel()
					select {
					case err := <-done:
						if !errors.Is(err, context.Canceled) {
							fail("cancel: err=%v", err)
						}
					case <-time.After(30 * time.Second):
						fail("cancel: Run did not return after cancellation")
					}
				}
			}
		}()
	}
	wg.Wait()
	if failures.Load() > 0 {
		return
	}
	if got := pTool.Load(); got != batches {
		t.Errorf("p_tool ran %d times, want %d", got, batches)
	}
	if got := cTool.Load(); got != batches {
		t.Errorf("c_tool2 ran %d times, want %d", got, batches)
	}
	if got := childModel.Load(); got != batches {
		t.Errorf("nested model called %d times, want %d", got, batches)
	}
	if got := entered.Load(); got != 2*cancels {
		t.Errorf("blocking calls started %d times, want %d", got, 2*cancels)
	}
	if got := exited.Load(); got != entered.Load() {
		t.Errorf("%d blocking calls started but %d returned", entered.Load(), got)
	}
	// A completed Run asks the parent model twice and the nested one once; a
	// consumer that left early never reaches the parent's second turn, and a
	// cancelled Run asks the parent once.
	if want, got := 3*batches-earlyExits+cancels, int64(provider.Calls()); got != want {
		t.Errorf("model calls = %d, want %d", got, want)
	}
	leakcheck.Check(t)
}

// TestLoadedStatesResumeConcurrently resumes independent copies of one saved
// state from many goroutines on a shared Runner.
func TestLoadedStatesResumeConcurrently(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	pauseRunner := mustRunner(t, WithProvider(faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})))
	ie := pausedRun(t, pauseRunner, ag)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	runner := mustRunner(t, WithProvider(faketest.NewFunc(func(context.Context, model.Request) (model.Response, error) {
		return faketest.TextResponse("done"), nil
	})))
	var wg sync.WaitGroup
	for w := 0; w < stressWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var st RunState
			if err := json.Unmarshal(data, &st); err != nil {
				t.Error(err)
				return
			}
			if res, err := runner.Resume(context.Background(), ag, &st); err != nil || res.FinalOutput != "done" {
				t.Errorf("resume: res=%v err=%v", res, err)
			}
		}()
	}
	wg.Wait()
	if got := len(rec.get()); got != stressWorkers {
		t.Errorf("handler ran %d times, want %d", got, stressWorkers)
	}
}

func mustFunc(t *testing.T, name string, fn func()) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, map[string]any) (string, error) { fn(); return "ok", nil })
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}
