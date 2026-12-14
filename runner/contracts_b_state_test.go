package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// pausedFixture returns a Runner and Agent whose first Run pauses on one
// call (c1, arguments {"n":1}) and, once approved, finishes with "final".
func pausedFixture(t *testing.T, rec *recorder, extra ...faketest.Response) (*Runner, *agent.Agent, *faketest.Provider) {
	t.Helper()
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	script := append([]faketest.Response{{Response: callsResp(fc("c1", "risky", `{"n":1}`))}}, extra...)
	fake := faketest.New(script...)
	return mustRunner(t, WithProvider(fake)), ag, fake
}

func TestContractZeroRunState(t *testing.T) {
	var s RunState
	if got := s.Pending(); got != nil {
		t.Errorf("Pending = %v", got)
	}
	if err := s.Approve("c1"); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("Approve: %v", err)
	}
	if err := s.Reject("c1", "no"); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("Reject: %v", err)
	}
	if got := s.String(); got == "" || s.GoString() != got {
		t.Errorf("String = %q, GoString = %q", got, s.GoString())
	}
	var nilState *RunState
	if got := nilState.Pending(); got != nil {
		t.Errorf("nil Pending = %v", got)
	}
	if err := nilState.Approve("c1"); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("nil Approve: %v", err)
	}
	if _, err := nilState.MarshalJSON(); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("nil MarshalJSON: %v", err)
	}
	if got := nilState.LogValue().String(); got != "runner.RunState(nil)" {
		t.Errorf("nil LogValue = %q", got)
	}
	// A zero state marshals, but what it writes is not a valid state.
	data, err := s.MarshalJSON()
	if err != nil {
		t.Fatalf("zero MarshalJSON: %v", err)
	}
	var back RunState
	if err := back.UnmarshalJSON(data); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("UnmarshalJSON of a zero state: %v", err)
	}
	// And it cannot be resumed.
	r := mustRunner(t, WithProvider(faketest.New()))
	ag := mustAgent(t, "a", agent.WithModel("m"))
	if _, err := r.Resume(context.Background(), ag, &RunState{}); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("Resume of a zero state: %v", err)
	}
	// A zero InterruptedError is a valid error value.
	var ie InterruptedError
	if !errors.Is(&ie, ErrInterrupted) || ie.Error() == "" || ie.GoString() != ie.Error() {
		t.Errorf("zero InterruptedError: %q", ie.Error())
	}
}

func TestContractStateConsumedAndErrors(t *testing.T) {
	rec := &recorder{}
	r, ag, _ := pausedFixture(t, rec, faketest.Response{Response: faketest.TextResponse("final")})
	_, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	// errors.As and errors.Is work through the application's wrapping.
	wrapped := fmt.Errorf("outer: %w", errors.Join(errors.New("other"), fmt.Errorf("mid: %w", err)))
	var ie *InterruptedError
	if !errors.As(wrapped, &ie) || !errors.Is(wrapped, ErrInterrupted) || errors.Is(wrapped, ErrInvalidRunState) {
		t.Fatalf("wrapped interruption: As = %v, err = %v", ie != nil, wrapped)
	}
	// Undecided calls fail the resume and leave the state usable.
	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrUndecidedApproval) {
		t.Fatalf("undecided: %v", err)
	}
	if err := ie.State.Approve("nope"); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("Approve of an unknown call: %v", err)
	}
	if err := ie.State.Reject("c1", "first"); err != nil {
		t.Fatal(err)
	}
	if err := ie.State.Approve("c1"); err != nil { // deciding again replaces
		t.Fatal(err)
	}
	if len(ie.State.Pending()) != 0 {
		t.Errorf("a decided call is still pending")
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if got := rec.get(); len(got) != 1 {
		t.Errorf("the approved call ran %v", got)
	}
	// Consumed: every state method that mutates, and Resume, now fails.
	if _, err := r.Resume(context.Background(), ag, ie.State); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("second Resume: %v", err)
	}
	if err := ie.State.Approve("c1"); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("Approve after Resume: %v", err)
	}
	if _, err := ie.State.MarshalJSON(); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("MarshalJSON after Resume: %v", err)
	}
	if got := ie.State.Pending(); got != nil {
		t.Errorf("Pending after Resume = %v", got)
	}
}

// TestContractStateJSONOwnership: MarshalJSON returns a new slice, and
// UnmarshalJSON copies its input and, on failure, leaves the receiver alone.
func TestContractStateJSONOwnership(t *testing.T) {
	rec := &recorder{}
	r, ag, _ := pausedFixture(t, rec, faketest.Response{Response: faketest.TextResponse("final")})
	ie := pausedRun(t, r, ag)

	first, err := ie.State.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	pristine := bytes.Clone(first)
	for i := range first { // the caller scribbles over what it was given
		first[i] = 'x'
	}
	second, err := ie.State.MarshalJSON()
	if err != nil || !bytes.Equal(second, pristine) {
		t.Fatalf("marshaling twice differs, or the first slice aliased the state: %v", err)
	}

	var decoded RunState
	input := bytes.Clone(second)
	if err := json.Unmarshal(input, &decoded); err != nil {
		t.Fatal(err)
	}
	for i := range input { // the decoder must not have kept the input
		input[i] = 'x'
	}
	again, err := decoded.MarshalJSON()
	if err != nil || !bytes.Equal(again, pristine) {
		t.Fatalf("the decoded state kept the input buffer: %v", err)
	}

	// A failed decode leaves the receiver as it was.
	if err := decoded.UnmarshalJSON([]byte(`{"version":1,"bogus":1}`)); !errors.Is(err, ErrInvalidRunState) {
		t.Fatalf("bad input: %v", err)
	}
	if after, err := decoded.MarshalJSON(); err != nil || !bytes.Equal(after, pristine) {
		t.Errorf("a failed UnmarshalJSON changed the receiver: %v", err)
	}

	// A decoded state is never consumed, even when it replaces one that was.
	if err := decoded.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), ag, &decoded); err != nil {
		t.Fatal(err)
	}
	if err := decoded.UnmarshalJSON(pristine); err != nil {
		t.Fatal(err)
	}
	if err := decoded.Approve("c1"); err != nil {
		t.Errorf("a freshly decoded state is consumed: %v", err)
	}
	// The original state is independent of its decoded copy: deciding on one
	// does not decide on the other.
	if len(ie.State.Pending()) != 1 {
		t.Errorf("the decoded copy shares decisions with the original")
	}
}

// TestContractStateOwnsItsHistory: the state a pause returns shares no
// memory with the Run's callbacks or with the Pending slice, including the
// nested call arguments of its history.
func TestContractStateOwnsItsHistory(t *testing.T) {
	rec := &recorder{}
	r, ag, _ := pausedFixture(t, rec, faketest.Response{Response: faketest.TextResponse("final")})
	ie := pausedRun(t, r, ag)
	before, err := ie.State.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	// Changing Pending and what Pending() returns changes nothing.
	ie.Pending[0].Arguments[5] = '7'
	ie.Pending[0].CallID = "changed"
	ie.State.Pending()[0].Arguments[5] = '6'
	after, err := ie.State.MarshalJSON()
	if err != nil || !bytes.Equal(before, after) {
		t.Fatalf("the state aliases Pending: %v", err)
	}
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resume(context.Background(), ag, ie.State); err != nil {
		t.Fatal(err)
	}
	if got := rec.get(); len(got) != 1 || got[0] != "risky:1" {
		t.Errorf("ran %v with changed arguments", got)
	}
}

// TestContractResumeCopiesState: nothing the resumed Run returns aliases the
// state, and a Run's history is independent of a later change to the state.
func TestContractResumeCopiesState(t *testing.T) {
	rec := &recorder{}
	r, ag, _ := pausedFixture(t, rec, faketest.Response{Response: faketest.TextResponse("final")})
	ie := pausedRun(t, r, ag)
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	want := kinds(res.History())
	// The consumed state is released: writing to JSON it decoded earlier or
	// to what it exposes cannot reach the result.
	h := res.History()
	h[0].Text = "changed"
	if res.History()[0].Text == "changed" {
		t.Errorf("History returned shared memory")
	}
	if kinds(res.History()) != want {
		t.Errorf("history changed")
	}
}

func TestContractRunResultZeroAndNil(t *testing.T) {
	var zero agent.Result
	var nilRes *agent.Result
	for name, r := range map[string]*agent.Result{"zero": &zero, "nil": nilRes} {
		if got := r.NewItems(); got != nil {
			t.Errorf("%s NewItems = %v", name, got)
		}
		if got := r.History(); got != nil {
			t.Errorf("%s History = %v", name, got)
		}
		if _, err := agent.FinalOutputAs[string](r); !errors.Is(err, agent.ErrFinalOutputType) {
			t.Errorf("%s FinalOutputAs: %v", name, err)
		}
	}
	if _, ok := UsageFromError(nil); ok {
		t.Errorf("UsageFromError(nil) reported usage")
	}
	if _, ok := UsageFromError(errors.New("plain")); ok {
		t.Errorf("UsageFromError(plain) reported usage")
	}
}

// TestContractRunResultOwnership: the items a result returns, and its
// FinalItem, are independent of the result and of each other, including the
// objects behind their pointers.
func TestContractRunResultOwnership(t *testing.T) {
	rec := &recorder{}
	safe := logTool(t, rec, "safe")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(safe))
	fake := faketest.New(
		faketest.Response{Response: callsResp(fc("c1", "safe", `{"n":1}`))},
		faketest.Response{Response: faketest.ResponseOf(faketest.TextOutput("msg1", "done"))})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.Message{
		Text:  "go",
		Parts: []items.ContentPart{items.ImageData("image/png", []byte("PNG"))}})
	if err != nil {
		t.Fatal(err)
	}
	scribble := func(list []items.Item) {
		for i := range list {
			list[i].Text = "scribble"
			list[i].ID = "scribble"
			if list[i].ToolCall != nil {
				list[i].ToolCall.Arguments[0] = 'X'
				list[i].ToolCall.Name = "scribble"
			}
			if list[i].ToolResult != nil {
				list[i].ToolResult.Output = "scribble"
			}
			if list[i].Content != nil {
				list[i].Content.Parts[0].Data[0] = 'X'
			}
		}
	}
	snapshot := func() string {
		b, err := json.Marshal(struct{ H, N []items.Item }{res.History(), res.NewItems()})
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	want := snapshot()
	scribble(res.History())
	scribble(res.NewItems())
	if snapshot() != want {
		t.Errorf("History or NewItems share memory with the result")
	}
	// FinalItem is the result's own copy, independent of the history.
	res.FinalItem.Text = "scribble"
	res.FinalItem.ID = "scribble"
	if snapshot() != want {
		t.Errorf("FinalItem shares memory with the history")
	}
	// Copying the agent.Result value is safe for reading: both copies see the
	// same history, and neither can change it through the methods.
	cp := *res
	scribble(cp.History())
	if snapshot() != want {
		t.Errorf("a copy of the result changed the original")
	}
}

// TestContractRunResultConcurrentReaders: a returned result is immutable, so
// many goroutines may read it, through the methods and the fields, at once.
func TestContractRunResultConcurrentReaders(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(faketest.Response{Response: faketest.ResponseOf(faketest.TextOutput("m1", "done"))})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				h, n := res.History(), res.NewItems()
				h[0].Text, n[0].Text = "mine", "mine" // each goroutine owns its copies
				if v, err := agent.FinalOutputAs[string](res); err != nil || v != "done" || res.FinalItem.Text != "done" {
					t.Errorf("FinalOutputAs = %q, %v", v, err)
					return
				}
			}
		}()
	}
	wg.Wait()
}

// TestContractIndependentStatesResumeConcurrently: states decoded from one
// stored JSON document are independent, and one Runner resumes several of
// them at once.
func TestContractIndependentStatesResumeConcurrently(t *testing.T) {
	rec := &recorder{}
	const n = 8
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(risky))
	pauseProvider := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})
	ie := pausedRun(t, mustRunner(t, WithProvider(pauseProvider)), ag)
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	resumeProvider := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse("final"), nil
	})
	r := mustRunner(t, WithProvider(resumeProvider))
	states := make([]*RunState, n)
	for i := range states {
		states[i] = new(RunState)
		if err := json.Unmarshal(data, states[i]); err != nil {
			t.Fatal(err)
		}
	}
	var wg sync.WaitGroup
	errs := make([]error, n)
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if errs[i] = states[i].Approve("c1"); errs[i] != nil {
				return
			}
			_, errs[i] = r.Resume(context.Background(), ag, states[i])
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Errorf("state %d: %v", i, err)
		}
	}
	if got := rec.get(); len(got) != n {
		t.Errorf("handler ran %d times, want %d", len(got), n)
	}
	if got := slices.Compact(rec.get()); len(got) != 1 {
		t.Errorf("unexpected calls %v", got)
	}
}

// TestContractApprovalEventIsACopy: the request of an ApprovalRequestedEvent
// is independent of the error's Pending slice and of the state.
func TestContractApprovalEventIsACopy(t *testing.T) {
	rec := &recorder{}
	r, ag, _ := pausedFixture(t, rec, faketest.Response{Response: faketest.TextResponse("final")})
	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	var ev ApprovalRequestedEvent
	for e := range stream.Events() {
		if a, ok := e.(ApprovalRequestedEvent); ok {
			ev = a
			a.Request.Arguments[5] = '7' // the consumer changes its own copy
		}
	}
	_, err = stream.Result()
	var ie *InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("Result error = %v", err)
	}
	if ev.Request.CallID != "c1" || string(ie.Pending[0].Arguments) != `{"n":1}` ||
		string(ie.State.Pending()[0].Arguments) != `{"n":1}` {
		t.Errorf("the event aliases the interruption: event %s, pending %s", ev.Request.Arguments, ie.Pending[0].Arguments)
	}
}

func TestContractStreamZeroNilAndSingleUse(t *testing.T) {
	var zero RunStream
	var nilStream *RunStream
	for name, s := range map[string]*RunStream{"zero": &zero, "nil": nilStream} {
		for range s.Events() {
			t.Errorf("%s stream yielded an event", name)
		}
		if res, err := s.Result(); res != nil || !errors.Is(err, ErrStreamNotFinished) {
			t.Errorf("%s Result = %v, %v", name, res, err)
		}
	}
	ag := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	stream := mustStream(t, mustRunner(t, WithProvider(fake)), ag, "go")
	if _, err := stream.Result(); !errors.Is(err, ErrStreamNotFinished) {
		t.Errorf("Result before ranging: %v", err)
	}
	var finished *RunFinishedEvent
	for ev := range stream.Events() {
		if f, ok := ev.(RunFinishedEvent); ok {
			finished = &f // the stream is finished while this event is delivered
		} else if _, err := stream.Result(); !errors.Is(err, ErrStreamNotFinished) {
			t.Errorf("Result inside the loop: %v", err)
		}
	}
	for range stream.Events() {
		t.Errorf("a second range yielded an event")
	}
	res, err := stream.Result()
	if err != nil || finished == nil || finished.Result != res || finished.Err != nil {
		t.Fatalf("Result = %v, %v; finished = %+v", res, err, finished)
	}
	if res2, _ := stream.Result(); res2 != res {
		t.Errorf("Result is not stable")
	}
	if fake.Calls() != 1 {
		t.Errorf("provider calls = %d", fake.Calls())
	}
}

func TestContractStreamEarlyExitAndCancellation(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	stream := mustStream(t, mustRunner(t, WithProvider(fake)), ag, "go")
	for range stream.Events() {
		break
	}
	if res, err := stream.Result(); res != nil || !errors.Is(err, ErrStreamClosed) {
		t.Errorf("after break: %v, %v", res, err)
	}

	// Cancelling the Run's context finishes the stream with the context's
	// error, delivered by the finished event and by Result alike.
	ctx, cancel := context.WithCancel(context.Background())
	p := faketest.NewFunc(func(ctx context.Context, _ model.Request) (model.Response, error) {
		cancel()
		<-ctx.Done()
		return model.Response{}, ctx.Err()
	})
	s2, err := mustRunner(t, WithProvider(p)).RunStreamed(ctx, ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	var last StreamEvent
	for ev := range s2.Events() {
		last = ev
	}
	fin, ok := last.(RunFinishedEvent)
	if !ok || fin.Result != nil || !errors.Is(fin.Err, context.Canceled) {
		t.Fatalf("last event = %#v", last)
	}
	if _, err := s2.Result(); !errors.Is(err, context.Canceled) || errors.Is(err, ErrStreamClosed) {
		t.Errorf("Result = %v", err)
	}
}

// TestContractConcurrentStreamsShareRunner: each stream is used by one
// goroutine, and a Runner serves many of them.
func TestContractConcurrentStreamsShareRunner(t *testing.T) {
	ag := mustAgent(t, "a", agent.WithModel("m"))
	p := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		return faketest.TextResponse("echo:" + req.Items[0].Text), nil
	})
	r := mustRunner(t, WithProvider(p))
	var wg sync.WaitGroup
	for w := range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			in := fmt.Sprint("in", w)
			stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage(in))
			if err != nil {
				t.Error(err)
				return
			}
			var item *ItemEvent
			for ev := range stream.Events() {
				if it, ok := ev.(ItemEvent); ok {
					it.Item.Text += "!" // an independent copy
					item = &it
				}
			}
			res, err := stream.Result()
			if err != nil || item == nil || res.FinalOutput != "echo:"+in || res.FinalItem.Text != "echo:"+in {
				t.Errorf("worker %d: %v, %v", w, res, err)
			}
		}()
	}
	wg.Wait()
}
