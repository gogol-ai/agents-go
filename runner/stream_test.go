package runner

import (
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
)

// stubStream emits n AgentUpdated events and then returns res, err. It
// records how many events the consumer accepted.
func stubStream(n int, res *agent.Result, err error, accepted *int) *RunStream {
	return &RunStream{run: func(emit func(StreamEvent) bool) (*agent.Result, error) {
		for range n {
			if !emit(AgentUpdatedEvent{}) {
				return nil, errStreamClosed
			}
			*accepted++
		}
		return res, err
	}}
}

func TestRunStreamSuccess(t *testing.T) {
	want := &agent.Result{FinalOutput: "ok"}
	var accepted int
	s := stubStream(2, want, nil, &accepted)
	if _, err := s.Result(); !errors.Is(err, ErrStreamNotFinished) {
		t.Fatalf("before start: %v", err)
	}
	var events []StreamEvent
	for ev := range s.Events() {
		if _, ok := ev.(RunFinishedEvent); !ok {
			if _, err := s.Result(); !errors.Is(err, ErrStreamNotFinished) {
				t.Fatalf("inside body: %v", err)
			}
		}
		events = append(events, ev)
	}
	if len(events) != 3 || accepted != 2 {
		t.Fatalf("events %d accepted %d", len(events), accepted)
	}
	fin, ok := events[2].(RunFinishedEvent)
	if !ok || fin.Result != want || fin.Err != nil {
		t.Fatalf("last event = %#v", events[2])
	}
	if res, err := s.Result(); res != want || err != nil {
		t.Fatalf("Result = %v, %v", res, err)
	}
	// A second range yields nothing and keeps the outcome.
	for range s.Events() {
		t.Fatal("second range yielded an event")
	}
	if res, _ := s.Result(); res != want {
		t.Fatal("outcome changed after second range")
	}
}

func TestRunStreamFailure(t *testing.T) {
	boom := errors.New("boom")
	var accepted int
	s := stubStream(1, &agent.Result{}, boom, &accepted)
	var last StreamEvent
	for ev := range s.Events() {
		last = ev
	}
	fin := last.(RunFinishedEvent)
	if fin.Result != nil || fin.Err != boom {
		t.Fatalf("finished = %#v", fin)
	}
	if res, err := s.Result(); res != nil || err != boom {
		t.Fatalf("Result = %v, %v", res, err)
	}
}

func TestRunStreamBreak(t *testing.T) {
	var accepted int
	s := stubStream(5, &agent.Result{}, nil, &accepted)
	seen := 0
	for ev := range s.Events() {
		if _, ok := ev.(RunFinishedEvent); ok {
			t.Fatal("finished event after break")
		}
		seen++
		if seen == 2 {
			break
		}
	}
	if accepted != 1 {
		t.Fatalf("run continued after break: accepted %d", accepted)
	}
	if res, err := s.Result(); res != nil || !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("Result = %v, %v", res, err)
	}
}

func TestRunStreamPanicInBody(t *testing.T) {
	var accepted int
	s := stubStream(3, &agent.Result{}, nil, &accepted)
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("panic did not propagate")
			}
		}()
		for range s.Events() {
			panic("consumer bug")
		}
	}()
	if _, err := s.Result(); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("Result after panic: %v", err)
	}
}

func TestRunStreamNil(t *testing.T) {
	var s *RunStream
	for range s.Events() {
		t.Fatal("nil stream yielded")
	}
	if _, err := s.Result(); !errors.Is(err, ErrStreamNotFinished) {
		t.Fatalf("err = %v", err)
	}
}

func TestRunStreamZeroValue(t *testing.T) {
	var s RunStream
	for range s.Events() {
		t.Fatal("zero RunStream yielded")
	}
	if res, err := s.Result(); res != nil || !errors.Is(err, ErrStreamNotFinished) {
		t.Fatalf("Result = %v, %v", res, err)
	}
}
