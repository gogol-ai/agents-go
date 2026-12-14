package model_test

import (
	"context"
	"errors"
	"testing"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/model"
)

func TestErrInvalidModelStreamWraps(t *testing.T) {
	if !errors.Is(model.ErrInvalidStream, model.ErrInvalidResponse) {
		t.Fatal("ErrInvalidModelStream must match ErrInvalidModelResponse")
	}
	if errors.Is(model.ErrInvalidResponse, model.ErrInvalidStream) {
		t.Fatal("ErrInvalidModelResponse must not match ErrInvalidModelStream")
	}
}

func consumeFake(t *testing.T, s faketest.Stream, onDelta func(model.StreamEvent) bool) (*faketest.StreamingProvider, model.Response, bool, error) {
	t.Helper()
	f := faketest.NewStreaming(s)
	resp, stopped, err := model.Consume(f.GenerateStream(context.Background(), model.Request{}), onDelta)
	return f, resp, stopped, err
}

func TestConsumeModelStreamDeltasThenCompletion(t *testing.T) {
	var got []string
	f, resp, stopped, err := consumeFake(t, faketest.TextStream("He", "llo"), func(ev model.StreamEvent) bool {
		got = append(got, ev.Delta)
		return true
	})
	if err != nil || stopped {
		t.Fatalf("err %v stopped %v", err, stopped)
	}
	if len(got) != 2 || got[0] != "He" || got[1] != "llo" || *resp.Output[0].Text != "Hello" {
		t.Fatalf("deltas %v resp %+v", got, resp)
	}
	if _, _, c := f.Counts(); c != 1 {
		t.Fatalf("cleanups = %d", c)
	}
}

func TestConsumeModelStreamMalformed(t *testing.T) {
	done := faketest.TextResponse("x")
	cases := map[string]faketest.Stream{
		"no completion":       {Deltas: faketest.TextDeltas("a"), NoCompletion: true},
		"two completions":     {Response: done, Extra: []model.StreamEvent{{Kind: model.StreamCompleted, Response: &done}}},
		"delta after":         {Response: done, Extra: faketest.TextDeltas("late")},
		"unknown kind":        {Raw: []model.StreamEvent{{Kind: "reasoning_delta"}}},
		"empty kind":          {Raw: []model.StreamEvent{{}}},
		"completion no resp":  {Raw: []model.StreamEvent{{Kind: model.StreamCompleted}}},
		"completion w/ delta": {Raw: []model.StreamEvent{{Kind: model.StreamCompleted, Delta: "x", Response: &done}}},
		"delta with response": {Raw: []model.StreamEvent{{Kind: model.StreamTextDelta, Response: &done}}},
	}
	for name, s := range cases {
		t.Run(name, func(t *testing.T) {
			_, _, _, err := consumeFake(t, s, nil)
			if !errors.Is(err, model.ErrInvalidStream) || !errors.Is(err, model.ErrInvalidResponse) {
				t.Fatalf("err = %v", err)
			}
		})
	}
	if _, _, err := model.Consume(nil, nil); !errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("nil stream: %v", err)
	}
}

func TestConsumeModelStreamProviderError(t *testing.T) {
	boom := errors.New("connection reset")
	_, _, _, err := consumeFake(t, faketest.Stream{Deltas: faketest.TextDeltas("a"), Err: boom}, nil)
	if !errors.Is(err, boom) || errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("err = %v", err)
	}
}

func TestConsumeModelStreamStopRunsCleanup(t *testing.T) {
	calls := 0
	f, _, stopped, err := consumeFake(t, faketest.TextStream("a", "b", "c"), func(model.StreamEvent) bool {
		calls++
		return false
	})
	if err != nil || !stopped || calls != 1 {
		t.Fatalf("err %v stopped %v calls %d", err, stopped, calls)
	}
	if _, _, c := f.Counts(); c != 1 {
		t.Fatalf("provider cleanup did not run: %d", c)
	}
}

func TestConsumeModelStreamCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	f := faketest.NewStreaming(faketest.Stream{Deltas: faketest.TextDeltas("a"), WaitForCancel: true})
	_, _, err := model.Consume(f.GenerateStream(ctx, model.Request{}), func(model.StreamEvent) bool {
		cancel()
		return true
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
}

func TestConsumeModelStreamReasoningSummaryDeltas(t *testing.T) {
	var got []string
	s := faketest.Stream{
		Deltas:   []model.StreamEvent{{Kind: model.StreamReasoningSummaryDelta, Delta: "a"}, {Kind: model.StreamReasoningSummaryDelta, Delta: "b"}},
		Response: faketest.ResponseOf(faketest.ReasoningOutput("rs1", "ab"), faketest.TextOutput("", "x")),
	}
	_, resp, stopped, err := consumeFake(t, s, func(ev model.StreamEvent) bool {
		got = append(got, ev.Kind+":"+ev.Delta)
		return true
	})
	if err != nil || stopped || len(got) != 2 || got[0] != model.StreamReasoningSummaryDelta+":a" || len(resp.Output) != 2 {
		t.Fatalf("got %v resp %+v err %v", got, resp, err)
	}
	// A reasoning delta carrying a response is malformed, like any delta.
	bad := faketest.Stream{Raw: []model.StreamEvent{{Kind: model.StreamReasoningSummaryDelta, Response: &model.Response{}}}}
	if _, _, _, err := consumeFake(t, bad, nil); !errors.Is(err, model.ErrInvalidStream) {
		t.Fatalf("err = %v", err)
	}
}
