package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

func readAll(t *testing.T, r *sseReader) ([]string, error) {
	t.Helper()
	var out []string
	for {
		d, err := r.next()
		if err != nil {
			return out, err
		}
		out = append(out, string(d))
	}
}

func TestSSEFraming(t *testing.T) {
	cases := []struct {
		name, in string
		want     []string
	}{
		{"basic", "event: x\ndata: {\"a\":1}\n\n", []string{`{"a":1}`}},
		{"crlf", "data: one\r\n\r\ndata: two\r\n\r\n", []string{"one", "two"}},
		{"multi-line data", "data: a\ndata: b\n\n", []string{"a\nb"}},
		{"no space", "data:x\n\n", []string{"x"}},
		{"comments and other fields", ": ping\nid: 1\nretry: 10\ndata: x\n\n", []string{"x"}},
		{"blank lines only", "\n\n\n", nil},
		{"unterminated last event", "data: a\n\ndata: b", []string{"a"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := readAll(t, newSSEReader(strings.NewReader(c.in), 1<<20))
			if !errors.Is(err, io.EOF) || strings.Join(got, "|") != strings.Join(c.want, "|") {
				t.Fatalf("got %q, %v", got, err)
			}
		})
	}
}

func TestSSELargeEvent(t *testing.T) {
	big := strings.Repeat("x", 300<<10) // larger than the reader's buffer
	got, err := readAll(t, newSSEReader(strings.NewReader("data: "+big+"\n\n"), 1<<20))
	if !errors.Is(err, io.EOF) || len(got) != 1 || got[0] != big {
		t.Fatalf("large event: %d events, %v", len(got), err)
	}
	_, err = readAll(t, newSSEReader(strings.NewReader("data: "+big+"\n\n"), 100<<10))
	if !errors.Is(err, errEventTooLarge) {
		t.Fatalf("over limit: %v", err)
	}
	_, err = readAll(t, newSSEReader(strings.NewReader(strings.Repeat("data: "+strings.Repeat("y", 60<<10)+"\n", 3)+"\n"), 100<<10))
	if !errors.Is(err, errEventTooLarge) {
		t.Fatalf("over limit across lines: %v", err)
	}
}

// trackedBody wraps a response body and records whether it was closed.
type trackedBody struct {
	io.ReadCloser
	closed *atomic.Bool
}

func (b trackedBody) Close() error {
	b.closed.Store(true)
	return b.ReadCloser.Close()
}

type trackingTransport struct {
	base   http.RoundTripper
	closed atomic.Bool
}

func (t *trackingTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := t.base.RoundTrip(r)
	if err == nil {
		resp.Body = trackedBody{resp.Body, &t.closed}
	}
	return resp, err
}

// sseServer streams a fixture; if after is set, it writes only the first
// after bytes, then closes the connection.
func sseServer(t *testing.T, name string, after int) (*ResponsesProvider, *recorder, *trackingTransport) {
	t.Helper()
	data := fixture(t, name)
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("x-request-id", "req_s")
		if after > 0 {
			data = data[:after]
		}
		_, _ = w.Write(data)
	})
	tr := &trackingTransport{base: srv.Client().Transport}
	p, _ := newTestProvider(t, srv, WithHTTPClient(&http.Client{Transport: tr}))
	return p, rec, tr
}

func collect(t *testing.T, seq func(func(model.StreamEvent, error) bool)) ([]model.StreamEvent, error) {
	t.Helper()
	var evs []model.StreamEvent
	for ev, err := range seq {
		if err != nil {
			return evs, err
		}
		evs = append(evs, ev)
	}
	return evs, nil
}

func TestStreamTextEvents(t *testing.T) {
	p, rec, tr := sseServer(t, "stream_text.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 3 || evs[0].Kind != model.StreamTextDelta || evs[0].Delta != "Hello " || evs[1].Delta != "there." ||
		evs[2].Kind != model.StreamCompleted || *evs[2].Response.Output[0].Text != "Hello there." {
		t.Fatalf("events %+v", evs)
	}
	if rec.header(0).Get("Accept") != "text/event-stream" || !strings.Contains(string(rec.body(0)), `"stream":true`) {
		t.Fatal("not a stream request")
	}
	if !tr.closed.Load() {
		t.Fatal("body not closed")
	}
}

func TestStreamToolEvents(t *testing.T) {
	p, _, _ := sseServer(t, "stream_tool.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 4 {
		t.Fatalf("got %d events", len(evs))
	}
	if evs[0].Kind != model.StreamReasoningSummaryDelta || evs[0].OutputIndex != 0 {
		t.Fatalf("reasoning delta %+v", evs[0])
	}
	if evs[1].Kind != model.StreamFunctionCallArgumentsDelta || evs[1].OutputIndex != 1 || evs[1].CallID != "call_1" ||
		evs[1].Delta+evs[2].Delta != `{"city":"Oslo"}` {
		t.Fatalf("argument deltas %+v %+v", evs[1], evs[2])
	}
	if r := evs[3].Response; r.Output[0].Kind != model.OutputReasoning || r.Output[1].ToolCall.ID != "call_1" {
		t.Fatalf("completed %+v", r)
	}
}

func TestStreamEndsEarly(t *testing.T) {
	data := string(fixture(t, "stream_text.sse"))
	cut := strings.Index(data, "event: response.completed")
	p, _, tr := sseServer(t, "stream_text.sse", cut)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if !errors.Is(err, ErrInvalidResponse) || len(evs) != 2 || !tr.closed.Load() {
		t.Fatalf("got %d events, %v, closed %v", len(evs), err, tr.closed.Load())
	}
}

func TestStreamErrorEvents(t *testing.T) {
	cases := []struct {
		name, body string
		check      func(error) bool
	}{
		{"error event", `data: {"type":"error","code":"rate_limit_exceeded","message":"slow down SECRET","param":null}` + "\n\n",
			func(err error) bool {
				var ae *APIError
				return errors.As(err, &ae) && ae.Code == "rate_limit_exceeded" && ae.RequestID == "req_x" && !strings.Contains(err.Error(), "SECRET")
			}},
		{"nested error event", `data: {"type":"error","error":{"code":"server_error","message":"m"}}` + "\n\n",
			func(err error) bool { var ae *APIError; return errors.As(err, &ae) && ae.Code == "server_error" }},
		{"incomplete", `data: {"type":"response.incomplete","response":{"id":"r","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}}` + "\n\n",
			func(err error) bool {
				var ie *IncompleteError
				return errors.As(err, &ie) && ie.Reason == "content_filter"
			}},
		{"failed", `data: {"type":"response.failed","response":{"id":"r","status":"failed","error":{"code":"server_error","message":"m"},"output":[]}}` + "\n\n",
			func(err error) bool { var ae *APIError; return errors.As(err, &ae) && ae.Code == "server_error" }},
		{"not JSON", "data: nope\n\n", func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
		{"done only", "data: [DONE]\n\n", func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var got error
			streamEvents(strings.NewReader(c.body), "req_x", nil, func(_ model.StreamEvent, err error) bool {
				got = err
				return true
			})
			if !c.check(got) {
				t.Fatalf("got %v", got)
			}
		})
	}
}

func TestStreamFailureBeforeBodyIsOneRequest(t *testing.T) {
	data := fixture(t, "stream_text.sse")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n == 0 {
			w.WriteHeader(503)
			return
		}
		_, _ = w.Write(data)
	})
	p, s := newTestProvider(t, srv)
	_, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	var ae *APIError
	if !errors.As(err, &ae) || !ae.Retryable() {
		t.Fatalf("got %v", err)
	}
	if rec.calls() != 1 || len(s.all()) != 0 {
		t.Fatalf("calls %d waits %v", rec.calls(), s.all())
	}
}

func TestStreamFailureAfterFirstDelta(t *testing.T) {
	data := string(fixture(t, "stream_text.sse"))
	cut := strings.Index(data, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":3")
	p, rec, _ := sseServer(t, "stream_text.sse", cut)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err == nil || len(evs) != 1 || rec.calls() != 1 {
		t.Fatalf("got %d events, %v, %d calls", len(evs), err, rec.calls())
	}
}

func TestStreamedRunWithTool(t *testing.T) {
	fnTool := fixture(t, "stream_tool.sse")
	text := fixture(t, "stream_text.sse")
	after := fixture(t, "after_tool.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		switch {
		case r.Header.Get("Accept") != "text/event-stream":
			_, _ = w.Write(after)
		case n == 0:
			_, _ = w.Write(fnTool)
		default:
			_, _ = w.Write(text)
		}
	})
	p, _ := newTestProvider(t, srv)
	a, calls := weatherAgent(t)
	rn, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := rn.RunStreamed(context.Background(), a, items.UserMessage("Weather in Oslo?"))
	if err != nil {
		t.Fatal(err)
	}
	var kinds []string
	for ev := range stream.Events() {
		switch e := ev.(type) {
		case runner.RawModelEvent:
			kinds = append(kinds, e.Event.Kind)
		case runner.ItemEvent:
			kinds = append(kinds, string(e.Name))
		}
	}
	res, err := stream.Result()
	if err != nil || res.FinalOutput != "Hello there." || calls.Load() != 1 {
		t.Fatalf("got %v, %v, %d calls", res, err, calls.Load())
	}
	want := "reasoning_summary_delta function_call_arguments_delta function_call_arguments_delta reasoning_item_created tool_called tool_output text_delta text_delta message_output_created"
	if strings.Join(kinds, " ") != want {
		t.Fatalf("events\n got %s\nwant %s", strings.Join(kinds, " "), want)
	}
	if rec.calls() != 2 {
		t.Fatalf("%d calls", rec.calls())
	}
	assertNoProviderGoroutines(t)
}

func TestConsumerStopsEarly(t *testing.T) {
	p, _, tr := sseServer(t, "stream_text.sse", 0)
	a, _ := weatherAgent(t)
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := r.RunStreamed(context.Background(), a, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for ev := range stream.Events() {
		if _, ok := ev.(runner.RawModelEvent); ok {
			break
		}
	}
	if _, err := stream.Result(); !errors.Is(err, runner.ErrStreamClosed) {
		t.Fatalf("got %v", err)
	}
	if !tr.closed.Load() {
		t.Fatal("body not closed after early stop")
	}
	assertNoProviderGoroutines(t)
}

func TestStreamCancelled(t *testing.T) {
	var once sync.Once
	release := make(chan struct{})
	srv, _ := testServer(t, func(w http.ResponseWriter, r *http.Request, _ int) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`data: {"type":"response.output_text.delta","output_index":0,"delta":"a"}` + "\n\n"))
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-release:
		}
	})
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	tr := &trackingTransport{base: srv.Client().Transport}
	p, _ := newTestProvider(t, srv, WithHTTPClient(&http.Client{Transport: tr}))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var got error
	n := 0
	for _, err := range p.GenerateStream(ctx, model.Request{Model: "m"}) {
		if err != nil {
			got = err
			break
		}
		n++
		cancel()
	}
	if n != 1 || !errors.Is(got, context.Canceled) || !tr.closed.Load() {
		t.Fatalf("deltas %d, err %v, closed %v", n, got, tr.closed.Load())
	}
	assertNoProviderGoroutines(t)
}

func TestStreamSkipsUnknownEventsOfAnyShape(t *testing.T) {
	text := strings.ReplaceAll(strings.TrimSpace(string(fixture(t, "text.json"))), "\n", "")
	body := "data: {\"type\":\"response.future_thing\",\"delta\":{\"a\":1},\"output_index\":\"x\",\"code\":[1]}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":" + text + "}\n\n"
	var got *model.Response
	streamEvents(strings.NewReader(body), "req", nil, func(ev model.StreamEvent, err error) bool {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == model.StreamCompleted {
			got = ev.Response
		}
		return true
	})
	if got == nil {
		t.Fatal("no completed response")
	}
}
