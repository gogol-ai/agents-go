package openai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// chatSSEServer streams a fixture with the Chat provider; if after is set,
// it writes only the first after bytes, then closes the connection.
func chatSSEServer(t *testing.T, name string, after int) (*ChatCompletionsProvider, *recorder, *trackingTransport) {
	t.Helper()
	data := fixture(t, name)
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) {
		w.Header().Set("Content-Type", "text/event-stream")
		if after > 0 {
			data = data[:after]
		}
		_, _ = w.Write(data)
	})
	tr := &trackingTransport{base: srv.Client().Transport}
	p, _ := newChatTestProvider(t, srv, WithHTTPClient(&http.Client{Transport: tr}))
	return p, rec, tr
}

func streamChatString(body string) ([]model.StreamEvent, error) {
	var evs []model.StreamEvent
	var got error
	streamChat(strings.NewReader(body), "req_x", func(ev model.StreamEvent, err error) bool {
		if err != nil {
			got = err
			return false
		}
		evs = append(evs, ev)
		return true
	})
	return evs, got
}

// assertSameAsComplete fails unless a streamed response equals the
// conversion of the equivalent complete-response fixture.
func assertSameAsComplete(t *testing.T, got *model.Response, complete string) {
	t.Helper()
	want, err := parseChatFixture(t, complete)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || !reflect.DeepEqual(*got, want) {
		t.Fatalf("streamed response\n got %+v\nwant %+v", got, want)
	}
}

func TestChatStreamText(t *testing.T) {
	p, rec, tr := chatSSEServer(t, "chat_stream_text.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 3 || evs[0].Kind != model.StreamTextDelta || evs[0].Delta != "Hello " || evs[0].OutputIndex != 0 ||
		evs[1].Delta != "there." || evs[1].OutputIndex != 0 || evs[2].Kind != model.StreamCompleted {
		t.Fatalf("events %+v", evs)
	}
	assertSameAsComplete(t, evs[2].Response, "chat_text.json")
	if !tr.closed.Load() {
		t.Fatal("body not closed")
	}
	assertJSON(t, field(t, rec.body(0), "stream_options"), `{"include_usage":true}`)
	if rec.header(0).Get("Accept") != "text/event-stream" || rec.paths[0] != "/v1/chat/completions" {
		t.Fatalf("accept %q path %q", rec.header(0).Get("Accept"), rec.paths[0])
	}
}

func TestChatStreamParallelToolCalls(t *testing.T) {
	p, _, _ := chatSSEServer(t, "chat_stream_tools.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	last := evs[len(evs)-1]
	if last.Kind != model.StreamCompleted {
		t.Fatalf("last %+v", last)
	}
	args := map[string]string{}
	for _, ev := range evs[1 : len(evs)-1] {
		if ev.Kind != model.StreamFunctionCallArgumentsDelta {
			t.Fatalf("event %+v", ev)
		}
		want := map[string]int{"call_1": 1, "call_2": 2}[ev.CallID]
		if want == 0 || ev.OutputIndex != want {
			t.Fatalf("delta %+v", ev)
		}
		args[ev.CallID] += ev.Delta
	}
	if args["call_1"] != `{"city":"Oslo"}` || args["call_2"] != `{"city":"Rome"}` {
		t.Fatalf("arguments %v", args)
	}
	if evs[0].Kind != model.StreamTextDelta || evs[0].OutputIndex != 0 {
		t.Fatalf("text %+v", evs[0])
	}
	assertSameAsComplete(t, last.Response, "chat_tool_calls.json")
}

func TestChatStreamUsageWithoutDone(t *testing.T) {
	p, _, _ := chatSSEServer(t, "chat_stream_usage.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 2 || evs[1].Kind != model.StreamCompleted {
		t.Fatalf("events %+v", evs)
	}
	assertSameAsComplete(t, evs[1].Response, "chat_text.json")
}

func TestChatStreamOutputOrderByFirstAppearance(t *testing.T) {
	body := `data: {"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}

data: {"id":"c","choices":[{"index":0,"delta":{"content":"after"}}]}

data: {"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"g","arguments":""}}]}}]}

data: {"id":"c","choices":[{"index":1,"delta":{"content":"other choice"}}]}

data: {"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	evs, err := streamChatString(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 3 || evs[0].OutputIndex != 0 || evs[0].CallID != "call_1" ||
		evs[1].Kind != model.StreamTextDelta || evs[1].OutputIndex != 1 || evs[1].Delta != "after" {
		t.Fatalf("events %+v", evs)
	}
	out := evs[2].Response.Output
	if len(out) != 3 || out[0].ToolCall.ID != "call_1" || *out[1].Text != "after" || out[2].ToolCall.ID != "call_2" ||
		string(out[2].ToolCall.Arguments) != "{}" {
		t.Fatalf("outputs %+v", out)
	}
}

func TestChatStreamFailures(t *testing.T) {
	cases := []struct {
		name, body string
		deltas     int
		check      func(error) bool
	}{
		{"truncation", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"The\"}}]}\n\n" +
			"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" answer\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n", 2,
			func(err error) bool { var ie *IncompleteError; return errors.As(err, &ie) && ie.Reason == "length" }},
		{"connection drops mid-answer", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n", 1,
			func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
		{"done without finish reason", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: [DONE]\n\n", 1,
			func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
		{"error chunk", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"}}]}\n\n" +
			`data: {"error":{"type":"server_error","code":"overloaded","message":"SECRET"}}` + "\n\n", 1,
			func(err error) bool {
				var ae *APIError
				return errors.As(err, &ae) && ae.Type == "server_error" && ae.Code == "overloaded" && ae.RequestID == "req_x" &&
					!strings.Contains(err.Error(), "SECRET")
			}},
		{"not JSON", "data: nope\n\n", 0, func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
		{"refusal and content", "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\",\"refusal\":\"b\"},\"finish_reason\":\"stop\"}]}\n\n", 1,
			func(err error) bool { return errors.Is(err, ErrInvalidResponse) }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			evs, err := streamChatString(c.body)
			if len(evs) != c.deltas || !c.check(err) {
				t.Fatalf("got %d events, %v", len(evs), err)
			}
		})
	}
}

func TestChatStreamRefusalIsCollected(t *testing.T) {
	evs, err := streamChatString("data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"I can't \"}}]}\n\n" +
		"data: {\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"help with that.\"},\"finish_reason\":\"stop\"}]}\n\n")
	if err != nil || len(evs) != 1 || evs[0].Kind != model.StreamCompleted {
		t.Fatalf("got %+v, %v", evs, err)
	}
	if o := evs[0].Response.Output[0]; o.Kind != model.OutputRefusal || *o.Text != "I can't help with that." {
		t.Fatalf("output %+v", o)
	}
}

func TestChatStreamFailureBeforeBodyIsOneRequest(t *testing.T) {
	data := fixture(t, "chat_stream_text.sse")
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, n int) {
		if n == 0 {
			w.WriteHeader(503)
			return
		}
		_, _ = w.Write(data)
	})
	p, s := newChatTestProvider(t, srv)
	_, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	var ae *APIError
	if !errors.As(err, &ae) || !ae.Retryable() {
		t.Fatalf("got %v", err)
	}
	if rec.calls() != 1 || len(s.all()) != 0 {
		t.Fatalf("calls %d waits %v", rec.calls(), s.all())
	}
}

func TestChatStreamFailureAfterFirstDelta(t *testing.T) {
	data := string(fixture(t, "chat_stream_text.sse"))
	cut := strings.Index(data, `{"content":"there."}`)
	p, rec, tr := chatSSEServer(t, "chat_stream_text.sse", cut)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if !errors.Is(err, ErrInvalidResponse) || len(evs) != 1 || rec.calls() != 1 || !tr.closed.Load() {
		t.Fatalf("got %d events, %v, %d calls, closed %v", len(evs), err, rec.calls(), tr.closed.Load())
	}
}

func TestChatStreamedRunWithAgentTool(t *testing.T) {
	text := fixture(t, "chat_stream_text.sse")
	nested := fixture(t, "chat_text.json")
	srv, rec := testServer(t, func(w http.ResponseWriter, r *http.Request, n int) {
		switch {
		case r.Header.Get("Accept") != "text/event-stream":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(nested)
		case n == 0:
			_, _ = w.Write([]byte(`data: {"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"helper","arguments":"{\"input\":\"go\"}"}}]},"finish_reason":"tool_calls"}]}` +
				"\n\ndata: [DONE]\n\n"))
		default:
			_, _ = w.Write(text)
		}
	})
	p, _ := newChatTestProvider(t, srv)
	helperAgent, err := agent.New("Helper", agent.WithModel("gpt-test"))
	if err != nil {
		t.Fatal(err)
	}
	helper, err := agent.NewAgentTool(helperAgent, agent.WithAgentToolName("helper"))
	if err != nil {
		t.Fatal(err)
	}
	root, err := agent.New("Root", agent.WithModel("gpt-test"), agent.WithAgentTools(helper))
	if err != nil {
		t.Fatal(err)
	}
	rn, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := rn.RunStreamed(context.Background(), root, items.UserMessage("hi"))
	if err != nil {
		t.Fatal(err)
	}
	for range stream.Events() {
	}
	res, err := stream.Result()
	if err != nil || res.FinalOutput != "Hello there." {
		t.Fatalf("got %v, %v", res, err)
	}
	if rec.calls() != 3 {
		t.Fatalf("%d calls", rec.calls())
	}
	streamed := []bool{field(t, rec.body(0), "stream") != nil, field(t, rec.body(1), "stream") != nil, field(t, rec.body(2), "stream") != nil}
	if !reflect.DeepEqual(streamed, []bool{true, false, true}) {
		t.Fatalf("streamed %v", streamed)
	}
	assertNoProviderGoroutines(t)
}

func TestChatConsumerStopsEarly(t *testing.T) {
	p, _, tr := chatSSEServer(t, "chat_stream_text.sse", 0)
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

func TestChatStreamCancelled(t *testing.T) {
	var once sync.Once
	release := make(chan struct{})
	srv, _ := testServer(t, func(w http.ResponseWriter, r *http.Request, _ int) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`data: {"choices":[{"index":0,"delta":{"content":"a"}}]}` + "\n\n"))
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-release:
		}
	})
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	tr := &trackingTransport{base: srv.Client().Transport}
	p, _ := newChatTestProvider(t, srv, WithHTTPClient(&http.Client{Transport: tr}))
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
	if got == nil || n != 1 || !tr.closed.Load() {
		t.Fatalf("got %v after %d events, closed %v", got, n, tr.closed.Load())
	}
	assertNoProviderGoroutines(t)
}

func TestChatStreamToolCallsWithoutIndex(t *testing.T) {
	// A compatible server that sends each call whole and omits "index".
	a := newChatAccumulator()
	for _, raw := range []string{
		`{"id":"x","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"w","arguments":"{\"a\":1}"}}]}}]}`,
		`{"id":"x","choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_2","type":"function","function":{"name":"w","arguments":"{\"b\":2}"}}]},"finish_reason":"tool_calls"}]}`,
	} {
		var c chatChunk
		if err := json.Unmarshal([]byte(raw), &c); err != nil {
			t.Fatal(err)
		}
		a.add(c)
	}
	resp, err := a.response()
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Output) != 2 {
		t.Fatalf("%+v", resp.Output)
	}
	for i, want := range []string{`{"a":1}`, `{"b":2}`} {
		if tc := resp.Output[i].ToolCall; tc == nil || tc.ID != fmt.Sprintf("call_%d", i+1) || string(tc.Arguments) != want {
			t.Fatalf("output %d: %+v", i, resp.Output[i].ToolCall)
		}
	}
}
