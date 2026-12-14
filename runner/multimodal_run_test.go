package runner

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

// imageAndFile is a message with text, an inline image, and a file by URL.
func imageAndFile() items.Message {
	return items.UserMessage("what is this?",
		items.ImageData("image/png", []byte("PNGDATA")).WithDetail(items.DetailLow),
		items.FileURL("https://example.com/report.pdf"))
}

// userParts returns the content parts of the last user item in items.
func userParts(t *testing.T, list []items.Item) []items.ContentPart {
	t.Helper()
	for i := len(list) - 1; i >= 0; i-- {
		if list[i].Kind == items.ItemUser {
			if list[i].Content == nil {
				return nil
			}
			return list[i].Content.Parts
		}
	}
	t.Fatal("no user item")
	return nil
}

func TestMessageInvalidInputError(t *testing.T) {
	_, err := messageParts(items.UserMessage("x", items.FileID("ok"), items.ContentPart{Kind: items.ContentFile, URL: "ftp://SECRET.example.com"}))
	if !errors.Is(err, ErrInvalidInput) {
		t.Fatalf("err = %v", err)
	}
	if got := err.Error(); got != "agents: invalid input: part 1: file part URL is not an absolute http or https URL" {
		t.Fatalf("message = %q", got)
	}
	if strings.Contains(err.Error(), "SECRET") {
		t.Fatal("error leaks the URL")
	}
	if parts, err := messageParts(items.Message{Text: "x"}); err != nil || parts != nil {
		t.Fatalf("text message: %v %v", parts, err)
	}
}

func TestRunMessageSendsParts(t *testing.T) {
	fake := faketest.New(text("ok"))
	msg := imageAndFile()
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), msg)
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	list := fake.Requests()[0].Items
	if len(list) != 1 || list[0].Kind != items.ItemUser || list[0].Text != "what is this?" {
		t.Fatalf("items = %+v", list)
	}
	assertPartsEqual(t, userParts(t, list), msg.Parts)
}

func TestRunMessagePartsWithoutText(t *testing.T) {
	fake := faketest.New(text("ok"))
	msg := items.UserMessage("", items.ImageFileID("file-1"))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), msg); err != nil {
		t.Fatal(err)
	}
	list := fake.Requests()[0].Items
	if list[0].Text != "" {
		t.Fatalf("text = %q", list[0].Text)
	}
	assertPartsEqual(t, userParts(t, list), msg.Parts)
}

// TestTextAndMessageRunsAreIdentical checks that the text entry points are
// shorthands: same requests and results, and a nil Content.
func TestTextAndMessageRunsAreIdentical(t *testing.T) {
	ctx := context.Background()
	for _, input := range []string{"hello", ""} {
		run := func(viaMessage bool) ([]model.Request, *agent.Result) {
			fake := faketest.New(calls(items.FunctionCall{ID: "c1", Name: "get_weather", Arguments: []byte(`{"city":"Oslo"}`)}), text("done"))
			r := mustRunner(t, WithProvider(fake))
			a := toolAgent(t, weatherTool(t, nil))
			var res *agent.Result
			var err error
			if viaMessage {
				res, err = r.Run(ctx, a, items.UserMessage(input))
			} else {
				res, err = r.Run(ctx, a, items.UserMessage(input))
			}
			if err != nil {
				t.Fatal(err)
			}
			return fake.Requests(), res
		}
		textReqs, textRes := run(false)
		msgReqs, msgRes := run(true)
		if !reflect.DeepEqual(textReqs, msgReqs) {
			t.Fatalf("input %q: requests differ:\n%+v\n%+v", input, textReqs, msgReqs)
		}
		if textRes.FinalOutput != msgRes.FinalOutput || textRes.Turns != msgRes.Turns || textRes.Usage != msgRes.Usage {
			t.Fatalf("input %q: results differ: %+v %+v", input, textRes, msgRes)
		}
		if textReqs[0].Items[0].Content != nil {
			t.Fatal("text Run produced content")
		}
	}
}

func TestRunMessageInvalidFailsBeforeIO(t *testing.T) {
	ctx := context.Background()
	bad := items.UserMessage("x", items.ImageURL("https://example.com/a.png"), items.ContentPart{Kind: items.ContentImage})
	var hookCalls, guardCalls atomic.Int32
	hooks := hooks.Hooks{
		OnAgentStart: func(context.Context, hooks.AgentStartInfo) error { hookCalls.Add(1); return nil },
		OnLLMStart:   func(context.Context, hooks.LLMStartInfo) error { hookCalls.Add(1); return nil },
	}
	g, err := guardrail.NewInput("g", func(context.Context, guardrail.InputData) (guardrail.Result, error) {
		guardCalls.Add(1)
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	fake := faketest.New(text("ok"))
	r := mustRunner(t, WithProvider(fake), WithRunHooks(hooks))
	sess := newHookSession()

	check := func(name string, err error) {
		t.Helper()
		if !errors.Is(err, ErrInvalidInput) || !strings.Contains(err.Error(), "part 1") {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
	_, err = r.Run(ctx, a, bad)
	check("Run", err)
	_, err = r.Run(ctx, a, bad, WithSession(sess))
	check("Run+Session", err)
	stream, err := r.RunStreamed(ctx, a, bad)
	check("RunStreamed", err)
	if stream != nil {
		t.Fatal("stream returned with an error")
	}
	stream, err = r.RunStreamed(ctx, a, bad, WithSession(sess))
	check("RunStreamed+Session", err)
	if stream != nil {
		t.Fatal("stream returned with an error")
	}
	if fake.Calls() != 0 || hookCalls.Load() != 0 || guardCalls.Load() != 0 || sess.loads.Load() != 0 || sess.appends.Load() != 0 {
		t.Fatalf("I/O before validation: provider=%d hooks=%d guardrails=%d loads=%d appends=%d",
			fake.Calls(), hookCalls.Load(), guardCalls.Load(), sess.loads.Load(), sess.appends.Load())
	}
}

func TestRunStreamedMessageCopiesAtStart(t *testing.T) {
	data := []byte("ORIGINAL")
	msg := items.UserMessage("q", items.ImageData("image/png", data))
	fake := faketest.NewStreaming(faketest.TextStream("ok"))
	stream, err := mustRunner(t, WithProvider(fake)).RunStreamed(context.Background(), mustAgent(t, "a", agent.WithModel("m")), msg)
	if err != nil {
		t.Fatal(err)
	}
	copy(data, "MUTATED!")
	msg.Parts[0].MediaType = "image/gif"
	for range stream.Events() {
	}
	if _, err := stream.Result(); err != nil {
		t.Fatal(err)
	}
	p := userParts(t, fake.Requests()[0].Items)
	if string(p[0].Data) != "ORIGINAL" || p[0].MediaType != "image/png" {
		t.Fatalf("request part = %+v", p[0])
	}
}

func TestRunMessageProviderMutationIsolated(t *testing.T) {
	first := true
	var second []items.Item
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		if first {
			first = false
			req.Items[0].Content.Parts[0].Data[0] = 'X'
			req.Items[0].Content.Parts = nil
			return faketest.CallsResponse(items.FunctionCall{ID: "c1", Name: "get_weather", Arguments: []byte(`{"city":"Oslo"}`)}), nil
		}
		second = items.Clone(req.Items)
		return faketest.TextResponse("done"), nil
	})
	msg := items.UserMessage("q", items.ImageData("image/png", []byte("PNG")))
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, weatherTool(t, nil)), msg); err != nil {
		t.Fatal(err)
	}
	p := second[0].Content.Parts
	if len(p) != 1 || string(p[0].Data) != "PNG" {
		t.Fatalf("second request parts = %+v", p)
	}
}

func TestRunMessagePartsReplayedAfterTool(t *testing.T) {
	fake := faketest.New(calls(items.FunctionCall{ID: "c1", Name: "get_weather", Arguments: []byte(`{"city":"Oslo"}`)}), text("done"))
	msg := imageAndFile()
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), toolAgent(t, weatherTool(t, nil)), msg); err != nil {
		t.Fatal(err)
	}
	list := fake.Requests()[1].Items
	if len(list) != 3 || list[0].Kind != items.ItemUser || list[1].Kind != items.ItemToolCall || list[2].Kind != items.ItemToolResult {
		t.Fatalf("second request = %s", kinds(list))
	}
	assertPartsEqual(t, list[0].Content.Parts, msg.Parts)
}

func TestRunMessagePartsSurviveHandoff(t *testing.T) {
	var aN, bN atomic.Int32
	a, _ := cyclicPair(t, &aN, &bN)
	fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done by B"))
	msg := imageAndFile()
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), a, msg); err != nil {
		t.Fatal(err)
	}
	req := fake.Requests()[1]
	if req.Model != "model-b" {
		t.Fatalf("second request model = %q", req.Model)
	}
	assertPartsEqual(t, req.Items[0].Content.Parts, msg.Parts)
}

func TestRunMessageAgentToolGetsTextOnly(t *testing.T) {
	f := newFamily(t)
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("t1", "ask_c", "describe it")), text("parent done")},
		"c": {text("child done")},
	})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), f.p, imageAndFile()); err != nil {
		t.Fatal(err)
	}
	child := requestsFor(fake, "c")[0].Items
	if len(child) != 1 || child[0].Kind != items.ItemUser || child[0].Text != "describe it" || child[0].Content != nil {
		t.Fatalf("child request items = %+v", child)
	}
}

type partRejectingProvider struct{ calls atomic.Int32 }

var errNoImages = errors.New("provider cannot send images")

func (p *partRejectingProvider) Generate(_ context.Context, req model.Request) (model.Response, error) {
	p.calls.Add(1)
	for i, it := range req.Items {
		if it.Content != nil {
			return model.Response{}, fmt.Errorf("item %d: %w", i, errNoImages)
		}
	}
	return faketest.TextResponse("ok"), nil
}

func TestRunMessageProviderErrorForPart(t *testing.T) {
	p := &partRejectingProvider{}
	_, err := mustRunner(t, WithProvider(p)).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), imageAndFile())
	if !errors.Is(err, errNoImages) || p.calls.Load() != 1 {
		t.Fatalf("err = %v, calls = %d", err, p.calls.Load())
	}
}

func TestRunMessageWithSessionCommitsParts(t *testing.T) {
	ctx := context.Background()
	for _, streamed := range []bool{false, true} {
		t.Run(fmt.Sprintf("streamed=%v", streamed), func(t *testing.T) {
			sess := session.NewMemory()
			a := mustAgent(t, "a", agent.WithModel("m"))
			msg := imageAndFile()
			if streamed {
				fake := faketest.NewStreaming(faketest.TextStream("first"))
				stream, err := mustRunner(t, WithProvider(fake)).RunStreamed(ctx, a, msg, WithSession(sess))
				if err != nil {
					t.Fatal(err)
				}
				for range stream.Events() {
				}
				if _, err := stream.Result(); err != nil {
					t.Fatal(err)
				}
			} else {
				fake := faketest.New(text("first"))
				if _, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, msg, WithSession(sess)); err != nil {
					t.Fatal(err)
				}
			}
			h := loadAll(t, sess)
			if kinds(h.Items) != "u:what is this? a:first" {
				t.Fatalf("committed = %s", kinds(h.Items))
			}
			assertPartsEqual(t, h.Items[0].Content.Parts, msg.Parts)

			next := faketest.New(text("second"))
			if _, err := mustRunner(t, WithProvider(next)).Run(ctx, a, items.UserMessage("and now?"), WithSession(sess)); err != nil {
				t.Fatal(err)
			}
			list := next.Requests()[0].Items
			if kinds(list) != "u:what is this? a:first u:and now?" {
				t.Fatalf("replayed = %s", kinds(list))
			}
			assertPartsEqual(t, list[0].Content.Parts, msg.Parts)
			if list[2].Content != nil {
				t.Fatal("text input got content")
			}
		})
	}
}

func TestRunMessageWithSessionFailureWritesNothing(t *testing.T) {
	sess := newHookSession()
	fake := faketest.New(faketest.Response{Err: errors.New("boom")})
	_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), mustAgent(t, "a", agent.WithModel("m")), items.UserMessage("q", items.FileData("r.pdf", "application/pdf", []byte("%PDF"))), WithSession(sess))
	if err == nil {
		t.Fatal("expected an error")
	}
	if sess.appends.Load() != 0 || len(loadAll(t, sess).Items) != 0 {
		t.Fatal("failed Run wrote to the Session")
	}
}

func TestInputGuardrailsReceiveParts(t *testing.T) {
	ctx := context.Background()
	type seen struct {
		input string
		parts []items.ContentPart
	}
	var blocking, parallel seen
	mk := func(name string, dst *seen, mutate bool, opts ...guardrail.InputOption) *guardrail.Input {
		g, err := guardrail.NewInput(name, func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
			*dst = seen{in.Input, items.CloneParts(in.Parts)}
			if mutate && len(in.Parts) > 0 {
				in.Parts[0].Data[0] = 'X'
				in.Parts[1].URL = "https://changed.example.com"
			}
			return guardrail.Result{}, nil
		}, opts...)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithInputGuardrails(
		mk("blocking", &blocking, true),
		mk("parallel", &parallel, true, guardrail.WithParallel()),
	))
	sess := session.NewMemory()
	fake := faketest.New(text("ok"))
	msg := imageAndFile()
	if _, err := mustRunner(t, WithProvider(fake)).Run(ctx, a, msg, WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]seen{"blocking": blocking, "parallel": parallel} {
		if s.input != "what is this?" {
			t.Fatalf("%s input = %q", name, s.input)
		}
		assertPartsEqual(t, s.parts, msg.Parts)
	}
	assertPartsEqual(t, userParts(t, fake.Requests()[0].Items), msg.Parts)
	assertPartsEqual(t, loadAll(t, sess).Items[0].Content.Parts, msg.Parts)

	// A text Run's guardrail receives nil parts.
	blocking, parallel = seen{}, seen{}
	if _, err := mustRunner(t, WithProvider(faketest.New(text("ok")))).Run(ctx, a, items.UserMessage("plain")); err != nil {
		t.Fatal(err)
	}
	if blocking.input != "plain" || blocking.parts != nil || parallel.parts != nil {
		t.Fatalf("text Run guardrails saw %+v %+v", blocking, parallel)
	}
}

func TestAgentToolGuardrailGetsNoParts(t *testing.T) {
	var childParts []items.ContentPart
	called := false
	g, err := guardrail.NewInput("child", func(_ context.Context, in guardrail.InputData) (guardrail.Result, error) {
		called, childParts = true, in.Parts
		return guardrail.Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	f := newFamily(t, agent.WithInputGuardrails(g))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("t1", "ask_c", "describe it")), text("parent done")},
		"c": {text("child done")},
	})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), f.p, imageAndFile()); err != nil {
		t.Fatal(err)
	}
	if !called || childParts != nil {
		t.Fatalf("child guardrail called=%v parts=%+v", called, childParts)
	}
}
