package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

const badWeather = `{"city":"Oslo","temp_c":"SECRET-WARM"}` // schema violation

func TestInvalidFinalOutputRetriesOption(t *testing.T) {
	fake := faketest.New()
	if r := mustRunner(t, WithProvider(fake)); r.invalidOutputRetries != 0 {
		t.Errorf("default = %d", r.invalidOutputRetries)
	}
	if r := mustRunner(t, WithProvider(fake), WithInvalidFinalOutputRetries(2)); r.invalidOutputRetries != 2 {
		t.Errorf("set = %d", r.invalidOutputRetries)
	}
	for _, n := range []int{0, -1} {
		if _, err := New(WithProvider(fake), WithInvalidFinalOutputRetries(n)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%d: %v", n, err)
		}
	}
}

func TestInvalidFinalOutputIsNotRetriedByDefault(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(text(badWeather), text(validWeather))
	_, err := runWith(t, fake, a, "hi")
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())
	if fake.Calls() != 1 {
		t.Errorf("calls = %d", fake.Calls())
	}
}

func TestInvalidFinalOutputRetrySucceeds(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(withUsage(text(badWeather), 10, 5), withUsage(text(validWeather), 20, 6))
	res, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(2))
	if err != nil || res.FinalOutput != validWeather || res.OutputRetries != 1 || res.Turns != 2 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if res.Usage.TotalTokens != 41 {
		t.Errorf("usage = %+v: the rejected turn must count", res.Usage)
	}
	// The second request shows the model its rejected answer and why.
	reqs := fake.Requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests", len(reqs))
	}
	got := reqs[1].Items
	if len(got) != 3 || got[0].Kind != items.ItemUser || got[1].Kind != items.ItemAssistant || got[1].Text != badWeather || got[2].Kind != items.ItemUser {
		t.Fatalf("second request items: %+v", got)
	}
	if c := got[2].Text; !strings.Contains(c, "schema violation") || strings.Contains(c, "SECRET-WARM") {
		t.Errorf("correction = %q: it must name the reason and never repeat a value", c)
	}
	// The history of the result holds the exchange.
	if kinds(res.History()) != "u:hi a:"+badWeather+" u:"+got[2].Text+" a:"+validWeather {
		t.Errorf("history = %s", kinds(res.History()))
	}
}

func TestInvalidFinalOutputRetriesAreBounded(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(text(badWeather), text(`not json`), text(badWeather), text(validWeather))
	_, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(2))
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())
	if fake.Calls() != 3 {
		t.Errorf("calls = %d, want the first answer and two retries", fake.Calls())
	}
	// After the retries, the handler of the last resort still gets its turn.
	var handled int
	h := WithRecoveryHandler(func(context.Context, RecoveryInput) (RecoveryDecision, error) {
		handled++
		return RecoveryDecision{Recover: true, Output: validWeather}, nil
	})
	fake = faketest.New(text(badWeather), text(badWeather))
	res, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(1), h)
	if err != nil || handled != 1 || !errors.Is(res.Recovered, output.ErrInvalidFinal) || res.OutputRetries != 1 || fake.Calls() != 2 {
		t.Fatalf("res=%+v err=%v handled=%d calls=%d", res, err, handled, fake.Calls())
	}
}

func TestInvalidFinalOutputRetriesStayInsideTheTurnLimit(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(text(badWeather), text(badWeather), text(badWeather), text(validWeather))
	_, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(9), WithMaxTurns(2))
	// The second rejection finds no turn left: it fails as it would
	// without retries, instead of recording a correction nobody reads.
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())
	if fake.Calls() != 2 {
		t.Fatalf("calls=%d", fake.Calls())
	}
}

func TestInvalidFinalOutputRetryScope(t *testing.T) {
	t.Run("nested executions are not retried", func(t *testing.T) {
		child := structuredAgent(t, "C")
		parent := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask"))))
		fake := routedProvider(map[string][]faketest.Response{
			"p":   {calls(atcall("p1", "ask", "q")), text("done")},
			"m-C": {text(badWeather), text(validWeather)},
		})
		_, err := runWith(t, fake, parent, "hi", WithInvalidFinalOutputRetries(3), WithToolErrorPolicy(ToolErrorPolicy{}))
		if !errors.Is(err, output.ErrInvalidFinal) {
			t.Fatalf("err = %v", err)
		}
		if n := len(requestsFor(fake, "m-C")); n != 1 {
			t.Errorf("the nested execution called its model %d times", n)
		}
	})
	t.Run("a text agent is unaffected", func(t *testing.T) {
		a := mustAgent(t, "a", agent.WithModel("m"))
		res, err := runWith(t, faketest.New(text("hello")), a, "hi", WithInvalidFinalOutputRetries(2))
		if err != nil || res.OutputRetries != 0 {
			t.Fatalf("res=%+v err=%v", res, err)
		}
	})
}

func TestInvalidFinalOutputRetryStreamsAndCommits(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(text(badWeather), text(validWeather))
	r := mustRunner(t, WithProvider(fake), WithInvalidFinalOutputRetries(1))
	stream := mustStream(t, r, a, "hi")
	var texts []string
	for _, ev := range collect(stream) {
		if ie, ok := ev.(ItemEvent); ok && ie.Item.Kind == items.ItemAssistant {
			texts = append(texts, ie.Item.Text)
		}
	}
	if res, err := stream.Result(); err != nil || res.OutputRetries != 1 || len(texts) != 2 || texts[0] != badWeather || texts[1] != validWeather {
		t.Fatalf("res=%+v err=%v texts=%v", res, err, texts)
	}

	s := session.NewMemory()
	fake = faketest.New(text(badWeather), text(validWeather))
	r = mustRunner(t, WithProvider(fake), WithInvalidFinalOutputRetries(1))
	if _, err := runSession(t, r, s, a, "hi"); err != nil {
		t.Fatal(err)
	}
	if got := kinds(loadAll(t, s).Items); !strings.HasPrefix(got, "u:hi a:"+badWeather+" u:") || !strings.HasSuffix(got, " a:"+validWeather) {
		t.Errorf("session = %s", got)
	}
}

func TestInvalidFinalOutputRetriesSurvivePause(t *testing.T) {
	rec := &recorder{}
	risky := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	a := structuredAgent(t, "a", agent.WithTools(risky))
	script := func(resps ...faketest.Response) *faketest.Provider { return faketest.New(resps...) }
	pauser := mustRunner(t, WithInvalidFinalOutputRetries(1), WithProvider(script(
		text(badWeather), calls(call("c1", "risky", `{"n":1}`)))))
	ie := pausedRun(t, pauser, a)
	_ = ie.State.Approve("c1")
	data, err := json.Marshal(ie.State)
	if err != nil || !strings.Contains(string(data), `"output_retries":1`) {
		t.Fatalf("state JSON %s (%v)", data, err)
	}
	var st RunState
	if err := json.Unmarshal(data, &st); err != nil {
		t.Fatal(err)
	}
	// The retry used before the pause is not given again after it.
	resumer := mustRunner(t, WithInvalidFinalOutputRetries(1), WithProvider(script(text(badWeather), text(validWeather))))
	_, err = resumer.Resume(context.Background(), a, &st)
	wantFinalOutputError(t, err, output.ReasonSchemaViolation, a.ID())

	var again RunState
	_ = json.Unmarshal(data, &again)
	roomy := mustRunner(t, WithInvalidFinalOutputRetries(2), WithProvider(script(text(badWeather), text(validWeather))))
	if res, err := roomy.Resume(context.Background(), a, &again); err != nil || res.OutputRetries != 2 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	var neg RunState
	if err := json.Unmarshal([]byte(strings.Replace(string(data), `"output_retries":1`, `"output_retries":-1`, 1)), &neg); !errors.Is(err, ErrInvalidRunState) {
		t.Errorf("negative retries: %v", err)
	}
}

func TestInvalidOutputRetryIgnoresWrappedFinalOutputError(t *testing.T) {
	a := structuredAgent(t, "a")
	// A rejection from another Run, carrying its own rejected text.
	_, foreign := mustWeatherOut(t).Decode("FOREIGN", "other")
	inner, ok := foreign.(*output.Error)
	if !ok {
		t.Fatalf("foreign rejection = %v", foreign)
	}
	fake := faketest.New(faketest.Response{Err: inner}, text(validWeather))
	_, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(2))
	if !errors.Is(err, output.ErrInvalidFinal) || fake.Calls() != 1 {
		t.Fatalf("err=%v calls=%d: a foreign rejection must not be retried", err, fake.Calls())
	}
}

func TestInvalidOutputRetryNotChargedWhenRecovered(t *testing.T) {
	a := structuredAgent(t, "a")
	fake := faketest.New(text(badWeather), text(validWeather))
	sess := session.NewMemory()
	h := WithRecoveryHandler(func(context.Context, RecoveryInput) (RecoveryDecision, error) {
		return RecoveryDecision{Recover: true, Output: validWeather}, nil
	})
	r := mustRunner(t, WithProvider(fake), WithInvalidFinalOutputRetries(3), WithMaxTurns(1), h)
	res, err := r.Run(context.Background(), a, items.UserMessage("hi"), WithSession(sess))
	if err != nil || res.OutputRetries != 0 || fake.Calls() != 1 {
		t.Fatalf("res=%+v err=%v calls=%d", res, err, fake.Calls())
	}
	items, _ := sess.Load(context.Background())
	if got := kinds(items.Items); strings.Contains(got, "not accepted") {
		t.Errorf("session holds a correction the model never saw: %s", got)
	}
}

func TestInvalidOutputRetryKeepsTheWholeResponse(t *testing.T) {
	a := structuredAgent(t, "a")
	bad := badWeather
	first := model.Response{Output: []model.Output{
		faketest.ReasoningOutput("rs1", "thinking"),
		faketest.ProviderOutput("p1", "web_search_call", `{"q":"x"}`),
		{Kind: model.OutputText, ID: "msg1", Text: &bad},
	}}
	fake := faketest.New(resp(first), text(validWeather))
	res, err := runWith(t, fake, a, "hi", WithInvalidFinalOutputRetries(1))
	if err != nil || res.OutputRetries != 1 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	got := fake.Requests()[1].Items
	if len(got) != 5 || got[1].Kind != items.ItemReasoning || got[1].ID != "rs1" ||
		got[2].Kind != items.ItemProvider || got[3].Kind != items.ItemAssistant || got[3].ID != "msg1" || got[4].Kind != items.ItemUser {
		t.Fatalf("second request items: %s", kinds(got))
	}
}

func TestInvalidOutputRetryResponseChaining(t *testing.T) {
	a := structuredAgent(t, "a")
	chain := func(fake faketest.Chaining) []string {
		t.Helper()
		r := mustRunner(t, WithProvider(fake), WithResponseChaining(), WithInvalidFinalOutputRetries(3))
		res, err := r.Run(context.Background(), a, items.UserMessage("hi"))
		if err != nil || res.OutputRetries != 2 {
			t.Fatalf("res=%+v err=%v", res, err)
		}
		var out []string
		for _, rq := range fake.Requests() {
			out = append(out, chainReq(rq))
		}
		return out
	}
	// Each retry continues from the response it corrects.
	got := chain(faketest.NewChaining(
		resp(faketest.WithID("r1", faketest.TextResponse(badWeather))),
		resp(faketest.WithID("r2", faketest.TextResponse(badWeather))),
		resp(faketest.WithID("r3", faketest.TextResponse(validWeather))),
	))
	if len(got) != 3 || !strings.HasPrefix(got[0], "|u:hi") || !strings.HasPrefix(got[1], "r1|u:") || strings.Contains(got[1], "a:") ||
		!strings.HasPrefix(got[2], "r2|u:") || strings.Contains(got[2], "a:") {
		t.Fatalf("requests = %q", got)
	}
	// Without a response ID the history is sent again.
	got = chain(faketest.NewChaining(text(badWeather), text(badWeather), text(validWeather)))
	if !strings.HasPrefix(got[1], "|u:hi a:") || !strings.HasPrefix(got[2], "|u:hi a:") {
		t.Fatalf("requests = %q", got)
	}
}
