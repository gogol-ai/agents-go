package runner

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/hooks"
	"github.com/gogol-ai/agents-go/items"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/model"
)

func temp(t *testing.T, s model.Settings) float64 {
	t.Helper()
	if s.Temperature == nil {
		t.Fatal("temperature is unset")
	}
	return *s.Temperature
}

// --- 1.2 validation, copy, merge ---

func TestValidateSettings(t *testing.T) {
	valid := []model.Settings{
		{},
		{Temperature: model.Ptr(0.0), TopP: model.Ptr(1.0), FrequencyPenalty: model.Ptr(-2.0), PresencePenalty: model.Ptr(2.0),
			MaxOutputTokens: model.Ptr(1), ToolChoice: model.ToolChoiceRequired, ParallelToolCalls: model.Ptr(false),
			Extra: extra("reasoning", `{"effort":"low"}`, "n", `1`)},
		{ToolChoice: model.ToolChoiceTool("x")},
	}
	for i, s := range valid {
		if err := model.ValidateSettings(s); err != nil {
			t.Errorf("valid[%d]: %v", i, err)
		}
	}
	invalid := map[string]model.Settings{
		"nan temperature":   {Temperature: model.Ptr(math.NaN())},
		"inf temperature":   {Temperature: model.Ptr(math.Inf(1))},
		"negative temp":     {Temperature: model.Ptr(-0.1)},
		"nan top-p":         {TopP: model.Ptr(math.NaN())},
		"negative top-p":    {TopP: model.Ptr(-1.0)},
		"inf frequency":     {FrequencyPenalty: model.Ptr(math.Inf(-1))},
		"nan presence":      {PresencePenalty: model.Ptr(math.NaN())},
		"zero max tokens":   {MaxOutputTokens: model.Ptr(0)},
		"negative max":      {MaxOutputTokens: model.Ptr(-5)},
		"empty tool name":   {ToolChoice: model.ToolChoiceTool("")},
		"invalid extra":     {Extra: extra("k", `{oops`)},
		"empty extra value": {Extra: extra("k", ``)},
		"empty extra key":   {Extra: extra("", `1`)},
	}
	for name, s := range invalid {
		if err := model.ValidateSettings(s); !errors.Is(err, model.ErrInvalidSettings) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestCloneSettingsIsIndependent(t *testing.T) {
	orig := model.Settings{Temperature: model.Ptr(0.5), MaxOutputTokens: model.Ptr(10), ParallelToolCalls: model.Ptr(true), Extra: extra("k", `"v"`)}
	c := model.CloneSettings(orig)
	*c.Temperature, *c.MaxOutputTokens, *c.ParallelToolCalls = 9, 99, false
	c.Extra["k"][1] = 'X'
	c.Extra["new"] = json.RawMessage(`1`)
	if *orig.Temperature != 0.5 || *orig.MaxOutputTokens != 10 || !*orig.ParallelToolCalls ||
		string(orig.Extra["k"]) != `"v"` || len(orig.Extra) != 1 {
		t.Fatalf("original changed: %+v", orig)
	}
	if got := model.CloneSettings(model.Settings{}); got.Extra != nil || got.Temperature != nil {
		t.Fatalf("clone of empty = %+v", got)
	}
}

func TestMergeSettings(t *testing.T) {
	base := model.Settings{Temperature: model.Ptr(0.7), MaxOutputTokens: model.Ptr(500), ToolChoice: model.ToolChoiceAuto, Extra: extra("a", `1`, "b", `2`)}
	over := model.Settings{Temperature: model.Ptr(0.0), TopP: model.Ptr(0.9), ToolChoice: model.ToolChoiceNone, Extra: extra("b", `3`)}
	got := model.MergeSettings(base, over)
	if *got.Temperature != 0 || *got.MaxOutputTokens != 500 || *got.TopP != 0.9 || got.ToolChoice != model.ToolChoiceNone {
		t.Fatalf("merged = %+v", got)
	}
	if string(got.Extra["a"]) != `1` || string(got.Extra["b"]) != `3` || len(got.Extra) != 2 {
		t.Fatalf("extra = %v", got.Extra)
	}
	if string(base.Extra["b"]) != `2` {
		t.Fatal("merge changed the base map")
	}
	// An unset override keeps everything; an explicit zero is a value.
	if got := model.MergeSettings(base, model.Settings{}); *got.Temperature != 0.7 || got.ToolChoice != model.ToolChoiceAuto || len(got.Extra) != 2 {
		t.Fatalf("empty override = %+v", got)
	}
}

func TestAgentModelSettings(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.2), MaxOutputTokens: model.Ptr(64)}))
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	s := fake.Requests()[0].Settings
	if temp(t, s) != 0.2 || *s.MaxOutputTokens != 64 {
		t.Fatalf("settings = %+v", s)
	}
}

func TestAgentModelSettingsInvalid(t *testing.T) {
	a, err := agent.New("a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(math.NaN())}))
	if a != nil || !errors.Is(err, model.ErrInvalidSettings) || !errors.Is(err, agent.ErrInvalid) {
		t.Fatalf("agent = %v, err = %v", a, err)
	}
}

func TestAgentNamedToolChoice(t *testing.T) {
	var n atomic.Int32
	child := mustAgent(t, "child", agent.WithModel("c"))
	ref := agent.NewRef("Later")
	ops := []agent.Option{
		agent.WithModel("m"),
		agent.WithTools(countingTool(t, "lookup", &n)),
		agent.WithAgentTools(mustAgentTool(t, child, agent.WithAgentToolName("ask_child"))),
		agent.WithHandoffs(agent.HandoffTo(child), agent.HandoffToRef(ref), agent.HandoffTo(child, agent.WithHandoffName("escalate"))),
	}
	for _, name := range []string{"lookup", "ask_child", "transfer_to_child", "transfer_to_later", "escalate"} {
		opts := append([]agent.Option{agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool(name)})}, ops...)
		if _, err := agent.New("a", opts...); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	// The option order does not matter: the check runs after indexing.
	opts := append(ops[:len(ops):len(ops)], agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("missing")}))
	a, err := agent.New("a", opts...)
	if a != nil || !errors.Is(err, model.ErrInvalidSettings) || !errors.Is(err, agent.ErrInvalid) {
		t.Fatalf("unknown name: agent = %v, err = %v", a, err)
	}
	if _, err := agent.New("a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("lookup")})); !errors.Is(err, model.ErrInvalidSettings) {
		t.Fatalf("named choice without tools: err = %v", err)
	}
}

func TestAgentModelSettingsRepeatedAndCopied(t *testing.T) {
	ex := extra("k", `1`)
	first := model.Settings{Temperature: model.Ptr(0.3), MaxOutputTokens: model.Ptr(10), Extra: ex}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(first), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.9)}))
	*first.MaxOutputTokens = 77
	ex["k"] = json.RawMessage(`2`)
	ex["added"] = json.RawMessage(`3`)

	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	s := fake.Requests()[0].Settings
	if temp(t, s) != 0.9 || *s.MaxOutputTokens != 10 || string(s.Extra["k"]) != `1` || len(s.Extra) != 1 {
		t.Fatalf("settings = %+v extra = %v", s, s.Extra)
	}
}

// --- 2.2 Runner registration ---

func TestRunnerDefaultModelSettingsInvalid(t *testing.T) {
	fake := faketest.New()
	for name, s := range map[string]model.Settings{
		"zero max tokens": {MaxOutputTokens: model.Ptr(0)},
		"named choice":    {ToolChoice: model.ToolChoiceTool("lookup")},
	} {
		r, err := New(WithProvider(fake), WithDefaultModelSettings(s))
		if r != nil || !errors.Is(err, model.ErrInvalidSettings) || !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: runner = %v, err = %v", name, r, err)
		}
	}
}

// --- 2.3 concurrency ---

func TestModelSettingsConcurrent(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.1), Extra: extra("k", `1`)}))
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		// Each request owns its copy, so writing to it must not race.
		*req.Settings.Temperature = 5
		req.Settings.Extra["k"] = json.RawMessage(`9`)
		return faketest.TextResponse("ok"), nil
	})
	r := mustRunner(t, WithProvider(fake), WithDefaultModelSettings(model.Settings{MaxOutputTokens: model.Ptr(8)}))
	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := r.Run(context.Background(), a, items.UserMessage("hi")); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	for _, req := range fake.Requests() {
		if temp(t, req.Settings) != 0.1 || *req.Settings.MaxOutputTokens != 8 || string(req.Settings.Extra["k"]) != `1` {
			t.Fatalf("settings = %+v", req.Settings)
		}
	}
}

// --- 3.1 requests ---

func TestRequestSettingsPrecedence(t *testing.T) {
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.0), Extra: extra("b", `"agent"`)}))
	fake := faketest.New(text("ok"))
	_, err := runWith(t, fake, a, "hi", WithDefaultModelSettings(model.Settings{
		Temperature: model.Ptr(0.7), MaxOutputTokens: model.Ptr(500), Extra: extra("a", `"runner"`, "b", `"runner"`)}))
	if err != nil {
		t.Fatal(err)
	}
	s := fake.Requests()[0].Settings
	if temp(t, s) != 0 || *s.MaxOutputTokens != 500 || string(s.Extra["a"]) != `"runner"` || string(s.Extra["b"]) != `"agent"` {
		t.Fatalf("settings = %+v extra = %v", s, s.Extra)
	}
}

func TestRequestWithoutSettingsIsEmpty(t *testing.T) {
	fake := faketest.New(text("ok"))
	if _, err := runWith(t, fake, mustAgent(t, "a", agent.WithModel("m")), "hi"); err != nil {
		t.Fatal(err)
	}
	s := fake.Requests()[0].Settings
	if s.Temperature != nil || s.TopP != nil || s.FrequencyPenalty != nil || s.PresencePenalty != nil || s.MaxOutputTokens != nil ||
		s.ParallelToolCalls != nil || s.ToolChoice != (model.ToolChoice{}) || s.Extra != nil {
		t.Fatalf("settings = %+v", s)
	}
}

func TestToolChoiceDroppedWithoutTools(t *testing.T) {
	fake := faketest.New(text("ok"))
	res, err := runWith(t, fake, mustAgent(t, "a", agent.WithModel("m")), "hi",
		WithDefaultModelSettings(model.Settings{ToolChoice: model.ToolChoiceRequired, Temperature: model.Ptr(0.4)}))
	if err != nil || res.FinalOutput != "ok" {
		t.Fatalf("res = %+v, err = %v", res, err)
	}
	s := fake.Requests()[0].Settings
	if s.ToolChoice != (model.ToolChoice{}) || temp(t, s) != 0.4 {
		t.Fatalf("settings = %+v", s)
	}
}

func TestProviderCannotChangeLaterSettings(t *testing.T) {
	var n atomic.Int32
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.3), Extra: extra("k", `1`)}))
	turn := 0
	var seen []model.Settings
	fake := faketest.NewFunc(func(_ context.Context, req model.Request) (model.Response, error) {
		seen = append(seen, model.CloneSettings(req.Settings))
		*req.Settings.Temperature = 2
		*req.Settings.MaxOutputTokens = 1
		req.Settings.Extra["k"] = json.RawMessage(`"changed"`)
		turn++
		if turn == 1 {
			return faketest.CallsResponse(hcall("c1", "t")), nil
		}
		return faketest.TextResponse("done"), nil
	})
	if _, err := runWith(t, fake, a, "hi", WithDefaultModelSettings(model.Settings{MaxOutputTokens: model.Ptr(50)})); err != nil {
		t.Fatal(err)
	}
	for i, s := range seen {
		if temp(t, s) != 0.3 || *s.MaxOutputTokens != 50 || string(s.Extra["k"]) != `1` {
			t.Fatalf("request %d settings = %+v", i, s)
		}
	}
}

// --- 3.2 forced tool choice reset ---

func choices(reqs []model.Request) []model.ToolChoice {
	out := make([]model.ToolChoice, len(reqs))
	for i, r := range reqs {
		out[i] = r.Settings.ToolChoice
	}
	return out
}

func TestForcedToolChoiceResets(t *testing.T) {
	for name, tc := range map[string]struct {
		choice model.ToolChoice
		later  model.ToolChoice
	}{
		"required": {model.ToolChoiceRequired, model.ToolChoice{}},
		"named":    {model.ToolChoiceTool("t"), model.ToolChoice{}},
		"auto":     {model.ToolChoiceAuto, model.ToolChoiceAuto},
		"none":     {model.ToolChoiceNone, model.ToolChoiceNone},
	} {
		t.Run(name, func(t *testing.T) {
			var n atomic.Int32
			a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)),
				agent.WithModelSettings(model.Settings{ToolChoice: tc.choice}))
			fake := faketest.New(calls(hcall("c1", "t")), calls(hcall("c2", "t")), text("done"))
			if _, err := runWith(t, fake, a, "hi"); err != nil {
				t.Fatal(err)
			}
			got := choices(fake.Requests())
			if len(got) != 3 || got[0] != tc.choice || got[1] != tc.later || got[2] != tc.later {
				t.Fatalf("choices = %+v", got)
			}
			// A model that calls a tool under "none" is not second-guessed.
			if n.Load() != 2 {
				t.Fatalf("tool ran %d times", n.Load())
			}
		})
	}
}

func TestForcedToolChoiceKeptByHandoffDestination(t *testing.T) {
	var an, bn atomic.Int32
	b := mustAgent(t, "B", agent.WithModel("model-b"), agent.WithTools(countingTool(t, "b_tool", &bn)),
		agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceRequired}))
	a := mustAgent(t, "A", agent.WithModel("model-a"), agent.WithTools(countingTool(t, "a_tool", &an)), agent.WithHandoffs(agent.HandoffTo(b)),
		agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceTool("a_tool")}))
	fake := faketest.New(
		calls(hcall("c1", "a_tool")),
		calls(hcall("h1", "transfer_to_b")),
		calls(hcall("c2", "b_tool")),
		text("done"))
	if _, err := runWith(t, fake, a, "hi"); err != nil {
		t.Fatal(err)
	}
	got := choices(fake.Requests())
	want := []model.ToolChoice{model.ToolChoiceTool("a_tool"), {}, model.ToolChoiceRequired, {}}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("choices = %+v, want %+v", got, want)
		}
	}
}

func TestForcedToolChoiceTrackedPerExecution(t *testing.T) {
	f := newFamily(t, agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceRequired}))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(hcall("p1", "p_tool")), calls(atcall("p2", "ask_c", "one")), calls(atcall("p3", "ask_c", "two")), text("done")},
		"c": {calls(hcall("c1", "c_tool")), text("first"), calls(hcall("c2", "c_tool")), text("second")},
	})
	if _, err := runWith(t, fake, f.p, "hi"); err != nil {
		t.Fatal(err)
	}
	// Each nested execution starts afresh, whatever its caller or an
	// earlier invocation of the same Agent did.
	got := choices(requestsFor(fake, "c"))
	want := []model.ToolChoice{model.ToolChoiceRequired, {}, model.ToolChoiceRequired, {}}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("child choices = %+v", got)
		}
	}
	for _, c := range choices(requestsFor(fake, "p")) {
		if c != (model.ToolChoice{}) {
			t.Fatalf("parent has a tool choice: %+v", c)
		}
	}
}

// --- 3.3 settings follow the current Agent ---

func TestSettingsFollowHandoff(t *testing.T) {
	b := mustAgent(t, "B", agent.WithModel("model-b"), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(1.0)}))
	a := mustAgent(t, "A", agent.WithModel("model-a"), agent.WithHandoffs(agent.HandoffTo(b)), agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.0)}))
	fake := faketest.New(calls(hcall("h1", "transfer_to_b")), text("done"))
	if _, err := runWith(t, fake, a, "hi", WithDefaultModelSettings(model.Settings{MaxOutputTokens: model.Ptr(30)})); err != nil {
		t.Fatal(err)
	}
	reqs := fake.Requests()
	if temp(t, reqs[0].Settings) != 0 || temp(t, reqs[1].Settings) != 1 {
		t.Fatalf("temperatures = %v, %v", *reqs[0].Settings.Temperature, *reqs[1].Settings.Temperature)
	}
	for _, r := range reqs {
		if *r.Settings.MaxOutputTokens != 30 {
			t.Fatalf("default missing for %s", r.Model)
		}
	}
}

func TestSettingsInNestedExecution(t *testing.T) {
	c := mustAgent(t, "C", agent.WithModel("c"), agent.WithModelSettings(model.Settings{TopP: model.Ptr(0.5)}))
	p := mustAgent(t, "P", agent.WithModel("p"), agent.WithAgentTools(mustAgentTool(t, c, agent.WithAgentToolName("ask_c"))),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.9), Extra: extra("only_p", `true`)}))
	fake := routedProvider(map[string][]faketest.Response{
		"p": {calls(atcall("p1", "ask_c", "q")), text("done")},
		"c": {text("answer")},
	})
	if _, err := runWith(t, fake, p, "hi", WithDefaultModelSettings(model.Settings{MaxOutputTokens: model.Ptr(40)})); err != nil {
		t.Fatal(err)
	}
	s := requestsFor(fake, "c")[0].Settings
	if s.Temperature != nil || s.Extra != nil || *s.TopP != 0.5 || *s.MaxOutputTokens != 40 {
		t.Fatalf("nested settings = %+v", s)
	}
}

// --- 3.4 hooks see a copy ---

func TestLLMStartHookSettingsAreACopy(t *testing.T) {
	var n atomic.Int32
	var seen []float64
	hooks := hooks.Hooks{OnLLMStart: func(_ context.Context, info hooks.LLMStartInfo) error {
		seen = append(seen, *info.Request.Settings.Temperature)
		*info.Request.Settings.Temperature = 9
		info.Request.Settings.Extra["k"] = json.RawMessage(`"hooked"`)
		info.Request.Settings.ToolChoice = model.ToolChoiceNone
		return nil
	}}
	a := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(countingTool(t, "t", &n)),
		agent.WithModelSettings(model.Settings{Temperature: model.Ptr(0.25), Extra: extra("k", `1`), ToolChoice: model.ToolChoiceAuto}))
	fake := faketest.New(calls(hcall("c1", "t")), text("done"))
	if _, err := runWith(t, fake, a, "hi", WithRunHooks(hooks)); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 || seen[0] != 0.25 || seen[1] != 0.25 {
		t.Fatalf("hook saw %v", seen)
	}
	for _, r := range fake.Requests() {
		if temp(t, r.Settings) != 0.25 || string(r.Settings.Extra["k"]) != `1` || r.Settings.ToolChoice != model.ToolChoiceAuto {
			t.Fatalf("provider settings = %+v", r.Settings)
		}
	}
}

func extra(kv ...string) map[string]json.RawMessage {
	m := map[string]json.RawMessage{}
	for i := 0; i < len(kv); i += 2 {
		m[kv[i]] = json.RawMessage(kv[i+1])
	}
	return m
}
