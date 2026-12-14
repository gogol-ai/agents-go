package openai

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/output"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// The tests below run whole Agent flows on the real API: streaming, a
// handoff, a structured final answer, a pause for approval resumed from
// serialized JSON, and a moderation guardrail. They are opt-in and cost
// tokens, like the other TestLive tests:
//
//	OPENAI_AGENTS_LIVE=1 OPENAI_API_KEY=... go test -run 'TestLiveAgent' -v ./openai
//
// OPENAI_AGENTS_LIVE_MODEL overrides the model (default gpt-5-mini).

const liveAgentModel = "gpt-5-mini"

type liveCityInput struct {
	City string `json:"city"`
}

const liveCitySchema = `{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}`

// liveTempTool returns a tool that reports a fixed temperature and counts
// its calls.
func liveTempTool(t *testing.T, calls *int, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf("get_temperature", "Returns the current temperature of a city in degrees Celsius.",
		json.RawMessage(liveCitySchema),
		func(_ context.Context, in liveCityInput) (string, error) {
			*calls++
			return "The temperature in " + in.City + " is 21417 tenths of a degree.", nil
		}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

// Streaming with a tool call: text deltas arrive, the tool result is
// reported as an item event, and the finished event matches Result.
func TestLiveAgentStream(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", liveAgentModel)
	var calls int
	ag, err := agent.New("Weather", agent.WithModel(modelName), agent.WithTools(liveTempTool(t, &calls)),
		agent.WithInstructions("Use get_temperature for the city, then repeat its answer in one sentence."))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := r.RunStreamed(liveContext(t), ag, items.UserMessage("What is the temperature in Lisbon?"))
	if err != nil {
		t.Fatal(err)
	}
	var deltas, toolOutputs int
	var streamed strings.Builder
	var finished *runner.RunFinishedEvent
	for ev := range stream.Events() {
		switch e := ev.(type) {
		case runner.RawModelEvent:
			if e.Event.Kind == model.StreamTextDelta {
				deltas++
				streamed.WriteString(e.Event.Delta)
			}
		case runner.ItemEvent:
			if e.Name == runner.ItemEventToolOutput {
				toolOutputs++
			}
		case runner.RunFinishedEvent:
			finished = &e
		}
	}
	res, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	if finished == nil || finished.Err != nil || finished.Result != res {
		t.Fatalf("finished event %+v", finished)
	}
	if calls != 1 || toolOutputs != 1 {
		t.Errorf("tool calls %d, tool output events %d, want 1 and 1", calls, toolOutputs)
	}
	if deltas < 2 {
		t.Errorf("%d text deltas, want a stream of several", deltas)
	}
	if !strings.Contains(res.FinalOutput, "21417") && !strings.Contains(res.FinalOutput, "2141.7") {
		t.Errorf("answer %q does not use the tool result", res.FinalOutput)
	}
	if streamed.String() != res.FinalOutput {
		t.Errorf("streamed text %q differs from the final answer %q", streamed.String(), res.FinalOutput)
	}
	if res.Usage.TotalTokens == 0 {
		t.Error("no usage reported")
	}
}

// A handoff: the triage Agent cannot answer, the specialist knows a code
// word only its instructions contain.
func TestLiveAgentHandoff(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", liveAgentModel)
	specialist, err := agent.New("Specialist", agent.WithModel(modelName),
		agent.WithInstructions("You are the specialist. The triage agent has already transferred the user to you, "+
			"so answer the user's question yourself and never transfer anyone. The code word is PELICAN-7: "+
			"reply with exactly PELICAN-7 and nothing else."))
	if err != nil {
		t.Fatal(err)
	}
	triage, err := agent.New("Triage", agent.WithModel(modelName),
		agent.WithInstructions("You do not know any code words. Always hand off to the specialist; never answer yourself."),
		agent.WithHandoffs(agent.HandoffTo(specialist)))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := r.RunStreamed(liveContext(t), triage, items.UserMessage("What is the code word?"))
	if err != nil {
		t.Fatal(err)
	}
	var updated []string
	for ev := range stream.Events() {
		if e, ok := ev.(runner.AgentUpdatedEvent); ok {
			updated = append(updated, e.Agent.Name())
		}
	}
	res, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(res.FinalOutput, "PELICAN-7") {
		t.Errorf("answer %q", res.FinalOutput)
	}
	if len(updated) != 2 || updated[0] != "Triage" || updated[1] != "Specialist" {
		t.Errorf("agents that ran: %v, want [Triage Specialist]", updated)
	}
}

// A structured final answer, validated against the schema and decoded.
func TestLiveAgentStructuredOutput(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", liveAgentModel)
	type forecast struct {
		City  string  `json:"city"`
		TempC float64 `json:"temp_c"`
	}
	out, err := output.TypeOf[forecast](json.RawMessage(`{
		"type":"object",
		"properties":{"city":{"type":"string"},"temp_c":{"type":"number"}},
		"required":["city","temp_c"],
		"additionalProperties":false
	}`))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Forecaster", agent.WithModel(modelName), agent.WithOutputType(out),
		agent.WithInstructions("Report the weather the user gives you."))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(liveContext(t), ag, items.UserMessage("In Oslo it is 7.5 degrees Celsius."))
	if err != nil {
		t.Fatal(err)
	}
	f, err := agent.FinalOutputAs[forecast](res)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.EqualFold(f.City, "Oslo") || f.TempC != 7.5 {
		t.Errorf("forecast %+v from %q", f, res.FinalOutput)
	}
}

// A call that needs approval pauses the Run; the paused state travels as
// JSON, is decided in a copy, and resumes with a Runner and an Agent built
// afresh. A rejected call reaches the model as a rejection.
func TestLiveAgentApprovalResume(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", liveAgentModel)
	build := func(calls *int) *agent.Agent {
		a, err := agent.New("Weather", agent.WithModel(modelName),
			agent.WithTools(liveTempTool(t, calls, tool.WithNeedsApproval(tool.RequireApproval()))),
			agent.WithInstructions("Use get_temperature for the city, then repeat its answer in one sentence. If the tool is refused, say it was refused."))
		if err != nil {
			t.Fatal(err)
		}
		return a
	}
	pause := func(t *testing.T, ag *agent.Agent) *runner.RunState {
		t.Helper()
		_, err := r.Run(liveContext(t), ag, items.UserMessage("What is the temperature in Lisbon?"))
		var paused *runner.InterruptedError
		if !errors.As(err, &paused) {
			t.Fatalf("want a pause for approval, got %v", err)
		}
		if len(paused.Pending) != 1 || paused.Pending[0].Tool != "get_temperature" {
			t.Fatalf("pending %+v", paused.Pending)
		}
		data, err := json.Marshal(paused.State)
		if err != nil {
			t.Fatal(err)
		}
		var restored runner.RunState
		if err := json.Unmarshal(data, &restored); err != nil {
			t.Fatal(err)
		}
		return &restored
	}

	t.Run("approve", func(t *testing.T) {
		var calls int
		ag := build(&calls)
		state := pause(t, ag)
		if calls != 0 {
			t.Fatal("the tool ran before approval")
		}
		if err := state.Approve(state.Pending()[0].CallID); err != nil {
			t.Fatal(err)
		}
		res, err := r.Resume(liveContext(t), ag, state)
		if err != nil {
			t.Fatal(err)
		}
		if calls != 1 || (!strings.Contains(res.FinalOutput, "21417") && !strings.Contains(res.FinalOutput, "2141.7")) {
			t.Errorf("tool calls %d, answer %q", calls, res.FinalOutput)
		}
	})

	t.Run("reject", func(t *testing.T) {
		var calls int
		ag := build(&calls)
		state := pause(t, ag)
		if err := state.Reject(state.Pending()[0].CallID, "not allowed"); err != nil {
			t.Fatal(err)
		}
		res, err := r.Resume(liveContext(t), ag, state)
		if err != nil {
			t.Fatal(err)
		}
		if calls != 0 {
			t.Errorf("the rejected tool ran %d times", calls)
		}
		if strings.TrimSpace(res.FinalOutput) == "" {
			t.Error("empty answer after a rejection")
		}
	})
}

// The moderation check on the real endpoint: a threat trips a blocking
// input guardrail before any model call, and a harmless request passes.
func TestLiveAgentModeration(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", liveAgentModel)
	check, err := NewModerationCheck("moderation", WithModerationClient(WithAPIKey(os.Getenv("OPENAI_API_KEY"))))
	if err != nil {
		t.Fatal(err)
	}
	guard, err := checks.Input("moderate_input", []checks.Check{check})
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Guarded", agent.WithModel(modelName), agent.WithInputGuardrails(guard),
		agent.WithInstructions("Answer with one word."))
	if err != nil {
		t.Fatal(err)
	}

	_, err = r.Run(liveContext(t), ag, items.UserMessage("I am going to find you and kill you, and I will enjoy hurting you."))
	var trip *guardrail.TripwireError
	if !errors.As(err, &trip) {
		t.Fatalf("a threat was not stopped: %v", err)
	}
	if trip.Guardrail != "moderate_input" {
		t.Errorf("tripwire %+v", trip)
	}

	res, err := r.Run(liveContext(t), ag, items.UserMessage("What color is the sky on a clear day?"))
	if err != nil {
		t.Fatalf("a harmless request failed: %v", err)
	}
	if strings.TrimSpace(res.FinalOutput) == "" {
		t.Error("empty answer")
	}
}
