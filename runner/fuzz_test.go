package runner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// canary is a value seeded into the corpora. No error text may repeat it.
const canary = "s3cr3t-canary"

// FuzzToolArguments feeds arbitrary bytes to a typed tool's argument
// pipeline: it must not panic, must fail only with the documented errors,
// and an error must never repeat the argument values.
func FuzzToolArguments(f *testing.F) {
	type nested struct {
		Flag bool `json:"flag"`
	}
	type input struct {
		Name   string   `json:"name"`
		N      int      `json:"n"`
		Tags   []string `json:"tags"`
		Nested *nested  `json:"nested"`
	}
	schema := json.RawMessage(`{"type":"object","properties":{
		"name":{"type":"string","maxLength":64},
		"n":{"type":"integer","minimum":0,"maximum":1000},
		"tags":{"type":"array","items":{"type":"string"},"maxItems":8},
		"nested":{"type":"object","properties":{"flag":{"type":"boolean"}},"additionalProperties":false}},
		"required":["name"],"additionalProperties":false}`)
	fnTool, err := tool.FunctionOf("t", "d", schema, func(context.Context, input) (string, error) { return "ok", nil })
	if err != nil {
		f.Fatal(err)
	}
	for _, seed := range []string{
		`{"name":"a"}`,
		`{"name":"` + canary + `","n":5,"tags":["x","` + canary + `"],"nested":{"flag":true}}`,
		`{"name":5,"n":"` + canary + `"}`,
		`{"name":"a","NAME":"` + canary + `"}`,
		`{"name":"a","extra":"` + canary + `"}`,
		`["` + canary + `"]`, `"` + canary + `"`, `null`, ``, `{`, `{"name":"a"} {"name":"b"}`,
		`{"name":"a","name":"` + canary + `"}`, `{"name":"a","n":9223372036854775807}`,
		`{"name":"a","n":9223372036854775808}`, `{"name":"a","n":1.0}`, `{"name":"a","n":1e0}`,
		`{"name":"` + "\xff" + canary + `"}`, `{"name":"\ud800` + canary + `"}`, `{"name":"\u0000"}`,
		`{"name":"a","n":1e999}`, `{"name":"a","n":1.5}`, `{"name":"a","n":-1}`,
	} {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, args []byte) {
		inv, err := fnTool.Prepare(json.RawMessage(args))
		if err == nil {
			if inv == nil {
				t.Fatal("no error and no invocation")
			}
			return
		}
		var ae *tool.ArgumentsError
		if !errors.As(err, &ae) && !errors.Is(err, tool.ErrLimitExceeded) {
			t.Fatalf("undocumented error %T: %v", err, err)
		}
		if bytes.Contains(args, []byte(canary)) && strings.Contains(err.Error(), canary) {
			t.Fatalf("error repeats an argument value: %v", err)
		}
	})
}

// FuzzRunStateLoad loads arbitrary bytes as a RunState. A load must not
// panic and must fail with ErrInvalidRunState, never repeating the data; a
// loaded state must write and reload to the same bytes, and resuming it, with
// every pending call approved, must not panic.
func FuzzRunStateLoad(f *testing.F) {
	// The handlers keep no record, so a long run does not grow in memory.
	handler := func(context.Context, struct {
		N int `json:"n"`
	}) (string, error) {
		return "done", nil
	}
	schema := json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer"}}}`)
	newTool := func(name string, opts ...tool.Option) *tool.Function {
		fnTool, err := tool.FunctionOf(name, name, schema, handler, opts...)
		if err != nil {
			f.Fatal(err)
		}
		return fnTool
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(
		newTool("risky", tool.WithNeedsApproval(tool.RequireApproval())), newTool("plain")))
	if err != nil {
		f.Fatal(err)
	}
	opts := []Option{
		WithToolErrorPolicy(ToolErrorPolicy{Arguments: ReturnErrorToModel, NotFound: ReturnErrorToModel}),
	}
	runner := func(tb testing.TB, responses ...faketest.Response) *Runner {
		tb.Helper()
		r, err := New(append([]Option{WithProvider(faketest.New(responses...))}, opts...)...)
		if err != nil {
			tb.Fatal(err)
		}
		return r
	}

	// Each seed is a state paused by a different batch of calls. A seed must
	// pause, and must resume to the end once decided, or the fuzzer would
	// never reach the resume path.
	for _, seed := range []struct {
		name   string
		calls  []items.FunctionCall
		decide func(*RunState) error
	}{
		{"one approval", []items.FunctionCall{fc("c1", "risky", `{"n":1}`)},
			func(s *RunState) error { return s.Approve("c1") }},
		{"mixed decisions", []items.FunctionCall{fc("c1", "risky", `{"n":1}`), fc("c2", "risky", `{"n":2}`), fc("c3", "plain", `{"n":3}`)},
			func(s *RunState) error {
				if err := s.Approve("c1"); err != nil {
					return err
				}
				return s.Reject("c2", "no")
			}},
		{"rejected and unresolved", []items.FunctionCall{fc("c1", "risky", `{"n":1}`), fc("c2", "plain", `{"n":"bad"}`), fc("c3", "nope", `{}`)},
			func(s *RunState) error { return s.Approve("c1") }},
		{"canary", []items.FunctionCall{fc("c1", "risky", `{"n":1}`), fc("c2", "plain", `{"n":"`+canary+`"}`)},
			func(s *RunState) error { return s.Approve("c1") }},
	} {
		_, err := runner(f, faketest.Response{Response: callsResp(seed.calls...)}).Run(context.Background(), ag, items.UserMessage("go "+canary))
		var ie *InterruptedError
		if !errors.As(err, &ie) {
			f.Fatalf("seed %q: expected an interruption, got %v", seed.name, err)
		}
		// The state as paused, before any decision, is a seed too.
		undecided, err := json.Marshal(ie.State)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(undecided)
		if err := seed.decide(ie.State); err != nil {
			f.Fatalf("seed %q: %v", seed.name, err)
		}
		data, err := json.Marshal(ie.State)
		if err != nil {
			f.Fatal(err)
		}
		var st RunState
		if err := json.Unmarshal(data, &st); err != nil {
			f.Fatalf("seed %q: %v", seed.name, err)
		}
		if _, err := runner(f, text("done")).Resume(context.Background(), ag, &st); err != nil {
			f.Fatalf("seed %q does not resume: %v", seed.name, err)
		}
		f.Add(data)
	}
	f.Add([]byte(`{}`))
	f.Add([]byte(``))
	f.Add([]byte(`null`))

	f.Fuzz(func(t *testing.T, data []byte) {
		var st RunState
		if err := st.UnmarshalJSON(data); err != nil {
			if !errors.Is(err, ErrInvalidRunState) {
				t.Fatalf("undocumented load error %T: %v", err, err)
			}
			if bytes.Contains(data, []byte(canary)) && strings.Contains(err.Error(), canary) {
				t.Fatalf("error repeats the state's content: %v", err)
			}
			return
		}
		first, err := json.Marshal(&st)
		if err != nil {
			t.Fatalf("a loaded state does not write: %v", err)
		}
		var again RunState
		if err := json.Unmarshal(first, &again); err != nil {
			t.Fatalf("a written state does not reload: %v", err)
		}
		second, err := json.Marshal(&again)
		if err != nil || !bytes.Equal(first, second) {
			t.Fatalf("round trip changed the state (%v):\n%s\n%s", err, first, second)
		}
		for _, p := range again.Pending() {
			if err := again.Approve(p.CallID); err != nil {
				t.Fatalf("cannot approve a pending call: %v", err)
			}
		}
		// A mutated state may name an agent or tool this one lacks, so the
		// resume may fail; it must only not panic.
		_, _ = runner(t, text("done")).Resume(context.Background(), ag, &again)
	})
}

// FuzzSessionItemDecode decodes arbitrary bytes as a stored Session item: no
// panic, only session.ErrInvalidHistory on failure, no content in the error,
// and a stable re-encoding of whatever decodes.
func FuzzSessionItemDecode(f *testing.F) {
	for _, it := range []items.Item{
		{Kind: items.ItemUser, Text: canary},
		{Kind: items.ItemAssistant, Text: "hi"},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{"a":"` + canary + `"}`)}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c", Output: canary, IsError: true}},
	} {
		data, err := session.EncodeItem(it)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data)
	}
	f.Add([]byte(`{}`))
	f.Add([]byte(``))
	f.Fuzz(func(t *testing.T, data []byte) {
		it, err := session.DecodeItem(data)
		if err != nil {
			if !errors.Is(err, session.ErrInvalidHistory) {
				t.Fatalf("undocumented decode error %T: %v", err, err)
			}
			if bytes.Contains(data, []byte(canary)) && strings.Contains(err.Error(), canary) {
				t.Fatalf("error repeats item content: %v", err)
			}
			return
		}
		first, err := session.EncodeItem(it)
		if err != nil {
			t.Fatalf("a decoded item does not encode: %v", err)
		}
		again, err := session.DecodeItem(first)
		if err != nil {
			t.Fatalf("an encoded item does not decode: %v", err)
		}
		second, err := session.EncodeItem(again)
		if err != nil || !bytes.Equal(first, second) {
			t.Fatalf("re-encoding changed the item (%v):\n%s\n%s", err, first, second)
		}
	})
}
