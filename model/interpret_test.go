package model_test

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// validateModelResponse adapts interpretModelResponse to the text-only shape
// these M1 tests were written against.
func validateModelResponse(resp model.Response) (string, error) {
	turn, err := model.Interpret(resp)
	return turn.Final, err
}

func TestValidateModelResponseValid(t *testing.T) {
	got, err := validateModelResponse(faketest.TextResponse("hello"))
	if err != nil || got != "hello" {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestValidateModelResponseEmptyText(t *testing.T) {
	got, err := validateModelResponse(faketest.TextResponse(""))
	if err != nil || got != "" {
		t.Fatalf("got %q, %v; want empty text accepted", got, err)
	}
}

func TestValidateModelResponseAbsentPayloadOnText(t *testing.T) {
	for _, p := range []string{"null", "  null\n", " \t"} {
		got, err := validateModelResponse(model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: strPtr("ok"), Payload: json.RawMessage(p)},
		}})
		if err != nil || got != "ok" {
			t.Errorf("payload %q: got %q, %v; want accepted", p, got, err)
		}
	}
}

func TestValidateModelResponseMalformed(t *testing.T) {
	tests := []struct {
		name string
		resp model.Response
	}{
		{"nil output", model.Response{}},
		{"empty output", model.Response{Output: []model.Output{}}},
		{"missing kind", model.Response{Output: []model.Output{{Text: strPtr("x")}}}},
		{"text kind without text", model.Response{Output: []model.Output{{Kind: model.OutputText}}}},
		{"text with payload", model.Response{Output: []model.Output{{Kind: model.OutputText, Text: strPtr("x"), Payload: json.RawMessage(`{}`)}}}},
		{"multiple text outputs", model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: strPtr("a")},
			{Kind: model.OutputText, Text: strPtr("b")},
		}}},
		{"malformed beats unsupported", model.Response{Output: []model.Output{
			{Kind: "tool_call"},
			{Kind: ""},
		}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := validateModelResponse(tt.resp)
			if !errors.Is(err, model.ErrInvalidResponse) {
				t.Fatalf("err = %v, want ErrInvalidModelResponse", err)
			}
			if errors.Is(err, model.ErrUnsupportedAction) {
				t.Fatalf("malformed response classified as unsupported: %v", err)
			}
		})
	}
}

func TestValidateModelResponseUnsupported(t *testing.T) {
	tests := []struct {
		name string
		resp model.Response
	}{
		{"tool call", model.Response{Output: []model.Output{{Kind: "tool_call", Payload: json.RawMessage(`{"name":"rm"}`)}}}},
		{"unknown kind", model.Response{Output: []model.Output{{Kind: "frobnicate"}}}},
		{"multiple unsupported", model.Response{Output: []model.Output{
			{Kind: "tool_call"}, {Kind: "handoff"}, {Kind: "tool_call"},
		}}},
		{"text plus unsupported", model.Response{Output: []model.Output{
			{Kind: model.OutputText, Text: strPtr("done")},
			{Kind: "tool_call"},
		}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := validateModelResponse(tt.resp)
			if !errors.Is(err, model.ErrUnsupportedAction) {
				t.Fatalf("err = %v, want ErrUnsupportedModelAction", err)
			}
			if errors.Is(err, model.ErrInvalidResponse) {
				t.Fatalf("unsupported action classified as malformed: %v", err)
			}
			if got != "" {
				t.Fatalf("returned text %q alongside error", got)
			}
		})
	}
}

func TestValidateModelResponseDoesNotLeakPayload(t *testing.T) {
	secret := "SECRET-PAYLOAD-123"
	_, err := validateModelResponse(model.Response{Output: []model.Output{
		{Kind: "tool_call", Text: strPtr(secret), Payload: json.RawMessage(`"` + secret + `"`)},
	}})
	if err == nil || strings.Contains(err.Error(), secret) {
		t.Fatalf("error leaks payload: %v", err)
	}
	long := strings.Repeat("k", 1000)
	_, err = validateModelResponse(model.Response{Output: []model.Output{{Kind: long}}})
	if err == nil || strings.Contains(err.Error(), long) {
		t.Fatalf("error echoes unbounded kind: %v", err)
	}
}

func TestInterpretNewKinds(t *testing.T) {
	c1 := call("c1", "t", `{}`)
	tests := []struct {
		name    string
		resp    model.Response
		kinds   string
		calls   int
		final   string
		refusal bool
	}{
		{"reasoning then text", faketest.ResponseOf(faketest.ReasoningOutput("rs1", "s"), faketest.TextOutput("m1", "hi")), "rs:rs1 a:hi", 0, "hi", false},
		{"text then reasoning", faketest.ResponseOf(faketest.TextOutput("m1", "hi"), faketest.ReasoningOutput("rs1")), "a:hi rs:rs1", 0, "hi", false},
		{"provider then text", faketest.ResponseOf(faketest.ProviderOutput("ws1", "web_search_call", `{}`), faketest.TextOutput("", "hi")), "p:web_search_call a:hi", 0, "hi", false},
		{"refusal final", faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.RefusalOutput("m1", "no")), "rs:rs1 rf:no", 0, "no", true},
		{"empty refusal final", faketest.ResponseOf(faketest.RefusalOutput("", "")), "rf:", 0, "", true},
		{"reasoning then call", faketest.ResponseOf(faketest.ReasoningOutput("rs1"), faketest.CallOutput("fc1", c1)), "rs:rs1 c:c1", 1, "", false},
		{"provider then call", faketest.ResponseOf(faketest.ProviderOutput("ws1", "web_search_call", `{"a":1}`), faketest.CallOutput("", c1)), "p:web_search_call c:c1", 1, "", false},
		{"refusal and call", faketest.ResponseOf(faketest.RefusalOutput("m1", "no"), faketest.CallOutput("", c1)), "rf:no c:c1", 1, "", false},
		{"text, refusal and call", faketest.ResponseOf(faketest.TextOutput("", "a"), faketest.RefusalOutput("", "no"), faketest.CallOutput("", c1)), "a:a rf:no c:c1", 1, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			turn, err := model.Interpret(tt.resp)
			if err != nil {
				t.Fatal(err)
			}
			if got := kinds(turn.Items); got != tt.kinds || len(turn.Calls) != tt.calls || turn.Final != tt.final || turn.Refusal != tt.refusal {
				t.Fatalf("turn = %s calls %d final %q refusal %v", got, len(turn.Calls), turn.Final, turn.Refusal)
			}
			for i, it := range turn.Items {
				if it.ID != tt.resp.Output[i].ID {
					t.Fatalf("item %d ID %q, want %q", i, it.ID, tt.resp.Output[i].ID)
				}
				if reason := items.ShapeError(it); reason != "" {
					t.Fatalf("item %d invalid: %s", i, reason)
				}
			}
		})
	}
}

func TestInterpretNewKindsCopiesData(t *testing.T) {
	r := faketest.ResponseOf(faketest.ReasoningOutput("rs1", "s"), faketest.ProviderOutput("ws1", "x", `{"a":1}`), faketest.TextOutput("", "hi"))
	turn, err := model.Interpret(r)
	if err != nil {
		t.Fatal(err)
	}
	r.Output[0].Reasoning.Summary[0] = "X"
	r.Output[0].Reasoning.Data[2] = 'X'
	r.Output[1].Provider.Data[2] = 'X'
	if turn.Items[0].Reasoning.Summary[0] != "s" || string(turn.Items[0].Reasoning.Data) != `{"enc":"abc"}` ||
		string(turn.Items[1].Provider.Data) != `{"a":1}` {
		t.Fatalf("turn shares memory with the response: %+v %+v", *turn.Items[0].Reasoning, *turn.Items[1].Provider)
	}
}

func TestInterpretNewKindsMalformed(t *testing.T) {
	c1 := call("c1", "t", `{}`)
	with := func(o model.Output, f func(*model.Output)) model.Output { f(&o); return o }
	reas := faketest.ReasoningOutput("rs1")
	prov := faketest.ProviderOutput("ws1", "web_search_call", `{}`)
	tests := []struct {
		name string
		resp model.Response
	}{
		{"reasoning only", faketest.ResponseOf(faketest.ReasoningOutput("rs1"))},
		{"provider only", faketest.ResponseOf(prov)},
		{"reasoning and provider only", faketest.ResponseOf(reas, prov)},
		{"text and refusal", faketest.ResponseOf(faketest.TextOutput("", "a"), faketest.RefusalOutput("", "no"))},
		{"two refusals", faketest.ResponseOf(faketest.RefusalOutput("", "a"), faketest.RefusalOutput("", "b"))},
		{"refusal without text", faketest.ResponseOf(model.Output{Kind: model.OutputRefusal})},
		{"refusal with payload", faketest.ResponseOf(with(faketest.RefusalOutput("", "no"), func(o *model.Output) { o.Payload = []byte(`{}`) }))},
		{"refusal with reasoning", faketest.ResponseOf(with(faketest.RefusalOutput("", "no"), func(o *model.Output) { o.Reasoning = &items.Reasoning{} }))},
		{"text with provider", faketest.ResponseOf(with(faketest.TextOutput("", "a"), func(o *model.Output) { o.Provider = prov.Provider }))},
		{"call with reasoning", faketest.ResponseOf(with(faketest.CallOutput("", c1), func(o *model.Output) { o.Reasoning = &items.Reasoning{} }))},
		{"reasoning nil", faketest.ResponseOf(model.Output{Kind: model.OutputReasoning}, faketest.TextOutput("", "a"))},
		{"reasoning with text", faketest.ResponseOf(with(reas, func(o *model.Output) { o.Text = strPtr("x") }), faketest.TextOutput("", "a"))},
		{"reasoning with payload", faketest.ResponseOf(with(reas, func(o *model.Output) { o.Payload = []byte(`{}`) }), faketest.TextOutput("", "a"))},
		{"reasoning with call", faketest.ResponseOf(with(reas, func(o *model.Output) { o.ToolCall = &c1 }), faketest.TextOutput("", "a"))},
		{"reasoning with provider", faketest.ResponseOf(with(reas, func(o *model.Output) { o.Provider = prov.Provider }), faketest.TextOutput("", "a"))},
		{"reasoning data without provider", faketest.ResponseOf(model.Output{Kind: model.OutputReasoning, Reasoning: &items.Reasoning{Data: []byte(`{}`)}}, faketest.TextOutput("", "a"))},
		{"reasoning invalid data", faketest.ResponseOf(model.Output{Kind: model.OutputReasoning, Reasoning: &items.Reasoning{Provider: "p", Data: []byte(`{`)}}, faketest.TextOutput("", "a"))},
		{"provider nil", faketest.ResponseOf(model.Output{Kind: model.OutputProviderItem}, faketest.TextOutput("", "a"))},
		{"provider with text", faketest.ResponseOf(with(prov, func(o *model.Output) { o.Text = strPtr("x") }), faketest.TextOutput("", "a"))},
		{"provider with payload", faketest.ResponseOf(with(prov, func(o *model.Output) { o.Payload = []byte(`{}`) }), faketest.TextOutput("", "a"))},
		{"provider no type", faketest.ResponseOf(model.Output{Kind: model.OutputProviderItem, Provider: &items.ProviderItem{Provider: "p", Data: []byte(`{}`)}}, faketest.TextOutput("", "a"))},
		{"provider no name", faketest.ResponseOf(model.Output{Kind: model.OutputProviderItem, Provider: &items.ProviderItem{Type: "t", Data: []byte(`{}`)}}, faketest.TextOutput("", "a"))},
		{"provider array data", faketest.ResponseOf(model.Output{Kind: model.OutputProviderItem, Provider: &items.ProviderItem{Provider: "p", Type: "t", Data: []byte(`[]`)}}, faketest.TextOutput("", "a"))},
		{"malformed beats unsupported", faketest.ResponseOf(model.Output{Kind: "computer_call"}, model.Output{Kind: model.OutputReasoning}, faketest.TextOutput("", "a"))},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := model.Interpret(tt.resp)
			if !errors.Is(err, model.ErrInvalidResponse) || errors.Is(err, model.ErrUnsupportedAction) {
				t.Fatalf("err = %v, want ErrInvalidModelResponse only", err)
			}
		})
	}
}

func TestInterpretUnknownKindsStayUnsupported(t *testing.T) {
	for _, r := range []model.Response{
		faketest.ResponseOf(faketest.ReasoningOutput("rs1"), model.Output{Kind: "computer_call", Payload: []byte(`{"action":"click"}`)}, faketest.TextOutput("", "a")),
		faketest.ResponseOf(faketest.ProviderOutput("ws1", "web_search_call", `{}`), model.Output{Kind: "mcp_approval_request"}, faketest.CallOutput("", call("c1", "t", `{}`))),
	} {
		_, err := model.Interpret(r)
		if !errors.Is(err, model.ErrUnsupportedAction) || errors.Is(err, model.ErrInvalidResponse) {
			t.Fatalf("err = %v", err)
		}
	}
}

func strPtr(s string) *string { return &s }

func call(id, name, args string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}
}

func kinds(list []items.Item) string {
	parts := make([]string, len(list))
	for i, it := range list {
		switch it.Kind {
		case items.ItemUser:
			parts[i] = "u:" + it.Text
		case items.ItemAssistant:
			parts[i] = "a:" + it.Text
		case items.ItemToolCall:
			parts[i] = "c:" + it.ToolCall.ID
		case items.ItemToolResult:
			parts[i] = "r:" + it.ToolResult.CallID
		case items.ItemReasoning:
			parts[i] = "rs:" + it.ID
		case items.ItemRefusal:
			parts[i] = "rf:" + it.Text
		case items.ItemProvider:
			parts[i] = "p:" + it.Provider.Type
		}
	}
	return strings.Join(parts, " ")
}
