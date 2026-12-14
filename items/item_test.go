package items

import (
	"encoding/json"
	"strings"
	"testing"
)

func reasoningItem(id string, summary ...string) Item {
	return Item{Kind: ItemReasoning, ID: id, Reasoning: &Reasoning{
		Summary: summary, Provider: "test", Data: json.RawMessage(`{"enc":"abc"}`),
	}}
}

func providerItem(id, typ, data string) Item {
	return Item{Kind: ItemProvider, ID: id, Provider: &ProviderItem{Provider: "test", Type: typ, Data: json.RawMessage(data)}}
}

func TestItemShape(t *testing.T) {
	call := &FunctionCall{ID: "c1", Name: "t", Arguments: json.RawMessage(`{}`)}
	res := &FunctionResult{CallID: "c1", Output: "ok"}
	reas := &Reasoning{Summary: []string{"s"}}
	prov := &ProviderItem{Provider: "p", Type: "web_search_call", Data: json.RawMessage(`{"id":"ws"}`)}
	tests := []struct {
		name string
		it   Item
		ok   bool
	}{
		{"user", Item{Kind: ItemUser, Text: "hi"}, true},
		{"user empty", Item{Kind: ItemUser}, true},
		{"user with ID", Item{Kind: ItemUser, ID: "u1", Text: "hi"}, true},
		{"user with call", Item{Kind: ItemUser, ToolCall: call}, false},
		{"user with reasoning", Item{Kind: ItemUser, Reasoning: reas}, false},
		{"assistant", Item{Kind: ItemAssistant, ID: "m1", Text: "a"}, true},
		{"assistant with provider", Item{Kind: ItemAssistant, Provider: prov}, false},
		{"refusal", Item{Kind: ItemRefusal, ID: "m2", Text: "no"}, true},
		{"refusal empty", Item{Kind: ItemRefusal}, true},
		{"refusal with call", Item{Kind: ItemRefusal, Text: "no", ToolCall: call}, false},
		{"refusal with reasoning", Item{Kind: ItemRefusal, Reasoning: reas}, false},
		{"refusal with result", Item{Kind: ItemRefusal, ToolResult: res}, false},
		{"refusal with provider", Item{Kind: ItemRefusal, Provider: prov}, false},
		{"tool call", Item{Kind: ItemToolCall, ID: "fc1", ToolCall: call}, true},
		{"tool call with reasoning", Item{Kind: ItemToolCall, ToolCall: call, Reasoning: reas}, false},
		{"tool call with provider", Item{Kind: ItemToolCall, ToolCall: call, Provider: prov}, false},
		{"tool result", Item{Kind: ItemToolResult, ToolResult: res}, true},
		{"tool result with reasoning", Item{Kind: ItemToolResult, ToolResult: res, Reasoning: reas}, false},
		{"tool result with provider", Item{Kind: ItemToolResult, ToolResult: res, Provider: prov}, false},
		{"reasoning summary only", Item{Kind: ItemReasoning, ID: "rs1", Reasoning: reas}, true},
		{"reasoning empty", Item{Kind: ItemReasoning, Reasoning: &Reasoning{}}, true},
		{"reasoning with data", Item{Kind: ItemReasoning, Reasoning: &Reasoning{Provider: "p", Data: json.RawMessage(`"x"`)}}, true},
		{"reasoning nil", Item{Kind: ItemReasoning}, false},
		{"reasoning data without provider", Item{Kind: ItemReasoning, Reasoning: &Reasoning{Data: json.RawMessage(`{}`)}}, false},
		{"reasoning provider without data", Item{Kind: ItemReasoning, Reasoning: &Reasoning{Provider: "p"}}, false},
		{"reasoning invalid data", Item{Kind: ItemReasoning, Reasoning: &Reasoning{Provider: "p", Data: json.RawMessage(`{`)}}, false},
		{"reasoning with text", Item{Kind: ItemReasoning, Text: "x", Reasoning: reas}, false},
		{"reasoning with call", Item{Kind: ItemReasoning, ToolCall: call, Reasoning: reas}, false},
		{"reasoning with result", Item{Kind: ItemReasoning, ToolResult: res, Reasoning: reas}, false},
		{"reasoning with provider", Item{Kind: ItemReasoning, Reasoning: reas, Provider: prov}, false},
		{"provider", Item{Kind: ItemProvider, ID: "ws1", Provider: prov}, true},
		{"provider nil", Item{Kind: ItemProvider}, false},
		{"provider no name", Item{Kind: ItemProvider, Provider: &ProviderItem{Type: "t", Data: json.RawMessage(`{}`)}}, false},
		{"provider no type", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Data: json.RawMessage(`{}`)}}, false},
		{"provider no data", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Type: "t"}}, false},
		{"provider array data", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Type: "t", Data: json.RawMessage(`[]`)}}, false},
		{"provider string data", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Type: "t", Data: json.RawMessage(`"x"`)}}, false},
		{"provider null data", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Type: "t", Data: json.RawMessage(`null`)}}, false},
		{"provider invalid data", Item{Kind: ItemProvider, Provider: &ProviderItem{Provider: "p", Type: "t", Data: json.RawMessage(`{"a":}`)}}, false},
		{"provider with text", Item{Kind: ItemProvider, Text: "x", Provider: prov}, false},
		{"provider with call", Item{Kind: ItemProvider, ToolCall: call, Provider: prov}, false},
		{"provider with result", Item{Kind: ItemProvider, ToolResult: res, Provider: prov}, false},
		{"user with parts", Item{Kind: ItemUser, Text: "look", Content: &UserContent{Parts: []ContentPart{ImageURL("https://example.com/a.png"), FileID("f")}}}, true},
		{"user parts without text", Item{Kind: ItemUser, Content: &UserContent{Parts: []ContentPart{ImageFileID("f")}}}, true},
		{"user with invalid part", Item{Kind: ItemUser, Content: &UserContent{Parts: []ContentPart{{Kind: ContentImage}}}}, false},
		{"user with unknown part kind", Item{Kind: ItemUser, Content: &UserContent{Parts: []ContentPart{{Kind: "audio", FileID: "f"}}}}, false},
		{"assistant with parts", Item{Kind: ItemAssistant, Text: "a", Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"refusal with parts", Item{Kind: ItemRefusal, Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"tool call with parts", Item{Kind: ItemToolCall, ToolCall: call, Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"tool result with parts", Item{Kind: ItemToolResult, ToolResult: res, Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"reasoning with parts", Item{Kind: ItemReasoning, Reasoning: reas, Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"provider with parts", Item{Kind: ItemProvider, Provider: prov, Content: &UserContent{Parts: []ContentPart{FileID("f")}}}, false},
		{"assistant with empty content", Item{Kind: ItemAssistant, Content: &UserContent{}}, false},
		{"user with empty content", Item{Kind: ItemUser, Text: "hi", Content: &UserContent{}}, false},
		{"unknown kind", Item{Kind: "computer_call"}, false},
		{"empty kind", Item{}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reason := ShapeError(tt.it)
			if (reason == "") != tt.ok {
				t.Fatalf("ShapeError = %q, want ok=%v", reason, tt.ok)
			}
		})
	}
}

func TestItemShapeErrorOmitsContent(t *testing.T) {
	it := Item{Kind: ItemProvider, Text: "secret-text", Provider: &ProviderItem{Provider: "p", Type: "secret-type", Data: json.RawMessage(`{"secret":1}`)}}
	reason := ShapeError(it)
	for _, s := range []string{"secret-text", "secret-type", "secret"} {
		if reason == "" || strings.Contains(reason, s) {
			t.Fatalf("reason %q leaks %q", reason, s)
		}
	}
}

func TestSnapshotItemsCopiesContent(t *testing.T) {
	orig := []Item{{Kind: ItemUser, Text: "hi", Content: &UserContent{Parts: []ContentPart{
		ImageData("image/png", []byte("png")), FileURL("https://example.com/r.pdf"),
	}}}}
	cp := Clone(orig)
	if cp[0].Content == orig[0].Content {
		t.Fatal("content pointer shared")
	}
	cp[0].Content.Parts[0].Data[0] = 'X'
	cp[0].Content.Parts[1].URL = "https://evil.example.com"
	cp[0].Content.Parts = append(cp[0].Content.Parts, FileID("more"))
	if p := orig[0].Content.Parts; len(p) != 2 || string(p[0].Data) != "png" || p[1].URL != "https://example.com/r.pdf" {
		t.Fatalf("original content changed: %+v", p)
	}
	cp2 := Clone(orig)
	orig[0].Content.Parts[0].Data[0] = 'Y'
	if string(cp2[0].Content.Parts[0].Data) != "png" {
		t.Fatal("copy shares data with the original")
	}
	if Clone([]Item{{Kind: ItemUser}})[0].Content != nil {
		t.Fatal("item without content must keep nil content")
	}
}

func TestSnapshotItemsCopiesNewKinds(t *testing.T) {
	orig := []Item{reasoningItem("rs1", "think"), providerItem("ws1", "web_search_call", `{"q":"go"}`)}
	cp := Clone(orig)
	if cp[0].ID != "rs1" || cp[1].ID != "ws1" {
		t.Fatalf("IDs not copied: %+v", cp)
	}
	cp[0].Reasoning.Summary[0] = "X"
	cp[0].Reasoning.Data[2] = 'X'
	cp[0].Reasoning.Provider = "X"
	cp[1].Provider.Data[2] = 'X'
	cp[1].Provider.Type = "X"
	cp[0].Reasoning.Summary = append(cp[0].Reasoning.Summary, "more")

	if r := orig[0].Reasoning; r.Summary[0] != "think" || len(r.Summary) != 1 || string(r.Data) != `{"enc":"abc"}` || r.Provider != "test" {
		t.Fatalf("original reasoning changed: %+v", *r)
	}
	if p := orig[1].Provider; string(p.Data) != `{"q":"go"}` || p.Type != "web_search_call" {
		t.Fatalf("original provider item changed: %+v", *p)
	}

	// And in the other direction.
	cp2 := Clone(orig)
	orig[0].Reasoning.Data[2] = 'Y'
	orig[1].Provider.Data[2] = 'Y'
	if string(cp2[0].Reasoning.Data) != `{"enc":"abc"}` || string(cp2[1].Provider.Data) != `{"q":"go"}` {
		t.Fatalf("copy shares memory with original: %+v %+v", *cp2[0].Reasoning, *cp2[1].Provider)
	}
}
