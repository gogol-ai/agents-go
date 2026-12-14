package session_test

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// codecFixtures returns one item of every kind with every field set.
func codecFixtures() []items.Item {
	return []items.Item{
		{Kind: items.ItemUser, ID: "u-1", Text: "hello", Content: &items.UserContent{Parts: []items.ContentPart{
			{Kind: items.ContentImage, Data: []byte{0, 1, 2, 255}, MediaType: "image/png", Detail: items.DetailHigh},
			{Kind: items.ContentImage, URL: "https://example.com/a.png"},
			{Kind: items.ContentFile, Data: []byte("%PDF-1"), MediaType: "application/pdf", Filename: "a.pdf"},
			{Kind: items.ContentFile, FileID: "file_123"},
		}}},
		{Kind: items.ItemUser, Text: "plain"},
		{Kind: items.ItemReasoning, ID: "r-1", Reasoning: &items.Reasoning{Summary: []string{"a", "b"}, Provider: "test", Data: json.RawMessage(`{"enc":"x","n":[1,2]}`)}},
		{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Summary: []string{"only"}}},
		{Kind: items.ItemAssistant, ID: "a-1", Text: "héllo wörld", Annotations: []items.Annotation{{
			Kind: items.AnnotationURLCitation, Start: 0, End: 6, URL: "https://example.com", Title: "T",
			FileID: "f", Filename: "n", Provider: "test", Data: json.RawMessage(`{"k":"<v>"}`),
		}}},
		{Kind: items.ItemToolCall, ID: "c-1", ToolCall: &items.FunctionCall{ID: "call-1", Name: "lookup", Arguments: json.RawMessage(`{"q":"x"}`)}},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "call-2", Name: "native", Arguments: json.RawMessage(`{}`),
			Native: &items.NativeCall{Provider: "test", Type: "native_call", Data: json.RawMessage(`{"type":"native_call"}`)}}},
		{Kind: items.ItemToolResult, ID: "t-1", ToolResult: &items.FunctionResult{CallID: "call-1", Output: "failed", IsError: true}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "call-2", Output: "shot", Content: &items.UserContent{Parts: []items.ContentPart{
			items.ImageData("image/png", []byte{0x89, 'P', 'N', 'G'}),
			items.FileData("a.pdf", "application/pdf", []byte("%PDF-1")),
		}}}},
		{Kind: items.ItemProvider, ID: "p-1", Provider: &items.ProviderItem{Provider: "test", Type: "web_search_call", Data: json.RawMessage(`{"id":"ws_1"}`)}},
		{Kind: items.ItemRefusal, ID: "f-1", Text: "no"},
	}
}

// normalizeJSON rewrites every JSON payload of it in compact form, so that
// items can be compared with reflect.DeepEqual.
func normalizeJSON(t *testing.T, it items.Item) items.Item {
	t.Helper()
	norm := func(b json.RawMessage) json.RawMessage {
		if b == nil {
			return nil
		}
		var v any
		if err := json.Unmarshal(b, &v); err != nil {
			t.Fatalf("payload is not JSON: %v", err)
		}
		out, _ := json.Marshal(v)
		return out
	}
	it = items.Clone([]items.Item{it})[0]
	for i := range it.Annotations {
		it.Annotations[i].Data = norm(it.Annotations[i].Data)
	}
	if c := it.ToolCall; c != nil {
		c.Arguments = norm(c.Arguments)
		if c.Native != nil {
			c.Native.Data = norm(c.Native.Data)
		}
	}
	if r := it.Reasoning; r != nil {
		r.Data = norm(r.Data)
	}
	if p := it.Provider; p != nil {
		p.Data = norm(p.Data)
	}
	return it
}

func TestSessionItemCodecRoundTrip(t *testing.T) {
	for i, it := range codecFixtures() {
		data, err := session.EncodeItem(it)
		if err != nil {
			t.Fatalf("item %d: Encode: %v", i, err)
		}
		got, err := session.DecodeItem(data)
		if err != nil {
			t.Fatalf("item %d: Decode: %v", i, err)
		}
		if want := normalizeJSON(t, it); !reflect.DeepEqual(normalizeJSON(t, got), want) {
			t.Errorf("item %d: round trip changed the item:\n got %#v\nwant %#v", i, got, want)
		}
		// The decoded item owns its memory: changing it does not affect
		// another decode of the same bytes.
		scribbleItem(&got)
		again, err := session.DecodeItem(data)
		if err != nil {
			t.Fatalf("item %d: second Decode: %v", i, err)
		}
		if !reflect.DeepEqual(normalizeJSON(t, again), normalizeJSON(t, it)) {
			t.Errorf("item %d: decoded item shares memory with the data", i)
		}
	}
}

// scribbleItem overwrites the bytes an item holds.
func scribbleItem(it *items.Item) {
	fill := func(b []byte) {
		for i := range b {
			b[i] = 'z'
		}
	}
	if it.Content != nil {
		for _, p := range it.Content.Parts {
			fill(p.Data)
		}
	}
	for _, a := range it.Annotations {
		fill(a.Data)
	}
	if c := it.ToolCall; c != nil {
		fill(c.Arguments)
		if c.Native != nil {
			fill(c.Native.Data)
		}
	}
	if r := it.ToolResult; r != nil && r.Content != nil {
		for _, p := range r.Content.Parts {
			fill(p.Data)
		}
	}
	if r := it.Reasoning; r != nil {
		fill(r.Data)
		for i := range r.Summary {
			r.Summary[i] = "z"
		}
	}
	if p := it.Provider; p != nil {
		fill(p.Data)
	}
}

func TestEncodeSessionItemRejectsMalformed(t *testing.T) {
	cases := map[string]items.Item{
		"unknown kind":      {Kind: "bogus", Text: "secret"},
		"unrelated field":   {Kind: items.ItemAssistant, Text: "secret", ToolCall: &items.FunctionCall{ID: "c", Name: "n"}},
		"call without name": {Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c"}},
		"invalid arguments": {Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c", Name: "n", Arguments: json.RawMessage(`{secret`)}},
	}
	for name, it := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := session.EncodeItem(it)
			if !errors.Is(err, session.ErrInvalidHistory) {
				t.Fatalf("err = %v, want session.ErrInvalidHistory", err)
			}
			if strings.Contains(err.Error(), "secret") {
				t.Errorf("error exposes item content: %v", err)
			}
		})
	}
}

func TestDecodeSessionItemRejectsInvalid(t *testing.T) {
	cases := map[string]string{
		"empty":          ``,
		"garbage":        `secret`,
		"not an object":  `["secret"]`,
		"unknown format": `{"format":2,"kind":"user","text":"secret"}`,
		"missing format": `{"kind":"user","text":"secret"}`,
		"unknown field":  `{"format":1,"kind":"user","text":"secret","extra":1}`,
		"trailing data":  `{"format":1,"kind":"user","text":"secret"} {}`,
		"bad shape":      `{"format":1,"kind":"assistant","text":"secret","tool_result":{"call_id":"c","output":""}}`,
		"unknown kind":   `{"format":1,"kind":"bogus","text":"secret"}`,
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := session.DecodeItem([]byte(data))
			if !errors.Is(err, session.ErrInvalidHistory) {
				t.Fatalf("err = %v, want session.ErrInvalidHistory", err)
			}
			if strings.Contains(err.Error(), "secret") {
				t.Errorf("error exposes item content: %v", err)
			}
		})
	}
}

func TestEncodeSessionItemFormat(t *testing.T) {
	data, err := session.EncodeItem(items.Item{Kind: items.ItemUser, Text: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := string(data), `{"format":1,"kind":"user","text":"hi"}`; got != want {
		t.Errorf("encoding = %s, want %s", got, want)
	}
}
