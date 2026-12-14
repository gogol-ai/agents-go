package session_test

import (
	"bytes"
	"encoding/json"
	"os"
	"reflect"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

// goldenItems are the items of testdata/items-golden.jsonl, written by
// session.EncodeItem one item per line: every item kind, multimodal user and
// tool result content, reasoning and provider payloads, a native tool call,
// an error result, and annotations on text with multi-byte characters. It is
// never regenerated: it proves that stored Sessions keep loading and that the
// encoder keeps writing the same bytes.
func goldenItems() []items.Item {
	return []items.Item{
		{Kind: items.ItemUser, ID: "u1", Text: "Compare these", Content: &items.UserContent{Parts: []items.ContentPart{
			{Kind: items.ContentImage, URL: "https://example.com/a.png", Detail: items.DetailHigh},
			{Kind: items.ContentImage, Data: []byte{0x89, 'P', 'N', 'G'}, MediaType: "image/png"},
			{Kind: items.ContentFile, Data: []byte("%PDF-1.7"), MediaType: "application/pdf", Filename: "r.pdf"},
			{Kind: items.ContentFile, FileID: "file-1"},
		}}},
		{Kind: items.ItemReasoning, Reasoning: &items.Reasoning{Summary: []string{"look", "compare"}, Provider: "openai", Data: json.RawMessage(`{"encrypted_content":"abc","id":"rs_1"}`)}},
		{Kind: items.ItemProvider, Provider: &items.ProviderItem{Provider: "openai", Type: "web_search_call", Data: json.RawMessage(`{"id":"ws_1","status":"completed","n":12345678901234567890}`)}},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "lookup", Arguments: json.RawMessage(`{"q":"héllo","n":1}`)}},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c2", Name: "shell", Arguments: json.RawMessage(`{"commands":["ls"]}`),
			Native: &items.NativeCall{Provider: "openai", Type: "shell", Data: []byte(`{"type":"shell_call","call_id":"c2","action":{"commands":["ls"]}}`)}}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: `{"answer":42}`, Content: &items.UserContent{Parts: []items.ContentPart{
			{Kind: items.ContentImage, Data: []byte{1, 2, 3}, MediaType: "image/jpeg", Detail: items.DetailLow}}}}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c2", Output: "tool failed", IsError: true}},
		{Kind: items.ItemAssistant, ID: "msg_1", Text: "See héllo and r.pdf.", Annotations: []items.Annotation{
			{Kind: items.AnnotationURLCitation, Start: 4, End: 10, URL: "https://example.com", Title: "Example", Provider: "openai", Data: json.RawMessage(`{"type":"url_citation","start_index":4,"end_index":9}`)},
			{Kind: items.AnnotationFileCitation, Start: 15, End: 20, FileID: "file-1", Filename: "r.pdf"},
		}},
		{Kind: items.ItemRefusal, Text: "I can't help with that."},
	}
}

// TestDecodeGoldenItems decodes the stored items, compares them with the
// items they were written from, and encodes them again byte for byte.
func TestDecodeGoldenItems(t *testing.T) {
	data, err := os.ReadFile("testdata/items-golden.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	lines := bytes.Split(bytes.TrimSuffix(data, []byte("\n")), []byte("\n"))
	want := goldenItems()
	if len(lines) != len(want) {
		t.Fatalf("fixture has %d items, want %d", len(lines), len(want))
	}
	for i, line := range lines {
		got, err := session.DecodeItem(line)
		if err != nil {
			t.Errorf("item %d: DecodeItem: %v", i, err)
			continue
		}
		if !reflect.DeepEqual(got, want[i]) {
			t.Errorf("item %d decoded as\n%#v\nwant\n%#v", i, got, want[i])
		}
		again, err := session.EncodeItem(got)
		if err != nil {
			t.Errorf("item %d: EncodeItem: %v", i, err)
			continue
		}
		if !bytes.Equal(again, line) {
			t.Errorf("item %d encodes as\n%s\nwant the stored\n%s", i, again, line)
		}
	}
}
