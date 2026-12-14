package sessiontest

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"

	"github.com/gogol-ai/agents-go/items"
)

// user and assistant build small valid items.
func user(text string) items.Item { return items.Item{Kind: items.ItemUser, Text: text} }

func assistant(text string) items.Item { return items.Item{Kind: items.ItemAssistant, Text: text} }

// fixtures returns a fresh, valid history that uses every Item field and
// kind. Each call returns independent memory, so a copy for comparison can
// be built next to the one that is appended.
func fixtures() []items.Item {
	return []items.Item{
		{Kind: items.ItemUser, ID: "u-1", Text: "hello", Content: &items.UserContent{Parts: []items.ContentPart{
			{Kind: items.ContentImage, Data: []byte{1, 2, 3, 4}, MediaType: "image/png", Detail: items.DetailHigh},
			{Kind: items.ContentImage, URL: "https://example.com/a.png"},
			{Kind: items.ContentFile, Data: []byte("%PDF-1"), MediaType: "application/pdf", Filename: "a.pdf"},
			{Kind: items.ContentFile, FileID: "file_123"},
		}}},
		{Kind: items.ItemReasoning, ID: "r-1", Reasoning: &items.Reasoning{
			Summary: []string{"first", "second"}, Provider: "test", Data: json.RawMessage(`{"enc":"abc","n":[1,2]}`),
		}},
		{Kind: items.ItemAssistant, ID: "a-1", Text: "héllo wörld", Annotations: []items.Annotation{{
			Kind: items.AnnotationURLCitation, Start: 0, End: 6, URL: "https://example.com", Title: "Example",
			Provider: "test", Data: json.RawMessage(`{"type":"url_citation","k":"v"}`),
		}}},
		{Kind: items.ItemToolCall, ID: "c-1", ToolCall: &items.FunctionCall{ID: "call-1", Name: "lookup", Arguments: json.RawMessage(`{"q":"x","n":1}`)}},
		{Kind: items.ItemToolCall, ID: "c-2", ToolCall: &items.FunctionCall{ID: "call-2", Name: "native", Arguments: json.RawMessage(`{"k":1}`),
			Native: &items.NativeCall{Provider: "test", Type: "native_call", Data: []byte(`{"type":"native_call","call_id":"call-2","n":[1,2]}`)}}},
		{Kind: items.ItemToolResult, ID: "t-1", ToolResult: &items.FunctionResult{CallID: "call-1", Output: "failed", IsError: true}},
		{Kind: items.ItemToolResult, ID: "t-2", ToolResult: &items.FunctionResult{CallID: "call-2", Output: "shot", Content: &items.UserContent{Parts: []items.ContentPart{
			items.ImageData("image/png", []byte{0x89, 'P', 'N', 'G', 1, 2, 3}),
			items.FileData("a.pdf", "application/pdf", []byte("%PDF-1")),
			items.ImageURL("https://example.com/s.png").WithDetail(items.DetailHigh),
		}}}},
		{Kind: items.ItemProvider, ID: "p-1", Provider: &items.ProviderItem{Provider: "test", Type: "web_search_call", Data: json.RawMessage(`{"id":"ws_1","status":"completed"}`)}},
		{Kind: items.ItemRefusal, ID: "f-1", Text: "I cannot do that"},
		{Kind: items.ItemAssistant, Text: "bye"},
	}
}

// scribble overwrites every piece of memory an item holds that a store
// might share with its caller.
func scribble(list []items.Item) {
	for i := range list {
		it := &list[i]
		it.ID += "!"
		it.Text += "!"
		if it.Content != nil {
			for j := range it.Content.Parts {
				p := &it.Content.Parts[j]
				for k := range p.Data {
					p.Data[k] ^= 0xff
				}
				p.URL += "!"
				p.FileID += "!"
				p.Filename += "!"
			}
			it.Content.Parts = append(it.Content.Parts[:0:0], items.ContentPart{Kind: items.ContentFile, FileID: "other"})
		}
		for j := range it.Annotations {
			a := &it.Annotations[j]
			a.URL += "!"
			a.Title += "!"
			for k := range a.Data {
				a.Data[k] = 'x'
			}
		}
		if c := it.ToolCall; c != nil {
			c.ID += "!"
			c.Name += "!"
			for k := range c.Arguments {
				c.Arguments[k] = 'x'
			}
			if n := c.Native; n != nil {
				n.Type += "!"
				for k := range n.Data {
					n.Data[k] = 'x'
				}
			}
		}
		if r := it.ToolResult; r != nil {
			r.Output += "!"
			r.IsError = !r.IsError
			if r.Content != nil {
				for j := range r.Content.Parts {
					p := &r.Content.Parts[j]
					for k := range p.Data {
						p.Data[k] ^= 0xff
					}
					p.URL += "!"
				}
				r.Content.Parts = r.Content.Parts[:0]
			}
		}
		if r := it.Reasoning; r != nil {
			for k := range r.Summary {
				r.Summary[k] += "!"
			}
			for k := range r.Data {
				r.Data[k] = 'x'
			}
		}
		if p := it.Provider; p != nil {
			p.Type += "!"
			for k := range p.Data {
				p.Data[k] = 'x'
			}
		}
	}
}

// sameItems reports the position of the first difference between two
// histories, or -1 when they are equal. Empty and nil slices are equal, and
// JSON payloads are compared as values.
func sameItems(got, want []items.Item) int {
	n := min(len(got), len(want))
	for i := range n {
		if !sameItem(got[i], want[i]) {
			return i
		}
	}
	if len(got) != len(want) {
		return n
	}
	return -1
}

func sameItem(a, b items.Item) bool {
	if a.Kind != b.Kind || a.ID != b.ID || a.Text != b.Text || !sameContent(a.Content, b.Content) ||
		!slices.EqualFunc(a.Annotations, b.Annotations, sameAnnotation) {
		return false
	}
	if (a.ToolCall == nil) != (b.ToolCall == nil) || (a.ToolResult == nil) != (b.ToolResult == nil) ||
		(a.Reasoning == nil) != (b.Reasoning == nil) || (a.Provider == nil) != (b.Provider == nil) {
		return false
	}
	if a.ToolCall != nil && (a.ToolCall.ID != b.ToolCall.ID || a.ToolCall.Name != b.ToolCall.Name || !sameJSON(a.ToolCall.Arguments, b.ToolCall.Arguments)) {
		return false
	}
	if a.ToolCall != nil {
		x, y := a.ToolCall.Native, b.ToolCall.Native
		if (x == nil) != (y == nil) || x != nil && (x.Provider != y.Provider || x.Type != y.Type || !sameJSON(x.Data, y.Data)) {
			return false
		}
	}
	if a.ToolResult != nil {
		x, y := *a.ToolResult, *b.ToolResult
		if x.CallID != y.CallID || x.Output != y.Output || x.IsError != y.IsError || !sameContent(x.Content, y.Content) {
			return false
		}
	}
	if a.Reasoning != nil {
		x, y := a.Reasoning, b.Reasoning
		if x.Provider != y.Provider || !sameJSON(x.Data, y.Data) || !slices.Equal(x.Summary, y.Summary) {
			return false
		}
	}
	if a.Provider != nil && (a.Provider.Provider != b.Provider.Provider || a.Provider.Type != b.Provider.Type || !sameJSON(a.Provider.Data, b.Provider.Data)) {
		return false
	}
	return true
}

func sameContent(a, b *items.UserContent) bool {
	if (a == nil) != (b == nil) {
		return false
	}
	return a == nil || slices.EqualFunc(a.Parts, b.Parts, func(x, y items.ContentPart) bool {
		return x.Kind == y.Kind && x.URL == y.URL && bytes.Equal(x.Data, y.Data) && x.MediaType == y.MediaType &&
			x.FileID == y.FileID && x.Filename == y.Filename && x.Detail == y.Detail
	})
}

func sameAnnotation(x, y items.Annotation) bool {
	return x.Kind == y.Kind && x.Start == y.Start && x.End == y.End && x.URL == y.URL && x.Title == y.Title &&
		x.FileID == y.FileID && x.Filename == y.Filename && x.Provider == y.Provider && sameJSON(x.Data, y.Data)
}

// sameJSON reports whether a and b are the same JSON value; two empty
// payloads are the same.
func sameJSON(a, b json.RawMessage) bool {
	if len(a) == 0 || len(b) == 0 {
		return len(a) == 0 && len(b) == 0
	}
	var x, y any
	if json.Unmarshal(a, &x) != nil || json.Unmarshal(b, &y) != nil {
		return bytes.Equal(a, b)
	}
	return reflect.DeepEqual(x, y)
}

// describe names a position in messages without exposing content.
func describe(list []items.Item, i int) string {
	if i < 0 || i >= len(list) {
		return fmt.Sprintf("position %d (past the end)", i)
	}
	return fmt.Sprintf("position %d (kind %q)", i, list[i].Kind)
}
