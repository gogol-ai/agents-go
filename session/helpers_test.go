package session_test

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/gogol-ai/agents-go/items"
)

// assertPartsEqual fails t unless got and want hold equal parts in order.
func assertPartsEqual(t *testing.T, got, want []items.ContentPart) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d parts, want %d", len(got), len(want))
	}
	for i := range want {
		g, w := got[i], want[i]
		if g.Kind != w.Kind || g.URL != w.URL || !bytes.Equal(g.Data, w.Data) || g.MediaType != w.MediaType ||
			g.FileID != w.FileID || g.Filename != w.Filename || g.Detail != w.Detail {
			t.Fatalf("part %d = %+v, want %+v", i, g, w)
		}
	}
}

// allPartShapes returns one valid part of each source per kind, with a
// detail hint on an image.
func allPartShapes() []items.ContentPart {
	return []items.ContentPart{
		items.ImageURL("https://example.com/cat.png").WithDetail(items.DetailHigh),
		items.ImageData("image/png", []byte{0x89, 'P', 'N', 'G'}),
		items.ImageFileID("file-img"),
		items.FileURL("https://example.com/r.pdf"),
		items.FileData("r.pdf", "application/pdf", []byte("%PDF-1.7")),
		items.FileID("file-doc"),
	}
}

func reasoningItem(id string, summary ...string) items.Item {
	return items.Item{Kind: items.ItemReasoning, ID: id, Reasoning: &items.Reasoning{
		Summary: summary, Provider: "test", Data: json.RawMessage(`{"enc":"abc"}`),
	}}
}

func providerItem(id, typ, data string) items.Item {
	return items.Item{Kind: items.ItemProvider, ID: id, Provider: &items.ProviderItem{Provider: "test", Type: typ, Data: json.RawMessage(data)}}
}

func userItem(s string) items.Item      { return items.Item{Kind: items.ItemUser, Text: s} }
func assistantItem(s string) items.Item { return items.Item{Kind: items.ItemAssistant, Text: s} }
func callItem(id, name, args string) items.Item {
	c := items.FunctionCall{ID: id, Name: name, Arguments: json.RawMessage(args)}
	return items.Item{Kind: items.ItemToolCall, ToolCall: &c}
}
func resultItem(id, out string) items.Item {
	return items.Item{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: id, Output: out}}
}
