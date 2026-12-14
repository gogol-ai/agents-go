package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

func contentItem(text string, parts ...items.ContentPart) items.Item {
	return items.Item{Kind: items.ItemUser, Text: text, Content: &items.UserContent{Parts: parts}}
}

// allParts holds one part of each source per kind; the inline bytes encode
// to the base64 strings in testdata/multimodal_input.json.
func allParts() []items.ContentPart {
	return []items.ContentPart{
		items.ImageURL("https://example.com/cat.png").WithDetail(items.DetailHigh),
		items.ImageData("image/png", []byte{0x89, 'P', 'N', 'G'}),
		items.ImageFileID("file-img"),
		items.FileURL("https://example.com/report.pdf"),
		items.FileData("report.pdf", "application/pdf", []byte("%PDF-1.7")),
		items.FileID("file-doc"),
	}
}

func TestUserContentGolden(t *testing.T) {
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{contentItem("Compare these.", allParts()...)}})
	var want bytes.Buffer
	if err := json.Compact(&want, fixture(t, "multimodal_input.json")); err != nil {
		t.Fatal(err)
	}
	// Byte for byte: field order and omitted fields are part of the wire
	// format.
	if in := field(t, got, "input"); !bytes.Equal(in, want.Bytes()) {
		t.Fatalf("input\n got %s\nwant %s", in, want.Bytes())
	}
}

func TestUserContentParts(t *testing.T) {
	tests := []struct {
		name string
		it   items.Item
		want string
	}{
		{"text only unchanged", userItem("Hi"), `{"type":"message","role":"user","content":"Hi"}`},
		{"parts without text", contentItem("", items.ImageFileID("f")),
			`{"type":"message","role":"user","content":[{"type":"input_image","file_id":"f","detail":"auto"}]}`},
		{"unknown detail passes through", contentItem("x", items.ImageURL("https://e.com/a.png").WithDetail("original")),
			`{"type":"message","role":"user","content":[{"type":"input_text","text":"x"},
			  {"type":"input_image","image_url":"https://e.com/a.png","detail":"original"}]}`},
		{"low detail inline", contentItem("", items.ImageData("image/jpeg", []byte("abc")).WithDetail(items.DetailLow)),
			`{"type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,YWJj","detail":"low"}]}`},
		{"file ID with filename", contentItem("", items.ContentPart{Kind: items.ContentFile, FileID: "f", Filename: "a.pdf"}),
			`{"type":"message","role":"user","content":[{"type":"input_file","file_id":"f","filename":"a.pdf"}]}`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{tc.it}})
			assertJSON(t, field(t, got, "input"), "["+tc.want+"]")
		})
	}
}

func TestUnknownPartKindFailsBeforeHTTP(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	bad := contentItem("SECRET-TEXT", items.FileID("ok"), items.ContentPart{Kind: "audio", URL: "https://SECRET.example.com/a.mp3"})
	_, err := p.Generate(context.Background(), model.Request{Model: "m", Items: []items.Item{userItem("first"), bad}})
	if !errors.Is(err, ErrInvalidRequest) {
		t.Fatalf("err = %v", err)
	}
	if msg := err.Error(); !strings.Contains(msg, "history item 1 part 1") || strings.Contains(msg, "SECRET") {
		t.Fatalf("message = %q", msg)
	}
	if rec.calls() != 0 {
		t.Fatalf("HTTP requests = %d", rec.calls())
	}
}

func TestRunMessageSendsPartsEveryTurn(t *testing.T) {
	srv, rec := serveJSON(t, "tool_reasoning.json", "after_tool.json")
	p, _ := newTestProvider(t, srv)
	a, calls := weatherAgent(t)
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	msg := items.UserMessage("Weather here?", items.ImageURL("https://example.com/sky.jpg"))
	res, err := r.Run(context.Background(), a, msg)
	if err != nil || res.FinalOutput != "Sunny in Oslo." || calls.Load() != 1 {
		t.Fatalf("res = %+v, err = %v, calls = %d", res, err, calls.Load())
	}
	want := `{"type":"message","role":"user","content":[{"type":"input_text","text":"Weather here?"},
		{"type":"input_image","image_url":"https://example.com/sky.jpg","detail":"auto"}]}`
	for i := range 2 {
		var input []json.RawMessage
		if err := json.Unmarshal(field(t, rec.body(i), "input"), &input); err != nil {
			t.Fatal(err)
		}
		assertJSON(t, input[0], want)
	}
	if rec.calls() != 2 {
		t.Fatalf("HTTP requests = %d", rec.calls())
	}
}
