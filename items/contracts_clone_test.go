package items

import (
	"encoding/json"
	"sync"
	"testing"
)

// fullItems returns items that exercise every nested value Clone must copy.
func fullItems() []Item {
	return []Item{
		{Kind: ItemUser, Text: "hi", Content: &UserContent{Parts: []ContentPart{
			ImageData("image/png", []byte("png")), FileData("a.pdf", "application/pdf", []byte("pdf")),
		}}},
		{Kind: ItemAssistant, Text: "see [1]", Annotations: []Annotation{{
			Kind: AnnotationURLCitation, Start: 4, End: 7, URL: "https://example.com",
			Provider: "p", Data: json.RawMessage(`{"a":1}`),
		}}},
		{Kind: ItemToolCall, ToolCall: &FunctionCall{
			ID: "c1", Name: "t", Arguments: json.RawMessage(`{"x":1}`),
			Native: &NativeCall{Provider: "p", Type: "apply_patch", Data: []byte(`{"n":1}`)},
		}},
		{Kind: ItemToolResult, ToolResult: &FunctionResult{
			CallID: "c1", Output: "ok",
			Content: &UserContent{Parts: []ContentPart{ImageData("image/png", []byte("res"))}},
		}},
		reasoningItem("r1", "think"),
		providerItem("p1", "web_search_call", `{"q":"go"}`),
	}
}

// Clone isolates everything reachable from an item, in both directions.
func TestCloneIsolatesNestedValues(t *testing.T) {
	orig := fullItems()
	cp := Clone(orig)

	// Mutate every nested value of the copy.
	cp[0].Content.Parts[0].Data[0] = 'X'
	cp[0].Content.Parts[1].Data[0] = 'X'
	cp[1].Annotations[0].Data[2] = 'X'
	cp[1].Annotations[0].URL = "X"
	cp[2].ToolCall.Arguments[2] = 'X'
	cp[2].ToolCall.Native.Data[2] = 'X'
	cp[2].ToolCall.Native.Type = "X"
	cp[2].ToolCall.Name = "X"
	cp[3].ToolResult.Content.Parts[0].Data[0] = 'X'
	cp[3].ToolResult.Output = "X"
	cp[4].Reasoning.Summary[0] = "X"
	cp[5].Provider.Data[2] = 'X'

	want := fullItems()
	for i := range want {
		if got, w := mustJSON(t, orig[i]), mustJSON(t, want[i]); got != w {
			t.Errorf("item %d changed through the copy:\n got %s\nwant %s", i, got, w)
		}
	}

	// And the copy does not follow later changes of the original.
	cp = Clone(want)
	want[0].Content.Parts[0].Data[0] = 'Y'
	want[2].ToolCall.Native.Data[2] = 'Y'
	want[2].ToolCall.Arguments[2] = 'Y'
	want[3].ToolResult.Content.Parts[0].Data[0] = 'Y'
	want[1].Annotations[0].Data[2] = 'Y'
	fresh := fullItems()
	for i := range fresh {
		if got, w := mustJSON(t, cp[i]), mustJSON(t, fresh[i]); got != w {
			t.Errorf("copy of item %d follows the original:\n got %s\nwant %s", i, got, w)
		}
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// Clone of nothing is an empty, non-nil slice; the pointer Clone functions
// return nil for nil; empty byte slices keep their nil-ness.
func TestCloneNilAndEmpty(t *testing.T) {
	if got := Clone(nil); got == nil || len(got) != 0 {
		t.Fatalf("Clone(nil) = %#v, want empty non-nil", got)
	}
	if CloneUserContent(nil) != nil || CloneReasoning(nil) != nil || CloneProviderItem(nil) != nil {
		t.Fatal("pointer clones of nil must be nil")
	}
	if CloneParts(nil) != nil || CloneParts([]ContentPart{}) != nil {
		t.Fatal("CloneParts of no parts must be nil")
	}
	if CloneAnnotations(nil) != nil || CloneAnnotations([]Annotation{}) != nil {
		t.Fatal("CloneAnnotations of no annotations must be nil")
	}
	c := CloneCall(FunctionCall{ID: "c", Name: "t"})
	if c.Arguments != nil || c.Native != nil {
		t.Fatalf("CloneCall of nil members = %+v", c)
	}
	c = CloneCall(FunctionCall{Arguments: json.RawMessage{}})
	if c.Arguments == nil {
		t.Fatal("empty non-nil arguments must stay non-nil")
	}
	if r := CloneResult(FunctionResult{CallID: "c"}); r.Content != nil {
		t.Fatalf("CloneResult without content = %+v", r)
	}
	p := CloneParts([]ContentPart{{Kind: ContentImage, Data: []byte{}}})
	if p[0].Data == nil {
		t.Fatal("empty non-nil data must stay non-nil (it differs from no data)")
	}
}

// The standalone clone functions share nothing with their arguments.
func TestCloneFunctionsIsolate(t *testing.T) {
	call := FunctionCall{ID: "c", Name: "t", Arguments: json.RawMessage(`{"a":1}`),
		Native: &NativeCall{Provider: "p", Type: "t", Data: []byte(`{}`)}}
	cc := CloneCall(call)
	cc.Arguments[2] = 'X'
	cc.Native.Data[0] = 'X'
	cc.Native.Type = "X"
	if string(call.Arguments) != `{"a":1}` || string(call.Native.Data) != `{}` || call.Native.Type != "t" {
		t.Fatalf("CloneCall shares memory: %+v %+v", call, *call.Native)
	}

	res := FunctionResult{CallID: "c", Content: &UserContent{Parts: []ContentPart{ImageData("image/png", []byte("a"))}}}
	cr := CloneResult(res)
	cr.Content.Parts[0].Data[0] = 'X'
	cr.Content.Parts = append(cr.Content.Parts, FileID("f"))
	if string(res.Content.Parts[0].Data) != "a" || len(res.Content.Parts) != 1 {
		t.Fatal("CloneResult shares content")
	}

	as := []Annotation{{Kind: "k", Provider: "p", Data: json.RawMessage(`{"a":1}`)}}
	ca := CloneAnnotations(as)
	ca[0].Data[2] = 'X'
	ca[0].Kind = "X"
	if string(as[0].Data) != `{"a":1}` || as[0].Kind != "k" {
		t.Fatal("CloneAnnotations shares memory")
	}

	// Constructors keep the caller's bytes (documented); the clone does not.
	data := []byte("img")
	part := ImageData("image/png", data)
	if &part.Data[0] != &data[0] {
		t.Fatal("ImageData is documented to keep the caller's slice")
	}
	if cp := CloneParts([]ContentPart{part}); &cp[0].Data[0] == &data[0] {
		t.Fatal("CloneParts shares data")
	}
	if d := part.WithDetail(DetailLow); d.Detail != DetailLow || part.Detail != "" || &d.Data[0] != &part.Data[0] {
		t.Fatal("WithDetail must copy the struct and share Data")
	}
	msg := UserMessage("t", part)
	if &msg.Parts[0].Data[0] != &data[0] {
		t.Fatal("UserMessage keeps the caller's parts")
	}
}

// ShapeError and the validators accept the zero value and nil members.
func TestZeroValuesAndNil(t *testing.T) {
	if reason := ShapeError(Item{}); reason != "unsupported item kind" {
		t.Fatalf("ShapeError(zero) = %q", reason)
	}
	if !ReasoningValid(Reasoning{}) {
		t.Fatal("zero Reasoning must be valid")
	}
	if ProviderItemValid(ProviderItem{}) || NativeCallValid(NativeCall{}) {
		t.Fatal("zero ProviderItem and NativeCall are invalid")
	}
	if IsJSONObject(nil) || IsJSONObject([]byte{}) || !IsJSONObject([]byte(" {} ")) {
		t.Fatal("IsJSONObject nil/empty/space handling")
	}
	if ResultContentError(nil) != "" || ResultContentError(&UserContent{}) == "" {
		t.Fatal("nil content is valid, empty content is not")
	}
	if PartsError(nil) != "" || AnnotationsError("", nil) != "" {
		t.Fatal("no parts and no annotations are valid")
	}
	if contentPartError(ContentPart{}) == "" {
		t.Fatal("zero ContentPart is invalid")
	}
	if (Message{}).Text != "" || len(Message{}.Parts) != 0 {
		t.Fatal("zero Message")
	}
}

// Pure functions are safe for concurrent use on shared, unmodified input.
func TestConcurrentReadOnlyUse(t *testing.T) {
	shared := fullItems()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				cp := Clone(shared)
				for _, it := range cp {
					if reason := ShapeError(it); reason != "" {
						t.Errorf("ShapeError = %q", reason)
					}
				}
				cp[0].Content.Parts[0].Data[0] = 'X' // own copy: no race
				_ = CloneCall(*shared[2].ToolCall)
				_ = CloneResult(*shared[3].ToolResult)
			}
		}()
	}
	wg.Wait()
}
