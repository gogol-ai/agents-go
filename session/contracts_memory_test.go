package session_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

func nestedItems() []items.Item {
	return []items.Item{
		{Kind: items.ItemUser, Text: "q", Content: &items.UserContent{Parts: []items.ContentPart{
			items.ImageData("image/png", []byte("png"))}}},
		{Kind: items.ItemAssistant, Text: "see [1]", Annotations: []items.Annotation{{
			Kind: items.AnnotationURLCitation, Start: 4, End: 7, URL: "https://e.com",
			Provider: "p", Data: json.RawMessage(`{"a":1}`)}}},
		{Kind: items.ItemToolCall, ToolCall: &items.FunctionCall{ID: "c1", Name: "t", Arguments: json.RawMessage(`{"x":1}`),
			Native: &items.NativeCall{Provider: "p", Type: "apply_patch", Data: []byte(`{"n":1}`)}}},
		{Kind: items.ItemToolResult, ToolResult: &items.FunctionResult{CallID: "c1", Output: "ok",
			Content: &items.UserContent{Parts: []items.ContentPart{items.ImageData("image/png", []byte("res"))}}}},
	}
}

func marshalAll(t *testing.T, list []items.Item) string {
	t.Helper()
	b, err := json.Marshal(list)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// Memory deep-copies in both directions, including values nested behind
// pointers: native call data, tool result content, and annotation data.
func TestMemoryIsolatesNestedValues(t *testing.T) {
	ctx := context.Background()
	want := marshalAll(t, nestedItems())

	s := session.NewMemory()
	in := nestedItems()
	v, err := s.Append(ctx, 0, in)
	if err != nil {
		t.Fatal(err)
	}
	// The caller changes its own list after Append.
	in[0].Content.Parts[0].Data[0] = 'X'
	in[1].Annotations[0].Data[2] = 'X'
	in[2].ToolCall.Native.Data[2] = 'X'
	in[2].ToolCall.Arguments[2] = 'X'
	in[3].ToolResult.Content.Parts[0].Data[0] = 'X'
	in[3].ToolResult.Content = nil

	h, err := s.Load(ctx)
	if err != nil || h.Version != v {
		t.Fatalf("Load = %+v, %v", h, err)
	}
	if got := marshalAll(t, h.Items); got != want {
		t.Fatalf("Append kept caller memory:\n got %s\nwant %s", got, want)
	}
	// The caller changes what Load returned.
	h.Items[0].Content.Parts[0].Data[0] = 'Y'
	h.Items[1].Annotations[0].Data[2] = 'Y'
	h.Items[2].ToolCall.Native.Data[2] = 'Y'
	h.Items[3].ToolResult.Content.Parts[0].Data[0] = 'Y'
	h.Items = append(h.Items[:1], h.Items[2:]...)

	h2, _ := s.Load(ctx)
	if got := marshalAll(t, h2.Items); got != want {
		t.Fatalf("Load returned memory the Memory still holds:\n got %s\nwant %s", got, want)
	}
}

// The item PopItem returns is the caller's.
func TestMemoryPopItemOwnership(t *testing.T) {
	ctx := context.Background()
	s := session.NewMemory()
	if _, err := s.Append(ctx, 0, nestedItems()[:2]); err != nil {
		t.Fatal(err)
	}
	it, ok, err := s.PopItem(ctx)
	if err != nil || !ok {
		t.Fatalf("PopItem = %v, %v", ok, err)
	}
	it.Annotations[0].Data[2] = 'X'
	h, _ := s.Load(ctx)
	if len(h.Items) != 1 || h.Items[0].Kind != items.ItemUser {
		t.Fatalf("after pop: %+v", h.Items)
	}
	// Popping an empty Memory is not an error.
	if err := s.Clear(ctx); err != nil {
		t.Fatal(err)
	}
	if it, ok, err := s.PopItem(ctx); ok || err != nil || it.Kind != "" {
		t.Fatalf("PopItem on empty = %+v, %v, %v", it, ok, err)
	}
}

// A zero Memory and a nil or empty batch behave as documented; an invalid
// batch is rejected whole, before the version is compared.
func TestMemoryZeroValueAndBatches(t *testing.T) {
	ctx := context.Background()
	var s session.Memory
	h, err := s.Load(ctx)
	if err != nil || len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("zero Memory Load = %+v, %v", h, err)
	}
	if v, err := s.Append(ctx, 0, nil); err != nil || v != 0 {
		t.Fatalf("Append(nil) = %d, %v", v, err)
	}
	if _, err := s.Append(ctx, 5, nil); !errors.Is(err, session.ErrConflict) {
		t.Fatalf("Append(nil) with stale version: %v, want ErrConflict", err)
	}
	// Invalid and stale: ErrInvalidHistory wins; nothing is stored.
	bad := []items.Item{{Kind: items.ItemUser, Text: "ok"}, {}}
	_, err = s.Append(ctx, 99, bad)
	if !errors.Is(err, session.ErrInvalidHistory) || errors.Is(err, session.ErrConflict) {
		t.Fatalf("invalid+stale batch: %v", err)
	}
	if wrapped := fmt.Errorf("outer: %w", err); !errors.Is(wrapped, session.ErrInvalidHistory) {
		t.Fatal("does not match through wrapping")
	}
	if h, _ := s.Load(ctx); len(h.Items) != 0 || h.Version != 0 {
		t.Fatalf("rejected batch changed the Memory: %+v", h)
	}
	// Clear advances the version of an empty Memory.
	if err := s.Clear(ctx); err != nil {
		t.Fatal(err)
	}
	if h, _ := s.Load(ctx); h.Version != 1 {
		t.Fatalf("version after Clear = %d, want 1", h.Version)
	}
}

// A cancelled context returns the context's error unchanged and changes
// nothing, for Memory used through its concrete type.
func TestMemoryCancelledContextMatches(t *testing.T) {
	ctx, cancel := context.WithCancelCause(context.Background())
	cancel(errors.New("stop"))
	s := session.NewMemory()
	if _, err := s.Load(ctx); err != context.Canceled {
		t.Fatalf("Load = %v, want ctx.Err()", err)
	}
	if _, err := s.Append(ctx, 0, nestedItems()[:1]); !errors.Is(err, context.Canceled) {
		t.Fatalf("Append = %v", err)
	}
	if h, _ := s.Load(context.Background()); h.Version != 0 {
		t.Fatal("cancelled Append changed the Memory")
	}
}

// Every method may be called from several goroutines at once; with the
// conditional Append, exactly the writers whose version was current succeed.
func TestMemoryConcurrentMixedUse(t *testing.T) {
	ctx := context.Background()
	s := session.NewMemory()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				h, err := s.Load(ctx)
				if err != nil {
					t.Error(err)
					return
				}
				for _, it := range h.Items { // own copy: modifying it must not race
					if it.Content != nil {
						it.Content.Parts[0].Data[0] = 'X'
					}
				}
				_, err = s.Append(ctx, h.Version, nestedItems()[:1])
				if err != nil && !errors.Is(err, session.ErrConflict) {
					t.Error(err)
				}
				switch (g + i) % 5 {
				case 0:
					_, _, _ = s.PopItem(ctx)
				case 1:
					_ = s.Clear(ctx)
				}
			}
		}(g)
	}
	wg.Wait()
}

// DecodeItem returns an Item that shares nothing with its input, and
// EncodeItem returns bytes the caller owns.
func TestCodecOwnership(t *testing.T) {
	for _, it := range nestedItems() {
		data, err := session.EncodeItem(it)
		if err != nil {
			t.Fatal(err)
		}
		keep := string(data)
		got, err := session.DecodeItem(data)
		if err != nil {
			t.Fatal(err)
		}
		for i := range data {
			data[i] = 0
		}
		again, err := session.DecodeItem([]byte(keep))
		if err != nil {
			t.Fatal(err)
		}
		if marshalAll(t, []items.Item{got}) != marshalAll(t, []items.Item{again}) {
			t.Fatalf("decoded item changed when its input did: %s", keep)
		}
		// Encoding does not modify the item or alias it.
		before := marshalAll(t, []items.Item{it})
		d2, _ := session.EncodeItem(it)
		d2[0] = 'X'
		if marshalAll(t, []items.Item{it}) != before {
			t.Fatal("EncodeItem result aliases the item")
		}
	}
}

// Invalid input to the codec matches ErrInvalidHistory, including the zero
// Item, nil data, and through wrapping.
func TestCodecErrorsMatch(t *testing.T) {
	_, err := session.EncodeItem(items.Item{})
	if !errors.Is(err, session.ErrInvalidHistory) {
		t.Fatalf("EncodeItem(zero) = %v", err)
	}
	for _, data := range [][]byte{nil, {}, []byte("{")} {
		_, err := session.DecodeItem(data)
		if !errors.Is(fmt.Errorf("wrap: %w", err), session.ErrInvalidHistory) {
			t.Fatalf("DecodeItem(%q) = %v", data, err)
		}
	}
}

// The codec is stateless and may be used concurrently.
func TestCodecConcurrent(t *testing.T) {
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 30; i++ {
				for _, it := range nestedItems() {
					data, err := session.EncodeItem(it)
					if err != nil {
						t.Error(err)
						return
					}
					if _, err := session.DecodeItem(data); err != nil {
						t.Error(err)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}
