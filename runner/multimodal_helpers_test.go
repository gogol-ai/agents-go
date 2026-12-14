package runner

import (
	"bytes"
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
