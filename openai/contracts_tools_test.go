package openai

import (
	"context"
	"testing"

	"github.com/gogol-ai/agents-go/localtools/applypatch"
	"github.com/gogol-ai/agents-go/localtools/shell"
	"github.com/gogol-ai/agents-go/tool"
)

func TestContractToolConstructorsDoNotTouchOptionSlices(t *testing.T) {
	root := t.TempDir()
	// Slices with spare capacity: appending in place would write after the
	// length, into the caller's backing array.
	patchOpts := make([]applypatch.Option, 1, 4)
	patchOpts[0] = applypatch.WithToolOptions()
	if _, err := ApplyPatchTool(root, patchOpts...); err != nil {
		t.Fatal(err)
	}
	if b := patchOpts[:4]; b[1] != nil || b[2] != nil || b[3] != nil {
		t.Error("ApplyPatchTool wrote into the caller's option slice")
	}
	shellOpts := make([]shell.Option, 1, 4)
	shellOpts[0] = shell.WithToolOptions()
	if _, err := ShellTool(root, shellOpts...); err != nil {
		t.Fatal(err)
	}
	if b := shellOpts[:4]; b[1] != nil || b[2] != nil || b[3] != nil {
		t.Error("ShellTool wrote into the caller's option slice")
	}
}

func TestContractCustomToolArguments(t *testing.T) {
	fn := func(context.Context, string) (string, error) { return "", nil }
	if _, err := CustomTool("t", "d", nil); err == nil {
		t.Error("nil fn accepted")
	}
	if _, err := CustomTool("t", "d", fn, nil); err == nil {
		t.Error("nil option accepted")
	}
	if _, err := CustomTool("t", "", fn); err == nil {
		t.Error("empty description accepted")
	}
	// CustomToolOptions copies its slice.
	extra := []tool.Option{tool.WithNeedsApproval(tool.RequireApproval())}
	opt := CustomToolOptions(extra...)
	extra[0] = nil
	if _, err := CustomTool("t", "d", fn, opt); err != nil {
		t.Fatalf("a later change to the option slice broke the tool: %v", err)
	}
}
