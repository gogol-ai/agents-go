package applypatch_test

import (
	"fmt"
	"os"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/localtools/applypatch"
)

// An apply_patch tool confined to a workspace directory. Calls need approval
// unless the application removes the requirement with WithoutApproval.
func ExampleTool() {
	dir, _ := os.MkdirTemp("", "workspace")
	defer func() { _ = os.RemoveAll(dir) }()
	fnTool, err := applypatch.Tool(dir, applypatch.WithLimits(32, 256<<10, 2<<20))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ag, _ := agent.New("editor", agent.WithModel("m"), agent.WithTools(fnTool))
	fmt.Println(ag.Name())
	// Output:
	// editor
}
