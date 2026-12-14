package shell_test

import (
	"fmt"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/localtools/shell"
)

// A shell tool whose calls always need approval (the default). Deny a few
// programs on top; remember that the tool is not a sandbox.
func ExampleTool() {
	fnTool, err := shell.Tool("/path/to/workspace",
		shell.WithDenyCommands("rm", "sudo"),
		shell.WithMaxOutput(16<<10),
	)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ag, _ := agent.New("dev", agent.WithModel("m"), agent.WithTools(fnTool))
	fmt.Println(ag.Name())
	// A Run pauses with *runner.InterruptedError before each command; approve
	// with state.Approve and continue with Runner.Resume.
}
