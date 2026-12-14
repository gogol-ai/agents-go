package shell

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/items"
)

// The options copy what they are given: the caller may reuse the map and the
// slices after building the tool.
func TestOptionsCopyTheirArguments(t *testing.T) {
	env := map[string]string{"FOO": "bar"}
	allow := []string{"env", "echo"}
	deny := []string{"rm"}
	fnTool, err := Tool(t.TempDir(), WithoutApproval(), WithEnv(env), WithAllowCommands(allow...), WithDenyCommands(deny...))
	if err != nil {
		t.Fatal(err)
	}
	env["FOO"] = "changed"
	env["EXTRA"] = "x"
	allow[0], allow[1] = "rm", "rm"
	deny[0] = "env"

	r, agent := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"command":["env"]}`)}})
	res, err := r.Run(context.Background(), agent, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	rs := results(t, res)
	if len(rs) != 1 || rs[0].Error != "" {
		t.Fatalf("the allow and deny lists changed after construction: %+v", rs)
	}
	if !strings.Contains(rs[0].Stdout, "FOO=bar") || strings.Contains(rs[0].Stdout, "EXTRA") || strings.Contains(rs[0].Stdout, "FOO=changed") {
		t.Errorf("the environment follows the caller's map: %q", rs[0].Stdout)
	}
}

// An empty allow list is a list that allows nothing.
func TestEmptyAllowListAllowsNothing(t *testing.T) {
	res := runCmd(t, t.TempDir(), `{"command":["echo","hi"]}`, WithAllowCommands())
	if res.Error == "" || res.Stdout != "" {
		t.Errorf("result %+v, want the call refused", res)
	}
}

// One tool is shared by concurrent Runs while the caller's option inputs are
// modified; run with -race.
func TestSharedToolAcrossRuns(t *testing.T) {
	env := map[string]string{"FOO": "bar"}
	fnTool, err := Tool(t.TempDir(), WithoutApproval(), WithEnv(env))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, agent := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"command":["echo","hi"]}`)}})
			res, err := r.Run(context.Background(), agent, items.UserMessage("go"))
			if err != nil {
				t.Error(err)
				return
			}
			if rs := results(t, res); len(rs) != 1 || rs[0].Stdout != "hi\n" {
				t.Errorf("run %d: %+v", i, rs)
			}
		}()
		env[string(rune('A'+i))] = "x" // the caller's map is not shared with the tool
	}
	wg.Wait()
}
