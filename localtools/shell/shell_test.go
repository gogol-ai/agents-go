package shell

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/internal/leakcheck"
	"github.com/gogol-ai/agents-go/runner"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

// scripted answers each request with the next batch of calls, then with text.
type scripted struct {
	batches [][]items.FunctionCall
	n       int
}

func (p *scripted) Generate(_ context.Context, _ model.Request) (model.Response, error) {
	if p.n < len(p.batches) {
		var outs []model.Output
		for _, c := range p.batches[p.n] {
			outs = append(outs, model.Output{Kind: model.OutputFunctionCall, ToolCall: &c})
		}
		p.n++
		return model.Response{Output: outs}, nil
	}
	text := "done"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func call(id, args string) items.FunctionCall {
	return items.FunctionCall{ID: id, Name: "shell", Arguments: json.RawMessage(args)}
}

func setup(t *testing.T, fnTool *tool.Function, batches [][]items.FunctionCall, opts ...runner.Option) (*runner.Runner, *agent.Agent) {
	t.Helper()
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(append([]runner.Option{runner.WithProvider(&scripted{batches: batches})}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	return r, ag
}

func results(t *testing.T, res *agent.Result) []Result {
	t.Helper()
	var out []Result
	for _, it := range res.NewItems() {
		if it.Kind != items.ItemToolResult {
			continue
		}
		var r Result
		if err := json.Unmarshal([]byte(it.ToolResult.Output), &r); err != nil {
			t.Fatalf("result %q: %v", it.ToolResult.Output, err)
		}
		out = append(out, r)
	}
	return out
}

// runCmd runs one call through a Run, without approval unless opts say otherwise.
func runCmd(t *testing.T, root string, args string, opts ...Option) Result {
	t.Helper()
	fnTool, err := Tool(root, append([]Option{WithoutApproval()}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	r, ag := setup(t, fnTool, [][]items.FunctionCall{{call("c1", args)}})
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	rs := results(t, res)
	if len(rs) != 1 {
		t.Fatalf("results = %+v", rs)
	}
	return rs[0]
}

func TestConstruction(t *testing.T) {
	if _, err := Tool(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("a missing root must fail")
	}
	f := filepath.Join(t.TempDir(), "f")
	_ = os.WriteFile(f, nil, 0o644)
	if _, err := Tool(f); err == nil {
		t.Error("a file as root must fail")
	}
	for name, o := range map[string]Option{
		"timeouts": WithTimeout(0, time.Second), "output": WithMaxOutput(0), "shell": WithShell(""), "policy": WithApprovalPolicy(nil),
	} {
		if _, err := Tool(t.TempDir(), o); err == nil {
			t.Errorf("invalid %s option must fail", name)
		}
	}
}

func TestApprovalRequiredByDefault(t *testing.T) {
	fnTool, err := Tool(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	r, ag := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"command":["echo","hi"]}`)}})
	_, err = r.Run(context.Background(), ag, items.UserMessage("go"))
	var ie *runner.InterruptedError
	if !errors.As(err, &ie) || len(ie.Pending) != 1 || ie.Pending[0].Tool != "shell" {
		t.Fatalf("err = %v, want an interruption", err)
	}
	if err := ie.State.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if rs := results(t, res); len(rs) != 1 || rs[0].Stdout != "hi\n" || rs[0].ExitCode != 0 {
		t.Fatalf("results %+v", rs)
	}
}

func TestArgvIsNotInterpretedByAShell(t *testing.T) {
	res := runCmd(t, t.TempDir(), `{"command":["echo","a; echo b"]}`)
	if res.Stdout != "a; echo b\n" {
		t.Errorf("stdout = %q", res.Stdout)
	}
}

func TestShellStringMode(t *testing.T) {
	unixOnly(t)
	res := runCmd(t, t.TempDir(), `{"command":"echo a; echo b"}`, WithShell("/bin/sh"))
	if res.Stdout != "a\nb\n" {
		t.Errorf("stdout = %q", res.Stdout)
	}
	if res := runCmd(t, t.TempDir(), `{"command":"   "}`, WithShell("/bin/sh")); res.Error == "" {
		t.Errorf("a blank command must be refused: %+v", res)
	}
}

func TestExitCodeAndStderr(t *testing.T) {
	res := runCmd(t, t.TempDir(), `{"command":["sh","-c","echo oops >&2; exit 2"]}`)
	if res.ExitCode != 2 || res.Stderr != "oops\n" || res.Error != "" || res.TimedOut {
		t.Errorf("%+v", res)
	}
}

func TestWorkdirConfinement(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Fatal(err)
	}
	if res := runCmd(t, root, `{"command":["pwd"],"workdir":"sub"}`); !strings.HasSuffix(strings.TrimSpace(res.Stdout), "sub") {
		t.Errorf("workdir sub: %+v", res)
	}
	for _, wd := range []string{"../x", "..", "/tmp", "link", "sub/../../x", "missing"} {
		args, _ := json.Marshal(map[string]any{"command": []string{"pwd"}, "workdir": wd})
		if res := runCmd(t, root, string(args)); res.Error == "" || res.Stdout != "" {
			t.Errorf("workdir %q was accepted: %+v", wd, res)
		}
	}
}

func TestOutputCap(t *testing.T) {
	res := runCmd(t, t.TempDir(), `{"command":["sh","-c","head -c 100000 /dev/zero | tr '\\0' a; echo err >&2"]}`, WithMaxOutput(1000))
	if len(res.Stdout) != 1000 || !res.StdoutTruncated || res.Stderr != "err\n" || res.StderrTruncated {
		t.Errorf("stdout %d bytes truncated=%v stderr=%q truncated=%v", len(res.Stdout), res.StdoutTruncated, res.Stderr, res.StderrTruncated)
	}
}

func TestEnvironmentIsScrubbed(t *testing.T) {
	t.Setenv("HOST_SECRET_FOR_TEST", "topsecret")
	res := runCmd(t, t.TempDir(), `{"command":["env"]}`, WithEnv(map[string]string{"FOO": "bar"}))
	if strings.Contains(res.Stdout, "topsecret") || strings.Contains(res.Stdout, "HOST_SECRET_FOR_TEST") {
		t.Errorf("host variable leaked: %q", res.Stdout)
	}
	if !strings.Contains(res.Stdout, "FOO=bar") || !strings.Contains(res.Stdout, "HOME=") || !strings.Contains(res.Stdout, "PATH=") {
		t.Errorf("expected variables missing: %q", res.Stdout)
	}
}

func TestAllowAndDenyLists(t *testing.T) {
	unixOnly(t)
	d := t.TempDir()
	if res := runCmd(t, d, `{"command":["echo","x"]}`, WithDenyCommands("echo")); res.Error == "" || res.Stdout != "" {
		t.Errorf("denied command ran: %+v", res)
	}
	if res := runCmd(t, d, `{"command":["true"]}`, WithAllowCommands("echo")); res.Error == "" {
		t.Errorf("command outside the allow list ran: %+v", res)
	}
	if res := runCmd(t, d, `{"command":["/bin/echo","ok"]}`, WithAllowCommands("echo")); res.Stdout != "ok\n" {
		t.Errorf("allowed command by base name: %+v", res)
	}
	if res := runCmd(t, d, `{"command":["echo","x"]}`, WithAllowCommands("echo"), WithDenyCommands("echo")); res.Error == "" {
		t.Errorf("deny must win: %+v", res)
	}
}

func TestStartFailureHasFixedMessage(t *testing.T) {
	res := runCmd(t, t.TempDir(), `{"command":["definitely-not-a-program-xyz","SECRET-ARG"]}`)
	if res.Error == "" || strings.Contains(res.Error, "xyz") || strings.Contains(res.Error, "SECRET") {
		t.Errorf("%+v", res)
	}
}

func TestNoGoroutinesStartedBySDK(t *testing.T) {
	runCmd(t, t.TempDir(), `{"command":["echo","x"]}`)
	for _, g := range leakcheck.Goroutines() {
		t.Errorf("SDK goroutine:\n%s", g)
	}
}

func TestGuardrailRejectsACommand(t *testing.T) {
	deny, err := tool.NewInputGuardrail("no_rm", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		if strings.Contains(string(in.Arguments), `"rm"`) {
			return tool.RejectContent("rm is not allowed"), nil
		}
		return tool.Allow(), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	fnTool, err := Tool(t.TempDir(), WithoutApproval(), WithToolOptions(tool.WithInputGuardrails(deny)))
	if err != nil {
		t.Fatal(err)
	}
	r, ag := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"command":["rm","-rf","x"]}`)}})
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	var out string
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult {
			out = it.ToolResult.Output
		}
	}
	if !strings.Contains(out, "rm is not allowed") {
		t.Errorf("tool output %q", out)
	}
}

func TestConcurrentBatch(t *testing.T) {
	fnTool, err := Tool(t.TempDir(), WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	batch := []items.FunctionCall{
		call("c1", `{"command":["echo","one"]}`), call("c2", `{"command":["echo","two"]}`), call("c3", `{"command":["echo","three"]}`),
	}
	r, ag := setup(t, fnTool, [][]items.FunctionCall{batch}, runner.WithToolConcurrency(3))
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	rs := results(t, res)
	if len(rs) != 3 || rs[0].Stdout != "one\n" || rs[1].Stdout != "two\n" || rs[2].Stdout != "three\n" {
		t.Errorf("results %+v", rs)
	}
}

func TestCommandBatch(t *testing.T) {
	unixOnly(t)
	res := runCmd(t, t.TempDir(), `{"commands":["echo one","sh -c 'exit 3'","echo three"]}`, WithShell("/bin/sh"))
	if len(res.Results) != 3 || res.Results[0].Stdout != "one\n" || res.Results[1].ExitCode != 3 || res.Results[2].Stdout != "three\n" {
		t.Fatalf("%+v", res)
	}
	if res.ExitCode != 0 || res.TimedOut || res.Error != "" {
		t.Errorf("summary %+v", res)
	}
	last := runCmd(t, t.TempDir(), `{"commands":["echo a","sh -c 'exit 4'"]}`, WithShell("/bin/sh"))
	if last.ExitCode != 4 || len(last.Results) != 2 {
		t.Errorf("%+v", last)
	}
	for _, r := range res.Results {
		if r.Results != nil {
			t.Error("entries must not nest")
		}
	}
}

func TestCommandBatchIsValidatedBeforeRunning(t *testing.T) {
	cases := map[string]struct {
		args string
		opts []Option
	}{
		"empty list":     {`{"commands":[]}`, nil},
		"blank command":  {`{"commands":["echo ok","  "]}`, nil},
		"too long":       {`{"commands":["echo 1","echo 2","echo 3"]}`, []Option{WithMaxCommands(2)}},
		"denied command": {`{"commands":["echo ok","rm SECRET-FILE"]}`, []Option{WithDenyCommands("rm")}},
		"not allowed":    {`{"commands":["echo ok","cat SECRET-FILE"]}`, []Option{WithAllowCommands("echo")}},
	}
	for name, c := range cases {
		root := t.TempDir()
		args := strings.Replace(c.args, "echo ok", "touch ran", 1)
		res := runCmd(t, root, args, append([]Option{WithShell("/bin/sh")}, c.opts...)...)
		if res.Error == "" || len(res.Results) != 0 || strings.Contains(res.Error, "SECRET") {
			t.Errorf("%s: %+v", name, res)
		}
		if _, err := os.Stat(filepath.Join(root, "ran")); err == nil {
			t.Errorf("%s: a command ran although the batch was invalid", name)
		}
	}
}

func TestBatchOutputCapsApplyPerCommand(t *testing.T) {
	unixOnly(t)
	res := runCmd(t, t.TempDir(), `{"commands":["head -c 5000 /dev/zero | tr '\\0' a","echo short"]}`, WithShell("/bin/sh"), WithMaxOutput(100))
	if len(res.Results) != 2 || !res.Results[0].StdoutTruncated || res.Results[1].StdoutTruncated || res.Results[1].Stdout != "short\n" {
		t.Errorf("%+v", res)
	}
}

func TestBatchTimeoutStopsTheRest(t *testing.T) {
	unixOnly(t)
	root := t.TempDir()
	res := runCmd(t, root, `{"commands":["echo first","sleep 30","touch after"],"timeout_ms":300}`, WithShell("/bin/sh"))
	if !res.TimedOut || len(res.Results) != 2 || !res.Results[1].TimedOut {
		t.Fatalf("%+v", res)
	}
	if _, err := os.Stat(filepath.Join(root, "after")); err == nil {
		t.Error("a command ran after the timeout")
	}
}

func TestCommandListNeedsShellMode(t *testing.T) {
	fnTool, err := Tool(t.TempDir(), WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	r, ag := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"commands":["echo a"]}`)}})
	if _, err := r.Run(context.Background(), ag, items.UserMessage("go")); err == nil {
		t.Error("a command list must be rejected in argument-vector mode")
	}
	shellTool, _ := Tool(t.TempDir(), WithoutApproval(), WithShell("/bin/sh"))
	r2, agent2 := setup(t, shellTool, [][]items.FunctionCall{{call("c1", `{"command":"echo a","commands":["echo b"]}`)}})
	if _, err := r2.Run(context.Background(), agent2, items.UserMessage("go")); err == nil {
		t.Error("command together with commands must be rejected")
	}
	if _, err := Tool(t.TempDir(), WithMaxCommands(0)); err == nil {
		t.Error("a non-positive command limit must fail")
	}
}

func TestAbsoluteWorkdir(t *testing.T) {
	unixOnly(t)
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Fatal(err)
	}
	run := func(wd string) Result {
		args, _ := json.Marshal(map[string]any{"command": []string{"pwd"}, "workdir": wd})
		return runCmd(t, root, string(args))
	}
	if res := run(filepath.Join(root, "sub")); res.Error != "" || !strings.HasSuffix(strings.TrimSpace(res.Stdout), "sub") {
		t.Errorf("absolute subdirectory: %+v", res)
	}
	if res := run(root); res.Error != "" {
		t.Errorf("the root itself: %+v", res)
	}
	for name, wd := range map[string]string{
		"outside":            outside,
		"symlink to outside": filepath.Join(root, "link"),
		"dotdot to outside":  filepath.Join(root, "sub", "..", "..", filepath.Base(outside)),
		"missing":            filepath.Join(root, "missing"),
		"filesystem root":    string(filepath.Separator),
	} {
		if res := run(wd); res.Error == "" || res.Stdout != "" {
			t.Errorf("%s was accepted: %+v", name, res)
		}
	}
}

// unixOnly skips a test that runs /bin/sh or Unix commands, or that relies on
// Unix path rules.
func unixOnly(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("needs a Unix shell and Unix paths")
	}
}
