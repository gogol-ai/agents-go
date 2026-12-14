// Package shell provides a function tool that runs host commands for an
// agent, with a working-directory root, a timeout, output caps, a scrubbed
// environment, and optional allow and deny lists.
//
// # This is not a sandbox
//
// A command runs as the application's operating-system user and can do
// anything that user can. The tool confines only the working directory the
// command starts in; it does not stop a command from reading or writing
// elsewhere. The control that matters is approval: by default every call
// needs it ([tool.RequireApproval]); remove it only with [WithoutApproval],
// and only in an environment that is isolated in its own right (a container
// or virtual machine). Allow and deny lists are checks on the executable's
// base name, useful against accidents, not against a determined model.
// A call may carry a list of command strings in shell-string mode, validated
// as a whole and run in order with one result each; the lists then check the
// first word of each string and are advisory, since a string can chain
// further commands (ls; rm x).
//
// By default the command is an array of strings executed directly, without a
// shell, so a metacharacter in an argument is just an argument. [WithShell]
// opts in to a command string run by a shell; the lists then see only its
// first word and are advisory.
//
// A working directory may be relative to the root or absolute; either way it
// must resolve, symlinks included, to a location inside the root.
//
// The tool is safe for concurrent calls. On Unix the command runs in its own
// process group, which is killed on timeout or cancellation and again when
// the command exits, so background jobs it started do not outlive the call;
// elsewhere only the process is killed.
//
// The tool is developed and tested on Unix. It builds on Windows, where the
// tests that need a Unix shell, Unix commands, or Unix path rules are not run.
//
// # Contracts
//
// The tool from [Tool] is immutable and concurrent-safe. Every call starts
// its own process; nothing is shared between calls, and the tool keeps no
// process, file or goroutine after a call returns (the SDK starts no
// goroutines; the standard library's process I/O copying ends with the
// command). The root is resolved, symlinks included, once, when the tool is
// built; later changes to the directory tree are seen, but replacing the
// root by another directory is not tracked. Options copy their arguments
// (the environment map, the command-name lists), so the caller may reuse or
// modify them after the option is built. Input is the model's JSON arguments
// and is owned by the call. A refused call, a non-zero exit, a timeout and
// output truncation are ordinary [Result]s the model sees; a cancelled
// context kills the command (waiting up to two seconds for its output to be
// flushed), releases it, and fails the Run with the context's error. The
// errors of [Tool] and its options are descriptive and match no sentinel.
package shell

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/gogol-ai/agents-go/internal/toolopt"
	"github.com/gogol-ai/agents-go/tool"
)

const (
	defaultTimeout     = 30 * time.Second
	defaultMaxTime     = 5 * time.Minute
	defaultMaxOutput   = 64 << 10
	defaultMaxCommands = 16
	waitDelay          = 2 * time.Second
)

// Result is what the tool returns to the model, as JSON. It is plain data
// with no concurrency of its own, and its zero value is the result of a
// command that exited with code 0 and printed nothing. A non-zero exit code
// is a normal result. Error is set when the call was refused or the command could
// not be started; it never contains the command line, environment, or output.
type Result struct {
	ExitCode        int    `json:"exit_code"`
	Stdout          string `json:"stdout"`
	Stderr          string `json:"stderr"`
	TimedOut        bool   `json:"timed_out"`
	StdoutTruncated bool   `json:"stdout_truncated"`
	StderrTruncated bool   `json:"stderr_truncated"`
	Error           string `json:"error,omitempty"`
	// Results has one entry per command that ran, for a call with a command
	// list (shell-string mode). The other fields then summarize: the exit
	// code of the last command that ran, whether any timed out, and an error
	// only when the whole list was refused. Entries have no Results of their
	// own.
	Results []Result `json:"results,omitempty"`
}

// Option customizes the tool.
type Option func(*config) error

type config struct {
	name         string
	root         string // resolved
	timeout, max time.Duration
	maxOutput    int
	maxCommands  int
	env          map[string]string
	allow, deny  map[string]struct{}
	shellPath    string
	approval     toolopt.Approval
}

// WithName sets the tool name (default "shell"), for registering several
// shell tools on one Agent.
func WithName(name string) Option {
	return func(c *config) error { c.name = name; return nil }
}

// WithTimeout sets the default timeout and the largest timeout the model may
// request. Defaults: 30 seconds and 5 minutes.
func WithTimeout(def, max time.Duration) Option {
	return func(c *config) error {
		if def <= 0 || max < def {
			return errors.New("shell: timeouts must satisfy 0 < default <= max")
		}
		c.timeout, c.max = def, max
		return nil
	}
}

// WithMaxOutput caps the bytes captured from each of standard output and
// standard error. Default 64 KiB.
func WithMaxOutput(n int) Option {
	return func(c *config) error {
		if n <= 0 {
			return errors.New("shell: the output cap must be positive")
		}
		c.maxOutput = n
		return nil
	}
}

// WithMaxCommands sets how many commands one call with a command list may
// carry (shell-string mode). Default 16.
func WithMaxCommands(n int) Option {
	return func(c *config) error {
		if n <= 0 {
			return errors.New("shell: the command limit must be positive")
		}
		c.maxCommands = n
		return nil
	}
}

// WithEnv adds environment variables for the command; vars is copied, so
// the caller may modify it afterwards without affecting the tool (nil adds
// nothing). The command's environment is built from scratch: these, plus
// PATH and LANG from the host when set, and HOME set to the root.
func WithEnv(vars map[string]string) Option {
	return func(c *config) error {
		for k := range vars {
			if k == "" || strings.ContainsAny(k, "=\x00") {
				return errors.New("shell: invalid environment variable name")
			}
		}
		c.env = maps.Clone(vars)
		return nil
	}
}

// WithAllowCommands accepts only executables whose base name is listed. The
// names are copied. An empty list (no names) allows no executable at all,
// unlike not using the option.
func WithAllowCommands(names ...string) Option {
	return func(c *config) error { c.allow = toSet(names); return nil }
}

// WithDenyCommands rejects executables whose base name is listed. Deny wins
// over allow.
func WithDenyCommands(names ...string) Option {
	return func(c *config) error { c.deny = toSet(names); return nil }
}

// WithShell makes the tool take a command string and run it as
// "<shellPath> -c <command>". The allow and deny lists then apply to the
// string's first word only and are advisory.
func WithShell(shellPath string) Option {
	return func(c *config) error {
		if shellPath == "" {
			return errors.New("shell: the shell path is empty")
		}
		c.shellPath = shellPath
		return nil
	}
}

// WithApprovalPolicy replaces the default policy that requires approval for
// every call.
func WithApprovalPolicy(p tool.ApprovalPolicy) Option {
	return func(c *config) error { return c.approval.SetPolicy("shell", p) }
}

// WithoutApproval removes the approval requirement. Read the package
// documentation first: calls then run without anyone looking at them.
func WithoutApproval() Option {
	return func(c *config) error { c.approval.Disable(); return nil }
}

// WithToolOptions passes options such as tool guardrails to the underlying
// function tool. Do not pass an approval policy here: use
// [WithApprovalPolicy].
func WithToolOptions(opts ...tool.Option) Option {
	return func(c *config) error { c.approval.Add(opts...); return nil }
}

func toSet(names []string) map[string]struct{} {
	m := make(map[string]struct{}, len(names))
	for _, n := range names {
		m[n] = struct{}{}
	}
	return m
}

// Tool returns a function tool that runs commands with root as the base of
// their working directory. root must be an existing directory.
func Tool(root string, opts ...Option) (*tool.Function, error) {
	cfg := config{name: "shell", timeout: defaultTimeout, max: defaultMaxTime, maxOutput: defaultMaxOutput, maxCommands: defaultMaxCommands}
	if err := toolopt.Apply("shell", &cfg, opts); err != nil {
		return nil, err
	}
	resolved, err := toolopt.ResolveRoot("shell", root)
	if err != nil {
		return nil, err
	}
	cfg.root = resolved

	toolOpts := cfg.approval.ToolOptions()

	if cfg.shellPath != "" {
		return tool.FunctionOf(cfg.name, description(true), schema(true),
			func(ctx context.Context, in stringInput) (Result, error) {
				if in.Commands != nil {
					if in.Command != "" {
						return refuse("command and commands cannot be combined")
					}
					return cfg.runBatch(ctx, in)
				}
				return cfg.run(ctx, []string{cfg.shellPath, "-c", in.Command}, firstWord(in.Command), in.Workdir, in.TimeoutMS)
			}, toolOpts...)
	}
	return tool.FunctionOf(cfg.name, description(false), schema(false),
		func(ctx context.Context, in argvInput) (Result, error) {
			first := ""
			if len(in.Command) > 0 {
				first = in.Command[0]
			}
			return cfg.run(ctx, in.Command, first, in.Workdir, in.TimeoutMS)
		}, toolOpts...)
}

type argvInput struct {
	Command   []string `json:"command"`
	Workdir   string   `json:"workdir,omitempty"`
	TimeoutMS int      `json:"timeout_ms,omitempty"`
}

type stringInput struct {
	Command   string   `json:"command,omitempty"`
	Commands  []string `json:"commands,omitempty"`
	Workdir   string   `json:"workdir,omitempty"`
	TimeoutMS int      `json:"timeout_ms,omitempty"`
}

func description(shellMode bool) string {
	if shellMode {
		return "Runs a shell command on the host and returns its exit code, standard output, and standard error. " +
			"The working directory is inside a fixed root; output may be truncated."
	}
	return "Runs a program on the host, given as an array of arguments (no shell), and returns its exit code, " +
		"standard output, and standard error. The working directory is inside a fixed root; output may be truncated."
}

func schema(shellMode bool) json.RawMessage {
	command := `{"type":"array","items":{"type":"string"},"minItems":1,"description":"Program and arguments, for example [\"git\",\"status\"]."}`
	props, required := "", `"required":["command"]`
	if shellMode {
		command = `{"type":"string","minLength":1,"description":"The command line."}`
		props = `"commands":{"type":"array","items":{"type":"string"},"description":"Several command lines run in order, instead of command."},`
		required = `"oneOf":[{"required":["command"]},{"required":["commands"]}]`
	}
	return json.RawMessage(`{"type":"object","properties":{` +
		`"command":` + command + `,` + props +
		`"workdir":{"type":"string","description":"Working directory relative to the root."},` +
		`"timeout_ms":{"type":"integer","minimum":1,"description":"Timeout in milliseconds, capped by the server."}` +
		`},` + required + `,"additionalProperties":false}`)
}

func firstWord(s string) string {
	f := strings.Fields(s)
	if len(f) == 0 {
		return ""
	}
	return f[0]
}

func refuse(msg string) (Result, error) { return Result{ExitCode: -1, Error: msg}, nil }

// allowed reports whether the allow and deny lists accept the command whose
// first word is first.
func (c *config) allowed(first string) bool {
	base := filepath.Base(first)
	if _, denied := c.deny[base]; denied {
		return false
	}
	if c.allow != nil {
		if _, ok := c.allow[base]; !ok {
			return false
		}
	}
	return true
}

// run checks one call and executes it. first is the word the allow and deny
// lists see; an empty first word refuses the call.
func (c *config) run(ctx context.Context, argv []string, first, workdir string, timeoutMS int) (Result, error) {
	if first == "" {
		return refuse("the command is empty")
	}
	if !c.allowed(first) {
		return refuse("the command is not allowed")
	}
	dir, ok := c.resolveWorkdir(workdir)
	if !ok {
		return refuse("the working directory is not inside the root")
	}
	return c.execute(ctx, argv, dir, timeoutMS)
}

// runBatch validates a whole command list, then runs its commands in order.
// A timeout stops the rest; a non-zero exit does not.
func (c *config) runBatch(ctx context.Context, in stringInput) (Result, error) {
	switch {
	case len(in.Commands) == 0:
		return refuse("the command list is empty")
	case len(in.Commands) > c.maxCommands:
		return refuse("the command list is too long")
	}
	for _, cmd := range in.Commands {
		first := firstWord(cmd)
		if first == "" {
			return refuse("a command is empty")
		}
		if !c.allowed(first) {
			return refuse("a command is not allowed")
		}
	}
	dir, ok := c.resolveWorkdir(in.Workdir)
	if !ok {
		return refuse("the working directory is not inside the root")
	}
	out := Result{Results: make([]Result, 0, len(in.Commands))}
	for _, cmd := range in.Commands {
		res, err := c.execute(ctx, []string{c.shellPath, "-c", cmd}, dir, in.TimeoutMS)
		if err != nil {
			return Result{}, err
		}
		out.Results = append(out.Results, res)
		out.ExitCode = res.ExitCode
		if res.TimedOut {
			out.TimedOut = true
		}
		if res.TimedOut || res.Error != "" {
			break
		}
	}
	return out, nil
}

// execute runs argv in dir with the timeout and limits of the tool.
func (c *config) execute(ctx context.Context, argv []string, dir string, timeoutMS int) (Result, error) {
	timeout := c.timeout
	if timeoutMS > 0 {
		timeout = min(time.Duration(timeoutMS)*time.Millisecond, c.max)
	}
	tctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	cmd := exec.CommandContext(tctx, argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Env = c.environment()
	cmd.WaitDelay = waitDelay
	configureProcess(cmd)
	stdout, stderr := &capWriter{max: c.maxOutput}, &capWriter{max: c.maxOutput}
	cmd.Stdout, cmd.Stderr = stdout, stderr

	err := cmd.Run()
	reapGroup(cmd)
	if cerr := ctx.Err(); cerr != nil {
		return Result{}, cerr // the Run was cancelled: that is fatal for the Run
	}
	res := Result{
		Stdout: toUTF8(stdout.buf), Stderr: toUTF8(stderr.buf),
		StdoutTruncated: stdout.truncated, StderrTruncated: stderr.truncated,
	}
	switch {
	case tctx.Err() != nil:
		res.TimedOut, res.ExitCode = true, -1
	case err == nil || errors.Is(err, exec.ErrWaitDelay):
	default:
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			res.ExitCode = ee.ExitCode()
		} else {
			return refuse("the command could not be started")
		}
	}
	return res, nil
}

// resolveWorkdir returns the directory to run in, or false when workdir is
// not a directory that lies inside the root once symlinks are resolved.
// Absolute paths are accepted on that condition only.
func (c *config) resolveWorkdir(workdir string) (string, bool) {
	if workdir == "" || workdir == "." {
		return c.root, true
	}
	if strings.ContainsRune(workdir, 0) {
		return "", false
	}
	clean := filepath.Clean(workdir)
	target := clean
	if !filepath.IsAbs(clean) {
		if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return "", false
		}
		target = filepath.Join(c.root, clean)
	}
	// Relative or absolute, only the resolved location counts.
	real, err := filepath.EvalSymlinks(target)
	if err != nil {
		return "", false
	}
	rel, err := filepath.Rel(c.root, real)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", false
	}
	if fi, err := os.Stat(real); err != nil || !fi.IsDir() {
		return "", false
	}
	return real, true
}

func (c *config) environment() []string {
	env := map[string]string{"HOME": c.root}
	for _, k := range []string{"PATH", "LANG"} {
		if v, ok := os.LookupEnv(k); ok {
			env[k] = v
		}
	}
	maps.Copy(env, c.env)
	out := make([]string, 0, len(env))
	for k, v := range env {
		out = append(out, k+"="+v)
	}
	slices.Sort(out)
	return out
}

// capWriter keeps the first max bytes written and discards the rest, always
// accepting the data so the command never blocks on a full pipe.
type capWriter struct {
	max       int
	buf       []byte
	truncated bool
}

func (w *capWriter) Write(p []byte) (int, error) {
	room := w.max - len(w.buf)
	if room < len(p) {
		w.truncated = true
	}
	if room > 0 {
		w.buf = append(w.buf, p[:min(room, len(p))]...)
	}
	return len(p), nil
}

func toUTF8(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	return strings.ToValidUTF8(string(b), "�")
}
