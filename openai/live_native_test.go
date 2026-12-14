package openai

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/applypatch"
	"github.com/gogol-ai/agents-go/localtools/shell"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// These tests check the native tool forms and tool result content against the
// real Responses API, whose wire shapes the mappings were written from the API
// reference. They are opt-in and cost tokens:
//
//	OPENAI_AGENTS_LIVE=1 OPENAI_API_KEY=... go test -run 'TestLiveNative' -v ./openai
//
// Each test needs a model that supports its tool and skips when its model
// variable is unset (except the two that work with a plain model):
//
//	OPENAI_AGENTS_LIVE_MODEL           tool result image, custom tool (default gpt-5-mini)
//	OPENAI_AGENTS_LIVE_PATCH_MODEL     native apply_patch
//	OPENAI_AGENTS_LIVE_SHELL_MODEL     native shell
//
// OPENAI_AGENTS_LIVE_RECORD=<dir> writes every request and response body to
// <dir> (files NNN-request.json and NNN-response.txt) so that a passing run
// can be turned into fixtures under testdata. Bodies hold the prompts and
// outputs of the test only; the API key is never written. The tests only
// act inside temporary directories, where the tools run without approval.

type recordingTransport struct {
	dir  string
	mu   sync.Mutex
	next int
}

func (r *recordingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		body, _ = io.ReadAll(req.Body)
		req.Body = io.NopCloser(bytes.NewReader(body))
	}
	resp, err := http.DefaultTransport.RoundTrip(req)
	if err != nil {
		return nil, err
	}
	data, rerr := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if rerr != nil {
		return nil, rerr
	}
	resp.Body = io.NopCloser(bytes.NewReader(data))
	r.mu.Lock()
	n := r.next
	r.next++
	r.mu.Unlock()
	_ = os.WriteFile(filepath.Join(r.dir, fmt.Sprintf("%03d-request.json", n)), body, 0o600)
	_ = os.WriteFile(filepath.Join(r.dir, fmt.Sprintf("%03d-response.txt", n)), data, 0o600)
	return resp, nil
}

// liveRunner returns a Runner on the real API, or skips the test. model is
// the model variable's value (or default); an empty model skips.
func liveRunner(t *testing.T, modelVar, def string) (*runner.Runner, string) {
	t.Helper()
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv(modelVar)
	if modelName == "" {
		modelName = def
	}
	if modelName == "" {
		t.Skipf("set %s to a model that supports this tool", modelVar)
	}
	opts := []Option{WithAPIKey(key)}
	if dir := os.Getenv("OPENAI_AGENTS_LIVE_RECORD"); dir != "" {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		opts = append(opts, WithHTTPClient(&http.Client{Transport: &recordingTransport{dir: dir}}))
	}
	p, err := NewResponsesProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	return r, modelName
}

func liveContext(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	t.Cleanup(cancel)
	return ctx
}

func liveSolidPNG(t *testing.T, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for x := range w {
		for y := range h {
			img.Set(x, y, c)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// usedNative reports whether the recorded requests (when recording is on)
// declared the tool type; without recording it returns true.
func usedNative(t *testing.T, declaration string) bool {
	t.Helper()
	dir := os.Getenv("OPENAI_AGENTS_LIVE_RECORD")
	if dir == "" {
		return true
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*-request.json"))
	for _, f := range files {
		if b, err := os.ReadFile(f); err == nil && strings.Contains(string(b), declaration) {
			return true
		}
	}
	return false
}

// A function tool answers with an image: checks the list form of
// function_call_output.
func TestLiveNativeToolResultImage(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", "gpt-5-mini")
	red := liveSolidPNG(t, 64, 64, color.RGBA{R: 255, A: 255})
	fnTool, err := tool.FunctionOf("look", "Returns a picture. Call it to see the picture.", []byte(`{"type":"object"}`),
		func(context.Context, struct{}) (tool.Content, error) {
			return tool.Content{Text: "Here is the picture.", Parts: []items.ContentPart{items.ImageData("image/png", red)}}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithTools(fnTool),
		agent.WithInstructions("Call the look tool, then answer with one lowercase word: the color of the picture."))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(liveContext(t), ag, items.UserMessage("What color is the picture?"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(res.FinalOutput), "red") {
		t.Fatalf("answer %q: the model did not see the image in the tool result", res.FinalOutput)
	}
}

// A custom tool with a regex format: checks the declaration, custom_tool_call,
// and custom_tool_call_output.
func TestLiveNativeCustomTool(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_MODEL", "gpt-5-mini")
	var got string
	fnTool, err := CustomTool("run_query", "Runs a read-only SQL query and returns its rows.",
		func(_ context.Context, in string) (string, error) {
			got = in
			return "rows: 42", nil
		}, CustomRegex(`^SELECT [a-z0-9_, *]+ FROM [a-z_]+;$`))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithTools(fnTool),
		agent.WithInstructions("Use the run_query tool, then answer with the number it returned."))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(liveContext(t), ag, items.UserMessage("How many rows are in the table users? Query: SELECT * FROM users;"))
	if err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`^SELECT [a-z0-9_, *]+ FROM [a-z_]+;$`).MatchString(got) || !strings.Contains(res.FinalOutput, "42") {
		t.Fatalf("input %q, answer %q", got, res.FinalOutput)
	}
	if !usedNative(t, `"type":"custom"`) {
		t.Error("the custom tool was not declared natively")
	}
}

func TestLiveNativeApplyPatch(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_PATCH_MODEL", "")
	dir := t.TempDir()
	path := filepath.Join(dir, "greeting.txt")
	if err := os.WriteFile(path, []byte("hello\nworld\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	fnTool, err := ApplyPatchTool(dir, applypatch.WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithTools(fnTool),
		agent.WithInstructions("Edit files only with the apply_patch tool."))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Run(liveContext(t), ag, items.UserMessage("greeting.txt has two lines, hello and world. Replace the second line, world, with Go, and create notes.txt containing the single line done.")); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(path)
	n, _ := os.ReadFile(filepath.Join(dir, "notes.txt"))
	if !strings.Contains(string(b), "Go") || strings.Contains(string(b), "world") || !strings.Contains(string(n), "done") {
		t.Fatalf("greeting.txt = %q, notes.txt = %q", b, n)
	}
	if !usedNative(t, `"type":"apply_patch"`) {
		t.Error("apply_patch was not declared natively")
	}
}

func TestLiveNativeShell(t *testing.T) {
	r, modelName := liveRunner(t, "OPENAI_AGENTS_LIVE_SHELL_MODEL", "")
	dir := t.TempDir()
	fnTool, err := ShellTool(dir, shell.WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithTools(fnTool),
		agent.WithInstructions("Run commands only with the shell tool."))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(liveContext(t), ag, items.UserMessage("Run `echo native-shell-ok` and report its output."))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(res.FinalOutput, "native-shell-ok") {
		t.Fatalf("answer %q", res.FinalOutput)
	}
	if !usedNative(t, `"type":"shell"`) {
		t.Error("shell was not declared natively")
	}
}
