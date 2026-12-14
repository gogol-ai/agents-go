package applypatch

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

type scripted struct {
	call items.FunctionCall
	n    int
}

func (p *scripted) Generate(context.Context, model.Request) (model.Response, error) {
	if p.n == 0 {
		p.n++
		c := p.call
		return model.Response{Output: []model.Output{{Kind: model.OutputFunctionCall, ToolCall: &c}}}, nil
	}
	text := "done"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func newRunner(t *testing.T, fnTool *tool.Function, args string) (*runner.Runner, *agent.Agent) {
	t.Helper()
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	p := &scripted{call: items.FunctionCall{ID: "c1", Name: "apply_patch", Arguments: json.RawMessage(args)}}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	return r, ag
}

func decode(t *testing.T, res *agent.Result) (Result, string) {
	t.Helper()
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult {
			var r Result
			if err := json.Unmarshal([]byte(it.ToolResult.Output), &r); err != nil {
				t.Fatalf("result %q: %v", it.ToolResult.Output, err)
			}
			return r, it.ToolResult.Output
		}
	}
	t.Fatal("no tool result")
	return Result{}, ""
}

// patch runs one call without approval.
func patch(t *testing.T, root string, ops any, opts ...Option) (Result, string) {
	t.Helper()
	b, err := json.Marshal(map[string]any{"operations": ops})
	if err != nil {
		t.Fatal(err)
	}
	fnTool, err := Tool(root, append([]Option{WithoutApproval()}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	r, ag := newRunner(t, fnTool, string(b))
	res, err := r.Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	return decode(t, res)
}

func write(t *testing.T, root, name, content string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(name))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func read(t *testing.T, root, name string) (string, bool) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(name)))
	if errors.Is(err, os.ErrNotExist) {
		return "", false
	}
	if err != nil {
		t.Fatal(err)
	}
	return string(b), true
}

type m = map[string]any

func TestConstructionAndApprovalByDefault(t *testing.T) {
	if _, err := Tool(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("missing root must fail")
	}
	if _, err := Tool(t.TempDir(), WithLimits(0, 1, 1)); err == nil {
		t.Error("bad limits must fail")
	}
	root := t.TempDir()
	fnTool, err := Tool(root)
	if err != nil {
		t.Fatal(err)
	}
	r, ag := newRunner(t, fnTool, `{"operations":[{"type":"create_file","path":"a.txt","content":"x"}]}`)
	_, err = r.Run(context.Background(), ag, items.UserMessage("go"))
	var ie *runner.InterruptedError
	if !errors.As(err, &ie) {
		t.Fatalf("err = %v, want an interruption", err)
	}
	if _, ok := read(t, root, "a.txt"); ok {
		t.Fatal("a file was written before approval")
	}
	_ = ie.State.Approve("c1")
	res, err := r.Resume(context.Background(), ag, ie.State)
	if err != nil {
		t.Fatal(err)
	}
	if out, _ := decode(t, res); len(out.Applied) != 1 || out.Error != "" {
		t.Fatalf("%+v", out)
	}
	if got, _ := read(t, root, "a.txt"); got != "x" {
		t.Errorf("a.txt = %q", got)
	}
}

func TestCreateUpdateMoveDelete(t *testing.T) {
	root := t.TempDir()
	write(t, root, "edit.txt", "hello world\nsecond line\n")
	write(t, root, "gone.txt", "bye")
	write(t, root, "old/name.txt", "keep me")
	res, _ := patch(t, root, []m{
		{"type": "create_file", "path": "new/dir/file.txt", "content": "fresh"},
		{"type": "update_file", "path": "edit.txt", "edits": []m{{"old": "world", "new": "there"}, {"old": "second", "new": "2nd"}}},
		{"type": "delete_file", "path": "gone.txt"},
		{"type": "update_file", "path": "old/name.txt", "move_to": "moved/name.txt", "edits": []m{{"old": "keep", "new": "kept"}}},
	})
	if res.Error != "" || len(res.Applied) != 4 {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "new/dir/file.txt"); got != "fresh" {
		t.Errorf("created = %q", got)
	}
	if got, _ := read(t, root, "edit.txt"); got != "hello there\n2nd line\n" {
		t.Errorf("edited = %q", got)
	}
	if _, ok := read(t, root, "gone.txt"); ok {
		t.Error("gone.txt still exists")
	}
	if _, ok := read(t, root, "old/name.txt"); ok {
		t.Error("the moved file is still at its old path")
	}
	if got, _ := read(t, root, "moved/name.txt"); got != "kept me" {
		t.Errorf("moved = %q", got)
	}
}

func TestInvalidOperationsChangeNothing(t *testing.T) {
	cases := map[string]m{
		"ambiguous edit":   {"type": "update_file", "path": "a.txt", "edits": []m{{"old": "x", "new": "y"}}},
		"missing edit":     {"type": "update_file", "path": "a.txt", "edits": []m{{"old": "absent", "new": "y"}}},
		"empty old":        {"type": "update_file", "path": "a.txt", "edits": []m{{"old": "", "new": "y"}}},
		"create existing":  {"type": "create_file", "path": "a.txt", "content": "z"},
		"update missing":   {"type": "update_file", "path": "nope.txt", "edits": []m{{"old": "a", "new": "b"}}},
		"delete missing":   {"type": "delete_file", "path": "nope.txt"},
		"update no change": {"type": "update_file", "path": "a.txt"},
		"move onto file":   {"type": "update_file", "path": "a.txt", "move_to": "b.txt", "edits": []m{{"old": "one", "new": "1"}}},
	}
	for name, bad := range cases {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			write(t, root, "a.txt", "x one x")
			write(t, root, "b.txt", "other")
			res, _ := patch(t, root, []m{{"type": "create_file", "path": "first.txt", "content": "should not exist"}, bad})
			if res.Error == "" || len(res.Applied) != 0 {
				t.Fatalf("%+v", res)
			}
			if _, ok := read(t, root, "first.txt"); ok {
				t.Error("the valid first operation was applied")
			}
			if got, _ := read(t, root, "a.txt"); got != "x one x" {
				t.Errorf("a.txt = %q", got)
			}
		})
	}
}

func TestDuplicatePathsAreRejected(t *testing.T) {
	root := t.TempDir()
	write(t, root, "a.txt", "one")
	res, _ := patch(t, root, []m{
		{"type": "update_file", "path": "a.txt", "edits": []m{{"old": "one", "new": "1"}}},
		{"type": "delete_file", "path": "a.txt"},
	})
	if res.Error == "" {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "a.txt"); got != "one" {
		t.Errorf("a.txt = %q", got)
	}
}

func TestPathConfinement(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	write(t, outside, "secret.txt", "TOP-SECRET")
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "secret.txt"), filepath.Join(root, "filelink")); err != nil {
		t.Fatal(err)
	}
	paths := []string{"../x.txt", "a/../../x.txt", "/etc/x.txt", "", ".", "link/x.txt", "link/secret.txt", "filelink", "a\x00b"}
	for _, p := range paths {
		for _, op := range []m{
			{"type": "create_file", "path": p, "content": "pwn"},
			{"type": "update_file", "path": p, "edits": []m{{"old": "TOP", "new": "pwn"}}},
			{"type": "delete_file", "path": p},
		} {
			res, out := patch(t, root, []m{op})
			if res.Error == "" || len(res.Applied) != 0 {
				t.Errorf("path %q op %v accepted: %+v", p, op["type"], res)
			}
			if strings.Contains(out, "TOP-SECRET") {
				t.Errorf("outside content leaked for %q", p)
			}
		}
	}
	if got, _ := read(t, outside, "secret.txt"); got != "TOP-SECRET" {
		t.Errorf("outside file changed: %q", got)
	}
	if _, ok := read(t, outside, "x.txt"); ok {
		t.Error("a file was created outside the root")
	}
	if res, _ := patch(t, root, []m{{"type": "update_file", "path": "a.txt", "move_to": "../moved.txt", "edits": []m{{"old": "a", "new": "b"}}}}); res.Error == "" {
		t.Error("move_to outside the root was accepted")
	}
}

func TestLimits(t *testing.T) {
	root := t.TempDir()
	big := strings.Repeat("a", 101)
	if res, _ := patch(t, root, []m{{"type": "create_file", "path": "big.txt", "content": big}}, WithLimits(10, 100, 1000)); res.Error == "" {
		t.Error("an oversized file was accepted")
	}
	if res, _ := patch(t, root, []m{
		{"type": "create_file", "path": "1.txt", "content": strings.Repeat("a", 60)},
		{"type": "create_file", "path": "2.txt", "content": strings.Repeat("a", 60)},
	}, WithLimits(10, 100, 100)); res.Error == "" {
		t.Error("the total limit was ignored")
	}
	var ops []m
	for i := range 3 {
		ops = append(ops, m{"type": "create_file", "path": string(rune('a'+i)) + ".txt", "content": "x"})
	}
	if res, _ := patch(t, root, ops, WithLimits(2, 100, 1000)); res.Error == "" {
		t.Error("too many operations were accepted")
	}
	if _, ok := read(t, root, "a.txt"); ok {
		t.Error("a limit failure still wrote a file")
	}
}

func TestRollbackAfterWriteFailure(t *testing.T) {
	root := t.TempDir()
	write(t, root, "edit.txt", "before")
	write(t, root, "del.txt", "keep")
	failAt := 3
	res, _ := patch(t, root, []m{
		{"type": "create_file", "path": "d/new.txt", "content": "n"},
		{"type": "update_file", "path": "edit.txt", "edits": []m{{"old": "before", "new": "after"}}},
		{"type": "delete_file", "path": "del.txt"},
		{"type": "create_file", "path": "last.txt", "content": "l"},
	}, func(c *config) error {
		c.beforeWrite = func(i int) error {
			if i == failAt {
				return errors.New("injected")
			}
			return nil
		}
		return nil
	})
	if res.Error == "" || res.RolledBack == nil || !*res.RolledBack {
		t.Fatalf("%+v", res)
	}
	if _, ok := read(t, root, "d/new.txt"); ok {
		t.Error("the created file survived rollback")
	}
	if _, err := os.Stat(filepath.Join(root, "d")); err == nil {
		t.Error("the created directory survived rollback")
	}
	if got, _ := read(t, root, "edit.txt"); got != "before" {
		t.Errorf("edit.txt = %q", got)
	}
	if got, _ := read(t, root, "del.txt"); got != "keep" {
		t.Errorf("del.txt = %q", got)
	}
}

func TestErrorsNeverContainContent(t *testing.T) {
	root := t.TempDir()
	write(t, root, "s.txt", "TOP-SECRET-CONTENT")
	_, out := patch(t, root, []m{{"type": "update_file", "path": "s.txt", "edits": []m{{"old": "NOT-THERE-EDIT-TEXT", "new": "x"}}}})
	if strings.Contains(out, "TOP-SECRET-CONTENT") || strings.Contains(out, "NOT-THERE-EDIT-TEXT") {
		t.Errorf("result leaks content: %s", out)
	}
}

func TestConcurrentCallsOnDifferentFiles(t *testing.T) {
	root := t.TempDir()
	fnTool, err := Tool(root, WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	ag, _ := agent.New("a", agent.WithModel("m"), agent.WithTools(fnTool))
	var calls []model.Output
	for i := range 4 {
		c := items.FunctionCall{ID: string(rune('a' + i)), Name: "apply_patch",
			Arguments: json.RawMessage(`{"operations":[{"type":"create_file","path":"f` + string(rune('a'+i)) + `.txt","content":"x"}]}`)}
		calls = append(calls, model.Output{Kind: model.OutputFunctionCall, ToolCall: &c})
	}
	n := 0
	prov := providerFunc(func() model.Response {
		if n == 0 {
			n++
			return model.Response{Output: calls}
		}
		text := "done"
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}
	})
	r, _ := runner.New(runner.WithProvider(prov), runner.WithToolConcurrency(4))
	if _, err := r.Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if _, ok := read(t, root, "f"+string(rune('a'+i))+".txt"); !ok {
			t.Errorf("file %d missing", i)
		}
	}
}

type providerFunc func() model.Response

func (f providerFunc) Generate(context.Context, model.Request) (model.Response, error) {
	return f(), nil
}

func TestUnknownOperationTypeFailsSchemaValidation(t *testing.T) {
	root := t.TempDir()
	fnTool, _ := Tool(root, WithoutApproval())
	r, ag := newRunner(t, fnTool, `{"operations":[{"type":"rename_file","path":"a.txt"}]}`)
	if _, err := r.Run(context.Background(), ag, items.UserMessage("go")); err == nil {
		t.Fatal("an unknown operation type must be rejected by the schema")
	}
}

func TestOneFileThroughTwoPathsIsRejected(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "d"), 0o755); err != nil {
		t.Fatal(err)
	}
	write(t, root, "d/f.txt", "one two")
	// An in-root alias of d (the same happens with a.txt and A.txt on a
	// case-insensitive file system).
	if err := os.Symlink("d", filepath.Join(root, "e")); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	res, _ := patch(t, root, []m{
		{"type": "update_file", "path": "d/f.txt", "edits": []m{{"old": "one", "new": "1"}}},
		{"type": "update_file", "path": "e/f.txt", "edits": []m{{"old": "two", "new": "2"}}},
	})
	if res.Error == "" || len(res.Applied) != 0 {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "d/f.txt"); got != "one two" {
		t.Errorf("f.txt = %q", got)
	}
}

func TestUpdateReplacesFileAtomically(t *testing.T) {
	root := t.TempDir()
	write(t, root, "d/f.txt", "one two")
	p := filepath.Join(root, "d", "f.txt")
	if err := os.Chmod(p, 0o600); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	// On Windows a FileInfo reads the file's identity from its path on first
	// use: read it now, while the path still names the original file.
	os.SameFile(before, before)
	res, _ := patch(t, root, []m{{"type": "update_file", "path": "d/f.txt", "edits": []m{{"old": "one", "new": "1"}}}})
	if res.Error != "" {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "d/f.txt"); got != "1 two" {
		t.Errorf("f.txt = %q", got)
	}
	after, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	if os.SameFile(before, after) {
		t.Error("the file was rewritten in place, not replaced")
	}
	if runtime.GOOS != "windows" && after.Mode().Perm() != 0o600 {
		t.Errorf("permissions = %v", after.Mode().Perm())
	}
	entries, err := os.ReadDir(filepath.Join(root, "d"))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Errorf("temporary files left: %v", entries)
	}
}

func TestUpdateThroughSymlinkKeepsTheLink(t *testing.T) {
	root := t.TempDir()
	write(t, root, "real.txt", "one two")
	if err := os.Symlink("real.txt", filepath.Join(root, "link.txt")); err != nil {
		t.Skip("symlinks unavailable:", err)
	}
	res, _ := patch(t, root, []m{{"type": "update_file", "path": "link.txt", "edits": []m{{"old": "one", "new": "1"}}}})
	if res.Error != "" {
		t.Fatalf("%+v", res)
	}
	if fi, err := os.Lstat(filepath.Join(root, "link.txt")); err != nil || fi.Mode()&os.ModeSymlink == 0 {
		t.Errorf("link.txt is no longer a symbolic link: %v %v", fi, err)
	}
	if got, _ := read(t, root, "real.txt"); got != "1 two" {
		t.Errorf("real.txt = %q", got)
	}
}

func TestUpdateFallsBackInReadOnlyDirectory(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("directory permissions do not stop this user")
	}
	root := t.TempDir()
	write(t, root, "d/f.txt", "one two")
	dir := filepath.Join(root, "d")
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	before, _ := os.Stat(filepath.Join(dir, "f.txt"))
	res, _ := patch(t, root, []m{{"type": "update_file", "path": "d/f.txt", "edits": []m{{"old": "one", "new": "1"}}}})
	if res.Error != "" {
		t.Fatalf("%+v", res)
	}
	after, _ := os.Stat(filepath.Join(dir, "f.txt"))
	if !os.SameFile(before, after) {
		t.Error("the file was replaced in a read-only directory")
	}
	if got, _ := read(t, root, "d/f.txt"); got != "1 two" {
		t.Errorf("f.txt = %q", got)
	}
}

func TestUpdateKeepsOriginalWhenTemporaryFileFails(t *testing.T) {
	failed := errors.New("no space left on device")
	sync := syncFile
	syncFile = func(*os.File) error { return failed }
	t.Cleanup(func() { syncFile = sync })
	root := t.TempDir()
	write(t, root, "d/f.txt", "one two")
	p := filepath.Join(root, "d", "f.txt")
	before, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	os.SameFile(before, before) // see TestUpdateReplacesFileAtomically
	res, _ := patch(t, root, []m{{"type": "update_file", "path": "d/f.txt", "edits": []m{{"old": "one", "new": "1"}}}})
	if res.Error == "" {
		t.Fatalf("the update succeeded: %+v", res)
	}
	if got, _ := read(t, root, "d/f.txt"); got != "one two" {
		t.Errorf("f.txt = %q", got)
	}
	after, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(before, after) {
		t.Error("the original file was replaced")
	}
	entries, err := os.ReadDir(filepath.Join(root, "d"))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Errorf("temporary files left: %v", entries)
	}
}
