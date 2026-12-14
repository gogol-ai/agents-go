// Package applypatch provides a function tool that creates, edits, moves,
// and deletes files under a root directory for an agent.
//
// A call carries a list of operations. Every path must be relative and stay
// inside the root: absolute paths and paths with ".." are refused, and file
// access goes through [os.Root], so symlinks that point outside the root are
// refused by the operating system's traversal-resistant checks too. The
// whole call is validated, with every edit matched against the current file
// contents, before the first file is written; if a write fails afterwards,
// the files already written are restored, best effort.
//
// An update is a list of exact-text edits: each edit's old text must occur
// exactly once in the file. An updated file is replaced atomically: the
// new content is written and synced to a temporary file in the same
// directory, which keeps the original's permission bits and is then renamed
// over it, so a crash leaves the old content or the new, never a partial
// file. The replacement is a new file: other hard links to the original keep
// the old content, and the file gets the owner and group of a file the
// process creates and loses the original's access control lists, extended
// attributes, and setuid, setgid, and sticky bits. A file reached through a
// symbolic link, or in a directory where no temporary file can be created,
// is rewritten in place instead, where a crash in the middle of the write
// can leave a partial file. Once the temporary file exists, a failure to
// write or rename it fails the update and leaves the original untouched.
//
// By default every call needs approval ([tool.RequireApproval]); remove it
// only with [WithoutApproval]. The tool is safe for concurrent calls, but two
// calls that write the same file race like any two writers.
//
// # Contracts
//
// The tool from [Tool] is immutable and concurrent-safe as a value; the
// files it changes are not synchronized between calls. It holds no resource
// between calls: each call opens the root, and closes it before returning;
// the application owns the directory. A call reads its [Input] and never
// modifies or retains it; the [Result] is built afresh for the call and
// owned by whoever receives it. A refused call, a failed write and a
// rollback are ordinary [Result]s with Error set (and Applied empty, never
// nil), not errors; the tool fails a Run with no error of its own. The
// context is checked only while the call is validated: if it is done then,
// the result has Error "cancelled" and nothing was written; once writing
// begins the call finishes (or rolls back) and the context is no longer
// looked at, so a started call is never left half-done by a cancellation.
// The errors of [Tool] and its options are descriptive and match no
// sentinel.
package applypatch

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/gogol-ai/agents-go/internal/toolopt"
	"github.com/gogol-ai/agents-go/tool"
)

const (
	defaultMaxOps        = 64
	defaultMaxFileSize   = 1 << 20
	defaultMaxTotalBytes = 8 << 20
)

// Operation types.
const (
	OpCreate = "create_file"
	OpUpdate = "update_file"
	OpDelete = "delete_file"
)

// Input is the tool's arguments: plain data decoded from the model's call,
// usable in its zero state (a call with no operations is refused). It is
// read-only for the tool and shares nothing with the Result.
type Input struct {
	Operations []Operation `json:"operations"`
}

// Operation is one file operation. The tool does not modify it, including its
// Edits.
type Operation struct {
	// Type is OpCreate, OpUpdate, or OpDelete.
	Type string `json:"type"`
	// Path is relative to the root.
	Path string `json:"path"`
	// Content is the whole new file for OpCreate.
	Content string `json:"content,omitempty"`
	// Edits are applied in order for OpUpdate.
	Edits []Edit `json:"edits,omitempty"`
	// Diff replaces Content for OpCreate (every line starts with "+") and
	// Edits for OpUpdate (hunks of context, "-" and "+" lines in the V4A
	// style: a line starting with "@@" begins a hunk). Each hunk must match
	// whole lines exactly once. Giving Diff together with Content or Edits
	// fails the operation.
	Diff string `json:"diff,omitempty"`
	// MoveTo, for OpUpdate, writes the result to a new path and removes the
	// old one.
	MoveTo string `json:"move_to,omitempty"`
}

// Edit replaces the single occurrence of Old with New. The zero Edit is
// invalid (an empty Old does not occur exactly once). It has unexported
// state set only for edits derived from a Diff; build edits as literals with
// Old and New.
type Edit struct {
	Old string `json:"old"`
	New string `json:"new"`

	// Set only for edits made from a diff: whole lines, matched at line
	// boundaries.
	oldLines, newLines []string
	lineAligned        bool
}

// Applied reports one operation that was carried out. Path is the operation's
// Path, also for an update that moved the file.
type Applied struct {
	Op   string `json:"op"`
	Path string `json:"path"`
}

// Result is what the tool returns to the model. Error is a fixed reason that
// never contains file contents or edit text. RolledBack is set only when a
// write failed after others succeeded; it is true when every undo step
// worked, false when the files may be left changed. Applied lists the
// operations that took effect and is empty after a failure that was rolled
// back. A Result is plain data and not safe to modify concurrently.
type Result struct {
	Applied    []Applied `json:"applied"`
	Error      string    `json:"error,omitempty"`
	RolledBack *bool     `json:"rolled_back,omitempty"`
}

// Option customizes the tool.
type Option func(*config) error

type config struct {
	name        string
	root        string
	maxOps      int
	maxFile     int
	maxTotal    int
	approval    toolopt.Approval
	beforeWrite func(index int) error // tests inject write failures
}

// WithName sets the tool name (default "apply_patch").
func WithName(name string) Option {
	return func(c *config) error { c.name = name; return nil }
}

// WithLimits sets the largest number of operations per call, the largest
// size of one file, and the most bytes written per call. Defaults: 64
// operations, 1 MiB, and 8 MiB.
func WithLimits(operations, fileBytes, totalBytes int) Option {
	return func(c *config) error {
		if operations <= 0 || fileBytes <= 0 || totalBytes < fileBytes {
			return errors.New("applypatch: limits must be positive and the total at least the file size")
		}
		c.maxOps, c.maxFile, c.maxTotal = operations, fileBytes, totalBytes
		return nil
	}
}

// WithApprovalPolicy replaces the default policy that requires approval for
// every call.
func WithApprovalPolicy(p tool.ApprovalPolicy) Option {
	return func(c *config) error { return c.approval.SetPolicy("applypatch", p) }
}

// WithoutApproval removes the approval requirement: files then change
// without anyone looking at the call.
func WithoutApproval() Option {
	return func(c *config) error { c.approval.Disable(); return nil }
}

// WithToolOptions passes options such as tool guardrails to the underlying
// function tool. Do not pass an approval policy here: use
// [WithApprovalPolicy].
func WithToolOptions(opts ...tool.Option) Option {
	return func(c *config) error { c.approval.Add(opts...); return nil }
}

var inputSchema = json.RawMessage(`{
 "type":"object",
 "properties":{"operations":{"type":"array","minItems":1,"items":{
  "type":"object",
  "properties":{
   "type":{"type":"string","enum":["create_file","update_file","delete_file"]},
   "path":{"type":"string","description":"Path relative to the root."},
   "content":{"type":"string","description":"Whole file content, for create_file."},
   "diff":{"type":"string","description":"Instead of content or edits: for create_file, lines starting with +; for update_file, hunks introduced by @@ with context, - and + lines. Each hunk must match whole lines exactly once."},
   "edits":{"type":"array","description":"For update_file: each old text must occur exactly once.","items":{
    "type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"}},"required":["old","new"],"additionalProperties":false}},
   "move_to":{"type":"string","description":"For update_file: new path."}
  },
  "required":["type","path"],"additionalProperties":false}}},
 "required":["operations"],"additionalProperties":false}`)

// Tool returns a function tool that applies file operations under root,
// which must be an existing directory.
func Tool(root string, opts ...Option) (*tool.Function, error) {
	cfg := config{name: "apply_patch", maxOps: defaultMaxOps, maxFile: defaultMaxFileSize, maxTotal: defaultMaxTotalBytes}
	if err := toolopt.Apply("applypatch", &cfg, opts); err != nil {
		return nil, err
	}
	real, err := toolopt.ResolveRoot("applypatch", root)
	if err != nil {
		return nil, err
	}
	cfg.root = real

	toolOpts := cfg.approval.ToolOptions()
	return tool.FunctionOf(cfg.name,
		"Creates, edits, and deletes files under a fixed root directory. Updates are exact-text edits: each old text must occur exactly once. "+
			"The whole call is checked first and applies all operations or none.",
		inputSchema,
		func(ctx context.Context, in Input) (Result, error) { return cfg.apply(ctx, in), nil },
		toolOpts...)
}

// staged is one operation after validation: what to write and how to undo it.
type staged struct {
	op       Operation
	original []byte      // for update and delete
	perm     fs.FileMode // of the original
	newData  []byte      // for create and update
	dest     string      // path written by create and update (MoveTo or Path)
}

func fail(index int, reason string) Result {
	return Result{Applied: []Applied{}, Error: fmt.Sprintf("operation %d: %s", index, reason)}
}

func (c *config) apply(ctx context.Context, in Input) Result {
	if len(in.Operations) == 0 {
		return Result{Applied: []Applied{}, Error: "no operations"}
	}
	if len(in.Operations) > c.maxOps {
		return Result{Applied: []Applied{}, Error: "too many operations"}
	}
	root, err := os.OpenRoot(c.root)
	if err != nil {
		return Result{Applied: []Applied{}, Error: "the root cannot be opened"}
	}
	defer func() { _ = root.Close() }()

	// Phase 1: validate and stage everything; nothing is written.
	seen := map[string]int{}
	claim := func(i int, p string) bool {
		if _, dup := seen[p]; dup {
			return false
		}
		seen[p] = i
		return true
	}
	var plan []staged
	var files []fs.FileInfo // existing files the operations read
	total := 0
	for i, op := range in.Operations {
		if err := ctx.Err(); err != nil {
			return Result{Applied: []Applied{}, Error: "cancelled"}
		}
		if !validPath(op.Path) {
			return fail(i, "invalid path")
		}
		if !claim(i, op.Path) {
			return fail(i, "the path is used by another operation")
		}
		st := staged{op: op, dest: op.Path}
		switch op.Type {
		case OpCreate:
			if _, err := root.Lstat(op.Path); err == nil {
				return fail(i, "the file already exists")
			} else if !errors.Is(err, fs.ErrNotExist) {
				return fail(i, "the path cannot be checked")
			}
			content := op.Content
			if op.Diff != "" {
				if op.Content != "" {
					return fail(i, "content and diff cannot be combined")
				}
				var ok bool
				if content, ok = parseCreateDiff(op.Diff); !ok {
					return fail(i, "the diff is not valid")
				}
			}
			if len(content) > c.maxFile {
				return fail(i, "the file would be too large")
			}
			st.newData = []byte(content)
		case OpUpdate, OpDelete:
			data, fi, reason := c.readFile(root, op.Path)
			if reason != "" {
				return fail(i, reason)
			}
			// Different spellings can name one file (case-insensitive file
			// systems, in-root symlinks, \ on Windows); two operations on it
			// would each stage the original and the second write would lose
			// the first.
			for _, other := range files {
				if os.SameFile(fi, other) {
					return fail(i, "the file is used by another operation")
				}
			}
			files = append(files, fi)
			st.original, st.perm = data, fi.Mode().Perm()
			if op.Type == OpDelete {
				break
			}
			edits := op.Edits
			if op.Diff != "" {
				if len(edits) > 0 {
					return fail(i, "edits and diff cannot be combined")
				}
				var ok bool
				if edits, ok = parseUpdateDiff(op.Diff); !ok {
					return fail(i, "the diff is not valid")
				}
			}
			if len(edits) == 0 && op.MoveTo == "" {
				return fail(i, "an update needs edits, a diff, or move_to")
			}
			text := string(data)
			for j, e := range edits {
				next, ok := applyEdit(text, e)
				if !ok {
					return fail(i, fmt.Sprintf("edit %d does not match exactly once", j))
				}
				text = next
			}
			if len(text) > c.maxFile {
				return fail(i, "the file would be too large")
			}
			st.newData = []byte(text)
			if op.MoveTo != "" {
				if !validPath(op.MoveTo) {
					return fail(i, "invalid move_to path")
				}
				if !claim(i, op.MoveTo) {
					return fail(i, "the move_to path is used by another operation")
				}
				if _, err := root.Lstat(op.MoveTo); err == nil {
					return fail(i, "the move_to path already exists")
				} else if !errors.Is(err, fs.ErrNotExist) {
					return fail(i, "the move_to path cannot be checked")
				}
				st.dest = op.MoveTo
			}
		default:
			return fail(i, "unsupported operation type")
		}
		total += len(st.newData)
		if total > c.maxTotal {
			return Result{Applied: []Applied{}, Error: "the call would write too many bytes"}
		}
		plan = append(plan, st)
	}

	// Phase 2: write, remembering how to undo each step.
	var undo []func() error
	var applied []Applied
	for i, st := range plan {
		if c.beforeWrite != nil {
			if err := c.beforeWrite(i); err != nil {
				return rollback(undo, i, "a write failed")
			}
		}
		u, err := writeOp(root, st)
		undo = append(undo, u...)
		if err != nil {
			return rollback(undo, i, "a write failed")
		}
		applied = append(applied, Applied{Op: st.op.Type, Path: st.op.Path})
	}
	return Result{Applied: applied}
}

// rollback runs the undo steps in reverse and builds the failure result.
func rollback(undo []func() error, index int, reason string) Result {
	ok := true
	for i := len(undo) - 1; i >= 0; i-- {
		if err := undo[i](); err != nil {
			ok = false
		}
	}
	r := fail(index, reason)
	r.RolledBack = &ok
	return r
}

func validPath(p string) bool {
	return p != "" && p != "." && fs.ValidPath(p) && !strings.ContainsRune(p, 0)
}

// readFile reads a regular file under the root within the size limit and
// returns it with the file's information.
func (c *config) readFile(root *os.Root, path string) ([]byte, fs.FileInfo, string) {
	fi, err := root.Stat(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil, "the file does not exist"
		}
		return nil, nil, "the file cannot be read"
	}
	if !fi.Mode().IsRegular() {
		return nil, nil, "the path is not a regular file"
	}
	if fi.Size() > int64(c.maxFile) {
		return nil, nil, "the file is too large"
	}
	f, err := root.Open(path)
	if err != nil {
		return nil, nil, "the file cannot be read"
	}
	defer func() { _ = f.Close() }()
	data, err := io.ReadAll(io.LimitReader(f, int64(c.maxFile)+1))
	if err != nil || len(data) > c.maxFile {
		return nil, nil, "the file cannot be read"
	}
	return data, fi, ""
}

// mkdirs creates the missing parent directories of path inside the root and
// returns an undo for the ones it created.
func mkdirs(root *os.Root, path string) ([]func() error, error) {
	var undo []func() error
	dir := filepath.ToSlash(filepath.Dir(filepath.FromSlash(path)))
	if dir == "." {
		return nil, nil
	}
	parts := strings.Split(dir, "/")
	for i := range parts {
		sub := strings.Join(parts[:i+1], "/")
		err := root.Mkdir(sub, 0o755)
		switch {
		case err == nil:
			undo = append(undo, func() error { return root.Remove(sub) })
		case errors.Is(err, fs.ErrExist):
		default:
			return undo, err
		}
	}
	return undo, nil
}

func createFile(root *os.Root, path string, data []byte, perm fs.FileMode) error {
	f, err := root.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
	if err != nil {
		return err
	}
	_, werr := f.Write(data)
	cerr := f.Close()
	if werr != nil {
		_ = root.Remove(path)
		return werr
	}
	if cerr != nil {
		_ = root.Remove(path)
	}
	return cerr
}

// replaceFile gives the existing file at path the content data: atomically,
// through a temporary file renamed over it, when path is a regular file and
// its directory accepts the temporary file; in place otherwise. Only a
// temporary file that cannot be created selects the in-place write: a later
// failure, such as a full disk, is returned with path unchanged, since
// writing in place would truncate the original first.
func replaceFile(root *os.Root, path string, data []byte, perm fs.FileMode) error {
	if fi, err := root.Lstat(path); err == nil && fi.Mode().IsRegular() {
		if tmp, f, err := createTemp(root, path, perm); err == nil {
			return renameOver(root, f, tmp, path, data, perm)
		}
	}
	return overwrite(root, path, data)
}

// createTemp creates an empty temporary file next to path.
func createTemp(root *os.Root, path string, perm fs.FileMode) (string, *os.File, error) {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", nil, err
	}
	dir, base := filepath.Split(path)
	tmp := dir + "." + base + "." + hex.EncodeToString(b[:]) + ".tmp"
	f, err := root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, perm)
	if err != nil {
		return "", nil, err
	}
	return tmp, f, nil
}

// syncFile flushes a temporary file to disk; tests replace it.
var syncFile = (*os.File).Sync

// renameOver writes data to the temporary file f, named tmp, and renames it
// over path. On failure the temporary file is removed and path is unchanged.
func renameOver(root *os.Root, f *os.File, tmp, path string, data []byte, perm fs.FileMode) error {
	_, err := f.Write(data)
	if err == nil {
		err = f.Chmod(perm) // the umask may have narrowed the bits
	}
	if err == nil {
		err = syncFile(f)
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = root.Rename(tmp, path)
	}
	if err != nil {
		_ = root.Remove(tmp)
	}
	return err
}

func overwrite(root *os.Root, path string, data []byte) error {
	f, err := root.OpenFile(path, os.O_WRONLY|os.O_TRUNC, 0)
	if err != nil {
		return err
	}
	_, werr := f.Write(data)
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	return werr
}

// writeOp performs one staged operation and returns the steps that undo it.
// The returned steps are valid even when it also returns an error.
func writeOp(root *os.Root, st staged) ([]func() error, error) {
	var undo []func() error
	switch st.op.Type {
	case OpCreate:
		du, err := mkdirs(root, st.dest)
		undo = append(undo, du...)
		if err != nil {
			return undo, err
		}
		if err := createFile(root, st.dest, st.newData, 0o644); err != nil {
			return undo, err
		}
		// Undo file creation before its directories (undo runs in reverse).
		undo = append(undo, func() error { return root.Remove(st.dest) })
	case OpDelete:
		if err := root.Remove(st.op.Path); err != nil {
			return undo, err
		}
		undo = append(undo, func() error { return createFile(root, st.op.Path, st.original, st.perm) })
	case OpUpdate:
		if st.dest == st.op.Path {
			// A failed in-place write may have truncated the file: restore
			// it too.
			err := replaceFile(root, st.op.Path, st.newData, st.perm)
			undo = append(undo, func() error { return replaceFile(root, st.op.Path, st.original, st.perm) })
			return undo, err
		}
		du, err := mkdirs(root, st.dest)
		undo = append(undo, du...)
		if err != nil {
			return undo, err
		}
		if err := createFile(root, st.dest, st.newData, st.perm); err != nil {
			return undo, err
		}
		undo = append(undo, func() error { return root.Remove(st.dest) })
		if err := root.Remove(st.op.Path); err != nil {
			return undo, err
		}
		undo = append(undo, func() error { return createFile(root, st.op.Path, st.original, st.perm) })
	}
	return undo, nil
}
