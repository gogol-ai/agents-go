// Package toolopt holds the option plumbing shared by the local tool
// packages (localtools/shell and localtools/applypatch): applying
// options, the approval settings, and resolving a root directory. Errors
// start with the calling package's prefix.
package toolopt

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/gogol-ai/agents-go/tool"
)

// Apply runs opts in order on cfg. A nil option fails with
// "<prefix>: option <i> is nil".
func Apply[C any, O ~func(*C) error](prefix string, cfg *C, opts []O) error {
	for i, o := range opts {
		if o == nil {
			return fmt.Errorf("%s: option %d is nil", prefix, i)
		}
		if err := o(cfg); err != nil {
			return err
		}
	}
	return nil
}

// Approval is a tool's approval setting and the extra options for its
// function tool. The zero value requires approval for every call.
type Approval struct {
	policy tool.ApprovalPolicy
	none   bool
	extra  []tool.Option
}

// SetPolicy replaces the default policy. A nil policy fails with
// "<prefix>: the approval policy is nil".
func (a *Approval) SetPolicy(prefix string, p tool.ApprovalPolicy) error {
	if p == nil {
		return errors.New(prefix + ": the approval policy is nil")
	}
	a.policy = p
	return nil
}

// Disable removes the approval requirement.
func (a *Approval) Disable() { a.none = true }

// Add appends options for the function tool.
func (a *Approval) Add(opts ...tool.Option) { a.extra = append(a.extra, opts...) }

// ToolOptions returns the approval option (none when disabled; the set
// policy, or [tool.RequireApproval]) followed by the added options.
func (a *Approval) ToolOptions() []tool.Option {
	var out []tool.Option
	switch {
	case a.none:
	case a.policy != nil:
		out = append(out, tool.WithNeedsApproval(a.policy))
	default:
		out = append(out, tool.WithNeedsApproval(tool.RequireApproval()))
	}
	return append(out, a.extra...)
}

// ResolveRoot returns root as an absolute path with symlinks resolved,
// failing with an error that starts with prefix unless it is an existing
// directory.
func ResolveRoot(prefix, root string) (string, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return "", errors.New(prefix + ": the root cannot be resolved")
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", errors.New(prefix + ": the root does not exist")
	}
	if fi, err := os.Stat(real); err != nil || !fi.IsDir() {
		return "", errors.New(prefix + ": the root is not a directory")
	}
	return real, nil
}
