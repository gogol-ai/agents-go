package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/gogol-ai/agents-go/tool"
)

// ToolOption configures [Tools] and the ToolOptions of a [ServerConfig].
// Options copy the slices and strings they are given. A nil ToolOption
// panics.
type ToolOption func(*toolConfig)

type toolConfig struct {
	prefix   string
	filter   func(Tool) bool
	approval tool.ApprovalPolicy
	approved map[string]bool // server-side names; nil means every tool
	asked    bool            // an approval option was given
}

// WithApproval makes every call to an MCP tool of this conversion go through
// policy, as [tool.WithNeedsApproval] does for any function tool: the
// Run pauses with an [*runner.InterruptedError] when the policy says so. Use
// [tool.RequireApproval] for "always". A nil policy fails [Tools]. The last of
// WithApproval and [WithApprovalFor] wins.
func WithApproval(policy tool.ApprovalPolicy) ToolOption {
	return func(c *toolConfig) { c.approval, c.approved, c.asked = policy, nil, true }
}

// WithApprovalFor is like [WithApproval] for the named tools only (server-side
// names, before any prefix); the others run without approval. Names the
// server does not offer are ignored.
func WithApprovalFor(policy tool.ApprovalPolicy, names ...string) ToolOption {
	names = slices.Clone(names)
	return func(c *toolConfig) {
		c.approval, c.approved, c.asked = policy, map[string]bool{}, true
		for _, n := range names {
			c.approved[n] = true
		}
	}
}

// WithNamePrefix prepends prefix to every tool name, to keep the tools of
// several servers apart.
func WithNamePrefix(prefix string) ToolOption { return func(c *toolConfig) { c.prefix = prefix } }

// WithToolFilter keeps only the tools for which keep returns true. keep is
// called on the goroutine that calls [Tools], once per tool, before it
// returns; it must not modify the Tool's InputSchema, which the tool built
// from it still uses. A nil keep keeps every tool.
func WithToolFilter(keep func(Tool) bool) ToolOption { return func(c *toolConfig) { c.filter = keep } }

// WithAllowedTools keeps only the named tools (server-side names). The names
// are copied.
func WithAllowedTools(names ...string) ToolOption {
	set := map[string]bool{}
	for _, n := range names {
		set[n] = true
	}
	return WithToolFilter(func(t Tool) bool { return set[t.Name] })
}

// Tools lists the server's tools and adapts each to an [tool.Function]
// whose handler calls the server.
//
// Names are made valid for the core (letters, digits, '_' and '-', at most 64
// bytes) by replacing other characters with '_' and truncating, after the
// prefix is applied; two tools that end up with the same name fail the call.
// Arguments are validated against the server's input schema before the call.
// The tool's result is the text of the server's answer. A result the server
// marks as an error is returned to the model as text prefixed with "error: "
// instead of failing the Run, as MCP intends; transport and protocol failures
// are handler errors and follow the Runner's [runner.ToolErrorPolicy] (Execution).
// When a server returns structured content and no text, the structured
// content is the result.
//
// With [WithApproval] or [WithApprovalFor], calls to the tools need approval
// by the core's approval machinery.
//
// The Client must stay open for as long as the tools are in use; the
// application closes it, and calls of the tools then fail with an error
// matching [ErrClosed]. ctx bounds the listing only: it is not retained, and
// each tool call uses the context of the Run. A nil Client panics; a nil
// option panics. The functions are independent of opts and of the listing
// afterwards, and, with the built-in transports, may be called from several
// goroutines at once, as the Runner does for parallel tool calls; an
// approval policy given to [WithApproval] is called from those goroutines
// and must be concurrent-safe. The result slice belongs to the caller.
func Tools(ctx context.Context, c *Client, opts ...ToolOption) ([]*tool.Function, error) {
	var cfg toolConfig
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.asked && cfg.approval == nil {
		return nil, errors.New("mcp: approval policy is nil")
	}
	list, err := c.ListTools(ctx)
	if err != nil {
		return nil, err
	}
	var out []*tool.Function
	seen := map[string]string{}
	for _, t := range list {
		if cfg.filter != nil && !cfg.filter(t) {
			continue
		}
		name := sanitizeName(cfg.prefix + t.Name)
		if prev, dup := seen[name]; dup {
			return nil, fmt.Errorf("mcp: tools %q and %q both map to the name %q", prev, t.Name, name)
		}
		seen[name] = t.Name
		ft, err := adapt(c, t, name, cfg.toolOptions(t))
		if err != nil {
			return nil, err
		}
		out = append(out, ft)
	}
	return out, nil
}

// toolOptions are the core options for one tool.
func (cfg *toolConfig) toolOptions(t Tool) []tool.Option {
	if cfg.approval == nil || (cfg.approved != nil && !cfg.approved[t.Name]) {
		return nil
	}
	return []tool.Option{tool.WithNeedsApproval(cfg.approval)}
}

func adapt(c *Client, t Tool, name string, opts []tool.Option) (*tool.Function, error) {
	desc := t.Description
	if strings.TrimSpace(desc) == "" {
		desc = t.Title
	}
	if strings.TrimSpace(desc) == "" {
		desc = "MCP tool " + t.Name
	}
	schema := t.InputSchema
	if len(schema) == 0 || string(schema) == "null" {
		schema = json.RawMessage(`{"type":"object"}`)
	}
	remote := t.Name
	ft, err := tool.FunctionOf(name, desc, schema,
		// Raw values, not map[string]any: decoding into float64 would
		// corrupt integers above 2^53 (IDs) before they reach the server.
		func(ctx context.Context, args map[string]json.RawMessage) (string, error) {
			res, err := c.callToolRaw(ctx, remote, args)
			if err != nil {
				return "", err
			}
			text := res.Text()
			if text == "" && len(res.StructuredContent) > 0 {
				text = string(res.StructuredContent)
			}
			if res.IsError {
				return "error: " + text, nil
			}
			return text, nil
		}, opts...)
	if err != nil {
		return nil, fmt.Errorf("mcp: tool %q: %w", t.Name, err)
	}
	return ft, nil
}

// sanitizeName maps s onto the core's tool name alphabet and length.
func sanitizeName(s string) string {
	b := []byte(s)
	for i, ch := range b {
		ok := ch == '_' || ch == '-' || ch >= '0' && ch <= '9' || ch >= 'a' && ch <= 'z' || ch >= 'A' && ch <= 'Z'
		if !ok {
			b[i] = '_'
		}
	}
	if len(b) > 64 {
		b = b[:64]
	}
	return string(b)
}
