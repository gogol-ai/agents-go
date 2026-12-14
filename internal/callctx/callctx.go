// Package callctx carries the information of a function tool call in the
// context of its handler: the Runner attaches it, and tool.CallInfoFromContext
// reads it. It is a closed channel between the runner and tool packages.
package callctx

import (
	"context"

	"github.com/gogol-ai/agents-go/runinfo"
)

// Info is the information of one function tool call.
type Info struct {
	CallID    string
	Execution runinfo.ExecutionInfo
}

type key struct{}

// With returns ctx carrying info.
func With(ctx context.Context, info Info) context.Context {
	return context.WithValue(ctx, key{}, &info)
}

// Hide returns ctx without the call information it inherited, so that a Run
// started from a handler's context does not report the outer call.
func Hide(ctx context.Context) context.Context {
	if info, _ := ctx.Value(key{}).(*Info); info == nil {
		return ctx
	}
	return context.WithValue(ctx, key{}, (*Info)(nil))
}

// From returns the call information ctx carries, if any.
func From(ctx context.Context) (Info, bool) {
	if info, _ := ctx.Value(key{}).(*Info); info != nil {
		return *info, true
	}
	return Info{}, false
}
