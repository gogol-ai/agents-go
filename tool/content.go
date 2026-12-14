package tool

import (
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// Content is the output of a function tool that answers with images or
// files next to its text, for example a screenshot. Return it from a
// handler whose output type is exactly Content:
//
//	tool.FunctionOf("screenshot", "Take a screenshot", schema,
//		func(ctx context.Context, in struct{}) (tool.Content, error) {
//			return tool.Content{
//				Text:  "Screenshot taken.",
//				Parts: []items.ContentPart{items.ImageData("image/png", png)},
//			}, nil
//		})
//
// Text is used as given, not JSON-encoded. Parts are valid under the same
// rules as the parts of a user message ([items.UserMessage]), at most 16 per
// result with at most 8 MiB of inline data in total; a tool that returns
// anything else fails the Run with [ErrResult], and the error never
// contains the content. The content becomes [items.FunctionResult].Content and
// is kept in history, Sessions, and a serialized RunState like user
// message parts.
//
// A Run whose provider cannot send tool result content (see
// [ResultContentProvider]) fails with ErrUnsupportedToolContent
// before any model call when an Agent has such a tool. The tool-use
// behaviors that produce a final output use the text only.
//
// Ownership: the Run copies Parts, with their data, when the handler returns
// (see [Outcome.Content]), so the handler may reuse its memory afterwards.
// Concurrency: not concurrent-safe (plain data). The zero Content is valid and
// returns empty text without parts.
//
// The content also reaches stream events, each holder getting a deep copy. A
// tool output guardrail rejection replaces the whole result, parts included.
// MCP tools and AgentTools return text only.
type Content struct {
	Text  string
	Parts []items.ContentPart
}

// ResultContentProvider is a [model.Provider] that can send tool result
// content ([items.FunctionResult].Content) to its model. For provider
// authors. A provider that does not
// implement it, or reports false, is treated as unable: a Run fails with
// ErrUnsupportedToolContent before its first model call when an Agent it
// can reach has a tool that returns [Content].
//
// SupportsToolResultContent must be cheap, free of side effects, safe for
// concurrent calls, and give the same answer for the life of the provider.
// Concurrency category of the interface: conditionally safe, on the
// implementation.
//
// A routing provider ([model.Router]) is asked through the route that serves
// the Agent's model.
type ResultContentProvider interface {
	model.Provider
	SupportsToolResultContent() bool
}
