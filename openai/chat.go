package openai

import (
	"context"
	"iter"

	"github.com/gogol-ai/agents-go/model"
)

// chatPath is the path of the Chat Completions endpoint.
const chatPath = "/chat/completions"

// ChatCompletionsProvider runs model requests against the OpenAI Chat
// Completions API and services that implement the same API. It implements
// [model.Provider] and [model.StreamingProvider], and
// deliberately neither [model.HostedToolProvider] nor
// [model.ResponseChainingProvider]: a Run with a hosted tool on an Agent it
// serves fails before any I/O, and a Runner cannot enable response chaining
// with it.
//
// It is configured once by [NewChatCompletionsProvider] with the same
// options as [ResponsesProvider], never changes afterwards, and has the same
// contracts as [ResponsesProvider] for concurrency (conditionally safe, on
// the HTTP client), zero value (not usable), lifecycle (nothing to close),
// ownership of requests and responses, cancellation, and errors.
//
// Non-empty instructions become a first system message. User items become
// user messages (a string, or a text part followed by image_url parts for
// images by URL or inline data and file parts for files by inline data or
// file ID), assistant items assistant messages, tool results tool messages.
// Consecutive tool calls are the tool_calls of one assistant message, joined
// to the assistant text or refusal right before them; reasoning and provider
// items are left out so they do not split a turn. Refusals go in the refusal
// field; item IDs and annotations are never sent. An image by file ID and a
// file by URL fail with [ErrInvalidRequest].
//
// Function tools, AgentTools, and handoffs are function tools; the tool choice
// is auto, required, none, or a named function; ParallelToolCalls is sent
// only when the request has tools. Temperature, TopP, FrequencyPenalty, and
// PresencePenalty keep their API names, MaxOutputTokens is
// max_completion_tokens, and the output schema a json_schema response_format.
// [KeyReasoningEffort] and [KeyVerbosity] become reasoning_effort and
// verbosity; [KeyStore], [KeyMetadata], [KeyPromptCacheKey], [KeyServiceTier],
// and [KeySafetyIdentifier] keep their names; [KeyReasoningSummary],
// [KeyTruncation], and [KeyInclude] fail with [ErrUnsupportedSetting] unless
// null. Other Extra keys are top-level fields, except model, messages, tools,
// tool_choice, parallel_tool_calls, temperature, top_p, frequency_penalty,
// presence_penalty, max_completion_tokens, response_format, stream,
// stream_options, n, functions, and function_call, which fail with
// [ErrUnsupportedSetting]. max_tokens is not reserved: for a server without
// max_completion_tokens, leave MaxOutputTokens unset and put max_tokens in
// Extra.
//
// The first choice's message becomes one text (or refusal) output followed by
// one function call output per tool call; a message with nothing becomes an
// empty text, and content with a refusal fails with [ErrInvalidResponse].
// Outputs have no IDs; the response ID is the completion's. A tool call
// without a type but with a function object is a function call, and empty
// arguments become {}; a tool call of another type becomes an output of kind
// "openai.chat.<type>", rejected with [model.ErrUnsupportedAction]; the legacy
// function_call field fails with [ErrInvalidResponse]. A finish reason of
// length or content_filter fails with an [*IncompleteError], even with tool
// calls; others, and none, are accepted. Usage is reported when present, with
// cached prompt and reasoning tokens. url_citation annotations are mapped as
// by [ResponsesProvider], under the provider name "openai.chat", so the
// Responses provider never replays them.
//
// A stream forwards content and tool argument fragments as deltas and
// collects refusal fragments; the final response is assembled by the same
// mapping, with outputs in order of first appearance, and ends with one
// completed event. A streamed request always sends stream_options with
// include_usage, so a server that rejects stream_options cannot be streamed
// from. The stream is complete once a finish reason arrived and the body
// ended, with [DONE] or without; one that ends before a finish reason fails
// with [ErrInvalidResponse].
type ChatCompletionsProvider struct {
	transport
}

var (
	_ model.Provider          = (*ChatCompletionsProvider)(nil)
	_ model.StreamingProvider = (*ChatCompletionsProvider)(nil)
)

// NewChatCompletionsProvider builds a provider from options. It fails with
// [ErrInvalidConfig] for an invalid or nil option, and when no API key is
// given for the default base URL.
func NewChatCompletionsProvider(opts ...Option) (*ChatCompletionsProvider, error) {
	t, err := newTransport(opts)
	if err != nil {
		return nil, err
	}
	return &ChatCompletionsProvider{t}, nil
}

// SupportsToolResultContent reports false: Chat Completions tool messages
// carry text only, so a Run with a tool that returns [tool.Content]
// fails with [runner.ErrUnsupportedToolContent] before any request. It
// implements [tool.ResultContentProvider].
func (p *ChatCompletionsProvider) SupportsToolResultContent() bool { return false }

// Generate sends the request as one Chat Completions call and maps the
// first choice of the response. See [ChatCompletionsProvider] for the
// mapping.
func (p *ChatCompletionsProvider) Generate(ctx context.Context, request model.Request) (model.Response, error) {
	body, err := buildChatRequest(request, false)
	if err != nil {
		return model.Response{}, err
	}
	opts, err := requestCallOptions(request)
	if err != nil {
		return model.Response{}, err
	}
	_, data, err := p.sendCall(ctx, chatPath, body, false, opts)
	if err != nil {
		return model.Response{}, err
	}
	return parseChat(data)
}

// GenerateStream sends the request as one streamed Chat Completions call.
// It yields text and function call argument deltas, then one completed
// event with the response the provider assembled from the chunks. The HTTP
// body is closed on every exit path, including when the consumer stops
// early.
func (p *ChatCompletionsProvider) GenerateStream(ctx context.Context, request model.Request) iter.Seq2[model.StreamEvent, error] {
	return func(yield func(model.StreamEvent, error) bool) {
		body, err := buildChatRequest(request, true)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		opts, err := requestCallOptions(request)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		resp, _, err := p.sendCall(ctx, chatPath, body, true, opts)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		defer func() { _ = resp.Body.Close() }()
		streamChat(resp.Body, resp.Header.Get("x-request-id"), yield)
	}
}
