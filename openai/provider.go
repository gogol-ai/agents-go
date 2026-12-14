package openai

import (
	"context"
	"iter"

	"github.com/gogol-ai/agents-go/model"
)

// ResponsesProvider runs model requests against the OpenAI Responses API. It
// implements [model.Provider] and [model.StreamingProvider].
//
// It is configured once by [NewResponsesProvider] and never changes
// afterwards. Concurrency: conditionally safe: Generate, GenerateStream, and
// the Supports methods may be called from any goroutines, as far as the
// HTTP client given to [WithHTTPClient] allows (the default client does).
// The zero value is not usable; create one with the constructor. It has no
// lifecycle: it starts no goroutines and holds nothing to close, the HTTP
// client belongs to the application, and it is not single-use.
//
// Ownership: a [model.Request] is read, never retained or modified, and may
// be reused after Generate returns, or, for GenerateStream, after the
// iteration ends; the [model.Response] and every stream event are new values
// that belong to the caller. Cancellation: both calls honor ctx, including
// the waits between retries; when it ends they return an error matching
// ctx.Err() under errors.Is. Errors: an [*APIError] for a failure the API
// reports ([ErrAPI] with errors.Is, the type with errors.As),
// [*IncompleteError] ([ErrIncompleteResponse]) for an incomplete response,
// [ErrInvalidRequest] and [ErrUnsupportedSetting] for a request that cannot
// be sent (before any HTTP request), [ErrInvalidResponse] (which also
// matches [model.ErrInvalidResponse]) for a response that cannot be mapped.
type ResponsesProvider struct {
	transport
}

var (
	_ model.Provider          = (*ResponsesProvider)(nil)
	_ model.StreamingProvider = (*ResponsesProvider)(nil)
)

// NewResponsesProvider builds a provider from options. It fails with
// [ErrInvalidConfig] for an invalid or nil option, and when no API key is
// given for the default base URL. It makes no request.
func NewResponsesProvider(opts ...Option) (*ResponsesProvider, error) {
	t, err := newTransport(opts)
	if err != nil {
		return nil, err
	}
	return &ResponsesProvider{t}, nil
}

// SupportsResponseChaining reports that the provider sends
// [model.Request.PreviousResponseID] as previous_response_id, so the
// Runner may send only the items after that response. It implements
// [model.ResponseChainingProvider].
func (p *ResponsesProvider) SupportsResponseChaining() bool { return true }

// SupportsToolResultContent reports that the provider sends tool results
// with images and files as a function call output list. It implements
// [tool.ResultContentProvider].
func (p *ResponsesProvider) SupportsToolResultContent() bool { return true }

// SupportsHostedTool reports whether the provider sends tool to the API:
// it must be a hosted tool of this package (see [HostedTool] and the typed
// constructors) that passes their checks. It reads fnTool only. It implements
// [model.HostedToolProvider].
func (p *ResponsesProvider) SupportsHostedTool(fnTool model.HostedTool) bool {
	return checkHostedTool(fnTool) == nil
}

// Generate sends the request as one Responses API call and maps the
// complete response. See the package documentation for the mapping.
func (p *ResponsesProvider) Generate(ctx context.Context, request model.Request) (model.Response, error) {
	body, natives, err := buildRequest(request, false)
	if err != nil {
		return model.Response{}, err
	}
	opts, err := requestCallOptions(request)
	if err != nil {
		return model.Response{}, err
	}
	resp, data, err := p.sendCall(ctx, "/responses", body, false, opts)
	if err != nil {
		return model.Response{}, err
	}
	return parseResponse(data, resp.Header.Get("x-request-id"), natives)
}

// GenerateStream sends the request as one streamed Responses API call. It
// yields text, function call argument, and reasoning summary deltas, then
// one completed event built from the final response object. The HTTP body
// is closed on every exit path, including when the consumer stops early.
// The request is read when the iteration starts, not when GenerateStream
// returns, and each iteration of the returned sequence makes a new API call;
// ctx ends the call and the iteration with an error matching ctx.Err().
func (p *ResponsesProvider) GenerateStream(ctx context.Context, request model.Request) iter.Seq2[model.StreamEvent, error] {
	return func(yield func(model.StreamEvent, error) bool) {
		body, natives, err := buildRequest(request, true)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		opts, err := requestCallOptions(request)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		resp, _, err := p.sendCall(ctx, "/responses", body, true, opts)
		if err != nil {
			yield(model.StreamEvent{}, err)
			return
		}
		defer func() { _ = resp.Body.Close() }()
		streamEvents(resp.Body, resp.Header.Get("x-request-id"), natives, yield)
	}
}
