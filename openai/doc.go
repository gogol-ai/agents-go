// Package openai implements [model.Provider] for OpenAI: [ResponsesProvider]
// for the Responses API and [ChatCompletionsProvider] for the Chat
// Completions API, which compatible services also implement. Both are built
// from the same [Option]s and share their HTTP handling, errors ([APIError],
// [IncompleteError]), retry classification, and limits. The package also
// holds the OpenAI hosted and native tools, OpenAI [Settings], and a
// moderation check ([NewModerationCheck]).
// It uses only the standard library and the root module (no OpenAI client
// library), and the core never imports it.
//
//	provider, err := openai.NewResponsesProvider(openai.WithAPIKey(os.Getenv("OPENAI_API_KEY")))
//	r, err := runner.New(runner.WithProvider(provider))
//
// The providers read nothing from the environment. What model settings,
// retries, history, and streaming mean is documented by package model and
// package runner; this documentation covers how the providers map them onto
// the OpenAI APIs.
//
// # Responses and Chat Completions
//
//	                     Responses                        Chat Completions
//	streaming            text, function call argument,    text and function call
//	                     and reasoning summary deltas     argument deltas
//	hosted tools         web_search, file_search,         none
//	                     code_interpreter,
//	                     image_generation, mcp
//	response chaining    previous_response_id             none
//	native tool forms    apply_patch, shell, custom       none (function tools)
//	tool result content  function_call_output list        none (text only)
//	reasoning items      own items replayed               never sent
//	penalties            rejected                         sent
//	annotations          every type                       url_citation
//
// For hosted tools, tool result content, and response chaining, a missing
// Chat Completions feature fails early instead of being dropped: a Run with a hosted tool on an Agent it serves fails with
// [runner.ErrUnsupportedHostedTool], one with a tool that returns
// [tool.Content] with [runner.ErrUnsupportedToolContent], both before any
// request, and [runner.New] rejects [runner.WithResponseChaining]. Native
// tool forms fall back to ordinary function tools, and a handoff from a
// Responses Agent to a Chat Completions Agent loses the reasoning context.
//
// # Requests
//
// A Responses request is one POST to <base>/responses carrying model,
// instructions, input (the history), tools, and text.format (a JSON Schema
// format with the schema's name and strict hint). Function tools are sent
// with strict false, because the SDK's tool schemas are not built for strict
// mode; hosted tools follow them, each as its fields plus its type. Of
// [model.Settings], Temperature, TopP, MaxOutputTokens, ToolChoice, and
// ParallelToolCalls are mapped; a frequency or presence penalty fails with
// [ErrUnsupportedSetting].
//
// OpenAI settings are the Extra keys of the Key* constants. A value of the
// wrong JSON type fails with [ErrUnsupportedSetting]; enum values are not
// checked, so new API values work unchanged. Any other Extra key is sent as a
// top-level field unchanged, except keys of fields the provider sets itself
// (model, input, instructions, tools, tool_choice, parallel_tool_calls,
// temperature, top_p, max_output_tokens, text, reasoning, stream) or that
// change how the API treats history or delivery (previous_response_id,
// conversation, background), which fail with [ErrUnsupportedSetting];
// previous_response_id is set only through response chaining.
//
// [model.Settings.ExtraHeaders] are added to that request only, after the
// headers of [WithHeader], which a header of the same name replaces. Both
// providers reject an extra header they set themselves (Authorization,
// Content-Type, Accept, OpenAI-Organization, OpenAI-Project, Content-Length,
// Host) with [ErrInvalidRequest]; the error names the header, never its
// value. All of these failures happen before any HTTP request.
//
// # History
//
// User, assistant, refusal, tool call, and tool result items are sent as
// Responses input items with their IDs. Reasoning and provider items with
// the provider name "openai" are sent back exactly as received; those of
// another or no provider are dropped. IDs of assistant and tool call items
// are sent whatever produced them, so a Session shared with another provider
// may hold IDs the API rejects.
//
// A user item without parts is sent as a plain string. One with parts
// ([items.UserMessage]) is one message whose content is the text as
// input_text, when not empty, then one item per part, in order:
//
//	image, URL       input_image  image_url: the URL
//	image, Data      input_image  image_url: data:<media type>;base64,<data>
//	image, FileID    input_image  file_id
//	file,  URL       input_file   file_url (and filename, if set)
//	file,  Data      input_file   file_data: data:<media type>;base64,<data>, filename
//	file,  FileID    input_file   file_id (and filename, if set)
//
// A tool result with content parts is a function_call_output whose output is
// a list built the same way; one without is its text as a string. An image's
// detail hint is sent unchanged, and as "auto" when unset, since the API
// requires it. Inline data is base64 encoded on every request it is part of.
// A part of a kind the provider does not know fails with [ErrInvalidRequest]
// before any HTTP request; the API rejects media types and sizes itself.
//
// # Hosted tools and response chaining
//
// The constructors ([WebSearchTool], [FileSearchTool], [CodeInterpreterTool],
// [ImageGenerationTool], [MCPTool], and [HostedTool] for raw fields) and
// [ResponsesProvider.SupportsHostedTool] document which tools can be declared.
// Their results come back inside the provider items only when Include asks for
// them. Such items can be large or short-lived: an image_generation_call holds
// its image as base64 and is resent with every later request unless response
// chaining is on, and a code_interpreter_call names a container the API
// deletes after a period of inactivity, so replaying it much later may fail
// with an [*APIError].
//
// A chained request is sent with previous_response_id and only the items
// after that response; the API continues from the stored response with the
// request's own model, instructions, and tools. A chained request whose
// settings set store to false fails with [ErrUnsupportedSetting] before any
// HTTP request, and a response the API no longer has (expired, deleted, or
// stored under another project) fails with an [*APIError]. Native tool forms
// cannot be combined with response chaining.
//
// # Responses
//
// Every Responses output item becomes exactly one model output at the same
// index:
//
//   - a message becomes a text output (its text parts joined) or a refusal
//     output; a message mixing both fails with [ErrInvalidResponse];
//   - a function call becomes a function call output;
//   - reasoning becomes a reasoning output with its summary texts and the raw
//     item;
//   - web_search_call, file_search_call, code_interpreter_call,
//     image_generation_call, mcp_call, and mcp_list_tools become provider
//     items holding the raw item;
//   - apply_patch_call, shell_call, and custom_tool_call, when
//     the request declared a matching tool natively ([ApplyPatchTool],
//     [ShellTool], [CustomTool] with the item's name), become
//     a function call of that tool carrying the raw item, and its result is
//     sent back as the matching *_output item: shell results with one entry
//     per command, a custom tool's input as {"input": text} and its result
//     text, errors included;
//   - every other type, including those client-side actions without a native
//     declaration and approval requests, keeps its type name as an output
//     kind the SDK does not define, so the Run fails with
//     [model.ErrUnsupportedAction] and nothing executes.
//
// The response ID and token usage, with cached input and reasoning tokens,
// are reported.
//
// The annotations of a message's text parts become [items.Annotation] values,
// in order, each keeping the raw object in Data under the provider name
// "openai":
//
//	url_citation             items.AnnotationURLCitation    URL, Title
//	file_citation            items.AnnotationFileCitation   FileID, Filename
//	container_file_citation  items.AnnotationFileCitation   FileID, Filename
//	file_path, other types   a kind named after the type    FileID (file_path)
//
// start_index and end_index become a byte span of the text, read as Unicode
// code points with an exclusive end (the API does not document the unit; the
// reading is exact for ASCII under any); a file_citation's index becomes a
// position. With several text parts, spans and the raw indices refer to the
// joined text. An annotation never fails a model call: one without a place in
// the text, or with missing, malformed, or out-of-range indices, is kept and
// covers the whole text, and an entry that is not an object or has no type is
// skipped. On later requests annotations with provider name "openai" are sent
// back as the raw objects; others are left out.
//
// # Errors, retries, and streaming
//
// An incomplete response fails with an [*IncompleteError] instead of being
// taken as a final answer; HTTP errors, failed responses, and stream error
// events yield an [*APIError]. The providers never retry a model call: each
// Generate or GenerateStream call makes one http.Client.Do call, so the
// Runner's [model.Retry] policy ([model.DefaultRetry] unless one is set) is
// the only SDK-level retry and its model-attempt limit counts those calls.
// Redirects and retries that the [WithHTTPClient] client or its transport
// performs are not counted separately. The provider classifies a failure for it through
// [APIError.Retryable] and [APIError.RetryAfter]; a connection failure before
// any response is retryable too, and a failure after a success status is
// not. The transport retries moderation checks on those failures at most
// twice, with a jittered backoff from 0.5 s to 8 s or the delay the server
// asks for (up to a minute). It waits on the caller's goroutine.
//
// A Responses stream forwards the deltas of the table above with their
// output index, then one completed event built from the final response
// object by the same mapping, which is where annotations come from; refusal
// deltas, annotation events, and other events are not forwarded.
//
// # Chat Completions
//
// [ChatCompletionsProvider] sends each request as one POST to
// <base>/chat/completions; its type documents the request, response, and
// stream mapping. Built from the same options, both providers can serve one
// Runner behind a [model.MultiProvider]:
//
//	chat, err := openai.NewChatCompletionsProvider(openai.WithBaseURL("http://localhost:8080/v1"))
//	multi, err := model.NewMultiProvider(
//		model.WithRoute("local", chat), model.WithDefaultRoute(responses))
//
// # Moderation
//
// [NewModerationCheck] builds a text check backed by the Moderations
// endpoint. Use the adapters in [github.com/gogol-ai/agents-go/guardrail/checks]
// to register it, for example as a parallel input guardrail. Image and
// file content parts are not moderated.
//
// # Not supported
//
// Conversations (the conversation parameter), forcing a hosted tool with a
// tool choice, MCP approvals, hosted tools other than the five above,
// streaming of hosted tool progress, strict function tools, stream events for
// single annotations, log probabilities, and, with Chat Completions, the
// legacy functions fields, more than one choice, audio, and vendor-specific
// reasoning fields.
package openai
