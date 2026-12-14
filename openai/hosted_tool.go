package openai

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/model"
)

// Hosted tool types the provider can declare. Each is a tool the Responses
// API runs on its side.
const (
	ToolWebSearch       = "web_search"
	ToolFileSearch      = "file_search"
	ToolCodeInterpreter = "code_interpreter"
	ToolImageGeneration = "image_generation"
	ToolMCP             = "mcp"
)

// hostedToolItems maps every hosted tool type that can be declared to the
// output item types that record its completed work. A type is declarable
// only if all of its item types are in serverSideTypes, so using a
// supported hosted tool never produces an item the Run rejects; keep both
// tables fail-closed and change them together.
var hostedToolItems = map[string][]string{
	ToolWebSearch:       {"web_search_call"},
	ToolFileSearch:      {"file_search_call"},
	ToolCodeInterpreter: {"code_interpreter_call"},
	ToolImageGeneration: {"image_generation_call"},
	ToolMCP:             {"mcp_call", "mcp_list_tools"},
}

// HostedTool builds a hosted tool of the given type from its fields, which
// are sent to the Responses API unchanged next to the type. Use it for
// fields the typed constructors ([WebSearchTool], [FileSearchTool],
// [CodeInterpreterTool], [ImageGenerationTool], [MCPTool]) do not cover:
//
//	tool, err := openai.HostedTool(openai.ToolImageGeneration,
//		map[string]any{"quality": "low", "partial_images": 1})
//
// The type must be one of the Tool* constants: tools the application would
// have to run itself, such as computer use, shell, or apply patch, cannot
// be declared. fields must not contain "type" and must encode as JSON. The
// same checks as for the typed constructors apply; in particular an MCP
// tool needs "require_approval" set to "never" (see [MCPTool]). Failures
// are reported with [ErrInvalidRequest] and never quote a field value. fields
// is encoded during the call and neither retained nor modified, so it and
// the values nested in it may be reused afterwards; a nil map means no
// fields. The result is a self-contained value the caller owns. HostedTool,
// like the typed constructors, is a pure function, safe to call from any
// goroutine.
func HostedTool(toolType string, fields map[string]any) (model.HostedTool, error) {
	if _, ok := fields["type"]; ok {
		return model.HostedTool{}, hostedToolError(toolType, `fields must not contain "type"`)
	}
	fnTool := model.HostedTool{Provider: providerName, Type: toolType}
	if len(fields) > 0 {
		b, err := json.Marshal(fields)
		if err != nil {
			return model.HostedTool{}, hostedToolError(toolType, "fields cannot be encoded as JSON")
		}
		fnTool.Config = b
	}
	if err := checkHostedTool(fnTool); err != nil {
		return model.HostedTool{}, err
	}
	return fnTool, nil
}

// hostedToolError reports a hosted tool the provider cannot send. It names
// the tool type and the failed check, never the configuration.
func hostedToolError(toolType, reason string) error {
	return fmt.Errorf("openai: %w: hosted tool %q: %s", ErrInvalidRequest, truncate(toolType, maxInError), reason)
}

// checkHostedTool is the single check of a hosted tool, shared by the
// constructors, [ResponsesProvider.SupportsHostedTool], and request
// construction, because a hosted tool is plain data an application can
// also build by hand.
func checkHostedTool(t model.HostedTool) error {
	_, err := hostedToolFields(t)
	return err
}

// hostedToolFields checks t and returns its configuration as a field map
// without "type".
func hostedToolFields(t model.HostedTool) (map[string]json.RawMessage, error) {
	if t.Provider != providerName {
		return nil, hostedToolError(t.Type, "belongs to another provider")
	}
	if _, ok := hostedToolItems[t.Type]; !ok {
		return nil, hostedToolError(t.Type, "type cannot be declared")
	}
	fields := map[string]json.RawMessage{}
	if len(bytes.TrimSpace(t.Config)) > 0 {
		if err := json.Unmarshal(t.Config, &fields); err != nil || fields == nil {
			return nil, hostedToolError(t.Type, "configuration is not a JSON object")
		}
	}
	if raw, ok := fields["type"]; ok {
		if s, isString := jsonString(raw); !isString || s != t.Type {
			return nil, hostedToolError(t.Type, `configuration names another "type"`)
		}
		delete(fields, "type")
	}
	text := func(key string) string {
		s, _ := jsonString(fields[key])
		return s
	}
	switch t.Type {
	case ToolFileSearch:
		var ids []string
		if err := json.Unmarshal(fields["vector_store_ids"], &ids); err != nil || len(ids) == 0 {
			return nil, hostedToolError(t.Type, "needs at least one vector store ID")
		}
	case ToolCodeInterpreter:
		c := bytes.TrimSpace(fields["container"])
		if text("container") == "" && (len(c) == 0 || c[0] != '{') {
			return nil, hostedToolError(t.Type, "needs a container ID or a container object")
		}
	case ToolMCP:
		switch {
		case text("server_label") == "":
			return nil, hostedToolError(t.Type, "needs a server label")
		case text("server_url") == "" && text("connector_id") == "":
			return nil, hostedToolError(t.Type, "needs a server URL or a connector ID")
		case text("require_approval") != "never":
			return nil, hostedToolError(t.Type, `"require_approval" must be "never": approvals are not supported`)
		}
	}
	return fields, nil
}

// jsonString decodes raw as a JSON string.
func jsonString(raw json.RawMessage) (string, bool) {
	var s string
	if len(raw) == 0 || json.Unmarshal(raw, &s) != nil {
		return "", false
	}
	return s, true
}

// wireHostedTool encodes a hosted tool as an entry of the request's tools:
// its configuration object with "type" set to the tool's type.
func wireHostedTool(t model.HostedTool) (json.RawMessage, error) {
	fields, err := hostedToolFields(t)
	if err != nil {
		return nil, err
	}
	fields["type"] = mustJSON(t.Type)
	b, err := json.Marshal(fields)
	if err != nil {
		return nil, hostedToolError(t.Type, "configuration cannot be encoded")
	}
	return b, nil
}

// SearchContextSize is how much context a web search gathers. Values the
// constants do not list are sent unchanged.
// It is an immutable string.
type SearchContextSize string

// Search context sizes.
const (
	SearchContextLow    SearchContextSize = "low"
	SearchContextMedium SearchContextSize = "medium"
	SearchContextHigh   SearchContextSize = "high"
)

// Location is an approximate user location for web search. Empty fields
// are not sent. It is a plain value of strings, valid in its zero state; it
// is copied by [WebSearchTool]. Concurrency: not concurrent-safe for writes;
// concurrent reads are fine.
type Location struct {
	City string
	// Country is a two-letter ISO country code.
	Country string
	Region  string
	// Timezone is an IANA time zone name.
	Timezone string
}

// WebSearch configures the hosted web search tool. Zero fields are not
// sent, so the API's defaults apply. It is a plain value, valid in its zero
// state; [WebSearchTool] copies everything reachable from it (the slice, the
// Location, and the bool), so it may be reused or modified afterwards.
// Concurrency: not concurrent-safe for writes; concurrent reads are fine.
type WebSearch struct {
	SearchContextSize SearchContextSize
	// AllowedDomains limits the search to these domains and their
	// subdomains.
	AllowedDomains []string
	// UserLocation localizes results. Without it the API assumes its own
	// default location.
	UserLocation *Location
	// ExternalWebAccess false makes the tool use only cached content.
	ExternalWebAccess *bool
}

// WebSearchTool returns the hosted web search tool. The search and its
// result come back as a web_search_call provider item; add
// [IncludeWebSearchSources] to the settings' Include to get the sources in
// it. The citations of the answer arrive as annotations of its text; read
// them from [agent.Result.FinalItem].
func WebSearchTool(c WebSearch) (model.HostedTool, error) {
	f := map[string]any{}
	if c.SearchContextSize != "" {
		f["search_context_size"] = string(c.SearchContextSize)
	}
	if len(c.AllowedDomains) > 0 {
		f["filters"] = map[string]any{"allowed_domains": c.AllowedDomains}
	}
	if l := c.UserLocation; l != nil {
		loc := map[string]any{"type": "approximate"}
		setString(loc, "city", l.City)
		setString(loc, "country", l.Country)
		setString(loc, "region", l.Region)
		setString(loc, "timezone", l.Timezone)
		f["user_location"] = loc
	}
	if c.ExternalWebAccess != nil {
		f["external_web_access"] = *c.ExternalWebAccess
	}
	return HostedTool(ToolWebSearch, f)
}

// FileSearch configures the hosted file search tool. It is a plain value;
// its zero value is not valid, since at least one vector store is required.
// [FileSearchTool] copies everything reachable from it (the IDs, Filters,
// and ScoreThreshold), so it may be reused or modified afterwards.
// Concurrency: not concurrent-safe for writes; concurrent reads are fine.
type FileSearch struct {
	// VectorStoreIDs are the vector stores to search. At least one is
	// required.
	VectorStoreIDs []string
	// MaxNumResults limits the number of results (1 to 50); zero is not
	// sent.
	MaxNumResults int
	// Filters is a comparison or compound filter object of the API, sent
	// unchanged.
	Filters json.RawMessage
	// Ranker names the ranker, for example "auto".
	Ranker string
	// ScoreThreshold drops results scoring below it (0 to 1).
	ScoreThreshold *float64
}

// FileSearchTool returns the hosted file search tool. The search comes
// back as a file_search_call provider item; add [IncludeFileSearchResults]
// to the settings' Include to get the results in it.
func FileSearchTool(c FileSearch) (model.HostedTool, error) {
	f := map[string]any{"vector_store_ids": c.VectorStoreIDs}
	if len(c.VectorStoreIDs) == 0 {
		delete(f, "vector_store_ids") // reported by the shared check
	}
	if c.MaxNumResults != 0 {
		f["max_num_results"] = c.MaxNumResults
	}
	if len(bytes.TrimSpace(c.Filters)) > 0 {
		if !json.Valid(c.Filters) {
			return model.HostedTool{}, hostedToolError(ToolFileSearch, "filters are not valid JSON")
		}
		f["filters"] = c.Filters
	}
	ranking := map[string]any{}
	setString(ranking, "ranker", c.Ranker)
	if c.ScoreThreshold != nil {
		ranking["score_threshold"] = *c.ScoreThreshold
	}
	if len(ranking) > 0 {
		f["ranking_options"] = ranking
	}
	return HostedTool(ToolFileSearch, f)
}

// CodeInterpreter configures the hosted code interpreter tool. With an
// empty ContainerID the API creates a container automatically. It is a plain
// value, valid in its zero state; [CodeInterpreterTool] copies FileIDs, so
// it may be reused or modified afterwards. Concurrency: not concurrent-safe
// for writes; concurrent reads are fine.
type CodeInterpreter struct {
	// ContainerID runs the code in an existing container. It excludes
	// FileIDs and MemoryLimit, which describe an automatic container.
	ContainerID string
	// FileIDs are uploaded files made available in an automatic container.
	FileIDs []string
	// MemoryLimit is the memory of an automatic container, for example
	// "4g".
	MemoryLimit string
}

// CodeInterpreterTool returns the hosted code interpreter tool. Each run
// comes back as a code_interpreter_call provider item that names its
// container; add [IncludeCodeInterpreterOutputs] to the settings' Include
// to get the outputs in it.
func CodeInterpreterTool(c CodeInterpreter) (model.HostedTool, error) {
	if c.ContainerID != "" {
		if len(c.FileIDs) > 0 || c.MemoryLimit != "" {
			return model.HostedTool{}, hostedToolError(ToolCodeInterpreter,
				"a container ID excludes file IDs and a memory limit")
		}
		return HostedTool(ToolCodeInterpreter, map[string]any{"container": c.ContainerID})
	}
	container := map[string]any{"type": "auto"}
	if len(c.FileIDs) > 0 {
		container["file_ids"] = c.FileIDs
	}
	setString(container, "memory_limit", c.MemoryLimit)
	return HostedTool(ToolCodeInterpreter, map[string]any{"container": container})
}

// ImageQuality is the rendering quality of a generated image. Values the
// constants do not list are sent unchanged.
// It is an immutable string.
type ImageQuality string

// Image qualities.
const (
	ImageQualityAuto   ImageQuality = "auto"
	ImageQualityLow    ImageQuality = "low"
	ImageQualityMedium ImageQuality = "medium"
	ImageQualityHigh   ImageQuality = "high"
)

// ImageFormat is the file format of a generated image. Values the
// constants do not list are sent unchanged.
// It is an immutable string.
type ImageFormat string

// Image formats.
const (
	ImageFormatPNG  ImageFormat = "png"
	ImageFormatWebP ImageFormat = "webp"
	ImageFormatJPEG ImageFormat = "jpeg"
)

// ImageBackground is the background of a generated image. Values the
// constants do not list are sent unchanged.
// It is an immutable string.
type ImageBackground string

// Image backgrounds.
const (
	ImageBackgroundAuto        ImageBackground = "auto"
	ImageBackgroundTransparent ImageBackground = "transparent"
	ImageBackgroundOpaque      ImageBackground = "opaque"
)

// ImageGeneration configures the hosted image generation tool. Zero fields
// are not sent, so the API's defaults apply. Use [HostedTool] for its other
// fields. It is a plain value, valid in its zero state, of strings only.
// Concurrency: not concurrent-safe for writes; concurrent reads are fine.
type ImageGeneration struct {
	// Model is the image model.
	Model string
	// Size is "auto" or WIDTHxHEIGHT, for example "1024x1024".
	Size         string
	Quality      ImageQuality
	OutputFormat ImageFormat
	Background   ImageBackground
}

// ImageGenerationTool returns the hosted image generation tool. An image
// comes back inside an image_generation_call provider item as base64 data,
// which is kept in history and sent again on later requests unless response
// chaining is on.
func ImageGenerationTool(c ImageGeneration) (model.HostedTool, error) {
	f := map[string]any{}
	setString(f, "model", c.Model)
	setString(f, "size", c.Size)
	setString(f, "quality", string(c.Quality))
	setString(f, "output_format", string(c.OutputFormat))
	setString(f, "background", string(c.Background))
	return HostedTool(ToolImageGeneration, f)
}

// MCP configures a remote MCP server whose tools the Responses API calls
// on its side. It is a plain value; its zero value is not valid (a label and
// a URL or connector are required). [MCPTool] copies Headers and
// AllowedTools, so the struct and its map and slice may be reused or
// modified afterwards. Concurrency: not concurrent-safe for writes;
// concurrent reads are fine. Not to be confused with package mcp.
type MCP struct {
	// ServerLabel names the server in the conversation. Required.
	ServerLabel string
	// ServerURL is the server's address. Either it or ConnectorID is
	// required.
	ServerURL string
	// ConnectorID names a service connector of the API, for example
	// "connector_googledrive".
	ConnectorID string
	// Authorization is an OAuth access token for the server or connector.
	Authorization string
	// Headers are extra HTTP headers the API sends to the server.
	Headers map[string]string
	// AllowedTools limits the model to these tools of the server. Empty
	// allows every tool the server lists.
	AllowedTools []string
	// ServerDescription tells the model what the server is for.
	ServerDescription string
}

// MCPTool returns a hosted tool that lets the model call a remote MCP
// server through the Responses API.
//
// The tool always runs without approvals ("require_approval": "never"),
// because the SDK cannot answer approval requests: declaring it authorizes
// every call the model makes to any tool of that server that AllowedTools
// permits, with no confirmation by the application. Declare only servers
// you trust with the conversation's data, and narrow them with
// AllowedTools. An approval request the API sends anyway fails the Run with
// [model.ErrUnsupportedAction].
//
// Authorization and Headers become part of the tool's configuration, which
// travels in every model request of the Agent and is visible to model
// hooks. Calls come back as mcp_list_tools and mcp_call provider items.
func MCPTool(c MCP) (model.HostedTool, error) {
	f := map[string]any{"require_approval": "never"}
	setString(f, "server_label", c.ServerLabel)
	setString(f, "server_url", c.ServerURL)
	setString(f, "connector_id", c.ConnectorID)
	setString(f, "authorization", c.Authorization)
	setString(f, "server_description", c.ServerDescription)
	if len(c.Headers) > 0 {
		f["headers"] = c.Headers
	}
	if len(c.AllowedTools) > 0 {
		f["allowed_tools"] = c.AllowedTools
	}
	return HostedTool(ToolMCP, f)
}

// setString sets m[key] to value unless value is empty.
func setString(m map[string]any, key, value string) {
	if value != "" {
		m[key] = value
	}
}
