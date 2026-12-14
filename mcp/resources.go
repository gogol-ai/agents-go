package mcp

import (
	"context"
	"encoding/json"
	"fmt"
)

// Prompt is a prompt template a server offers.
type Prompt struct {
	Name        string           `json:"name"`
	Title       string           `json:"title,omitempty"`
	Description string           `json:"description,omitempty"`
	Arguments   []PromptArgument `json:"arguments,omitempty"`
}

// PromptArgument describes one argument of a [Prompt].
type PromptArgument struct {
	Name        string `json:"name"`
	Title       string `json:"title,omitempty"`
	Description string `json:"description,omitempty"`
	Required    bool   `json:"required,omitempty"`
}

// PromptMessage is one message of a rendered prompt. Role is "user" or
// "assistant".
type PromptMessage struct {
	Role    string  `json:"role"`
	Content Content `json:"content"`
}

// PromptResult is a rendered prompt.
type PromptResult struct {
	Description string          `json:"description,omitempty"`
	Messages    []PromptMessage `json:"messages"`
}

// Resource is a piece of data a server exposes.
type Resource struct {
	URI         string `json:"uri"`
	Name        string `json:"name"`
	Title       string `json:"title,omitempty"`
	Description string `json:"description,omitempty"`
	MIMEType    string `json:"mimeType,omitempty"`
	Size        *int64 `json:"size,omitempty"`
}

// ResourceTemplate describes a family of resources by an RFC 6570 URI
// template.
type ResourceTemplate struct {
	URITemplate string `json:"uriTemplate"`
	Name        string `json:"name"`
	Title       string `json:"title,omitempty"`
	Description string `json:"description,omitempty"`
	MIMEType    string `json:"mimeType,omitempty"`
}

// ResourceContents is the content of a resource: Text for text resources, or
// Blob, already decoded from base64, for binary ones. An empty text resource
// has neither set.
type ResourceContents struct {
	URI      string `json:"uri"`
	MIMEType string `json:"mimeType,omitempty"`
	Text     string `json:"text,omitempty"`
	Blob     []byte `json:"blob,omitempty"`
}

// ResourceResult is the answer to a resource read; a URI may expand to
// several contents.
type ResourceResult struct {
	Contents []ResourceContents `json:"contents"`
}

// The data types of this file are plain values owned by whoever holds them;
// the Client keeps no reference to the ones it returns, and their zero
// values are valid.

// ListPrompts returns every prompt of the server, following pagination.
// A server without prompts answers with an [*RPCError] (method not found),
// found with errors.As. The slice belongs to the caller.
func (c *Client) ListPrompts(ctx context.Context) ([]Prompt, error) {
	return listAll[Prompt](ctx, c, "prompts/list", "prompts")
}

// GetPrompt renders the named prompt with args (nil for none). args is
// encoded before the call returns and not retained.
func (c *Client) GetPrompt(ctx context.Context, name string, args map[string]string) (*PromptResult, error) {
	params := map[string]any{"name": name}
	if len(args) > 0 {
		params["arguments"] = args
	}
	raw, err := c.request(ctx, "prompts/get", params)
	if err != nil {
		return nil, fmt.Errorf("mcp: prompts/get %q: %w", name, err)
	}
	var res PromptResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("mcp: prompts/get %q: bad response: %w", name, err)
	}
	return &res, nil
}

// ListResources returns every resource of the server, following pagination.
func (c *Client) ListResources(ctx context.Context) ([]Resource, error) {
	return listAll[Resource](ctx, c, "resources/list", "resources")
}

// ListResourceTemplates returns every resource template of the server,
// following pagination.
func (c *Client) ListResourceTemplates(ctx context.Context) ([]ResourceTemplate, error) {
	return listAll[ResourceTemplate](ctx, c, "resources/templates/list", "resourceTemplates")
}

// ReadResource reads the resource at uri. An unknown resource is an
// [*RPCError] from the server, found with errors.As.
func (c *Client) ReadResource(ctx context.Context, uri string) (*ResourceResult, error) {
	raw, err := c.request(ctx, "resources/read", map[string]any{"uri": uri})
	if err != nil {
		return nil, fmt.Errorf("mcp: resources/read %q: %w", uri, err)
	}
	var res ResourceResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("mcp: resources/read %q: bad response: %w", uri, err)
	}
	return &res, nil
}
