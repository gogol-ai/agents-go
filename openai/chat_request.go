package openai

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

type chatMessage struct {
	Role string `json:"role"`
	// Content is a string, a list of user content parts, or nil for an
	// assistant message without text.
	Content    any            `json:"content,omitempty"`
	Refusal    string         `json:"refusal,omitempty"`
	ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
}

type chatToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function chatFunction `json:"function"`
}

type chatFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatTool struct {
	Type     string           `json:"type"`
	Function chatToolFunction `json:"function"`
}

type chatToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
}

type chatResponseFormat struct {
	Type       string         `json:"type"`
	JSONSchema chatJSONSchema `json:"json_schema"`
}

type chatJSONSchema struct {
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict"`
}

type chatTextPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type chatImagePart struct {
	Type     string       `json:"type"`
	ImageURL chatImageURL `json:"image_url"`
}

type chatImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail"`
}

type chatFilePart struct {
	Type string       `json:"type"`
	File chatFileData `json:"file"`
}

type chatFileData struct {
	FileData string `json:"file_data,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	Filename string `json:"filename,omitempty"`
}

// buildChatRequest encodes a model request as a Chat Completions body. Every
// check happens here, before any HTTP request.
func buildChatRequest(req model.Request, stream bool) ([]byte, error) {
	if strings.TrimSpace(req.Model) == "" {
		return nil, fmt.Errorf("openai: %w: model must not be empty", ErrInvalidRequest)
	}
	if len(req.HostedTools) > 0 {
		return nil, fmt.Errorf("openai: %w: the Chat Completions API takes no hosted tools", ErrInvalidRequest)
	}
	if req.PreviousResponseID != "" {
		return nil, fmt.Errorf("openai: %w: the Chat Completions API has no response chaining", ErrInvalidRequest)
	}
	s := req.Settings

	body := map[string]json.RawMessage{}
	put := func(k string, v any) error {
		b, err := json.Marshal(v)
		if err != nil {
			return fmt.Errorf("openai: %w: encoding %s: %v", ErrInvalidRequest, k, err)
		}
		body[k] = b
		return nil
	}
	if err := applyExtra(chatExtra, s.Extra, body, nil); err != nil {
		return nil, err
	}

	messages, err := buildMessages(req.Instructions, req.Items)
	if err != nil {
		return nil, err
	}
	if err := put("model", req.Model); err != nil {
		return nil, err
	}
	if err := put("messages", messages); err != nil {
		return nil, err
	}
	if len(req.Tools) > 0 {
		tools := make([]chatTool, 0, len(req.Tools))
		for _, t := range req.Tools {
			tools = append(tools, chatTool{Type: "function",
				Function: chatToolFunction{Name: t.Name, Description: t.Description, Parameters: toolParams(t)}})
		}
		if err := put("tools", tools); err != nil {
			return nil, err
		}
		// OpenAI rejects parallel_tool_calls in a request without tools.
		if err := putSettings(put, optional("parallel_tool_calls", s.ParallelToolCalls)); err != nil {
			return nil, err
		}
	}
	if err := putSettings(put,
		setting{"tool_choice", toolChoice(s.ToolChoice, func(name string) any {
			return map[string]any{"type": "function", "function": map[string]string{"name": name}}
		})},
		optional("temperature", s.Temperature),
		optional("top_p", s.TopP),
		optional("frequency_penalty", s.FrequencyPenalty),
		optional("presence_penalty", s.PresencePenalty),
		optional("max_completion_tokens", s.MaxOutputTokens),
	); err != nil {
		return nil, err
	}
	if o := req.Output; o != nil {
		if err := put("response_format", chatResponseFormat{Type: "json_schema",
			JSONSchema: chatJSONSchema{Name: o.Name, Schema: o.Schema, Strict: o.Strict}}); err != nil {
			return nil, err
		}
	}
	if stream {
		body["stream"] = json.RawMessage("true")
		body["stream_options"] = json.RawMessage(`{"include_usage":true}`)
	}
	out, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("openai: %w: %v", ErrInvalidRequest, err)
	}
	return out, nil
}

// buildMessages maps instructions and history items to messages in order.
// It keeps one pending assistant message: an assistant or refusal item
// opens a new one, a tool call joins it (opening an empty one if there is
// none), and user and tool result items close it. Reasoning and provider
// items are left out without closing it, so the calls of one turn stay in
// one message, as the API requires.
func buildMessages(instructions string, list []items.Item) ([]chatMessage, error) {
	out := make([]chatMessage, 0, len(list)+1)
	if instructions != "" {
		out = append(out, chatMessage{Role: "system", Content: instructions})
	}
	var pending *chatMessage
	flush := func() {
		if pending != nil {
			out = append(out, *pending)
			pending = nil
		}
	}
	for i, it := range list {
		switch it.Kind {
		case items.ItemUser:
			flush()
			var content any = it.Text
			if it.Content != nil {
				parts, err := chatUserContent(i, it)
				if err != nil {
					return nil, err
				}
				content = parts
			}
			out = append(out, chatMessage{Role: "user", Content: content})
		case items.ItemAssistant:
			flush()
			pending = &chatMessage{Role: "assistant", Content: it.Text}
		case items.ItemRefusal:
			flush()
			pending = &chatMessage{Role: "assistant", Refusal: it.Text}
		case items.ItemToolCall:
			if it.ToolCall == nil {
				return nil, fmt.Errorf("openai: %w: history item %d has no call", ErrInvalidRequest, i)
			}
			if pending == nil {
				pending = &chatMessage{Role: "assistant"}
			}
			pending.ToolCalls = append(pending.ToolCalls, chatToolCall{ID: it.ToolCall.ID, Type: "function",
				Function: chatFunction{Name: it.ToolCall.Name, Arguments: string(it.ToolCall.Arguments)}})
		case items.ItemToolResult:
			if it.ToolResult == nil {
				return nil, fmt.Errorf("openai: %w: history item %d has no result", ErrInvalidRequest, i)
			}
			if it.ToolResult.Content != nil {
				return nil, fmt.Errorf("openai: %w: history item %d is a tool result with content, which Chat Completions cannot send", ErrInvalidRequest, i)
			}
			flush()
			out = append(out, chatMessage{Role: "tool", ToolCallID: it.ToolResult.CallID, Content: it.ToolResult.Output})
		case items.ItemReasoning, items.ItemProvider:
			// The API has no place for them, whichever provider produced them.
		default:
			return nil, fmt.Errorf("openai: %w: history item %d has an unsupported kind", ErrInvalidRequest, i)
		}
	}
	flush()
	return out, nil
}

// chatUserContent encodes a user item with content parts: its text (when
// not empty) as a text part, then one image_url or file part per part, in
// order. A part the API cannot express fails with ErrInvalidRequest naming
// the item and part, never their content.
func chatUserContent(index int, it items.Item) ([]any, error) {
	parts := it.Content.Parts
	out := make([]any, 0, len(parts)+1)
	if it.Text != "" {
		out = append(out, chatTextPart{Type: "text", Text: it.Text})
	}
	for j, p := range parts {
		switch p.Kind {
		case items.ContentImage:
			detail := string(p.Detail)
			if detail == "" {
				detail = string(items.DetailAuto)
			}
			var u string
			switch {
			case p.Data != nil:
				u = dataURL(p.MediaType, p.Data)
			case p.URL != "":
				u = p.URL
			default:
				return nil, fmt.Errorf("openai: %w: history item %d part %d: the Chat Completions API takes no image by file ID",
					ErrInvalidRequest, index, j)
			}
			out = append(out, chatImagePart{Type: "image_url", ImageURL: chatImageURL{URL: u, Detail: detail}})
		case items.ContentFile:
			f := chatFileData{Filename: p.Filename}
			switch {
			case p.Data != nil:
				f.FileData = dataURL(p.MediaType, p.Data)
			case p.FileID != "":
				f.FileID = p.FileID
			default:
				return nil, fmt.Errorf("openai: %w: history item %d part %d: the Chat Completions API takes no file by URL",
					ErrInvalidRequest, index, j)
			}
			out = append(out, chatFilePart{Type: "file", File: f})
		default:
			return nil, fmt.Errorf("openai: %w: history item %d part %d has an unsupported kind", ErrInvalidRequest, index, j)
		}
	}
	return out, nil
}
