package openai

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// providerName is the name this provider gives its reasoning and provider
// items. Only items with this name are replayed.
const providerName = "openai"

type wireTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
	Strict      bool            `json:"strict"`
}

type wireFormat struct {
	Type   string          `json:"type"`
	Name   string          `json:"name"`
	Schema json.RawMessage `json:"schema"`
	Strict bool            `json:"strict"`
}

type wireMessage struct {
	Type    string `json:"type"`
	Role    string `json:"role"`
	ID      string `json:"id,omitempty"`
	Status  string `json:"status,omitempty"`
	Content any    `json:"content"`
}

type wireInputText struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type wireInputImage struct {
	Type     string `json:"type"`
	ImageURL string `json:"image_url,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	Detail   string `json:"detail"`
}

type wireInputFile struct {
	Type     string `json:"type"`
	FileURL  string `json:"file_url,omitempty"`
	FileData string `json:"file_data,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	Filename string `json:"filename,omitempty"`
}

type wireOutputText struct {
	Type        string `json:"type"`
	Text        string `json:"text"`
	Annotations []any  `json:"annotations"`
}

type wireRefusalPart struct {
	Type    string `json:"type"`
	Refusal string `json:"refusal"`
}

type wireFunctionCall struct {
	Type      string `json:"type"`
	ID        string `json:"id,omitempty"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type wireFunctionOutput struct {
	Type   string `json:"type"`
	CallID string `json:"call_id"`
	Output any    `json:"output"`
}

// emptyParameters is sent for a tool without a parameter schema.
var emptyParameters = json.RawMessage(`{"type":"object","properties":{}}`)

// buildRequest encodes a model request as a Responses API body and returns
// it with the request's native tools (see nativeTools). Every check happens
// here, before any HTTP request.
func buildRequest(req model.Request, stream bool) ([]byte, map[string]string, error) {
	if strings.TrimSpace(req.Model) == "" {
		return nil, nil, fmt.Errorf("openai: %w: model must not be empty", ErrInvalidRequest)
	}
	s := req.Settings
	if s.FrequencyPenalty != nil {
		return nil, nil, fmt.Errorf("openai: %w: the Responses API has no frequency penalty", ErrUnsupportedSetting)
	}
	if s.PresencePenalty != nil {
		return nil, nil, fmt.Errorf("openai: %w: the Responses API has no presence penalty", ErrUnsupportedSetting)
	}

	body := map[string]json.RawMessage{}
	text := map[string]json.RawMessage{}
	reasoning := map[string]json.RawMessage{}
	put := func(m map[string]json.RawMessage, k string, v any) error {
		b, err := json.Marshal(v)
		if err != nil {
			return fmt.Errorf("openai: %w: encoding %s: %v", ErrInvalidRequest, k, err)
		}
		m[k] = b
		return nil
	}
	putBody := func(k string, v any) error { return put(body, k, v) }

	if err := applyExtra(responsesExtra, s.Extra, body, map[string]map[string]json.RawMessage{"text": text, "reasoning": reasoning}); err != nil {
		return nil, nil, err
	}
	if req.PreviousResponseID != "" {
		// The API keeps no response to continue from when store is false.
		if v, ok := body[KeyStore]; ok && string(bytes.TrimSpace(v)) == "false" {
			return nil, nil, fmt.Errorf("openai: %w: response chaining needs stored responses, but store is false", ErrUnsupportedSetting)
		}
		if err := putBody("previous_response_id", req.PreviousResponseID); err != nil {
			return nil, nil, err
		}
	}

	natives, err := nativeTools(req)
	if err != nil {
		return nil, nil, err
	}
	input, err := buildInput(req.Items, natives)
	if err != nil {
		return nil, nil, err
	}
	if err := putBody("model", req.Model); err != nil {
		return nil, nil, err
	}
	if req.Instructions != "" {
		if err := putBody("instructions", req.Instructions); err != nil {
			return nil, nil, err
		}
	}
	if err := putBody("input", input); err != nil {
		return nil, nil, err
	}
	if len(req.Tools)+len(req.HostedTools) > 0 {
		// Function tools first, then hosted tools, each in request order.
		tools := make([]any, 0, len(req.Tools)+len(req.HostedTools))
		for _, t := range req.Tools {
			if nt, ok := nativeTypeOf(natives, t.Name); ok {
				decl := nt.declaration
				if nt.declare != nil {
					var err error
					if decl, err = nt.declare(t); err != nil {
						return nil, nil, err
					}
				}
				tools = append(tools, decl)
				continue
			}
			tools = append(tools, wireTool{Type: "function", Name: t.Name, Description: t.Description, Parameters: toolParams(t)})
		}
		for _, t := range req.HostedTools {
			hosted, err := wireHostedTool(t)
			if err != nil {
				return nil, nil, err
			}
			tools = append(tools, hosted)
		}
		if err := putBody("tools", tools); err != nil {
			return nil, nil, err
		}
	}
	if err := putSettings(putBody,
		setting{"tool_choice", toolChoice(s.ToolChoice, func(name string) any {
			return map[string]string{"type": "function", "name": name}
		})},
		optional("parallel_tool_calls", s.ParallelToolCalls),
		optional("temperature", s.Temperature),
		optional("top_p", s.TopP),
		optional("max_output_tokens", s.MaxOutputTokens),
	); err != nil {
		return nil, nil, err
	}
	if o := req.Output; o != nil {
		if err := put(text, "format", wireFormat{Type: "json_schema", Name: o.Name, Schema: o.Schema, Strict: o.Strict}); err != nil {
			return nil, nil, err
		}
	}
	if len(text) > 0 {
		if err := putBody("text", text); err != nil {
			return nil, nil, err
		}
	}
	if len(reasoning) > 0 {
		if err := putBody("reasoning", reasoning); err != nil {
			return nil, nil, err
		}
	}
	if stream {
		body["stream"] = json.RawMessage("true")
	}
	out, err := json.Marshal(body)
	if err != nil {
		return nil, nil, fmt.Errorf("openai: %w: %v", ErrInvalidRequest, err)
	}
	return out, natives, nil
}

// toolParams returns a tool's parameter schema, or emptyParameters when it
// has none.
func toolParams(t model.ToolDefinition) json.RawMessage {
	if len(bytes.TrimSpace(t.Parameters)) == 0 {
		return emptyParameters
	}
	return t.Parameters
}

// toolChoice maps a tool choice, using named for a choice of one tool; it
// returns nil when the choice is unset.
func toolChoice(c model.ToolChoice, named func(name string) any) any {
	switch c.Mode() {
	case model.ToolChoiceModeAuto:
		return "auto"
	case model.ToolChoiceModeRequired:
		return "required"
	case model.ToolChoiceModeNone:
		return "none"
	case model.ToolChoiceModeTool:
		return named(c.Name())
	}
	return nil
}

// setting is an optional body field: its key and value, nil when unset.
type setting struct {
	key string
	val any
}

// optional is the setting key with the value p points to, unset when p is
// nil.
func optional[T any](key string, p *T) setting {
	if p == nil {
		return setting{key: key}
	}
	return setting{key, *p}
}

// putSettings puts each set setting with put, in order.
func putSettings(put func(k string, v any) error, settings ...setting) error {
	for _, s := range settings {
		if s.val != nil {
			if err := put(s.key, s.val); err != nil {
				return err
			}
		}
	}
	return nil
}

// sentNative is a call sent in native form: its type and original item.
type sentNative struct {
	nt   nativeType
	call json.RawMessage
}

// buildInput maps history items to input items in order. Reasoning and
// provider items are replayed verbatim when this provider produced them and
// dropped otherwise.
func buildInput(list []items.Item, natives map[string]string) ([]json.RawMessage, error) {
	nativeCalls := map[string]sentNative{} // call IDs sent in native form
	out := make([]json.RawMessage, 0, len(list))
	add := func(v any) error {
		b, err := json.Marshal(v)
		if err != nil {
			return fmt.Errorf("openai: %w: encoding history: %v", ErrInvalidRequest, err)
		}
		out = append(out, b)
		return nil
	}
	for i, it := range list {
		var err error
		switch it.Kind {
		case items.ItemUser:
			var content any = it.Text
			if it.Content != nil {
				if content, err = encodeParts(i, "", it.Text, it.Content.Parts); err != nil {
					return nil, err
				}
			}
			err = add(wireMessage{Type: "message", Role: "user", Content: content})
		case items.ItemAssistant:
			err = add(wireMessage{Type: "message", Role: "assistant", ID: it.ID, Status: "completed",
				Content: []wireOutputText{{Type: "output_text", Text: it.Text, Annotations: wireAnnotations(it.Annotations)}}})
		case items.ItemRefusal:
			err = add(wireMessage{Type: "message", Role: "assistant", ID: it.ID, Status: "completed",
				Content: []wireRefusalPart{{Type: "refusal", Refusal: it.Text}}})
		case items.ItemToolCall:
			if it.ToolCall == nil {
				return nil, fmt.Errorf("openai: %w: history item %d has no call", ErrInvalidRequest, i)
			}
			if n := it.ToolCall.Native; n != nil && n.Provider == providerName {
				if nt, ok := nativeTypes[n.Type]; ok && natives[nativeKey(nt, it.ToolCall.Name)] == it.ToolCall.Name {
					nativeCalls[it.ToolCall.ID] = sentNative{nt, n.Data}
					out = append(out, bytes.Clone(n.Data))
					break
				}
			}
			// A native call sent in function form drops its item ID: the ID
			// belongs to the native item type (sh_, cu_, …) and the API
			// rejects it on a function_call.
			id := it.ID
			if it.ToolCall.Native != nil {
				id = ""
			}
			err = add(wireFunctionCall{Type: "function_call", ID: id, CallID: it.ToolCall.ID,
				Name: it.ToolCall.Name, Arguments: string(it.ToolCall.Arguments)})
		case items.ItemToolResult:
			if it.ToolResult == nil {
				return nil, fmt.Errorf("openai: %w: history item %d has no result", ErrInvalidRequest, i)
			}
			if sent, ok := nativeCalls[it.ToolResult.CallID]; ok {
				var v any
				if v, err = sent.nt.output(it.ToolResult, sent.call); err == nil {
					err = add(v)
				}
				break
			}
			var output any = it.ToolResult.Output
			if c := it.ToolResult.Content; c != nil {
				var list []any
				list, err = encodeParts(i, " (tool result)", it.ToolResult.Output, c.Parts)
				if err != nil {
					return nil, err
				}
				output = list
			}
			err = add(wireFunctionOutput{Type: "function_call_output", CallID: it.ToolResult.CallID, Output: output})
		case items.ItemReasoning:
			if r := it.Reasoning; r != nil && r.Provider == providerName && len(r.Data) > 0 {
				out = append(out, bytes.Clone(r.Data))
			}
		case items.ItemProvider:
			if p := it.Provider; p != nil && p.Provider == providerName && len(p.Data) > 0 {
				out = append(out, bytes.Clone(p.Data))
			}
		default:
			return nil, fmt.Errorf("openai: %w: history item %d has an unsupported kind", ErrInvalidRequest, i)
		}
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// encodeParts encodes text (when not empty) as input_text, then one
// input_image or input_file per part, in order, as Responses input content.
// A part it cannot encode fails with ErrInvalidRequest naming the item and
// part, never their content; what, when not empty, qualifies the history
// item in errors.
func encodeParts(index int, what, text string, parts []items.ContentPart) ([]any, error) {
	out := make([]any, 0, len(parts)+1)
	if text != "" {
		out = append(out, wireInputText{Type: "input_text", Text: text})
	}
	for j, p := range parts {
		switch p.Kind {
		case items.ContentImage:
			detail := string(p.Detail)
			if detail == "" {
				detail = string(items.DetailAuto)
			}
			img := wireInputImage{Type: "input_image", ImageURL: p.URL, FileID: p.FileID, Detail: detail}
			if p.Data != nil {
				img.ImageURL = dataURL(p.MediaType, p.Data)
			}
			out = append(out, img)
		case items.ContentFile:
			f := wireInputFile{Type: "input_file", FileURL: p.URL, FileID: p.FileID, Filename: p.Filename}
			if p.Data != nil {
				f.FileData = dataURL(p.MediaType, p.Data)
			}
			out = append(out, f)
		default:
			return nil, fmt.Errorf("openai: %w: history item %d%s part %d has an unsupported kind", ErrInvalidRequest, index, what, j)
		}
	}
	return out, nil
}

// dataURL returns data as a base64 data: URL of mediaType.
func dataURL(mediaType string, data []byte) string {
	return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(data)
}
