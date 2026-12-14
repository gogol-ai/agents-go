package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// serverSideTypes are output item types that record work the API completed
// on its side. They become provider items; every other unmapped type is an
// action the application would have to perform and is rejected by the Run.
// hostedToolItems pairs them with the hosted tools that can be declared.
var serverSideTypes = map[string]bool{
	"web_search_call":       true,
	"file_search_call":      true,
	"code_interpreter_call": true,
	"image_generation_call": true,
	"mcp_call":              true,
	"mcp_list_tools":        true,
}

type wireResponse struct {
	ID                string            `json:"id"`
	Status            string            `json:"status"`
	Output            []json.RawMessage `json:"output"`
	Usage             *wireUsage        `json:"usage"`
	Error             *wireError        `json:"error"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
}

type wireUsage struct {
	InputTokens        int64 `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"input_tokens_details"`
	OutputTokens        int64 `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	TotalTokens int64 `json:"total_tokens"`
}

// parseResponse decodes and maps a complete response body that came with the
// given x-request-id, which a failed response's error carries, for a request
// that declared the tools in natives (native form type to tool name).
func parseResponse(data []byte, requestID string, natives map[string]string) (model.Response, error) {
	var w wireResponse
	if err := json.Unmarshal(data, &w); err != nil {
		return model.Response{}, fmt.Errorf("openai: %w: body is not a response object", ErrInvalidResponse)
	}
	return convertResponse(w, requestID, natives)
}

// convertResponse maps a response object. Each output item becomes exactly
// one model output at the same index.
func convertResponse(w wireResponse, requestID string, natives map[string]string) (model.Response, error) {
	switch w.Status {
	case "", "completed":
	case "incomplete":
		e := &IncompleteError{}
		if w.IncompleteDetails != nil {
			e.Reason = w.IncompleteDetails.Reason
		}
		return model.Response{}, e
	case "failed":
		return model.Response{}, w.Error.apiError(0, requestID)
	default:
		return model.Response{}, fmt.Errorf("openai: %w: unexpected response status %q", ErrInvalidResponse, truncate(w.Status, maxInError))
	}
	resp := model.Response{ID: w.ID, Output: make([]model.Output, 0, len(w.Output))}
	for i, raw := range w.Output {
		out, err := convertItem(raw, natives)
		if err != nil {
			return model.Response{}, fmt.Errorf("openai: %w: output %d: %s", ErrInvalidResponse, i, err.Error())
		}
		resp.Output = append(resp.Output, out)
	}
	if u := w.Usage; u != nil {
		resp.Usage = &model.Usage{
			InputTokens:       u.InputTokens,
			OutputTokens:      u.OutputTokens,
			TotalTokens:       u.TotalTokens,
			CachedInputTokens: u.InputTokensDetails.CachedTokens,
			ReasoningTokens:   u.OutputTokensDetails.ReasoningTokens,
		}
	}
	return resp, nil
}

// convertItem maps one output item for a request that declared the tools in
// natives (native form type to tool name). Errors never quote content.
func convertItem(raw json.RawMessage, natives map[string]string) (model.Output, error) {
	var head struct {
		Type string `json:"type"`
		ID   string `json:"id"`
	}
	if err := json.Unmarshal(raw, &head); err != nil {
		return model.Output{}, fmt.Errorf("item is not an object")
	}
	compact := func() (json.RawMessage, error) {
		var b bytes.Buffer
		if err := json.Compact(&b, raw); err != nil {
			return nil, err
		}
		return b.Bytes(), nil
	}
	switch head.Type {
	case "":
		return model.Output{}, fmt.Errorf("item has no type")
	case "message":
		return convertMessage(raw, head.ID)
	case "function_call":
		var fc struct {
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		if err := json.Unmarshal(raw, &fc); err != nil {
			return model.Output{}, fmt.Errorf("function call is malformed")
		}
		args := fc.Arguments
		if strings.TrimSpace(args) == "" {
			args = "{}" // as for Chat Completions: no arguments is an empty object
		}
		call := items.FunctionCall{ID: fc.CallID, Name: fc.Name, Arguments: json.RawMessage(args)}
		return model.Output{Kind: model.OutputFunctionCall, ID: head.ID, ToolCall: &call}, nil
	case "reasoning":
		var r struct {
			Summary []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"summary"`
		}
		if err := json.Unmarshal(raw, &r); err != nil {
			return model.Output{}, fmt.Errorf("reasoning is malformed")
		}
		data, err := compact()
		if err != nil {
			return model.Output{}, fmt.Errorf("reasoning is malformed")
		}
		reasoning := &items.Reasoning{Provider: providerName, Data: data}
		for _, s := range r.Summary {
			if s.Type == "summary_text" {
				reasoning.Summary = append(reasoning.Summary, s.Text)
			}
		}
		return model.Output{Kind: model.OutputReasoning, ID: head.ID, Reasoning: reasoning}, nil
	}
	for key, fnTool := range natives {
		nt := nativeTypeOfKey(key)
		if nt.itemType != head.Type {
			continue
		}
		if nt.perName {
			var named struct {
				Name string `json:"name"`
			}
			if json.Unmarshal(raw, &named) != nil || named.Name != fnTool {
				continue
			}
		}
		return nt.convertCall(raw, head.ID, fnTool)
	}
	data, err := compact()
	if err != nil {
		return model.Output{}, fmt.Errorf("item is malformed")
	}
	if serverSideTypes[head.Type] {
		return model.Output{Kind: model.OutputProviderItem, ID: head.ID,
			Provider: &items.ProviderItem{Provider: providerName, Type: head.Type, Data: data}}, nil
	}
	// An action for the application, or a type this provider does not know:
	// returned under its own type name so that the Run rejects it.
	return model.Output{Kind: head.Type, ID: head.ID, Payload: data}, nil
}

// convertMessage maps a message whose parts are all text or all refusal.
// Text parts are joined, and their annotations refer to the joined text.
func convertMessage(raw json.RawMessage, id string) (model.Output, error) {
	var m struct {
		Content []struct {
			Type        string          `json:"type"`
			Text        string          `json:"text"`
			Refusal     string          `json:"refusal"`
			Annotations json.RawMessage `json:"annotations"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return model.Output{}, fmt.Errorf("message is malformed")
	}
	var text, refusal strings.Builder
	var texts, refusals, runes int
	var annotations []partAnnotation
	for _, c := range m.Content {
		switch c.Type {
		case "output_text":
			texts++
			annotations = append(annotations, convertAnnotations(c.Annotations, c.Text, text.Len(), runes)...)
			runes += runeLen(c.Text)
			text.WriteString(c.Text)
		case "refusal":
			refusals++
			refusal.WriteString(c.Refusal)
		default:
			return model.Output{}, fmt.Errorf("message has a content part of unsupported type %q", truncate(c.Type, maxInError))
		}
	}
	switch {
	case texts > 0 && refusals > 0:
		return model.Output{}, fmt.Errorf("message mixes text and refusal parts")
	case texts > 0:
		s := text.String()
		return model.Output{Kind: model.OutputText, ID: id, Text: &s, Annotations: joinAnnotations(annotations, s)}, nil
	case refusals > 0:
		s := refusal.String()
		return model.Output{Kind: model.OutputRefusal, ID: id, Text: &s}, nil
	}
	return model.Output{}, fmt.Errorf("message has no content")
}
