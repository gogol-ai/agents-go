package openai

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
)

// chatProviderName marks annotations of this provider. It differs from
// providerName so that the Responses provider, which replays the raw
// annotations of its own name, never replays these: their shape is
// different.
const chatProviderName = "openai.chat"

// chatKindPrefix prefixes the output kind of a tool call of an unknown type,
// so that no type name can collide with a kind the SDK defines.
const chatKindPrefix = "openai.chat."

type chatCompletion struct {
	ID      string       `json:"id"`
	Choices []chatChoice `json:"choices"`
	Usage   *chatUsage   `json:"usage"`
}

type chatChoice struct {
	Message      chatResponseMessage `json:"message"`
	FinishReason *string             `json:"finish_reason"`
}

type chatResponseMessage struct {
	Content      *string           `json:"content"`
	Refusal      *string           `json:"refusal"`
	ToolCalls    []json.RawMessage `json:"tool_calls"`
	FunctionCall json.RawMessage   `json:"function_call"`
	Annotations  json.RawMessage   `json:"annotations"`
}

type chatUsage struct {
	PromptTokens        int64 `json:"prompt_tokens"`
	CompletionTokens    int64 `json:"completion_tokens"`
	TotalTokens         int64 `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int64 `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

// parseChat decodes and maps a complete Chat Completions body.
func parseChat(data []byte) (model.Response, error) {
	var c chatCompletion
	if err := json.Unmarshal(data, &c); err != nil {
		return model.Response{}, fmt.Errorf("openai: %w: body is not a chat completion object", ErrInvalidResponse)
	}
	return convertChat(c)
}

// convertChat maps the first choice: at most one text or refusal output,
// then one function call output per tool call, in order. Errors never quote
// content.
func convertChat(c chatCompletion) (model.Response, error) {
	invalid := func(format string, args ...any) (model.Response, error) {
		return model.Response{}, fmt.Errorf("openai: %w: "+format, append([]any{ErrInvalidResponse}, args...)...)
	}
	if len(c.Choices) == 0 {
		return invalid("chat completion has no choices")
	}
	ch := c.Choices[0]
	if ch.FinishReason != nil {
		switch *ch.FinishReason {
		case "length", "content_filter":
			// Truncated text or tool arguments are never used.
			return model.Response{}, &IncompleteError{Reason: *ch.FinishReason}
		}
	}
	m := ch.Message
	if fc := bytes.TrimSpace(m.FunctionCall); len(fc) > 0 && !bytes.Equal(fc, []byte("null")) {
		return invalid("message uses the legacy function_call field")
	}
	var content, refusal string
	if m.Content != nil {
		content = *m.Content
	}
	if m.Refusal != nil {
		refusal = *m.Refusal
	}
	if content != "" && refusal != "" {
		return invalid("message has both content and a refusal")
	}

	resp := model.Response{ID: c.ID, Output: make([]model.Output, 0, len(m.ToolCalls)+1)}
	switch {
	case content != "":
		resp.Output = append(resp.Output, model.Output{Kind: model.OutputText, Text: &content,
			Annotations: convertChatAnnotations(m.Annotations, content)})
	case refusal != "":
		resp.Output = append(resp.Output, model.Output{Kind: model.OutputRefusal, Text: &refusal})
	}
	for i, raw := range m.ToolCalls {
		out, err := convertChatToolCall(raw)
		if err != nil {
			return invalid("tool call %d: %s", i, err.Error())
		}
		resp.Output = append(resp.Output, out)
	}
	if len(resp.Output) == 0 {
		// A compatible server's "content": "" is an empty answer, not an error.
		empty := ""
		resp.Output = append(resp.Output, model.Output{Kind: model.OutputText, Text: &empty})
	}
	if u := c.Usage; u != nil {
		resp.Usage = &model.Usage{
			InputTokens:       u.PromptTokens,
			OutputTokens:      u.CompletionTokens,
			TotalTokens:       u.TotalTokens,
			CachedInputTokens: u.PromptTokensDetails.CachedTokens,
			ReasoningTokens:   u.CompletionTokensDetails.ReasoningTokens,
		}
	}
	return resp, nil
}

// convertChatToolCall maps one tool call. A call of type function, or
// without a type but with a function object, becomes a function call; any
// other type is returned under a prefixed kind so that the Run rejects it.
func convertChatToolCall(raw json.RawMessage) (model.Output, error) {
	var tc struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function *struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &tc); err != nil {
		return model.Output{}, fmt.Errorf("tool call is malformed")
	}
	if tc.Type == "function" || (tc.Type == "" && tc.Function != nil) {
		if tc.Function == nil {
			return model.Output{}, fmt.Errorf("function call has no function")
		}
		args := tc.Function.Arguments
		if args == "" {
			args = "{}"
		}
		call := items.FunctionCall{ID: tc.ID, Name: tc.Function.Name, Arguments: json.RawMessage(args)}
		return model.Output{Kind: model.OutputFunctionCall, ToolCall: &call}, nil
	}
	if tc.Type == "" {
		return model.Output{}, fmt.Errorf("tool call has no type")
	}
	var b bytes.Buffer
	if err := json.Compact(&b, raw); err != nil {
		return model.Output{}, fmt.Errorf("tool call is malformed")
	}
	return model.Output{Kind: chatKindPrefix + tc.Type, Payload: b.Bytes()}, nil
}

// convertChatAnnotations maps the annotations of a message's content. Each
// entry is {"type": T, T: {...}}; the fields of the nested object are read
// as the Responses provider reads its flat ones, and the entry is kept as
// received. Nothing here fails: an entry that is not an object or has no
// type is skipped, and one that cannot be placed covers the whole text.
func convertChatAnnotations(raw json.RawMessage, text string) []items.Annotation {
	var entries []json.RawMessage
	if json.Unmarshal(raw, &entries) != nil {
		return nil
	}
	var out []partAnnotation
	for _, entry := range entries {
		var fields map[string]json.RawMessage
		if json.Unmarshal(entry, &fields) != nil || fields == nil {
			continue
		}
		typ := stringField(fields, "type")
		if typ == "" {
			continue
		}
		var inner map[string]json.RawMessage
		if json.Unmarshal(fields[typ], &inner) != nil || inner == nil {
			inner = fields
		}
		a := partAnnotation{Annotation: items.Annotation{Kind: items.AnnotationKind(typ), Provider: chatProviderName,
			Data: bytes.Clone(entry)}, whole: true}
		if typ == annotationURLCitation {
			a.Kind = items.AnnotationURLCitation
			a.URL, a.Title = stringField(inner, "url"), stringField(inner, "title")
		}
		start, okStart := intField(inner, "start_index")
		end, okEnd := intField(inner, "end_index")
		if from, to, ok := byteSpan(text, start, end); okStart && okEnd && ok {
			a.whole = false
			a.Start, a.End = from, to
		}
		out = append(out, a)
	}
	return joinAnnotations(out, text)
}
