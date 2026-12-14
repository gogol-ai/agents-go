package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/gogol-ai/agents-go/model"
)

type chatChunk struct {
	ID      string `json:"id"`
	Choices []struct {
		Index        int       `json:"index"`
		Delta        chatDelta `json:"delta"`
		FinishReason *string   `json:"finish_reason"`
	} `json:"choices"`
	Usage *chatUsage `json:"usage"`
	Error *wireError `json:"error"`
}

type chatDelta struct {
	Content     *string           `json:"content"`
	Refusal     *string           `json:"refusal"`
	Annotations []json.RawMessage `json:"annotations"`
	ToolCalls   []struct {
		Index    int    `json:"index"`
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
}

// chatAccumulator assembles the first choice of a streamed completion. Each
// output's index is fixed by its first appearance in the stream, so the
// deltas and the completed response always agree.
type chatAccumulator struct {
	id          string
	content     strings.Builder
	refusal     strings.Builder
	annotations []json.RawMessage
	// messageIndex is the output index of the text or refusal, or -1 until
	// a non-empty fragment of either arrived.
	messageIndex int
	calls        []*chatStreamCall
	byIndex      map[int]*chatStreamCall
	outputs      int
	finish       *string
	usage        *chatUsage
}

type chatStreamCall struct {
	id, typ, name string
	args          strings.Builder
	outputIndex   int
}

func newChatAccumulator() *chatAccumulator {
	return &chatAccumulator{messageIndex: -1, byIndex: map[int]*chatStreamCall{}}
}

// add takes one chunk and returns the deltas it carries, in order.
func (a *chatAccumulator) add(c chatChunk) []model.StreamEvent {
	if c.ID != "" && a.id == "" {
		a.id = c.ID
	}
	if c.Usage != nil {
		a.usage = c.Usage
	}
	var events []model.StreamEvent
	for _, ch := range c.Choices {
		if ch.Index != 0 {
			continue
		}
		d := ch.Delta
		if d.Content != nil && *d.Content != "" {
			a.placeMessage()
			a.content.WriteString(*d.Content)
			events = append(events, model.StreamEvent{Kind: model.StreamTextDelta,
				OutputIndex: a.messageIndex, Delta: *d.Content})
		}
		if d.Refusal != nil && *d.Refusal != "" {
			// Collected, not forwarded: a refusal ends the Run with an error.
			a.placeMessage()
			a.refusal.WriteString(*d.Refusal)
		}
		a.annotations = append(a.annotations, d.Annotations...)
		for _, tc := range d.ToolCalls {
			call := a.byIndex[tc.Index]
			// Some compatible servers omit the index (it decodes as 0) on
			// parallel calls; a different call ID then starts a new call.
			if call != nil && tc.ID != "" && call.id != "" && tc.ID != call.id {
				call = nil
			}
			if call == nil {
				call = &chatStreamCall{outputIndex: a.outputs}
				a.outputs++
				a.byIndex[tc.Index] = call
				a.calls = append(a.calls, call)
			}
			if call.id == "" {
				call.id = tc.ID
			}
			if call.typ == "" {
				call.typ = tc.Type
			}
			if call.name == "" {
				call.name = tc.Function.Name
			}
			if tc.Function.Arguments != "" {
				call.args.WriteString(tc.Function.Arguments)
				events = append(events, model.StreamEvent{Kind: model.StreamFunctionCallArgumentsDelta,
					OutputIndex: call.outputIndex, Delta: tc.Function.Arguments, CallID: call.id})
			}
		}
		if ch.FinishReason != nil && *ch.FinishReason != "" {
			r := *ch.FinishReason
			a.finish = &r
		}
	}
	return events
}

func (a *chatAccumulator) placeMessage() {
	if a.messageIndex < 0 {
		a.messageIndex = a.outputs
		a.outputs++
	}
}

// response converts the assembled choice by the mapping of complete
// responses, then moves the text or refusal output to the place of its
// first appearance.
func (a *chatAccumulator) response() (model.Response, error) {
	msg := chatResponseMessage{}
	if a.content.Len() > 0 {
		s := a.content.String()
		msg.Content = &s
	}
	if a.refusal.Len() > 0 {
		s := a.refusal.String()
		msg.Refusal = &s
	}
	if len(a.annotations) > 0 {
		raw, err := json.Marshal(a.annotations)
		if err == nil {
			msg.Annotations = raw
		}
	}
	for _, c := range a.calls {
		tc := map[string]any{"id": c.id, "function": map[string]string{"name": c.name, "arguments": c.args.String()}}
		if c.typ != "" {
			tc["type"] = c.typ
		}
		raw, err := json.Marshal(tc)
		if err != nil {
			return model.Response{}, fmt.Errorf("openai: %w: tool call cannot be assembled", ErrInvalidResponse)
		}
		msg.ToolCalls = append(msg.ToolCalls, raw)
	}
	resp, err := convertChat(chatCompletion{ID: a.id, Choices: []chatChoice{{Message: msg, FinishReason: a.finish}}, Usage: a.usage})
	if err != nil {
		return model.Response{}, err
	}
	// convertChat puts the text or refusal first; in the stream it may have
	// come after calls.
	if a.messageIndex > 0 && len(resp.Output) == len(a.calls)+1 {
		first := resp.Output[0]
		copy(resp.Output, resp.Output[1:a.messageIndex+1])
		resp.Output[a.messageIndex] = first
	}
	return resp, nil
}

// streamChat maps the chunks of a streamed completion and yields its
// deltas, then one completed event. The stream is complete once a finish
// reason arrived and the body ended, by [DONE] or at its end; reading goes
// on after the finish reason because the usage chunk follows it.
func streamChat(body io.Reader, requestID string, yield func(model.StreamEvent, error) bool) {
	fail := func(err error) { yield(model.StreamEvent{}, err) }
	acc := newChatAccumulator()
	// complete ends a stream whose body ended.
	complete := func() {
		if acc.finish == nil {
			fail(fmt.Errorf("openai: %w: stream ended before a finish reason", ErrInvalidResponse))
			return
		}
		resp, err := acc.response()
		if err != nil {
			fail(err)
			return
		}
		yield(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}, nil)
	}
	rd := newSSEReader(body, maxEventBytes)
	for {
		data, err := rd.next()
		switch {
		case errors.Is(err, io.EOF):
			complete()
			return
		case errors.Is(err, errEventTooLarge):
			fail(fmt.Errorf("openai: %w: stream event exceeds %d bytes", ErrInvalidResponse, maxEventBytes))
			return
		case err != nil:
			fail(fmt.Errorf("openai: reading stream: %w", err))
			return
		}
		if bytes.Equal(bytes.TrimSpace(data), []byte("[DONE]")) {
			complete()
			return
		}
		var c chatChunk
		if err := json.Unmarshal(data, &c); err != nil {
			fail(fmt.Errorf("openai: %w: stream chunk is not a JSON object", ErrInvalidResponse))
			return
		}
		if c.Error != nil {
			fail(c.Error.apiError(0, requestID))
			return
		}
		for _, ev := range acc.add(c) {
			if !yield(ev, nil) {
				return
			}
		}
	}
}
