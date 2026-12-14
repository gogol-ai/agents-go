package openai

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/gogol-ai/agents-go/model"
)

// maxEventBytes bounds one Server-Sent Event. Encrypted reasoning makes
// events large, so the reader does not use bufio.Scanner's small default.
const maxEventBytes = 64 << 20

var errEventTooLarge = errors.New("event too large")

// sseReader reads the data of Server-Sent Events. Only data fields matter:
// the Responses API puts the event type into the JSON payload.
type sseReader struct {
	r   *bufio.Reader
	max int
}

func newSSEReader(r io.Reader, limit int) *sseReader {
	return &sseReader{r: bufio.NewReaderSize(r, 64<<10), max: limit}
}

// readLine returns one line without its terminator. A final line without a
// terminator is returned with io.EOF.
func (s *sseReader) readLine(budget int) ([]byte, error) {
	var line []byte
	for {
		chunk, err := s.r.ReadSlice('\n')
		if len(line)+len(chunk) > budget+2 {
			return nil, errEventTooLarge
		}
		line = append(line, chunk...)
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		line = bytes.TrimSuffix(line, []byte("\n"))
		line = bytes.TrimSuffix(line, []byte("\r"))
		return line, err
	}
}

// next returns the data of the next event, with multiple data lines joined
// by "\n". It returns io.EOF at the end of the stream; an unterminated
// event at the end is discarded.
func (s *sseReader) next() ([]byte, error) {
	var data []byte
	seen := false
	for {
		line, err := s.readLine(s.max - len(data))
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		if errors.Is(err, io.EOF) && len(line) == 0 {
			return nil, io.EOF
		}
		switch {
		case len(line) == 0:
			if seen {
				return data, nil
			}
		case line[0] == ':':
		default:
			field, value, _ := bytes.Cut(line, []byte(":"))
			value = bytes.TrimPrefix(value, []byte(" "))
			if string(field) == "data" {
				if seen {
					data = append(data, '\n')
				}
				data = append(data, value...)
				seen = true
				if len(data) > s.max {
					return nil, errEventTooLarge
				}
			}
		}
		if errors.Is(err, io.EOF) {
			return nil, io.EOF
		}
	}
}

type wireStreamEvent struct {
	Type        string          `json:"type"`
	OutputIndex int             `json:"output_index"`
	Delta       string          `json:"delta"`
	Item        json.RawMessage `json:"item"`
	Response    json.RawMessage `json:"response"`
	// An error event carries its fields at the top level or in "error".
	Error *wireError `json:"error"`
	wireError
}

// handledStreamEvents are the event types streamEvents decodes.
var handledStreamEvents = map[string]bool{
	"response.output_item.added": true, "response.output_text.delta": true,
	"response.function_call_arguments.delta": true, "response.reasoning_summary_text.delta": true,
	"response.completed": true, "response.incomplete": true, "response.failed": true, "error": true,
}

// streamEvents maps the events of a streamed response for a request that
// declared the tools in natives (native form type to tool name) and yields
// them. It returns after the completed event, after an error, or when yield
// returns false.
func streamEvents(body io.Reader, requestID string, natives map[string]string, yield func(model.StreamEvent, error) bool) {
	fail := func(err error) { yield(model.StreamEvent{}, err) }
	rd := newSSEReader(body, maxEventBytes)
	callIDs := map[int]string{}
	for {
		data, err := rd.next()
		switch {
		case errors.Is(err, io.EOF):
			fail(fmt.Errorf("openai: %w: stream ended before the response completed", ErrInvalidResponse))
			return
		case errors.Is(err, errEventTooLarge):
			fail(fmt.Errorf("openai: %w: stream event exceeds %d bytes", ErrInvalidResponse, maxEventBytes))
			return
		case err != nil:
			fail(fmt.Errorf("openai: reading stream: %w", err))
			return
		}
		if bytes.Equal(bytes.TrimSpace(data), []byte("[DONE]")) {
			continue
		}
		// The type first: events this provider does not handle are skipped
		// whatever shape their other fields have.
		var head struct {
			Type string `json:"type"`
		}
		if err := json.Unmarshal(data, &head); err != nil {
			fail(fmt.Errorf("openai: %w: stream event is not a JSON object", ErrInvalidResponse))
			return
		}
		if !handledStreamEvents[head.Type] {
			continue
		}
		var ev wireStreamEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			fail(fmt.Errorf("openai: %w: malformed %s stream event", ErrInvalidResponse, truncate(head.Type, maxInError)))
			return
		}
		var out model.StreamEvent
		switch ev.Type {
		case "response.output_item.added":
			var item struct {
				Type   string `json:"type"`
				CallID string `json:"call_id"`
			}
			if json.Unmarshal(ev.Item, &item) == nil && item.Type == "function_call" {
				callIDs[ev.OutputIndex] = item.CallID
			}
			continue
		case "response.output_text.delta":
			out = model.StreamEvent{Kind: model.StreamTextDelta, OutputIndex: ev.OutputIndex, Delta: ev.Delta}
		case "response.function_call_arguments.delta":
			out = model.StreamEvent{Kind: model.StreamFunctionCallArgumentsDelta, OutputIndex: ev.OutputIndex,
				Delta: ev.Delta, CallID: callIDs[ev.OutputIndex]}
		case "response.reasoning_summary_text.delta":
			out = model.StreamEvent{Kind: model.StreamReasoningSummaryDelta, OutputIndex: ev.OutputIndex, Delta: ev.Delta}
		case "response.completed", "response.incomplete", "response.failed":
			var w wireResponse
			if err := json.Unmarshal(ev.Response, &w); err != nil {
				fail(fmt.Errorf("openai: %w: %s event has no response object", ErrInvalidResponse, ev.Type))
				return
			}
			if ev.Type == "response.incomplete" && w.Status == "" {
				w.Status = "incomplete"
			}
			if ev.Type == "response.failed" && w.Status == "" {
				w.Status = "failed"
			}
			resp, err := convertResponse(w, requestID, natives)
			if err != nil {
				fail(err)
				return
			}
			if ev.Type != "response.completed" {
				fail(fmt.Errorf("openai: %w: %s event with status %q", ErrInvalidResponse, ev.Type, truncate(w.Status, maxInError)))
				return
			}
			yield(model.StreamEvent{Kind: model.StreamCompleted, Response: &resp}, nil)
			return
		case "error":
			if ev.Error != nil {
				fail(ev.Error.apiError(0, requestID))
				return
			}
			fail(ev.apiError(0, requestID))
			return
		default:
			continue
		}
		if !yield(out, nil) {
			return
		}
	}
}
