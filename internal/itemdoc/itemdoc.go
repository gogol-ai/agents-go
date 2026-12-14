// Package itemdoc is the wire form of conversation items: the JSON
// documents that Sessions and run states serialize, and the conversion to and
// from [items.Item]. It is an implementation detail shared by the session
// codec and the run-state format; the JSON tags are part of the stored
// formats.
package itemdoc

import (
	"encoding/json"

	"github.com/gogol-ai/agents-go/items"
)

// The item doc types are the wire form of conversation items. Their JSON
// tags are part of the stored Session and RunState formats.
type (
	// Doc is the wire form of one [items.Item].
	Doc struct {
		Kind        string          `json:"kind"`
		ID          string          `json:"id,omitempty"`
		Text        string          `json:"text,omitempty"`
		Content     []partDoc       `json:"content,omitempty"`
		HasContent  bool            `json:"has_content,omitempty"`
		Annotations []annotationDoc `json:"annotations,omitempty"`
		ToolCall    *CallDoc        `json:"tool_call,omitempty"`
		ToolResult  *resultDoc      `json:"tool_result,omitempty"`
		Reasoning   *reasoningDoc   `json:"reasoning,omitempty"`
		Provider    *providerDoc    `json:"provider,omitempty"`
	}
	partDoc struct {
		Kind      string `json:"kind"`
		URL       string `json:"url,omitempty"`
		Data      []byte `json:"data,omitempty"`
		MediaType string `json:"media_type,omitempty"`
		FileID    string `json:"file_id,omitempty"`
		Filename  string `json:"filename,omitempty"`
		Detail    string `json:"detail,omitempty"`
	}
	annotationDoc struct {
		Kind     string          `json:"kind"`
		Start    int             `json:"start"`
		End      int             `json:"end"`
		URL      string          `json:"url,omitempty"`
		Title    string          `json:"title,omitempty"`
		FileID   string          `json:"file_id,omitempty"`
		Filename string          `json:"filename,omitempty"`
		Provider string          `json:"provider,omitempty"`
		Data     json.RawMessage `json:"data,omitempty"`
	}
	// CallDoc is the wire form of a [items.FunctionCall].
	CallDoc struct {
		ID        string          `json:"id"`
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Native    *nativeDoc      `json:"native,omitempty"`
	}
	nativeDoc struct {
		Provider string          `json:"provider"`
		Type     string          `json:"type"`
		Data     json.RawMessage `json:"data"`
	}
	resultDoc struct {
		CallID  string    `json:"call_id"`
		Output  string    `json:"output"`
		IsError bool      `json:"is_error,omitempty"`
		Content []partDoc `json:"content,omitempty"`
	}
	reasoningDoc struct {
		Summary  []string        `json:"summary,omitempty"`
		Provider string          `json:"provider,omitempty"`
		Data     json.RawMessage `json:"data,omitempty"`
	}
	providerDoc struct {
		Provider string          `json:"provider"`
		Type     string          `json:"type"`
		Data     json.RawMessage `json:"data"`
	}
)

// Encode returns the wire form of list. It does not validate the items; run
// [items.ShapeError] and the other checks first if they come from an untrusted
// source.
//
// The result shares memory with list: byte slices and JSON values (tool call
// arguments, native, provider, reasoning and annotation data, content part
// data) and reasoning summaries are not copied. Treat both sides as
// read-only while either is in use, or pass [items.Clone]d items to get an
// independent result.
func Encode(list []items.Item) []Doc {
	out := make([]Doc, len(list))
	for i, it := range list {
		d := Doc{Kind: string(it.Kind), ID: it.ID, Text: it.Text}
		if it.Content != nil {
			d.HasContent = true
			for _, p := range it.Content.Parts {
				d.Content = append(d.Content, toPartDoc(p))
			}
		}
		for _, a := range it.Annotations {
			d.Annotations = append(d.Annotations, annotationDoc{Kind: string(a.Kind), Start: a.Start, End: a.End,
				URL: a.URL, Title: a.Title, FileID: a.FileID, Filename: a.Filename, Provider: a.Provider, Data: a.Data})
		}
		if c := it.ToolCall; c != nil {
			d.ToolCall = EncodeCall(*c)
		}
		if r := it.ToolResult; r != nil {
			d.ToolResult = &resultDoc{CallID: r.CallID, Output: r.Output, IsError: r.IsError, Content: partsToDocs(r.Content)}
		}
		if r := it.Reasoning; r != nil {
			d.Reasoning = &reasoningDoc{Summary: r.Summary, Provider: r.Provider, Data: r.Data}
		}
		if p := it.Provider; p != nil {
			d.Provider = &providerDoc{Provider: p.Provider, Type: p.Type, Data: p.Data}
		}
		out[i] = d
	}
	return out
}

// Decode returns the items for docs, the inverse of [Encode] for valid
// items. It does not validate docs and does not guarantee that the returned
// items are valid: for example, Content is ignored unless HasContent is set.
// Check the result with [items.ShapeError] before relying on it.
//
// Like Encode, it shares byte slices and JSON values with docs. Use [items.Clone]
// on the result to detach it from docs.
func Decode(docs []Doc) []items.Item {
	out := make([]items.Item, len(docs))
	for i, d := range docs {
		it := items.Item{Kind: items.Kind(d.Kind), ID: d.ID, Text: d.Text}
		if d.HasContent {
			it.Content = &items.UserContent{}
			for _, p := range d.Content {
				it.Content.Parts = append(it.Content.Parts, fromPartDoc(p))
			}
		}
		for _, a := range d.Annotations {
			it.Annotations = append(it.Annotations, items.Annotation{Kind: items.AnnotationKind(a.Kind), Start: a.Start, End: a.End,
				URL: a.URL, Title: a.Title, FileID: a.FileID, Filename: a.Filename, Provider: a.Provider, Data: a.Data})
		}
		if c := d.ToolCall; c != nil {
			call := DecodeCall(*c)
			it.ToolCall = &call
		}
		if r := d.ToolResult; r != nil {
			it.ToolResult = &items.FunctionResult{CallID: r.CallID, Output: r.Output, IsError: r.IsError, Content: docsToParts(r.Content)}
		}
		if r := d.Reasoning; r != nil {
			it.Reasoning = &items.Reasoning{Summary: r.Summary, Provider: r.Provider, Data: r.Data}
		}
		if p := d.Provider; p != nil {
			it.Provider = &items.ProviderItem{Provider: p.Provider, Type: p.Type, Data: p.Data}
		}
		out[i] = it
	}
	return out
}

func toPartDoc(p items.ContentPart) partDoc {
	return partDoc{Kind: string(p.Kind), URL: p.URL, Data: p.Data,
		MediaType: p.MediaType, FileID: p.FileID, Filename: p.Filename, Detail: string(p.Detail)}
}

func fromPartDoc(p partDoc) items.ContentPart {
	return items.ContentPart{Kind: items.ContentPartKind(p.Kind), URL: p.URL, Data: p.Data,
		MediaType: p.MediaType, FileID: p.FileID, Filename: p.Filename, Detail: items.ImageDetail(p.Detail)}
}

func partsToDocs(c *items.UserContent) []partDoc {
	if c == nil {
		return nil
	}
	out := make([]partDoc, 0, len(c.Parts))
	for _, p := range c.Parts {
		out = append(out, toPartDoc(p))
	}
	return out
}

func docsToParts(docs []partDoc) *items.UserContent {
	if docs == nil {
		return nil
	}
	c := &items.UserContent{Parts: make([]items.ContentPart, 0, len(docs))}
	for _, p := range docs {
		c.Parts = append(c.Parts, fromPartDoc(p))
	}
	return c
}

// EncodeCall returns the wire form of c, sharing its byte slices as
// [Encode] does.
func EncodeCall(c items.FunctionCall) *CallDoc {
	d := &CallDoc{ID: c.ID, Name: c.Name, Arguments: c.Arguments}
	if n := c.Native; n != nil {
		d.Native = &nativeDoc{Provider: n.Provider, Type: n.Type, Data: n.Data}
	}
	return d
}

// DecodeCall returns the call for d, sharing its byte slices as [Decode]
// does.
func DecodeCall(d CallDoc) items.FunctionCall {
	c := items.FunctionCall{ID: d.ID, Name: d.Name, Arguments: d.Arguments}
	if n := d.Native; n != nil {
		c.Native = &items.NativeCall{Provider: n.Provider, Type: n.Type, Data: n.Data}
	}
	return c
}
