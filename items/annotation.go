package items

import (
	"bytes"
	"encoding/json"
	"unicode/utf8"
)

// AnnotationKind identifies what an [Annotation] says about its text.
//
// The set of kinds is open: a provider may report kinds of its own, for
// which only the span and the raw Data are meaningful. An annotation is
// never executed and never changes how a Run proceeds. AnnotationKind is
// immutable.
type AnnotationKind string

// Annotation kinds the SDK defines.
const (
	// AnnotationURLCitation cites a web page; URL and Title describe it.
	AnnotationURLCitation AnnotationKind = "url_citation"
	// AnnotationFileCitation cites a file; FileID and Filename describe it.
	AnnotationFileCitation AnnotationKind = "file_citation"
)

// Annotation is a note a provider attached to model text, such as the
// citation of a source.
//
// Start and End select the part of the text the annotation applies to, in
// bytes, End exclusive, so that text[Start:End] is always a valid slice on
// character boundaries. Start == End marks a position, for example where a
// citation belongs. The span 0..len(text) means the annotation applies to
// the text as a whole, which is also what a provider reports when it cannot
// place an annotation.
//
// Only assistant text carries annotations: see model.Output.Annotations and
// [Item.Annotations].
//
// Data is shared by plain copies; [CloneAnnotations] copies it. Concurrency:
// not concurrent-safe (plain data). The zero value has no kind and is
// invalid.
//
// An invalid annotation in a loaded Session history fails with
// session.ErrInvalidHistory. No stream event reports a single annotation;
// annotations arrive with the completed item.
//
// Annotations never change how a Run proceeds: structured output validation,
// guardrails, and budgets see the text only, and the text result of an
// AgentTool carries none of the nested answer's annotations.
type Annotation struct {
	// Kind says what the annotation is. Required.
	Kind AnnotationKind
	// Start and End are byte offsets into the text, End exclusive, with
	// 0 <= Start <= End <= len(text), both on character boundaries.
	Start, End int
	// URL and Title describe a cited web page, when known.
	URL, Title string
	// FileID and Filename describe a cited file, when known.
	FileID, Filename string
	// Provider names the owner of Data, for example "openai". It is empty
	// exactly when Data is empty.
	Provider string
	// Data is the provider's own annotation as a JSON object, or empty. It
	// holds what the fields above do not, and is what the provider needs to
	// send the annotation back.
	Data json.RawMessage
}

// AnnotationsError returns why as is not a valid annotation list for text,
// or "" if it is. The reason never includes the text or annotation content.
// Nil and empty as are valid. It does not modify or keep its arguments.
func AnnotationsError(text string, as []Annotation) string {
	for _, a := range as {
		switch {
		case a.Kind == "":
			return "an annotation has no kind"
		case a.Start < 0 || a.End < a.Start || a.End > len(text):
			return "an annotation has a span outside its text"
		case !runeStart(text, a.Start) || !runeStart(text, a.End):
			return "an annotation has a span inside a character"
		case len(a.Data) == 0 && a.Provider != "":
			return "an annotation names a provider without data"
		case len(a.Data) > 0 && a.Provider == "":
			return "an annotation has data without a provider"
		case len(a.Data) > 0 && !IsJSONObject(a.Data):
			return "an annotation has data that is not a JSON object"
		}
	}
	return ""
}

// runeStart reports whether offset i of s, with 0 <= i <= len(s), does not
// fall inside a multi-byte character.
func runeStart(s string, i int) bool {
	return i == len(s) || utf8.RuneStart(s[i])
}

// CloneAnnotations returns an independent copy of as, including data bytes,
// or nil when as is empty. It does not modify as.
func CloneAnnotations(as []Annotation) []Annotation {
	if len(as) == 0 {
		return nil
	}
	out := make([]Annotation, len(as))
	for i, a := range as {
		a.Data = bytes.Clone(a.Data)
		out[i] = a
	}
	return out
}
