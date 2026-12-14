package openai

import (
	"bytes"
	"encoding/json"
	"strconv"
	"unicode/utf8"

	"github.com/gogol-ai/agents-go/items"
)

// Annotation types of the Responses API that the provider gives a meaning.
// Every other type is kept under its own name as the annotation's kind.
const (
	annotationURLCitation           = "url_citation"
	annotationFileCitation          = "file_citation"
	annotationContainerFileCitation = "container_file_citation"
)

// byteSpan converts the API's index range of text to a byte range. The API
// does not document the unit of its indices; they are read as Unicode code
// points with an exclusive end. It reports false when the range does not fit text.
func byteSpan(text string, start, end int) (from, to int, ok bool) {
	if start < 0 || end < start {
		return 0, 0, false
	}
	n, from, to := 0, -1, -1
	for i := range text {
		if n == start {
			from = i
		}
		if n == end {
			to = i
			break
		}
		n++
	}
	if from < 0 && n == start {
		from = len(text)
	}
	if to < 0 && n == end {
		to = len(text)
	}
	if from < 0 || to < 0 {
		return 0, 0, false
	}
	return from, to, true
}

// partAnnotation is an annotation of one text part before the parts are
// joined: its span is relative to the part unless whole is set.
type partAnnotation struct {
	items.Annotation
	// whole marks an annotation without a place in the text; it covers the
	// whole joined text.
	whole bool
}

// convertAnnotations maps the annotations of one text part. byteOffset and
// runeOffset are the length of the message text before this part: spans are
// shifted by the former, and the indices inside the kept raw objects by the
// latter, so that both refer to the joined text.
//
// Nothing here fails: an annotation is metadata, so an entry that is not an
// object or has no type is skipped, and one whose indices do not fit the
// text is kept without a place.
func convertAnnotations(raw json.RawMessage, text string, byteOffset, runeOffset int) []partAnnotation {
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
		a := partAnnotation{Annotation: items.Annotation{Kind: items.AnnotationKind(typ), Provider: providerName}}
		var indexKeys []string
		switch typ {
		case annotationURLCitation:
			a.Kind = items.AnnotationURLCitation
			a.URL, a.Title = stringField(fields, "url"), stringField(fields, "title")
			indexKeys = []string{"start_index", "end_index"}
		case annotationFileCitation:
			a.Kind = items.AnnotationFileCitation
			a.FileID, a.Filename = stringField(fields, "file_id"), stringField(fields, "filename")
			// A file citation has one index: where the citation belongs.
			indexKeys = []string{"index", "index"}
		case annotationContainerFileCitation:
			a.Kind = items.AnnotationFileCitation
			a.FileID, a.Filename = stringField(fields, "file_id"), stringField(fields, "filename")
			indexKeys = []string{"start_index", "end_index"}
		case "file_path":
			// Its index numbers the file; it is not a place in the text.
			a.FileID = stringField(fields, "file_id")
		default:
			if _, ok := fields["start_index"]; ok {
				indexKeys = []string{"start_index", "end_index"}
			}
		}
		a.whole = true
		if indexKeys != nil {
			start, okStart := intField(fields, indexKeys[0])
			end, okEnd := intField(fields, indexKeys[1])
			if from, to, ok := byteSpan(text, start, end); okStart && okEnd && ok {
				a.whole = false
				a.Start, a.End = byteOffset+from, byteOffset+to
				if runeOffset > 0 {
					fields[indexKeys[0]] = json.RawMessage(strconv.Itoa(start + runeOffset))
					fields[indexKeys[1]] = json.RawMessage(strconv.Itoa(end + runeOffset))
					if shifted, err := json.Marshal(fields); err == nil {
						entry = shifted
					}
				}
			}
		}
		a.Data = bytes.Clone(entry)
		out = append(out, a)
	}
	return out
}

// joinAnnotations gives annotations without a place the span of the whole
// joined text and returns them as SDK annotations, or nil when there are
// none.
func joinAnnotations(parts []partAnnotation, text string) []items.Annotation {
	if len(parts) == 0 {
		return nil
	}
	out := make([]items.Annotation, len(parts))
	for i, p := range parts {
		if p.whole {
			p.Start, p.End = 0, len(text)
		}
		out[i] = p.Annotation
	}
	return out
}

// wireAnnotations returns the annotations of an assistant item that this
// provider produced, as the raw objects it received. Annotations of another
// provider, or without raw data, are left out. The result is never nil: the
// API requires the field.
func wireAnnotations(as []items.Annotation) []any {
	out := []any{}
	for _, a := range as {
		if a.Provider == providerName && len(a.Data) > 0 {
			out = append(out, json.RawMessage(a.Data))
		}
	}
	return out
}

func stringField(fields map[string]json.RawMessage, key string) string {
	var s string
	if json.Unmarshal(fields[key], &s) != nil {
		return ""
	}
	return s
}

func intField(fields map[string]json.RawMessage, key string) (int, bool) {
	raw, ok := fields[key]
	if !ok {
		return 0, false
	}
	var n *int
	if json.Unmarshal(raw, &n) != nil || n == nil {
		return 0, false
	}
	return *n, true
}

// runeLen is the length of s in the unit of the API's indices.
func runeLen(s string) int { return utf8.RuneCountInString(s) }
