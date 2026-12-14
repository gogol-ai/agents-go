package items

import (
	"strings"
	"testing"
)

const secretMarker = "SECRET-MARKER"

// cite returns a URL citation of text[start:end] with raw provider data.
func cite(start, end int) Annotation {
	return Annotation{Kind: AnnotationURLCitation, Start: start, End: end, URL: "https://go.dev", Title: "Go",
		Provider: "test", Data: []byte(`{"type":"url_citation","n":1}`)}
}

// --- 1.1 value ---

func TestAnnotationsError(t *testing.T) {
	const text = "né (go.dev)" // 'é' is two bytes
	valid := map[string][]Annotation{
		"none":           nil,
		"url citation":   {cite(4, len(text))},
		"position":       {{Kind: AnnotationFileCitation, Start: len(text), End: len(text), FileID: "f"}},
		"whole text":     {{Kind: AnnotationFileCitation, Start: 0, End: len(text)}},
		"provider kind":  {{Kind: "file_path", End: len(text)}},
		"after the rune": {cite(3, 3)},
	}
	for name, as := range valid {
		if reason := AnnotationsError(text, as); reason != "" {
			t.Errorf("%s: %s", name, reason)
		}
	}
	invalid := map[string]Annotation{
		"empty kind":            {Start: 0, End: 1},
		"negative":              {Kind: "k", Start: -1, End: 1},
		"reversed":              {Kind: "k", Start: 3, End: 1},
		"beyond the text":       {Kind: "k", Start: 0, End: len(text) + 1},
		"start inside a rune":   {Kind: "k", Start: 2, End: 4},
		"end inside a rune":     {Kind: "k", Start: 0, End: 2},
		"array data":            {Kind: "k", Provider: "p", Data: []byte(`["` + secretMarker + `"]`)},
		"scalar data":           {Kind: "k", Provider: "p", Data: []byte(`1`)},
		"data without provider": {Kind: "k", Data: []byte(`{"a":"` + secretMarker + `"}`)},
		"provider without data": {Kind: "k", Provider: "p"},
	}
	for name, a := range invalid {
		reason := AnnotationsError(text, []Annotation{cite(0, 1), a})
		if reason == "" {
			t.Errorf("%s: accepted", name)
		}
		if strings.Contains(reason, secretMarker) || strings.Contains(reason, "go.dev") {
			t.Errorf("%s: reason quotes content: %s", name, reason)
		}
	}
}

func TestCloneAnnotations(t *testing.T) {
	if CloneAnnotations(nil) != nil || CloneAnnotations([]Annotation{}) != nil {
		t.Fatal("an empty list must clone to nil")
	}
	orig := []Annotation{cite(0, 1)}
	c := CloneAnnotations(orig)
	c[0].Data[2] = 'X'
	c[0].URL = "changed"
	if string(orig[0].Data) != `{"type":"url_citation","n":1}` || orig[0].URL != "https://go.dev" {
		t.Fatalf("clone shares memory: %+v", orig[0])
	}
}
