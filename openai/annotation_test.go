package openai

import (
	"context"
	"encoding/json"
	"reflect"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

func TestByteSpan(t *testing.T) {
	// 'é' is two bytes, '日' three, '😀' four; each is one code point.
	const text = "aé日😀z"
	type span struct{ from, to int }
	valid := map[[2]int]span{
		{0, 0}: {0, 0},
		{0, 1}: {0, 1},
		{1, 2}: {1, 3},
		{2, 3}: {3, 6},
		{3, 4}: {6, 10},
		{4, 5}: {10, 11},
		{0, 5}: {0, 11},
		{5, 5}: {11, 11},
		{2, 2}: {3, 3},
	}
	for in, want := range valid {
		from, to, ok := byteSpan(text, in[0], in[1])
		if !ok || from != want.from || to != want.to {
			t.Errorf("byteSpan(%v) = %d, %d, %v; want %+v", in, from, to, ok, want)
		}
	}
	for _, in := range [][2]int{{-1, 2}, {3, 2}, {0, 6}, {6, 6}, {7, 9}} {
		if _, _, ok := byteSpan(text, in[0], in[1]); ok {
			t.Errorf("byteSpan(%v) accepted", in)
		}
	}
	if from, to, ok := byteSpan("", 0, 0); !ok || from != 0 || to != 0 {
		t.Errorf("empty text: %d, %d, %v", from, to, ok)
	}
}

// parseMessage maps a response holding one message with the given content.
func parseMessage(t *testing.T, content string) model.Output {
	t.Helper()
	resp, err := parseResponse([]byte(`{"id":"r","status":"completed","output":[{"type":"message","id":"m","role":"assistant","content":`+content+`}]}`), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	return resp.Output[0]
}

func TestAnnotationMapping(t *testing.T) {
	const (
		url       = `{"type":"url_citation","start_index":8,"end_index":14,"url":"https://go.dev","title":"Go"}`
		file      = `{"type":"file_citation","file_id":"file_1","filename":"a.pdf","index":7}`
		container = `{"type":"container_file_citation","container_id":"c_1","file_id":"file_2","filename":"out.csv","start_index":0,"end_index":2}`
		path      = `{"type":"file_path","file_id":"file_3","index":0}`
		unknown   = `{"type":"future_note","start_index":3,"end_index":7,"x":1}`
		bare      = `{"type":"future_flag"}`
	)
	// "né en " is seven bytes and six code points.
	const text = "né en 1912 source"
	out := parseMessage(t, `[{"type":"output_text","text":"`+text+`","annotations":[`+
		url+`,`+file+`,`+container+`,`+path+`,`+unknown+`,`+bare+`, 7, null, {"no":"type"}]}]`)
	want := []items.Annotation{
		{Kind: items.AnnotationURLCitation, Start: 9, End: 15, URL: "https://go.dev", Title: "Go", Provider: "openai", Data: json.RawMessage(url)},
		{Kind: items.AnnotationFileCitation, Start: 8, End: 8, FileID: "file_1", Filename: "a.pdf", Provider: "openai", Data: json.RawMessage(file)},
		{Kind: items.AnnotationFileCitation, Start: 0, End: 3, FileID: "file_2", Filename: "out.csv", Provider: "openai", Data: json.RawMessage(container)},
		{Kind: "file_path", Start: 0, End: len(text), FileID: "file_3", Provider: "openai", Data: json.RawMessage(path)},
		{Kind: "future_note", Start: 4, End: 8, Provider: "openai", Data: json.RawMessage(unknown)},
		{Kind: "future_flag", Start: 0, End: len(text), Provider: "openai", Data: json.RawMessage(bare)},
	}
	if *out.Text != text || !reflect.DeepEqual(out.Annotations, want) {
		t.Fatalf("annotations:\n got  %+v\n want %+v", out.Annotations, want)
	}
	if got := text[out.Annotations[0].Start:out.Annotations[0].End]; got != "12 sou" {
		t.Fatalf("url citation selects %q", got)
	}
}

func TestAnnotationsAbsent(t *testing.T) {
	for _, content := range []string{
		`[{"type":"output_text","text":"plain","annotations":[]}]`,
		`[{"type":"output_text","text":"plain"}]`,
		`[{"type":"output_text","text":"plain","annotations":null}]`,
		`[{"type":"output_text","text":"plain","annotations":{"not":"a list"}}]`,
	} {
		if out := parseMessage(t, content); out.Annotations != nil || *out.Text != "plain" {
			t.Errorf("%s: %+v", content, out)
		}
	}
}

func TestUnplaceableAnnotationsCoverTheText(t *testing.T) {
	const text = "short"
	for name, indices := range map[string]string{
		"end beyond text": `"start_index":0,"end_index":99`,
		"reversed":        `"start_index":4,"end_index":2`,
		"negative":        `"start_index":-1,"end_index":2`,
		"missing end":     `"start_index":1`,
		"missing both":    `"x":1`,
		"string index":    `"start_index":"1","end_index":"2"`,
		"fraction":        `"start_index":1.5,"end_index":2`,
		"null index":      `"start_index":null,"end_index":2`,
	} {
		raw := `{"type":"url_citation","url":"https://go.dev","title":"Go",` + indices + `}`
		out := parseMessage(t, `[{"type":"output_text","text":"`+text+`","annotations":[`+raw+`]}]`)
		want := []items.Annotation{{Kind: items.AnnotationURLCitation, Start: 0, End: len(text),
			URL: "https://go.dev", Title: "Go", Provider: "openai", Data: json.RawMessage(raw)}}
		if !reflect.DeepEqual(out.Annotations, want) {
			t.Errorf("%s: %+v", name, out.Annotations)
		}
	}
}

// twoParts is a message of two annotated text parts; the first holds
// non-ASCII text, so byte and index offsets differ.
const twoParts = `[
	{"type":"output_text","text":"né. ","annotations":[{"type":"url_citation","start_index":0,"end_index":2,"url":"https://a.example","title":"A"}]},
	{"type":"output_text","text":"Voir b.","annotations":[
		{"type":"url_citation","start_index":5,"end_index":6,"url":"https://b.example","title":"B"},
		{"type":"file_citation","file_id":"file_1","filename":"b.pdf","index":7},
		{"type":"file_path","file_id":"file_2","index":0},
		{"type":"url_citation","start_index":0,"end_index":50,"url":"https://c.example","title":"C"}]}
]`

func TestAnnotationsOfSeveralParts(t *testing.T) {
	out := parseMessage(t, twoParts)
	const text = "né. Voir b."
	if *out.Text != text || len(out.Annotations) != 5 {
		t.Fatalf("text %q, %d annotations", *out.Text, len(out.Annotations))
	}
	a := out.Annotations
	// The first part's raw object is kept as received.
	if string(a[0].Data) != `{"type":"url_citation","start_index":0,"end_index":2,"url":"https://a.example","title":"A"}` ||
		text[a[0].Start:a[0].End] != "né" {
		t.Fatalf("first part: %+v", a[0])
	}
	// Later parts: spans in bytes of the joined text, raw indices shifted
	// by the four code points before the part.
	if text[a[1].Start:a[1].End] != "b" {
		t.Fatalf("second part selects %q", text[a[1].Start:a[1].End])
	}
	assertJSON(t, a[1].Data, `{"type":"url_citation","start_index":9,"end_index":10,"url":"https://b.example","title":"B"}`)
	if a[2].Start != len(text) || a[2].End != len(text) {
		t.Fatalf("file citation position: %+v", a[2])
	}
	assertJSON(t, a[2].Data, `{"type":"file_citation","file_id":"file_1","filename":"b.pdf","index":11}`)
	// Without a place: the whole joined text, raw object untouched.
	for _, i := range []int{3, 4} {
		if a[i].Start != 0 || a[i].End != len(text) {
			t.Fatalf("annotation %d: %+v", i, a[i])
		}
	}
	if string(a[3].Data) != `{"type":"file_path","file_id":"file_2","index":0}` ||
		string(a[4].Data) != `{"type":"url_citation","start_index":0,"end_index":50,"url":"https://c.example","title":"C"}` {
		t.Fatalf("unplaced raw objects changed: %s %s", a[3].Data, a[4].Data)
	}

	// Replayed as one part, every index refers to the joined text.
	got := mustBuild(t, model.Request{Model: "m", Items: []items.Item{
		userItem("q"), {Kind: items.ItemAssistant, ID: "m", Text: *out.Text, Annotations: out.Annotations}}})
	var input []struct {
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(field(t, got, "input"), &input); err != nil {
		t.Fatal(err)
	}
	assertJSON(t, input[1].Content, `[{"type":"output_text","text":"né. Voir b.","annotations":[
		{"type":"url_citation","start_index":0,"end_index":2,"url":"https://a.example","title":"A"},
		{"type":"url_citation","start_index":9,"end_index":10,"url":"https://b.example","title":"B"},
		{"type":"file_citation","file_id":"file_1","filename":"b.pdf","index":11},
		{"type":"file_path","file_id":"file_2","index":0},
		{"type":"url_citation","start_index":0,"end_index":50,"url":"https://c.example","title":"C"}]}]`)
}

func TestAnnotationReplay(t *testing.T) {
	const first = `{ "url":"https://go.dev", "type":"url_citation","title":"Go","end_index":2,"start_index":0 }`
	const second = `{"type":"file_citation","file_id":"file_1","filename":"a.pdf","index":2}`
	list := []items.Item{
		userItem("q"),
		{Kind: items.ItemAssistant, ID: "msg_1", Text: "Go", Annotations: []items.Annotation{
			{Kind: items.AnnotationURLCitation, End: 2, URL: "https://go.dev", Provider: "openai", Data: json.RawMessage(first)},
			{Kind: items.AnnotationFileCitation, Start: 2, End: 2, Provider: "openai", Data: json.RawMessage(second)},
		}},
		{Kind: items.ItemAssistant, ID: "msg_2", Text: "Other", Annotations: []items.Annotation{
			{Kind: items.AnnotationURLCitation, End: 5, URL: "https://x.example", Provider: "other", Data: json.RawMessage(`{"a":1}`)},
			{Kind: items.AnnotationURLCitation, End: 5, URL: "https://y.example"},
		}},
		{Kind: items.ItemAssistant, ID: "msg_3", Text: "Plain"},
	}
	got := mustBuild(t, model.Request{Model: "m", Items: list})
	// Key order is kept: the objects are not rebuilt from their fields.
	const sent = `{"url":"https://go.dev","type":"url_citation","title":"Go","end_index":2,"start_index":0}`
	if as := replayedAnnotations(t, got, 1); len(as) != 2 || string(as[0]) != sent || string(as[1]) != second {
		t.Fatalf("replayed annotations = %s", as)
	}
	assertJSON(t, field(t, got, "input"), `[
		{"type":"message","role":"user","content":"q"},
		{"type":"message","role":"assistant","id":"msg_1","status":"completed","content":[{"type":"output_text","text":"Go","annotations":[`+first+`,`+second+`]}]},
		{"type":"message","role":"assistant","id":"msg_2","status":"completed","content":[{"type":"output_text","text":"Other","annotations":[]}]},
		{"type":"message","role":"assistant","id":"msg_3","status":"completed","content":[{"type":"output_text","text":"Plain","annotations":[]}]}
	]`)
}

func TestRunWithCitationsRoundTrip(t *testing.T) {
	srv, rec := serveJSON(t, "web_search.json", "text.json")
	p, _ := newTestProvider(t, srv)
	fnTool := mustHosted(t)(WebSearchTool(WebSearch{}))
	a, err := agent.New("Researcher", agent.WithModel("m"), agent.WithHostedTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	sess := session.NewMemory()
	first, err := r.Run(context.Background(), a, items.UserMessage("weather in oslo?"), runner.WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	const raw = `{"type": "url_citation", "start_index": 6, "end_index": 12, "url": "https://example.com", "title": "Oslo weather"}`
	want := items.Item{Kind: items.ItemAssistant, ID: "msg_w", Text: "It is sunny.", Annotations: []items.Annotation{{
		Kind: items.AnnotationURLCitation, Start: 6, End: 12, URL: "https://example.com", Title: "Oslo weather",
		Provider: "openai", Data: json.RawMessage(raw)}}}
	if first.FinalItem == nil || !reflect.DeepEqual(*first.FinalItem, want) {
		t.Fatalf("final item = %+v", first.FinalItem)
	}
	if c := first.FinalItem.Annotations[0]; first.FinalOutput[c.Start:c.End] != "sunny." {
		t.Fatalf("citation selects %q", first.FinalOutput[c.Start:c.End])
	}
	if _, err := r.Run(context.Background(), a, items.UserMessage("and tomorrow?"), runner.WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	const sent = `{"type":"url_citation","start_index":6,"end_index":12,"url":"https://example.com","title":"Oslo weather"}`
	if as := replayedAnnotations(t, rec.body(1), 2); len(as) != 1 || string(as[0]) != sent {
		t.Fatalf("replayed input = %s", field(t, rec.body(1), "input"))
	}
}

// replayedAnnotations returns the annotation objects of the first content
// part of input item i in a request body, as sent.
func replayedAnnotations(t *testing.T, body []byte, i int) []json.RawMessage {
	t.Helper()
	var input []struct {
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(field(t, body, "input"), &input); err != nil {
		t.Fatal(err)
	}
	var parts []struct {
		Annotations []json.RawMessage `json:"annotations"`
	}
	if err := json.Unmarshal(input[i].Content, &parts); err != nil || len(parts) != 1 {
		t.Fatalf("content of input item %d: %s (%v)", i, input[i].Content, err)
	}
	return parts[0].Annotations
}

func TestStreamTakesAnnotationsFromCompletedResponse(t *testing.T) {
	p, _, _ := sseServer(t, "stream_citation.sse", 0)
	evs, err := collect(t, p.GenerateStream(context.Background(), model.Request{Model: "m"}))
	if err != nil {
		t.Fatal(err)
	}
	// Two deltas and the completed response: the annotation event adds none.
	if len(evs) != 3 || evs[2].Kind != model.StreamCompleted {
		t.Fatalf("events %+v", evs)
	}
	as := evs[2].Response.Output[0].Annotations
	if len(as) != 1 || as[0].Kind != items.AnnotationURLCitation || as[0].URL != "https://example.com" || as[0].Start != 0 || as[0].End != 5 {
		t.Fatalf("annotations %+v", as)
	}
}
