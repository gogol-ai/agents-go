package openai

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// TestLive calls the real API. It runs only with OPENAI_AGENTS_LIVE=1 and
// OPENAI_API_KEY set; OPENAI_AGENTS_LIVE_MODEL overrides the model.
func TestLive(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	p, err := NewResponsesProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithInstructions("Answer with one word."))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	res, err := r.Run(ctx, ag, items.UserMessage("What color is the sky on a clear day?"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(res.FinalOutput) == "" || res.Usage.TotalTokens == 0 {
		t.Fatalf("plain call: %q, usage %+v", res.FinalOutput, res.Usage)
	}

	stream, err := r.RunStreamed(ctx, ag, items.UserMessage("What color is grass?"))
	if err != nil {
		t.Fatal(err)
	}
	deltas := 0
	for ev := range stream.Events() {
		if _, ok := ev.(runner.RawModelEvent); ok {
			deltas++
		}
	}
	sres, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	if deltas == 0 || strings.TrimSpace(sres.FinalOutput) == "" {
		t.Fatalf("streamed call: %d deltas, %q", deltas, sres.FinalOutput)
	}
}

// TestLiveImage sends an inline image to the real API, under the same
// environment gate as TestLive. The image is generated, so the test needs no
// host besides the API.
func TestLiveImage(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	img := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for x := range 64 {
		for y := range 64 {
			img.Set(x, y, color.RGBA{R: 255, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	p, err := NewResponsesProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithInstructions("Answer with one lowercase word."))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	res, err := r.Run(ctx, ag, items.UserMessage("What color is this image?",
		items.ImageData("image/png", buf.Bytes()).WithDetail(items.DetailLow)))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(res.FinalOutput), "red") {
		t.Fatalf("image call: %q", res.FinalOutput)
	}
}

// TestLiveChaining continues a conversation through previous_response_id on
// the real API, under the same environment gate as TestLive.
func TestLiveChaining(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	p, err := NewResponsesProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p), runner.WithResponseChaining())
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Live", agent.WithModel(modelName), agent.WithInstructions("Answer with one lowercase word."))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	first, err := r.Run(ctx, ag, items.UserMessage("Remember the word: pineapple. Reply ok."))
	if err != nil {
		t.Fatal(err)
	}
	if first.LastResponseID == "" {
		t.Fatal("no response ID")
	}
	msg := items.UserMessage("Which word did I ask you to remember?")
	msg.PreviousResponseID = first.LastResponseID
	second, err := r.Run(ctx, ag, msg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(second.FinalOutput), "pineapple") {
		t.Fatalf("chained call: %q", second.FinalOutput)
	}
}

// TestLiveHostedWebSearch runs the hosted web search tool on the real API,
// under the same environment gate as TestLive, and then hands the
// conversation to an Agent that does not declare the tool, so the request
// replays a web_search_call item without its tool definition.
func TestLiveHostedWebSearch(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	p, err := NewResponsesProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	search, err := WebSearchTool(WebSearch{SearchContextSize: SearchContextLow})
	if err != nil {
		t.Fatal(err)
	}
	writer, err := agent.New("Writer", agent.WithModel(modelName),
		agent.WithInstructions("Summarize what the researcher found in one sentence."))
	if err != nil {
		t.Fatal(err)
	}
	settings := Settings{Include: []string{IncludeWebSearchSources}}.Apply(model.Settings{})
	researcher, err := agent.New("Researcher", agent.WithModel(modelName),
		agent.WithInstructions("Search the web for the answer, then transfer to the writer."),
		agent.WithHostedTools(search), agent.WithModelSettings(settings), agent.WithHandoffs(agent.HandoffTo(writer)))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	sess := session.NewMemory()
	res, err := r.Run(ctx, researcher, items.UserMessage("What is the latest stable Go release?"), runner.WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	hist, err := sess.Load(ctx)
	if err != nil {
		t.Fatal(err)
	}
	searches := 0
	for _, it := range hist.Items {
		if it.Kind == items.ItemProvider && it.Provider.Type == "web_search_call" {
			searches++
		}
	}
	if searches == 0 || strings.TrimSpace(res.FinalOutput) == "" {
		t.Fatalf("web search run: %d searches, last agent %q, output %q", searches, res.LastAgent.Name(), res.FinalOutput)
	}
	if res.LastAgent != writer {
		t.Logf("the model did not hand off; replay without the tool definition was not exercised")
	}
}

// TestLiveCitations checks the annotations of a real web search answer. The
// prompt asks for non-ASCII text so that the logged spans show whether the
// API counts its indices in code points, as byteSpan assumes: every
// selected text should be the citation marker the model wrote, not text
// shifted by the accented characters before it.
func TestLiveCitations(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	p, err := NewResponsesProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	search, err := WebSearchTool(WebSearch{SearchContextSize: SearchContextLow})
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("Chercheur", agent.WithModel(modelName),
		agent.WithInstructions("Cherche sur le web, puis réponds en français, en deux phrases, avec des accents et un émoji 🇫🇷 au début. Cite tes sources."),
		agent.WithHostedTools(search),
		agent.WithModelSettings(model.Settings{ToolChoice: model.ToolChoiceRequired}))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	sess := session.NewMemory()
	res, err := r.Run(ctx, ag, items.UserMessage("Quelle est la dernière version stable de Go ?"), runner.WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("answer: %s", res.FinalOutput)
	citations := 0
	for _, a := range res.FinalItem.Annotations {
		t.Logf("%s [%d:%d] %q url=%s raw=%s", a.Kind, a.Start, a.End, res.FinalOutput[a.Start:a.End], a.URL, a.Data)
		if a.Kind != items.AnnotationURLCitation {
			continue
		}
		citations++
		if a.URL == "" || a.Provider != "openai" || len(a.Data) == 0 {
			t.Errorf("incomplete citation: %+v", a)
		}
		if a.Start == 0 && a.End == len(res.FinalOutput) {
			t.Errorf("citation could not be placed: %s", a.Data)
		}
	}
	if citations == 0 {
		t.Fatal("the answer has no URL citation")
	}
	// The annotated answer is accepted back by the API.
	if _, err := r.Run(ctx, ag, items.UserMessage("Merci. Et la précédente ?"), runner.WithSession(sess)); err != nil {
		t.Fatalf("replaying annotations: %v", err)
	}
}

// TestLiveChat calls the real Chat Completions API under the same
// environment gate as TestLive: a text answer, a tool round trip, and a
// streamed answer with usage.
func TestLiveChat(t *testing.T) {
	if os.Getenv("OPENAI_AGENTS_LIVE") != "1" {
		t.Skip("set OPENAI_AGENTS_LIVE=1 and OPENAI_API_KEY to run against the real API")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Fatal("OPENAI_AGENTS_LIVE=1 needs OPENAI_API_KEY")
	}
	modelName := os.Getenv("OPENAI_AGENTS_LIVE_MODEL")
	if modelName == "" {
		modelName = "gpt-5-mini"
	}
	p, err := NewChatCompletionsProvider(WithAPIKey(key))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	plain, err := agent.New("Live", agent.WithModel(modelName), agent.WithInstructions("Answer with one word."))
	if err != nil {
		t.Fatal(err)
	}
	res, err := r.Run(ctx, plain, items.UserMessage("What color is the sky on a clear day?"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(res.FinalOutput) == "" || res.Usage.TotalTokens == 0 {
		t.Fatalf("plain call: %q, usage %+v", res.FinalOutput, res.Usage)
	}

	tools, calls := weatherAgent(t, agent.WithModel(modelName),
		agent.WithInstructions("Use get_weather to answer, then answer in one sentence."))
	res, err = r.Run(ctx, tools, items.UserMessage("What is the weather in Oslo?"))
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() == 0 || strings.TrimSpace(res.FinalOutput) == "" {
		t.Fatalf("tool round trip: %d calls, %q", calls.Load(), res.FinalOutput)
	}

	stream, err := r.RunStreamed(ctx, plain, items.UserMessage("What color is grass?"))
	if err != nil {
		t.Fatal(err)
	}
	deltas := 0
	for ev := range stream.Events() {
		if _, ok := ev.(runner.RawModelEvent); ok {
			deltas++
		}
	}
	sres, err := stream.Result()
	if err != nil {
		t.Fatal(err)
	}
	if deltas == 0 || strings.TrimSpace(sres.FinalOutput) == "" || sres.Usage.TotalTokens == 0 {
		t.Fatalf("streamed call: %d deltas, %q, usage %+v", deltas, sres.FinalOutput, sres.Usage)
	}
}
