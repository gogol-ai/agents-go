package openai_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/localtools/shell"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/openai"
	"github.com/gogol-ai/agents-go/runner"
)

// fakeAPI stands in for the Responses API so that the examples run offline.
// Real code uses the default base URL and an API key instead.
func fakeAPI() *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Accept") == "text/event-stream" {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"Hello\"}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\" from the stream.\"}\n\n")
			_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_2","status":"completed","output":[{"type":"message","id":"msg_2","role":"assistant","content":[{"type":"output_text","text":"Hello from the stream.","annotations":[]}]}]}}`+"\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"id":"resp_1","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Hello!","annotations":[]}]}],"usage":{"input_tokens":9,"output_tokens":2,"total_tokens":11}}`)
	}))
}

func ExampleNewResponsesProvider() {
	api := fakeAPI()
	defer api.Close()

	// With the real API: openai.NewResponsesProvider(openai.WithAPIKey(os.Getenv("OPENAI_API_KEY"))).
	provider, err := openai.NewResponsesProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("gpt-5-mini"), agent.WithInstructions("Be brief."))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Say hello."))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput, result.Usage.TotalTokens)
	// Output: Hello! 11
}

func ExampleResponsesProvider_GenerateStream() {
	api := fakeAPI()
	defer api.Close()

	provider, err := openai.NewResponsesProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("gpt-5-mini"))
	if err != nil {
		log.Fatal(err)
	}
	stream, err := r.RunStreamed(context.Background(), ag, items.UserMessage("Say hello."))
	if err != nil {
		log.Fatal(err)
	}
	for ev := range stream.Events() {
		if e, ok := ev.(runner.RawModelEvent); ok {
			fmt.Printf("delta %q\n", e.Event.Delta)
		}
	}
	result, err := stream.Result()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	// Output:
	// delta "Hello"
	// delta " from the stream."
	// Hello from the stream.
}

func ExampleSettings_Apply() {
	// Runner-wide defaults: low reasoning effort, no stored responses, so
	// encrypted reasoning is requested for replay.
	defaults := openai.Settings{
		ReasoningEffort: openai.ReasoningEffortLow,
		Store:           model.Ptr(false),
		Include:         []string{openai.IncludeReasoningEncryptedContent},
	}.Apply(model.Settings{MaxOutputTokens: model.Ptr(2000)})

	// An Agent overrides only verbosity; the other settings still apply.
	agentSettings := openai.Settings{Verbosity: openai.VerbosityLow}.Apply(model.Settings{})

	fmt.Println(len(defaults.Extra), *defaults.MaxOutputTokens, string(agentSettings.Extra[openai.KeyVerbosity]))
	// Output: 3 2000 "low"
}

func ExampleNewResponsesProvider_images() {
	api := fakeAPI()
	defer api.Close()

	provider, err := openai.NewResponsesProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("gpt-5-mini"))
	if err != nil {
		log.Fatal(err)
	}
	// Sent as input_text followed by input_image.
	msg := items.UserMessage("What is in this picture?",
		items.ImageURL("https://example.com/photo.jpg").WithDetail(items.DetailLow))
	result, err := r.Run(context.Background(), ag, msg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	// Output: Hello!
}

func ExampleResponsesProvider_SupportsResponseChaining() {
	// A stand-in API that answers with the previous_response_id it received.
	n := 0
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Previous string `json:"previous_response_id"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		n++
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"resp_%d","status":"completed","output":[{"type":"message","id":"msg_%d","role":"assistant","content":[{"type":"output_text","text":"previous=%s","annotations":[]}]}]}`, n, n, body.Previous)
	}))
	defer api.Close()

	provider, err := openai.NewResponsesProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	rn, err := runner.New(runner.WithProvider(provider), runner.WithResponseChaining())
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("gpt-5-mini"))
	if err != nil {
		log.Fatal(err)
	}
	first, err := rn.Run(context.Background(), ag, items.UserMessage("Hi"))
	if err != nil {
		log.Fatal(err)
	}
	msg := items.UserMessage("And then?")
	msg.PreviousResponseID = first.LastResponseID
	second, err := rn.Run(context.Background(), ag, msg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(first.FinalOutput, first.LastResponseID)
	fmt.Println(second.FinalOutput, second.LastResponseID)
	// Output:
	// previous= resp_1
	// previous=resp_1 resp_2
}

func ExampleWebSearchTool() {
	// A stand-in API that reports the tools it was offered and answers with
	// a completed search followed by the final message.
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Tools []json.RawMessage `json:"tools"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		for _, fnTool := range body.Tools {
			fmt.Println("offered:", string(fnTool))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"id":"resp_1","status":"completed","output":[
			{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"latest go release"}},
			{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Go 1.24 (go.dev).",
				"annotations":[{"type":"url_citation","start_index":8,"end_index":16,"url":"https://go.dev/doc/go1.24","title":"Go 1.24 Release Notes"}]}]}]}`)
	}))
	defer api.Close()

	provider, err := openai.NewResponsesProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	rn, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}
	search, err := openai.WebSearchTool(openai.WebSearch{
		SearchContextSize: openai.SearchContextLow,
		AllowedDomains:    []string{"go.dev"},
	})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Researcher",
		agent.WithModel("gpt-5-mini"), agent.WithHostedTools(search))
	if err != nil {
		log.Fatal(err)
	}
	result, err := rn.Run(context.Background(), ag, items.UserMessage("What is the latest Go release?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)

	// The answer's citations are annotations of its text.
	for _, a := range result.FinalItem.Annotations {
		fmt.Printf("%s cites %s (%s)\n", result.FinalOutput[a.Start:a.End], a.URL, a.Title)
	}

	// Tools the application would have to run cannot be declared.
	_, err = openai.HostedTool("shell", nil)
	fmt.Println(err)
	// Output:
	// offered: {"filters":{"allowed_domains":["go.dev"]},"search_context_size":"low","type":"web_search"}
	// Go 1.24 (go.dev).
	// (go.dev) cites https://go.dev/doc/go1.24 (Go 1.24 Release Notes)
	// openai: invalid request: hosted tool "shell": type cannot be declared
}

// An apply_patch tool the model sees in the Responses API's native form.
// Calls need approval by default; other providers get a function tool.
func ExampleApplyPatchTool() {
	dir, _ := os.MkdirTemp("", "workspace")
	defer func() { _ = os.RemoveAll(dir) }()
	fnTool, err := openai.ApplyPatchTool(dir)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ag, _ := agent.New("editor", agent.WithModel("gpt-5"), agent.WithTools(fnTool))
	fmt.Println(ag.Name())
	// Output:
	// editor
}

// A shell tool the model sees in the Responses API's native shell form. It
// is not a sandbox; calls need approval by default.
func ExampleShellTool() {
	dir, _ := os.MkdirTemp("", "workspace")
	defer func() { _ = os.RemoveAll(dir) }()
	fnTool, err := openai.ShellTool(dir, shell.WithDenyCommands("sudo"))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ag, _ := agent.New("dev", agent.WithModel("gpt-5"), agent.WithTools(fnTool))
	fmt.Println(ag.Name())
	// Output:
	// dev
}

// A tool with free-form text input, constrained to a regular expression: the
// model sees it in the Responses API's native custom form, and the handler
// still validates what it gets.
func ExampleCustomTool() {
	fnTool, err := openai.CustomTool("sql", "Runs a read-only SQL query.",
		func(ctx context.Context, query string) (string, error) {
			return "1 row", nil
		}, openai.CustomRegex(`^SELECT .*;$`))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	ag, _ := agent.New("analyst", agent.WithModel("gpt-5"), agent.WithTools(fnTool))
	fmt.Println(ag.Name(), fnTool.Name())
	// Output:
	// analyst sql
}
