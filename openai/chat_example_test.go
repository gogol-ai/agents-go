package openai_test

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/openai"
	"github.com/gogol-ai/agents-go/runner"
)

// fakeChatAPI stands in for a Chat Completions server, such as a local
// model server, so that the examples run offline. It echoes the model name.
func fakeChatAPI() *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"id":"chatcmpl-1","choices":[{"index":0,"message":{"role":"assistant","content":"Hello from Chat Completions!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":5,"total_tokens":14}}`)
	}))
}

func ExampleNewChatCompletionsProvider() {
	api := fakeChatAPI()
	defer api.Close()

	// A compatible server needs no API key; for OpenAI itself pass
	// openai.WithAPIKey(os.Getenv("OPENAI_API_KEY")) and no base URL.
	provider, err := openai.NewChatCompletionsProvider(openai.WithBaseURL(api.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("llama-3.1-8b"), agent.WithInstructions("Be brief."))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("Say hello."))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput, result.Usage.TotalTokens)
	// Output: Hello from Chat Completions! 14
}

// A MultiProvider sends models with the "chat/" prefix to a Chat
// Completions server and every other model to the Responses API.
func ExampleChatCompletionsProvider_multiProvider() {
	responsesAPI, chatAPI := fakeAPI(), fakeChatAPI()
	defer responsesAPI.Close()
	defer chatAPI.Close()

	responses, err := openai.NewResponsesProvider(openai.WithBaseURL(responsesAPI.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	chat, err := openai.NewChatCompletionsProvider(openai.WithBaseURL(chatAPI.URL + "/v1"))
	if err != nil {
		log.Fatal(err)
	}
	multi, err := model.NewMultiProvider(model.WithRoute("chat", chat), model.WithDefaultRoute(responses))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(multi))
	if err != nil {
		log.Fatal(err)
	}
	for _, modelName := range []string{"chat/llama-3.1-8b", "gpt-5-mini"} {
		ag, err := agent.New("Assistant", agent.WithModel(modelName))
		if err != nil {
			log.Fatal(err)
		}
		result, err := r.Run(context.Background(), ag, items.UserMessage("Say hello."))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: %s\n", modelName, result.FinalOutput)
	}
	// Output:
	// chat/llama-3.1-8b: Hello from Chat Completions!
	// gpt-5-mini: Hello!
}
