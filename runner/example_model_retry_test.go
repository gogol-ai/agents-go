package runner_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// overloadedError is a provider error that reports itself retryable.
type overloadedError struct{}

func (overloadedError) Error() string   { return "service overloaded" }
func (overloadedError) Retryable() bool { return true }

// flakyProvider fails its first call and then answers.
type flakyProvider struct{ calls int }

func (p *flakyProvider) Generate(context.Context, model.Request) (model.Response, error) {
	p.calls++
	if p.calls == 1 {
		return model.Response{}, overloadedError{}
	}
	text := "Hello!"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func Example_modelRetry() {
	provider := &flakyProvider{}
	r, err := runner.New(runner.WithProvider(provider),
		runner.WithDefaultModelSettings(model.Settings{Retry: &model.Retry{
			MaxRetries:     3,
			InitialBackoff: 10 * time.Millisecond,
			MaxBackoff:     100 * time.Millisecond,
		}}))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"))
	if err != nil {
		log.Fatal(err)
	}
	res, err := r.Run(context.Background(), ag, items.UserMessage("Hi"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.FinalOutput, "after", provider.calls, "calls in", res.Turns, "turn")
	// Output:
	// Hello! after 2 calls in 1 turn
}
