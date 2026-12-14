package runner_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// memoryProvider is a deterministic fake model that answers with how many
// user messages it has seen in the conversation so far.
type memoryProvider struct{}

func (memoryProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	users := 0
	for _, it := range req.Items {
		if it.Kind == items.ItemUser {
			users++
		}
	}
	last := req.Items[len(req.Items)-1].Text
	text := fmt.Sprintf("message %d: %s", users, last)
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleWithSession() {
	r, err := runner.New(runner.WithProvider(memoryProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	sess := session.NewMemory() // one conversation
	for _, input := range []string{"Hello", "Do you remember me?"} {
		res, err := r.Run(ctx, ag, items.UserMessage(input), runner.WithSession(sess))
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(res.FinalOutput)
		// Continue with the Agent that answered, in case of a handoff.
		ag = res.LastAgent
	}

	history, err := sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("stored items:", len(history.Items), "version:", history.Version)
	// Output:
	// message 1: Hello
	// message 2: Do you remember me?
	// stored items: 4 version: 2
}

// A session limit bounds how much of a long conversation is sent to the
// model, and an input filter then chooses the history the Run starts from.
// Here the filter drops leading items until a user message, so the model
// never starts in the middle of a turn. The Session still stores everything.
func ExampleWithSessionInputFilter() {
	fromUserMessage := func(_ context.Context, in runner.SessionInputData) ([]items.Item, error) {
		for i, it := range in.History {
			if it.Kind == items.ItemUser {
				return in.History[i:], nil
			}
		}
		return nil, nil
	}
	r, err := runner.New(runner.WithProvider(memoryProvider{}),
		runner.WithSessionLimit(3), // the latest three stored items
		runner.WithSessionInputFilter(fromUserMessage))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	sess := session.NewMemory()
	for _, input := range []string{"One", "Two", "Three", "Four"} {
		res, err := r.Run(ctx, ag, items.UserMessage(input), runner.WithSession(sess))
		if err != nil {
			log.Fatal(err)
		}
		// The fake model reports how many user messages it was sent.
		fmt.Println(res.FinalOutput, "- started from", len(res.History())-2, "items")
	}

	history, err := sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("stored items:", len(history.Items))
	// Output:
	// message 1: One - started from 0 items
	// message 2: Two - started from 2 items
	// message 2: Three - started from 2 items
	// message 2: Four - started from 2 items
	// stored items: 8
}
