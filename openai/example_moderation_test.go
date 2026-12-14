package openai_test

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/openai"
	"github.com/gogol-ai/agents-go/runner"
)

// textProvider answers every request with the same text.
type textProvider string

func (p textProvider) Generate(context.Context, model.Request) (model.Response, error) {
	s := string(p)
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}}}, nil
}

func ExampleNewModerationCheck() {
	// A stand-in for the Moderations endpoint that flags every input.
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"results":[{"flagged":true,"categories":{"violence":true,"hate":false},"category_scores":{"violence":0.97,"hate":0.02}}]}`)
	}))
	defer api.Close()

	// With the real API: openai.WithModerationClient(openai.WithAPIKey(os.Getenv("OPENAI_API_KEY"))).
	moderation, err := openai.NewModerationCheck("moderation",
		openai.WithModerationClient(openai.WithBaseURL(api.URL)),
		openai.WithCategoryThreshold("violence", 0.8))
	if err != nil {
		log.Fatal(err)
	}
	guard, err := checks.Input("moderate_input", []checks.Check{moderation}, checks.Parallel())
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("assistant", agent.WithModel("m"), agent.WithInputGuardrails(guard))
	if err != nil {
		log.Fatal(err)
	}
	rn, err := runner.New(runner.WithProvider(textProvider("ok")))
	if err != nil {
		log.Fatal(err)
	}
	_, err = rn.Run(context.Background(), ag, items.UserMessage("some violent request"))
	var trip *guardrail.TripwireError
	if errors.As(err, &trip) {
		fmt.Println(trip.Info)
	}
	// Output:
	// guardrail "moderate_input": 1 finding(s): moderation/violence=1
}
