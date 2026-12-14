package agent_test

import (
	"context"

	"github.com/gogol-ai/agents-go/model"
)

// fakeProvider is a deterministic model.Provider that returns a fixed reply.
// It needs no network access or API key. Applications supply a real
// model.Provider implementation in its place.
type fakeProvider struct{ reply string }

func (p fakeProvider) Generate(ctx context.Context, _ model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	text := p.reply
	return model.Response{
		Output: []model.Output{{Kind: model.OutputText, Text: &text}},
	}, nil
}
