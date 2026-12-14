package runner_test

import (
	"context"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

// partsProvider is a deterministic fake model that describes the images and
// files it received with the user's text.
type partsProvider struct{}

func (partsProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	if err := ctx.Err(); err != nil {
		return model.Response{}, err
	}
	user := req.Items[len(req.Items)-1]
	text := fmt.Sprintf("question %q with", user.Text)
	if user.Content != nil {
		for _, p := range user.Content.Parts {
			switch {
			case p.URL != "":
				text += fmt.Sprintf(" %s from %s;", p.Kind, p.URL)
			case p.Data != nil:
				text += fmt.Sprintf(" %s %q (%s, %d bytes);", p.Kind, p.Filename, p.MediaType, len(p.Data))
			default:
				text += fmt.Sprintf(" stored %s %s;", p.Kind, p.FileID)
			}
		}
	}
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
}

func ExampleRunner_Run_multimodal() {
	r, err := runner.New(runner.WithProvider(partsProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("Assistant", agent.WithModel("example-model"))
	if err != nil {
		log.Fatal(err)
	}

	pdf := []byte("%PDF-1.7 ...")
	msg := items.UserMessage("Does the photo match the report?",
		items.ImageURL("https://example.com/site.jpg").WithDetail(items.DetailHigh),
		items.FileData("report.pdf", "application/pdf", pdf),
		items.FileID("file-123"))
	result, err := r.Run(context.Background(), ag, msg)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)

	// A part without a source is rejected before the model is called.
	_, err = r.Run(context.Background(), ag, items.UserMessage("hi", items.ContentPart{Kind: items.ContentImage}))
	fmt.Println(err)
	// Output:
	// question "Does the photo match the report?" with image from https://example.com/site.jpg; file "report.pdf" (application/pdf, 12 bytes); stored file file-123;
	// agents: invalid input: part 0: image part has no source
}
