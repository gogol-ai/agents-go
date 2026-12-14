package tool_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

// visionProvider is a deterministic fake model that supports tool result
// content: it calls the screenshot tool once, then describes what it got.
type visionProvider struct{}

func (visionProvider) SupportsToolResultContent() bool { return true }

func (visionProvider) Generate(ctx context.Context, req model.Request) (model.Response, error) {
	last := req.Items[len(req.Items)-1]
	if last.Kind == items.ItemToolResult {
		r := last.ToolResult
		text := fmt.Sprintf("%s (%d image, %d bytes)", r.Output, len(r.Content.Parts), len(r.Content.Parts[0].Data))
		return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &text}}}, nil
	}
	return model.Response{Output: []model.Output{{
		Kind:     model.OutputFunctionCall,
		ToolCall: &items.FunctionCall{ID: "call_1", Name: "screenshot", Arguments: json.RawMessage(`{}`)},
	}}}, nil
}

// A tool answers with an image next to its text by returning tool.Content.
func ExampleContent() {
	fnTool, err := tool.FunctionOf("screenshot", "Take a screenshot of the screen",
		json.RawMessage(`{"type":"object"}`),
		func(ctx context.Context, in struct{}) (tool.Content, error) {
			png := []byte{0x89, 'P', 'N', 'G'}
			return tool.Content{
				Text:  "Screenshot taken.",
				Parts: []items.ContentPart{items.ImageData("image/png", png)},
			}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	ag, err := agent.New("operator", agent.WithModel("example-model"), agent.WithTools(fnTool))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(visionProvider{}))
	if err != nil {
		log.Fatal(err)
	}
	result, err := r.Run(context.Background(), ag, items.UserMessage("What is on the screen?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
	// Output:
	// Screenshot taken. (1 image, 4 bytes)
}
