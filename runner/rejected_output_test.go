package runner

import (
	"errors"
	"fmt"
	"testing"

	"github.com/gogol-ai/agents-go/internal/outputtext"
	"github.com/gogol-ai/agents-go/output"
)

// TestRejectedOutputChannel checks the module-internal channel that brings a
// rejected answer's text to the invalid-final-output handler: it reads the
// text of an *output.Error, also of a copy, and nothing from other errors.
func TestRejectedOutputChannel(t *testing.T) {
	_, err := acceptOutput(mustWeatherOut(t), "not json", "a")
	fe, ok := err.(*output.Error)
	if !ok {
		t.Fatalf("want *output.Error, got %v", err)
	}
	own := *fe
	if outputtext.Text(fe) != "not json" || outputtext.Text(&own) != "not json" {
		t.Fatalf("channel lost the text: %q", outputtext.Text(fe))
	}
	var nilErr *output.Error
	for _, other := range []error{nil, nilErr, errors.New("not json"), fmt.Errorf("wrapped: %w", fe), &output.Error{}} {
		if got := outputtext.Text(other); got != "" {
			t.Fatalf("Text(%v) = %q", other, got)
		}
	}
}
