package session_test

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/session"
)

func ExampleMemory() {
	ctx := context.Background()
	sess := session.NewMemory()

	// A writer appends on top of the version it loaded.
	h, err := sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	next, err := sess.Append(ctx, h.Version, []items.Item{
		{Kind: items.ItemUser, Text: "Hello"},
		{Kind: items.ItemAssistant, Text: "Hi! How can I help?"},
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("version advanced:", next > h.Version)

	// A second writer that still holds the old version changes nothing.
	_, err = sess.Append(ctx, h.Version, []items.Item{{Kind: items.ItemUser, Text: "Are you there?"}})
	fmt.Println("stale append:", errors.Is(err, session.ErrConflict))

	h, err = sess.Load(ctx)
	if err != nil {
		log.Fatal(err)
	}
	for _, it := range h.Items {
		fmt.Println(it.Text)
	}
	// Output:
	// version advanced: true
	// stale append: true
	// Hello
	// Hi! How can I help?
}
