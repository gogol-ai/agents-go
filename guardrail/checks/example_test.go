package checks_test

import (
	"context"
	"fmt"

	"github.com/gogol-ai/agents-go/guardrail/checks"
)

func ExampleNewPII() {
	pii, err := checks.NewPII("pii", checks.PIIEmail, checks.PIIPaymentCard)
	if err != nil {
		panic(err)
	}
	text := "Charge 4111 1111 1111 1111 and mail the receipt to ann@example.com."
	findings, err := pii.Scan(context.Background(), text)
	if err != nil {
		panic(err)
	}
	for _, f := range findings {
		fmt.Println(f.Kind, f.Start, f.End)
	}
	// Output:
	// payment_card 7 26
	// email 51 66
}

func ExampleNewSecrets() {
	secrets, err := checks.NewSecrets("secrets")
	if err != nil {
		panic(err)
	}
	findings, err := secrets.Scan(context.Background(), `config: {"api_key": "s3cr3t-value-123"}`)
	if err != nil {
		panic(err)
	}
	for _, f := range findings {
		fmt.Println(f.Kind)
	}
	// Output:
	// secret_assignment
}

func ExampleRedact() {
	pii, err := checks.NewPII("pii")
	if err != nil {
		panic(err)
	}
	text := "Call me at +1 415 555 2671 or write to ann@example.com."
	findings, err := pii.Scan(context.Background(), text)
	if err != nil {
		panic(err)
	}
	redacted, err := checks.Redact(text, findings)
	if err != nil {
		panic(err)
	}
	fmt.Println(redacted)
	// Output:
	// Call me at [phone] or write to [email].
}
