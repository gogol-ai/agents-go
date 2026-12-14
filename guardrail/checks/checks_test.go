package checks_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
)

// Test credentials are assembled from pieces so that the source does not
// contain anything a secret scanner would flag.
var (
	awsKey       = "AKIA" + "IOSFODNN7EXAMPLE"
	githubToken  = "ghp" + "_" + strings.Repeat("a1B2", 9)
	slackToken   = "xox" + "b-123456789012-abcdefABCDEF"
	openaiKey    = "sk-" + "proj-" + strings.Repeat("Ab3", 8)
	anthropicKey = "sk-" + "ant-api03-" + strings.Repeat("xY9", 8)
	googleKey    = "AI" + "za" + strings.Repeat("A1b2C", 7)
	stripeKey    = "sk_" + "live_" + strings.Repeat("Zz9", 8)
	privateKey   = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIBOgIBAAJBAK\n-----END RSA " + "PRIVATE KEY-----"
	jwt          = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxIn0" + ".c2lnbmF0dXJl"
)

type match struct {
	kind string
	text string
}

func scanMatches(t *testing.T, c checks.Check, text string) []match {
	t.Helper()
	fs, err := c.Scan(context.Background(), text)
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	var out []match
	for i, f := range fs {
		if f.Check != c.Name() {
			t.Fatalf("finding %d check = %q, want %q", i, f.Check, c.Name())
		}
		if i > 0 && (fs[i-1].Start > f.Start || fs[i-1].Start == f.Start && fs[i-1].End > f.End) {
			t.Fatalf("findings out of order: %+v", fs)
		}
		out = append(out, match{f.Kind, text[f.Start:f.End]})
	}
	return out
}

func expect(t *testing.T, c checks.Check, text string, want ...match) {
	t.Helper()
	got := scanMatches(t, c, text)
	if len(got) != len(want) {
		t.Fatalf("Scan(%q) = %v, want %v", text, got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Scan(%q) = %v, want %v", text, got, want)
		}
	}
}

func TestPII(t *testing.T) {
	pii, err := checks.NewPII("pii")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		text string
		want []match
	}{
		{"mail alice.b+x@mail.example.com now", []match{{"email", "alice.b+x@mail.example.com"}}},
		{"card 4111 1111 1111 1111.", []match{{"payment_card", "4111 1111 1111 1111"}}},
		{"card 4111-1111-1111-1111", []match{{"payment_card", "4111-1111-1111-1111"}}},
		{"card 4111 1111 1111 1112", nil},
		{"iban GB82 WEST 1234 5698 7654 32 IS here", []match{{"iban", "GB82 WEST 1234 5698 7654 32"}}},
		{"iban DE89370400440532013000", []match{{"iban", "DE89370400440532013000"}}},
		{"iban GB82 WEST 1234 5698 7654 33", nil},
		{"ssn 123-45-6789", []match{{"us_ssn", "123-45-6789"}}},
		{"ssn 000-45-6789 666-45-6789 900-45-6789 123-00-6789 123-45-0000", nil},
		{"call +1 (415) 555-2671 today", []match{{"phone", "+1 (415) 555-2671"}}},
		{"call +44 20 7946 0958", []match{{"phone", "+44 20 7946 0958"}}},
		{"call 415-555-2671 or (415) 555 2671", []match{{"phone", "415-555-2671"}, {"phone", "(415) 555 2671"}}},
		{"host 192.168.1.10.", []match{{"ip_address", "192.168.1.10"}}},
		{"host 2001:db8::1 up", []match{{"ip_address", "2001:db8::1"}}},
		// Near misses.
		{"on 2024-01-15 at 12:30:45 order 12345678 version 999.1.1.1", nil},
		{"std::vector and a :: b", nil},
		{"user@localhost", nil},
	}
	for _, tc := range cases {
		expect(t, pii, tc.text, tc.want...)
	}
}

func TestPIISelectedKinds(t *testing.T) {
	only, err := checks.NewPII("email_only", checks.PIIEmail)
	if err != nil {
		t.Fatal(err)
	}
	expect(t, only, "a@b.co or +1 415 555 2671", match{"email", "a@b.co"})
	for _, kinds := range [][]checks.PIIKind{{"name"}, {checks.PIIEmail, checks.PIIEmail}} {
		if _, err := checks.NewPII("x", kinds...); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("NewPII(%v) = %v", kinds, err)
		}
	}
}

func TestSecrets(t *testing.T) {
	s, err := checks.NewSecrets("secrets")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []match{
		{checks.KindAWSAccessKey, awsKey},
		{checks.KindGitHubToken, githubToken},
		{checks.KindSlackToken, slackToken},
		{checks.KindOpenAIAPIKey, openaiKey},
		{checks.KindAnthropicAPIKey, anthropicKey},
		{checks.KindGoogleAPIKey, googleKey},
		{checks.KindStripeKey, stripeKey},
		{checks.KindPrivateKey, privateKey},
		{checks.KindJWT, jwt},
	} {
		expect(t, s, "value: "+tc.text+" end", tc)
	}
	expect(t, s, "password = hunter2hunter2", match{checks.KindSecretAssignment, "hunter2hunter2"})
	expect(t, s, `{"client_secret": "s3cr3tvalue"}`, match{checks.KindSecretAssignment, "s3cr3tvalue"})
	expect(t, s, "dbPassword: 'longenough'", match{checks.KindSecretAssignment, "longenough"})
	// A cut-off key block is reported by its header.
	expect(t, s, "-----BEGIN "+"PRIVATE KEY-----\nMIIB", match{checks.KindPrivateKey, "-----BEGIN PRIVATE KEY-----"})
	// Near misses.
	for _, text := range []string{
		strings.ToLower(awsKey),
		"ghp_short",
		"sk-short",
		"sk_" + "test_" + strings.Repeat("Zz9", 8),
		"-----BEGIN PUBLIC KEY-----",
		"eyJ0eXAiOiJKV1QifQ.eyJzdWIiOiIxIn0.c2ln", // no alg
		"password = short",
		"monkey = bananas123",
		"the key to success",
	} {
		expect(t, s, text)
	}
}

func TestRegex(t *testing.T) {
	r, err := checks.NewRegex("tickets", "ticket", `TKT-[0-9]{4}`, `x*`)
	if err != nil {
		t.Fatal(err)
	}
	expect(t, r, "see TKT-1234", match{"ticket", "TKT-1234"})
	for _, args := range [][]string{{"k", `(`}, {"bad kind"}, {"k"}} {
		if _, err := checks.NewRegex("r", args[0], args[1:]...); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("NewRegex(%q) = %v", args, err)
		}
	}
}

func TestLength(t *testing.T) {
	l, err := checks.NewLength("len", 2, 10)
	if err != nil {
		t.Fatal(err)
	}
	expect(t, l, "12345678901", match{checks.KindTooLong, "12345678901"})
	expect(t, l, "é", match{checks.KindTooShort, "é"})
	expect(t, l, "éééééééééé") // 10 characters, 20 bytes
	for _, lim := range [][2]int{{0, 0}, {-1, 5}, {6, 5}} {
		if _, err := checks.NewLength("len", lim[0], lim[1]); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("NewLength(%v) = %v", lim, err)
		}
	}
	if _, err := checks.NewLength("len", 3, 0); err != nil {
		t.Fatal(err)
	}
}

func TestURLs(t *testing.T) {
	deny, err := checks.NewURLs("urls", checks.DenyHosts("Example.com"))
	if err != nil {
		t.Fatal(err)
	}
	expect(t, deny, "see https://api.Example.com/x, and https://notexample.com.",
		match{checks.KindDeniedHost, "https://api.Example.com/x"})
	expect(t, deny, "ftp://files.org/a and https://user@example.com:8443%zz",
		match{checks.KindDisallowedScheme, "ftp://files.org/a"}, match{checks.KindDeniedHost, "https://user@example.com:8443%zz"})

	allow, err := checks.NewURLs("urls", checks.AllowHosts("docs.example.org"), checks.AllowSchemes("https"))
	if err != nil {
		t.Fatal(err)
	}
	expect(t, allow, "read https://docs.example.org/a and https://v2.docs.example.org then https://evil.test/p (http://docs.example.org)",
		match{checks.KindUnlistedHost, "https://evil.test/p"}, match{checks.KindDisallowedScheme, "http://docs.example.org"})
	expect(t, allow, "https://[::1]:8080/x", match{checks.KindUnlistedHost, "https://[::1]:8080/x"})

	for _, opt := range []checks.URLOption{checks.AllowHosts(), checks.DenyHosts("a b"), checks.AllowSchemes("1x"), nil} {
		if _, err := checks.NewURLs("urls", opt); !errors.Is(err, guardrail.ErrInvalid) {
			t.Errorf("NewURLs: %v", err)
		}
	}
}

func TestChecksHonorContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	pii, _ := checks.NewPII("pii")
	sec, _ := checks.NewSecrets("sec")
	re, _ := checks.NewRegex("re", "k", "a")
	ln, _ := checks.NewLength("len", 1, 0)
	urls, _ := checks.NewURLs("urls")
	for _, c := range []checks.Check{pii, sec, re, ln, urls} {
		if _, err := c.Scan(ctx, "a@b.co"); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: Scan = %v", c.Name(), err)
		}
	}
}

func TestCheckNames(t *testing.T) {
	if _, err := checks.NewPII("bad name"); !errors.Is(err, guardrail.ErrInvalid) {
		t.Fatal(err)
	}
	if _, err := checks.NewSecrets(""); !errors.Is(err, guardrail.ErrInvalid) {
		t.Fatal(err)
	}
}
