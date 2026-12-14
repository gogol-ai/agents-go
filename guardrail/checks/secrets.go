package checks

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"regexp"
	"strings"
)

// Kinds of findings of the [Secrets] check.
const (
	KindAWSAccessKey     = "aws_access_key"
	KindGitHubToken      = "github_token"
	KindSlackToken       = "slack_token"
	KindOpenAIAPIKey     = "openai_api_key"
	KindAnthropicAPIKey  = "anthropic_api_key"
	KindGoogleAPIKey     = "google_api_key"
	KindStripeKey        = "stripe_key"
	KindPrivateKey       = "private_key"
	KindJWT              = "jwt"
	KindSecretAssignment = "secret_assignment"
)

var secretDetectors = []detector{
	{kind: KindAWSAccessKey, re: regexp.MustCompile(`\b(?:AKIA|ASIA)[0-9A-Z]{16}\b`)},
	{kind: KindGitHubToken, re: regexp.MustCompile(`\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b`)},
	{kind: KindSlackToken, re: regexp.MustCompile(`\bxox[abprs]-[A-Za-z0-9-]{10,250}`)},
	{kind: KindAnthropicAPIKey, re: regexp.MustCompile(`\bsk-ant-[A-Za-z0-9_-]{20,}`)},
	{
		kind: KindOpenAIAPIKey,
		re:   regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{20,}`),
		valid: accept(func(text string, start, _ int) bool {
			return !strings.HasPrefix(text[start:], "sk-ant-")
		}),
	},
	{kind: KindGoogleAPIKey, re: regexp.MustCompile(`\bAIza[0-9A-Za-z_-]{35}`)},
	{kind: KindStripeKey, re: regexp.MustCompile(`\b(?:sk|rk)_live_[0-9A-Za-z]{20,}`)},
	{
		kind: KindPrivateKey,
		re:   regexp.MustCompile(`-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----(?s:.*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----)?`),
	},
	{
		kind:  KindJWT,
		re:    regexp.MustCompile(`\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*`),
		valid: accept(jwtHeader),
	},
	{
		kind: KindSecretAssignment,
		re: regexp.MustCompile(`\b(?:(?:[A-Za-z0-9]+[_.-])*(?i:api[_-]?key|key|secret|token|password|passwd|pwd)|[a-z][a-z0-9]*(?:Key|Secret|Token|Password))\b` +
			`["']?\s*[:=]\s*["']?([^\s"'` + "`" + `,;]{8,})`),
		group: 1,
	},
}

// jwtHeader keeps a JWT candidate whose first segment decodes to a JSON
// object with an "alg" member.
func jwtHeader(text string, start, end int) bool {
	seg, _, _ := strings.Cut(text[start:end], ".")
	raw, err := base64.RawURLEncoding.DecodeString(seg)
	if err != nil {
		return false
	}
	var h map[string]json.RawMessage
	if json.Unmarshal(raw, &h) != nil {
		return false
	}
	_, ok := h["alg"]
	return ok
}

// Secrets detects credentials. Create one with [NewSecrets].
//
// It reports these kinds: [KindAWSAccessKey], [KindGitHubToken],
// [KindSlackToken], [KindOpenAIAPIKey], [KindAnthropicAPIKey],
// [KindGoogleAPIKey], [KindStripeKey] (live keys), [KindPrivateKey] (a PEM
// private key block, or its header when the block is cut off), [KindJWT],
// and [KindSecretAssignment]: a value of at least 8 non-space characters
// assigned with = or : to a name such as api_key, client-secret, TOKEN, or
// dbPassword. The assignment finding covers the value only.
//
// It is immutable and concurrent-safe; the zero value is not usable (it has
// no name), and the methods of a nil *Secrets panic.
type Secrets struct {
	name string
}

// NewSecrets returns a check named name that detects credentials. An invalid
// name is an error that matches [guardrail.ErrInvalid].
func NewSecrets(name string) (*Secrets, error) {
	if err := validateName("check name", name); err != nil {
		return nil, err
	}
	return &Secrets{name: name}, nil
}

// Name returns the check's name.
func (s *Secrets) Name() string { return s.name }

// Scan returns the credentials found in text, in a new slice. It returns the
// context's error if ctx is done at the start or between detector passes.
func (s *Secrets) Scan(ctx context.Context, text string) ([]Finding, error) {
	return runDetectors(ctx, s.name, text, secretDetectors)
}
