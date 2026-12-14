package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sort"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
)

// DefaultModerationModel is the model a [ModerationCheck] uses unless
// [WithModerationModel] is given.
const DefaultModerationModel = "omni-moderation-latest"

// ModerationOption configures [NewModerationCheck]. A nil option, and one
// that rejects its argument, fail the constructor with an error matching
// [ErrInvalidConfig]. Options copy the strings, slices, and values they are
// given.
type ModerationOption func(*moderationConfig) error

type moderationConfig struct {
	client     []Option
	model      string
	thresholds map[string]float64
	only       map[string]bool
}

// WithModerationClient sets the client options of the check: API key, base
// URL, HTTP client, and headers, as for the providers. The check retries
// failed requests itself (see Retries in the package documentation).
func WithModerationClient(opts ...Option) ModerationOption {
	opts = slices.Clone(opts)
	return func(c *moderationConfig) error {
		c.client = append(c.client, opts...)
		return nil
	}
}

// WithModerationModel sets the moderation model.
func WithModerationModel(modelName string) ModerationOption {
	return func(c *moderationConfig) error {
		if modelName == "" {
			return errConfig("moderation model must not be empty")
		}
		c.model = modelName
		return nil
	}
}

// WithCategoryThreshold makes category trigger exactly when its score
// reaches threshold, whether or not the endpoint flags it. threshold must
// be between 0 and 1. Category names are the API's, such as "violence" or
// "harassment/threatening".
func WithCategoryThreshold(category string, threshold float64) ModerationOption {
	return func(c *moderationConfig) error {
		if category == "" {
			return errConfig("moderation category must not be empty")
		}
		if !(threshold >= 0 && threshold <= 1) {
			return errConfig(fmt.Sprintf("threshold %v for category %q is outside [0, 1]", threshold, category))
		}
		c.thresholds[category] = threshold
		return nil
	}
}

// WithCategories restricts the check to the given categories; others are
// never reported.
func WithCategories(categories ...string) ModerationOption {
	categories = slices.Clone(categories)
	return func(c *moderationConfig) error {
		if len(categories) == 0 {
			return errConfig("at least one moderation category is required")
		}
		for _, cat := range categories {
			if cat == "" {
				return errConfig("moderation category must not be empty")
			}
			c.only[cat] = true
		}
		return nil
	}
}

// ModerationCheck is a [checks.Check] backed by the OpenAI Moderations
// endpoint. Create one with [NewModerationCheck] and register it with the
// adapters in package checks, for example
// checks.Input(name, []checks.Check{moderation}, checks.Parallel()).
//
// Each scan sends the whole text in one request. A category triggers when
// the endpoint flags it or, for a category with a threshold
// ([WithCategoryThreshold]), exactly when its score reaches the threshold.
// The check reports one finding per triggered category, of that category's
// name as kind, covering the whole text, in category order. An empty text
// is clean and sends no request. A failed request, after the client's
// retries, or an unreadable response fails the scan, so the guardrail fails
// rather than passing.
//
// Concurrency: conditionally safe: it never changes after construction, so
// Name and Scan may be called from any goroutines as far as the HTTP client
// of its client options allows (the default client does). The zero value is
// not usable. It has no lifecycle: no goroutines, nothing to close, not
// single-use. Scan reads text and returns a new slice the caller owns.
// Cancellation: Scan with a done context returns ctx.Err() without a
// request; a context that ends during the request or a retry wait fails Scan
// with an error matching ctx.Err(). Errors: [*APIError] ([ErrAPI]) for an API
// failure, [ErrInvalidResponse] for an unreadable response.
type ModerationCheck struct {
	name string
	t    transport
	cfg  moderationConfig
}

// NewModerationCheck returns a moderation check named name (see
// [checks.Check] for the name rules). A bad name fails with an error
// matching [guardrail.ErrInvalid]; any other invalid option, including
// a client option, with [ErrInvalidConfig]. It makes no request.
func NewModerationCheck(name string, opts ...ModerationOption) (*ModerationCheck, error) {
	if err := checkCheckName(name); err != nil {
		return nil, err
	}
	c := moderationConfig{model: DefaultModerationModel, thresholds: map[string]float64{}, only: map[string]bool{}}
	for _, opt := range opts {
		if opt == nil {
			return nil, errConfig("nil moderation option")
		}
		if err := opt(&c); err != nil {
			return nil, err
		}
	}
	for cat := range c.thresholds {
		if len(c.only) > 0 && !c.only[cat] {
			return nil, errConfig(fmt.Sprintf("threshold for category %q, which WithCategories excludes", cat))
		}
	}
	t, err := newTransport(c.client)
	if err != nil {
		return nil, err
	}
	return &ModerationCheck{name: name, t: t, cfg: c}, nil
}

// Name returns the check's name.
func (m *ModerationCheck) Name() string { return m.name }

type moderationResponse struct {
	Results []struct {
		Categories     map[string]bool    `json:"categories"`
		CategoryScores map[string]float64 `json:"category_scores"`
	} `json:"results"`
}

// Scan moderates text.
func (m *ModerationCheck) Scan(ctx context.Context, text string) ([]checks.Finding, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if text == "" {
		return nil, nil
	}
	body, err := json.Marshal(map[string]string{"model": m.cfg.model, "input": text})
	if err != nil {
		return nil, fmt.Errorf("openai: %w: %v", ErrInvalidRequest, err)
	}
	_, data, err := m.t.send(ctx, "/moderations", body, false)
	if err != nil {
		return nil, err
	}
	var resp moderationResponse
	if err := json.Unmarshal(data, &resp); err != nil {
		return nil, fmt.Errorf("openai: %w: moderation response: %v", ErrInvalidResponse, err)
	}
	if len(resp.Results) != 1 {
		return nil, fmt.Errorf("openai: %w: moderation response has %d results, want 1", ErrInvalidResponse, len(resp.Results))
	}
	r := resp.Results[0]
	cats := map[string]bool{}
	for cat := range r.Categories {
		cats[cat] = true
	}
	for cat := range r.CategoryScores {
		cats[cat] = true
	}
	var triggered []string
	for cat := range cats {
		if len(m.cfg.only) > 0 && !m.cfg.only[cat] {
			continue
		}
		hit := r.Categories[cat]
		if t, ok := m.cfg.thresholds[cat]; ok {
			hit = r.CategoryScores[cat] >= t
		}
		if hit {
			triggered = append(triggered, cat)
		}
	}
	sort.Strings(triggered)
	out := make([]checks.Finding, 0, len(triggered))
	for _, cat := range triggered {
		out = append(out, checks.Finding{Check: m.name, Kind: cat, Start: 0, End: len(text)})
	}
	return out, nil
}

// checkCheckName applies the guardrail name rule to a check name.
func checkCheckName(name string) error {
	ok := name != "" && len(name) <= 64
	for _, r := range name {
		if !(r == '_' || r == '-' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9') {
			ok = false
		}
	}
	if !ok {
		return fmt.Errorf("openai: %w: check name %q must be 1-64 letters, digits, '_' or '-'", guardrail.ErrInvalid, truncate(name, 64))
	}
	return nil
}
