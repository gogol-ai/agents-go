package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/guardrail/checks"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
)

type moderationServer struct {
	*httptest.Server
	calls atomic.Int32
	last  atomic.Value // map[string]any
}

func newModerationServer(t *testing.T, status int, body string) *moderationServer {
	t.Helper()
	s := &moderationServer{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.calls.Add(1)
		if r.URL.Path != "/moderations" || r.Method != http.MethodPost {
			t.Errorf("request %s %s", r.Method, r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Errorf("Authorization = %q", got)
		}
		raw, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(raw, &req)
		s.last.Store(req)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(s.Close)
	return s
}

func newModeration(t *testing.T, s *moderationServer, opts ...ModerationOption) *ModerationCheck {
	t.Helper()
	client := WithModerationClient(WithBaseURL(s.URL), WithAPIKey("test-key"))
	m, err := NewModerationCheck("moderation", append([]ModerationOption{client}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	m.t.sleep = func(ctx context.Context, _ time.Duration) error { return ctx.Err() } // instant retry waits
	return m
}

const flaggedBody = `{"id":"modr-1","model":"omni-moderation-latest","results":[{"flagged":true,
"categories":{"violence":true,"harassment":false,"hate":false},
"category_scores":{"violence":0.91,"harassment":0.4,"hate":0.01}}]}`

func kinds(fs []checks.Finding) []string {
	var out []string
	for _, f := range fs {
		out = append(out, f.Kind)
	}
	return out
}

func TestModerationFlagged(t *testing.T) {
	s := newModerationServer(t, 200, flaggedBody)
	m := newModeration(t, s)
	text := "some violent text"
	fs, err := m.Scan(context.Background(), text)
	if err != nil {
		t.Fatal(err)
	}
	if len(fs) != 1 || fs[0].Kind != "violence" || fs[0].Check != "moderation" || fs[0].Start != 0 || fs[0].End != len(text) {
		t.Fatalf("findings = %+v", fs)
	}
	req := s.last.Load().(map[string]any)
	if req["model"] != DefaultModerationModel || req["input"] != text {
		t.Fatalf("request = %v", req)
	}
}

func TestModerationClean(t *testing.T) {
	s := newModerationServer(t, 200, `{"results":[{"flagged":false,"categories":{"violence":false},"category_scores":{"violence":0.01}}]}`)
	m := newModeration(t, s, WithModerationModel("omni-moderation-2024-09-26"))
	fs, err := m.Scan(context.Background(), "hello")
	if err != nil || len(fs) != 0 {
		t.Fatalf("Scan = %v, %v", fs, err)
	}
	if req := s.last.Load().(map[string]any); req["model"] != "omni-moderation-2024-09-26" {
		t.Fatalf("model = %v", req["model"])
	}
}

func TestModerationThresholds(t *testing.T) {
	s := newModerationServer(t, 200, flaggedBody)
	// harassment 0.4 reaches 0.3 though not flagged; violence 0.91 is
	// flagged but below its 0.95 threshold.
	m := newModeration(t, s, WithCategoryThreshold("harassment", 0.3), WithCategoryThreshold("violence", 0.95))
	fs, err := m.Scan(context.Background(), "text")
	if err != nil {
		t.Fatal(err)
	}
	if got := kinds(fs); len(got) != 1 || got[0] != "harassment" {
		t.Fatalf("kinds = %v", got)
	}
	// Restricted categories.
	m = newModeration(t, s, WithCategories("hate", "harassment"))
	fs, err = m.Scan(context.Background(), "text")
	if err != nil || len(fs) != 0 {
		t.Fatalf("restricted Scan = %v, %v", fs, err)
	}
}

func TestModerationInvalidOptions(t *testing.T) {
	for name, opts := range map[string][]ModerationOption{
		"threshold above 1":  {WithCategoryThreshold("violence", 1.5)},
		"negative threshold": {WithCategoryThreshold("violence", -0.1)},
		"empty category":     {WithCategoryThreshold("", 0.5)},
		"no categories":      {WithCategories()},
		"excluded threshold": {WithCategories("hate"), WithCategoryThreshold("violence", 0.5)},
		"empty model":        {WithModerationModel("")},
		"nil option":         {nil},
		"no API key":         {},
	} {
		if _, err := NewModerationCheck("m", opts...); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if _, err := NewModerationCheck("bad name", WithModerationClient(WithAPIKey("k"))); !errors.Is(err, guardrail.ErrInvalid) {
		t.Errorf("bad name: %v", err)
	}
}

func TestModerationEmptyText(t *testing.T) {
	s := newModerationServer(t, 200, flaggedBody)
	m := newModeration(t, s)
	fs, err := m.Scan(context.Background(), "")
	if err != nil || len(fs) != 0 || s.calls.Load() != 0 {
		t.Fatalf("Scan = %v, %v, %d calls", fs, err, s.calls.Load())
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Scan(ctx, "x"); !errors.Is(err, context.Canceled) || s.calls.Load() != 0 {
		t.Fatalf("cancelled Scan = %v", err)
	}
}

func TestModerationErrors(t *testing.T) {
	s := newModerationServer(t, 500, `{"error":{"message":"boom","type":"server_error"}}`)
	m := newModeration(t, s)
	if _, err := m.Scan(context.Background(), "x"); !errors.Is(err, ErrAPI) {
		t.Fatalf("err = %v", err)
	}
	if n := s.calls.Load(); n != 3 {
		t.Fatalf("calls = %d, want 3 (2 retries)", n)
	}
	for _, body := range []string{`not json`, `{"results":[]}`} {
		s := newModerationServer(t, 200, body)
		if _, err := newModeration(t, s).Scan(context.Background(), "x"); !errors.Is(err, ErrInvalidResponse) {
			t.Errorf("body %q: err = %v", body, err)
		}
	}
}

func TestModerationGuardrailFails(t *testing.T) {
	s := newModerationServer(t, 400, `{"error":{"message":"bad","type":"invalid_request_error"}}`)
	g, err := checks.Input("moderate", []checks.Check{newModeration(t, s)})
	if err != nil {
		t.Fatal(err)
	}
	ag, err := agent.New("a", agent.WithModel("m"), agent.WithInputGuardrails(g))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(stubProvider{}))
	if err != nil {
		t.Fatal(err)
	}
	_, err = r.Run(context.Background(), ag, items.UserMessage("hi"))
	var gerr *guardrail.Error
	if !errors.As(err, &gerr) || !errors.Is(err, ErrAPI) {
		t.Fatalf("err = %v", err)
	}
}

type stubProvider struct{}

func (stubProvider) Generate(context.Context, model.Request) (model.Response, error) {
	s := "ok"
	return model.Response{Output: []model.Output{{Kind: model.OutputText, Text: &s}}}, nil
}
