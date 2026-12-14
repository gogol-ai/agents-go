package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/model"
)

func TestContractSettingsApplyIsolatesEverything(t *testing.T) {
	base := model.Settings{
		Temperature:  model.Ptr(0.5),
		ExtraHeaders: map[string]string{"X-A": "1"},
		Retry:        &model.Retry{MaxRetries: 1, InitialBackoff: time.Second, MaxBackoff: time.Second},
		Extra:        map[string]json.RawMessage{"top_logprobs": json.RawMessage("2")},
	}
	want := model.CloneSettings(base)
	out := Settings{Verbosity: VerbosityLow}.Apply(base)

	// Changing the result leaves base alone.
	*out.Temperature = 0.9
	out.ExtraHeaders["X-A"] = "changed"
	out.Retry.MaxRetries = 7
	out.Extra["top_logprobs"][0] = '9'
	out.Extra["added"] = json.RawMessage("1")
	if !reflect.DeepEqual(base, want) {
		t.Fatalf("modifying the result changed base:\n got %+v\nwant %+v", base, want)
	}

	// Changing base afterwards leaves the result alone.
	out = Settings{Verbosity: VerbosityLow}.Apply(base)
	snapshot := model.CloneSettings(out)
	*base.Temperature = 0.1
	base.ExtraHeaders["X-A"] = "later"
	base.Retry.MaxRetries = 9
	base.Extra["top_logprobs"][0] = '5'
	if !reflect.DeepEqual(out, snapshot) {
		t.Fatalf("modifying base changed the result:\n got %+v\nwant %+v", out, snapshot)
	}

	// An Apply that adds nothing is a copy too.
	solo := model.Settings{Temperature: model.Ptr(1.0)}
	same := Settings{}.Apply(solo)
	*same.Temperature = 2
	if *solo.Temperature != 1 {
		t.Fatal("Apply of zero Settings returned base's pointer")
	}
}

func TestContractSettingsExtraIsOwnedByTheCaller(t *testing.T) {
	store := true
	s := Settings{Store: &store, Metadata: map[string]string{"a": "1"}, Include: []string{IncludeFileSearchResults}}
	extra := s.Extra()
	before := map[string]string{}
	for k, v := range extra {
		before[k] = string(v)
	}
	// The caller changes every input after the call, and the result.
	store = false
	s.Metadata["a"] = "2"
	s.Metadata["b"] = "3"
	s.Include[0] = "other"
	for k := range extra {
		if len(extra[k]) > 0 {
			extra[k][0] = '#'
		}
	}
	again := s.Extra()
	if string(again[KeyMetadata]) != `{"a":"2","b":"3"}` || string(again[KeyStore]) != "false" || string(again[KeyInclude]) != `["other"]` {
		t.Fatalf("second Extra = %v", again)
	}
	for k, v := range before {
		if v == "" {
			t.Fatalf("empty %s", k)
		}
	}
	if (Settings{}).Extra() != nil || len((Settings{}).Apply(model.Settings{}).Extra) != 0 {
		t.Fatal("zero Settings is not empty")
	}
}

func TestContractSettingsConcurrentReads(t *testing.T) {
	s := Settings{ReasoningEffort: ReasoningEffortLow, Metadata: map[string]string{"a": "1"}, Include: []string{"x"}}
	base := model.Settings{Extra: map[string]json.RawMessage{"k": json.RawMessage(`1`)}}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				if got := s.Apply(base); len(got.Extra) != 4 {
					t.Errorf("Extra %v", got.Extra)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestContractHostedToolConstructorsCopyTheirInput(t *testing.T) {
	ids := []string{"vs_1"}
	filters := json.RawMessage(`{"type":"eq","key":"a","value":"b"}`)
	threshold := 0.5
	fs := FileSearch{VectorStoreIDs: ids, Filters: filters, ScoreThreshold: &threshold}
	fileTool, err := FileSearchTool(fs)
	if err != nil {
		t.Fatal(err)
	}
	enabled := true
	loc := &Location{City: "Paris"}
	domains := []string{"a.example"}
	web, err := WebSearchTool(WebSearch{AllowedDomains: domains, UserLocation: loc, ExternalWebAccess: &enabled})
	if err != nil {
		t.Fatal(err)
	}
	headers := map[string]string{"X-K": "v"}
	allowed := []string{"search"}
	mcpTool, err := MCPTool(MCP{ServerLabel: "s", ServerURL: "https://s.example", Headers: headers, AllowedTools: allowed})
	if err != nil {
		t.Fatal(err)
	}
	files := []string{"file_1"}
	code, err := CodeInterpreterTool(CodeInterpreter{FileIDs: files})
	if err != nil {
		t.Fatal(err)
	}
	fields := map[string]any{"nested": map[string]any{"k": "v"}, "list": []any{"a"}}
	generic, err := HostedTool(ToolImageGeneration, fields)
	if err != nil {
		t.Fatal(err)
	}
	tools := []model.HostedTool{fileTool, web, mcpTool, code, generic}
	want := make([][]byte, len(tools))
	for i, h := range tools {
		want[i] = bytes.Clone(h.Config)
	}

	// Modify everything reachable from the inputs.
	ids[0] = "changed"
	for i := range filters {
		filters[i] = 'X'
	}
	threshold = 0.9
	enabled = false
	loc.City = "Rome"
	domains[0] = "changed"
	headers["X-K"] = "changed"
	headers["new"] = "x"
	allowed[0] = "changed"
	files[0] = "changed"
	fields["nested"].(map[string]any)["k"] = "changed"
	fields["list"].([]any)[0] = "changed"
	fields["extra"] = 1

	for i, h := range tools {
		if !bytes.Equal(h.Config, want[i]) {
			t.Errorf("tool %d (%s) changed after its inputs did:\n got %s\nwant %s", i, h.Type, h.Config, want[i])
		}
	}
	// And the result is the caller's: changing it does not affect a rebuild.
	for i := range generic.Config {
		generic.Config[i] = 'X'
	}
	again, err := HostedTool(ToolWebSearch, nil)
	if err != nil || !bytes.Equal(again.Config, nil) {
		t.Fatalf("nil fields: %q, %v", again.Config, err)
	}
}

func TestContractHostedToolsConcurrentAndErrors(t *testing.T) {
	var wg sync.WaitGroup
	p, err := NewResponsesProvider(WithAPIKey("k"))
	if err != nil {
		t.Fatal(err)
	}
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				h, err := WebSearchTool(WebSearch{SearchContextSize: SearchContextLow})
				if err != nil || !p.SupportsHostedTool(h) {
					t.Errorf("%v %v", h, err)
					return
				}
			}
		}()
	}
	wg.Wait()
	// Failures match ErrInvalidRequest, also through wrapping.
	for name, err := range map[string]error{
		"file search without stores": func() error { _, err := FileSearchTool(FileSearch{}); return err }(),
		"type field":                 func() error { _, err := HostedTool(ToolWebSearch, map[string]any{"type": "x"}); return err }(),
		"unknown type":               func() error { _, err := HostedTool("computer", nil); return err }(),
		"unencodable":                func() error { _, err := HostedTool(ToolWebSearch, map[string]any{"c": make(chan int)}); return err }(),
		"mcp without label":          func() error { _, err := MCPTool(MCP{ServerURL: "https://x"}); return err }(),
		"container and files": func() error {
			_, err := CodeInterpreterTool(CodeInterpreter{ContainerID: "c", FileIDs: []string{"f"}})
			return err
		}(),
	} {
		if !errors.Is(fmt.Errorf("wrapped: %w", err), ErrInvalidRequest) {
			t.Errorf("%s: %v does not match ErrInvalidRequest", name, err)
		}
	}
}

func TestContractErrorTypesMatchThroughWrapping(t *testing.T) {
	api := fmt.Errorf("outer: %w", fmt.Errorf("inner: %w", &APIError{StatusCode: 429, Code: "rate_limit_exceeded"}))
	var ae *APIError
	if !errors.As(api, &ae) || ae.StatusCode != 429 || !errors.Is(api, ErrAPI) {
		t.Fatalf("APIError not matched: %v", api)
	}
	if ae.Retryable() {
		t.Error("a hand-built APIError reports Retryable")
	}
	if d, ok := ae.RetryAfter(); ok || d != 0 {
		t.Error("a hand-built APIError reports RetryAfter")
	}
	inc := fmt.Errorf("outer: %w", &IncompleteError{Reason: "max_output_tokens"})
	var ie *IncompleteError
	if !errors.As(inc, &ie) || ie.Reason != "max_output_tokens" || !errors.Is(inc, ErrIncompleteResponse) {
		t.Fatalf("IncompleteError not matched: %v", inc)
	}
	if !errors.Is((&IncompleteError{}), ErrIncompleteResponse) || (&IncompleteError{}).Error() == "" {
		t.Error("zero IncompleteError")
	}
	if !errors.Is(fmt.Errorf("w: %w", ErrInvalidResponse), model.ErrInvalidResponse) {
		t.Error("ErrInvalidResponse does not match model.ErrInvalidResponse")
	}
	if errors.Is(&APIError{}, ErrIncompleteResponse) || errors.Is(&IncompleteError{}, ErrAPI) {
		t.Error("distinct errors match each other")
	}
}

func TestContractOptionsAreReusableAndHeadersCopied(t *testing.T) {
	opts := []Option{WithAPIKey("k"), WithHeader("X-Trace", "1")}
	a, err := NewResponsesProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewChatCompletionsProvider(opts...)
	if err != nil {
		t.Fatal(err)
	}
	a.headers.Set("X-Trace", "mutated")
	if b.headers.Get("X-Trace") != "1" {
		t.Fatal("providers built from the same options share their headers")
	}
	// A header slice handed to a request is the request's own.
	h1, h2 := map[string][]string{}, map[string][]string{}
	b.setHeaders(h1, false)
	b.setHeaders(h2, false)
	h1["X-Trace"][0] = "x"
	if h2["X-Trace"][0] != "1" || b.headers.Get("X-Trace") != "1" {
		t.Fatal("request headers alias the provider's")
	}
}
