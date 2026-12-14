package openai

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/session"
)

// mustHosted returns a function that unwraps a constructor's result.
func mustHosted(t *testing.T) func(model.HostedTool, error) model.HostedTool {
	t.Helper()
	return func(fnTool model.HostedTool, err error) model.HostedTool {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return fnTool
	}
}

// --- 5.1 generic constructor and the paired allowlists ---

func TestHostedToolItemsArePaired(t *testing.T) {
	declared := map[string]bool{}
	for typ, list := range hostedToolItems {
		if len(list) == 0 {
			t.Errorf("%s has no item types", typ)
		}
		for _, item := range list {
			declared[item] = true
			if !serverSideTypes[item] {
				t.Errorf("%s: item type %s is not a server-side type", typ, item)
			}
			// The completed call of a declarable tool is never rejected.
			out, err := convertItem(json.RawMessage(`{"type":"`+item+`","id":"x_1"}`), nil)
			if err != nil || out.Kind != model.OutputProviderItem || out.Provider.Type != item {
				t.Errorf("%s: %s converts to %+v, %v", typ, item, out, err)
			}
		}
	}
	for item := range serverSideTypes {
		if !declared[item] {
			t.Errorf("server-side type %s belongs to no declarable tool", item)
		}
	}
}

func TestHostedToolGeneric(t *testing.T) {
	fnTool := mustHosted(t)(HostedTool(ToolImageGeneration, map[string]any{"partial_images": 2, "moderation": "low"}))
	if fnTool.Provider != "openai" || fnTool.Type != "image_generation" {
		t.Fatalf("tool = %+v", fnTool)
	}
	assertJSON(t, fnTool.Config, `{"partial_images":2,"moderation":"low"}`)

	bare := mustHosted(t)(HostedTool(ToolWebSearch, nil))
	if bare.Config != nil {
		t.Fatalf("config = %s", bare.Config)
	}
	for _, typ := range []string{ToolWebSearch, ToolImageGeneration} {
		mustHosted(t)(HostedTool(typ, map[string]any{}))
	}
	mustHosted(t)(HostedTool(ToolFileSearch, map[string]any{"vector_store_ids": []string{"vs_1"}}))
	mustHosted(t)(HostedTool(ToolCodeInterpreter, map[string]any{"container": "cntr_1"}))
	mustHosted(t)(HostedTool(ToolMCP, map[string]any{"server_label": "docs", "server_url": "https://example.com/mcp", "require_approval": "never"}))
}

func TestHostedToolGenericRejects(t *testing.T) {
	const marker = "SECRET-MARKER"
	cases := map[string]struct {
		typ    string
		fields map[string]any
	}{
		"type field":       {ToolWebSearch, map[string]any{"type": "web_search", "k": marker}},
		"unencodable":      {ToolWebSearch, map[string]any{"k": math.NaN(), "s": marker}},
		"computer":         {"computer_use_preview", map[string]any{"k": marker}},
		"shell":            {"shell", nil},
		"apply patch":      {"apply_patch", nil},
		"custom":           {"custom", map[string]any{"name": marker}},
		"function":         {"function", map[string]any{"name": marker}},
		"local shell":      {"local_shell", nil},
		"tool search":      {"tool_search", nil},
		"preview search":   {"web_search_preview", nil},
		"empty type":       {"", nil},
		"file search bare": {ToolFileSearch, map[string]any{"max_num_results": 3}},
		"interpreter bare": {ToolCodeInterpreter, nil},
	}
	for name, c := range cases {
		_, err := HostedTool(c.typ, c.fields)
		if !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
			continue
		}
		if strings.Contains(err.Error(), marker) {
			t.Errorf("%s: message quotes a field: %q", name, err)
		}
	}
}

// --- 5.2 typed helpers ---

func TestTypedHostedTools(t *testing.T) {
	no := false
	threshold := 0.5
	cases := []struct {
		name string
		tool func() (model.HostedTool, error)
		typ  string
		want string
	}{
		{"web search zero", func() (model.HostedTool, error) { return WebSearchTool(WebSearch{}) }, "web_search", ""},
		{"web search full", func() (model.HostedTool, error) {
			return WebSearchTool(WebSearch{
				SearchContextSize: SearchContextLow,
				AllowedDomains:    []string{"go.dev"},
				UserLocation:      &Location{City: "Oslo", Country: "NO", Timezone: "Europe/Oslo"},
				ExternalWebAccess: &no,
			})
		}, "web_search", `{"search_context_size":"low","filters":{"allowed_domains":["go.dev"]},
			"user_location":{"type":"approximate","city":"Oslo","country":"NO","timezone":"Europe/Oslo"},
			"external_web_access":false}`},
		{"web search empty location", func() (model.HostedTool, error) {
			return WebSearchTool(WebSearch{UserLocation: &Location{}})
		}, "web_search", `{"user_location":{"type":"approximate"}}`},
		{"file search", func() (model.HostedTool, error) {
			return FileSearchTool(FileSearch{
				VectorStoreIDs: []string{"vs_1", "vs_2"}, MaxNumResults: 5,
				Filters: json.RawMessage(`{"type":"eq","key":"lang","value":"go"}`),
				Ranker:  "auto", ScoreThreshold: &threshold,
			})
		}, "file_search", `{"vector_store_ids":["vs_1","vs_2"],"max_num_results":5,
			"filters":{"type":"eq","key":"lang","value":"go"},
			"ranking_options":{"ranker":"auto","score_threshold":0.5}}`},
		{"file search minimal", func() (model.HostedTool, error) {
			return FileSearchTool(FileSearch{VectorStoreIDs: []string{"vs_1"}})
		}, "file_search", `{"vector_store_ids":["vs_1"]}`},
		{"code interpreter auto", func() (model.HostedTool, error) { return CodeInterpreterTool(CodeInterpreter{}) },
			"code_interpreter", `{"container":{"type":"auto"}}`},
		{"code interpreter auto with files", func() (model.HostedTool, error) {
			return CodeInterpreterTool(CodeInterpreter{FileIDs: []string{"file_1"}, MemoryLimit: "4g"})
		}, "code_interpreter", `{"container":{"type":"auto","file_ids":["file_1"],"memory_limit":"4g"}}`},
		{"code interpreter container", func() (model.HostedTool, error) {
			return CodeInterpreterTool(CodeInterpreter{ContainerID: "cntr_1"})
		}, "code_interpreter", `{"container":"cntr_1"}`},
		{"image generation zero", func() (model.HostedTool, error) { return ImageGenerationTool(ImageGeneration{}) },
			"image_generation", ""},
		{"image generation", func() (model.HostedTool, error) {
			return ImageGenerationTool(ImageGeneration{Model: "gpt-image-2", Size: "1024x1024",
				Quality: ImageQualityLow, OutputFormat: ImageFormatWebP, Background: ImageBackgroundTransparent})
		}, "image_generation", `{"model":"gpt-image-2","size":"1024x1024","quality":"low","output_format":"webp","background":"transparent"}`},
	}
	for _, c := range cases {
		fnTool, err := c.tool()
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if fnTool.Provider != "openai" || fnTool.Type != c.typ {
			t.Errorf("%s: tool = %+v", c.name, fnTool)
		}
		if c.want == "" {
			if fnTool.Config != nil {
				t.Errorf("%s: config = %s", c.name, fnTool.Config)
			}
			continue
		}
		t.Run(c.name, func(t *testing.T) { assertJSON(t, fnTool.Config, c.want) })
	}
}

func TestTypedHostedToolsReject(t *testing.T) {
	cases := map[string]func() (model.HostedTool, error){
		"file search without stores": func() (model.HostedTool, error) { return FileSearchTool(FileSearch{MaxNumResults: 3}) },
		"file search bad filters": func() (model.HostedTool, error) {
			return FileSearchTool(FileSearch{VectorStoreIDs: []string{"vs_1"}, Filters: json.RawMessage(`{"a":`)})
		},
		"container with files": func() (model.HostedTool, error) {
			return CodeInterpreterTool(CodeInterpreter{ContainerID: "cntr_1", FileIDs: []string{"file_1"}})
		},
		"container with memory": func() (model.HostedTool, error) {
			return CodeInterpreterTool(CodeInterpreter{ContainerID: "cntr_1", MemoryLimit: "4g"})
		},
	}
	for name, build := range cases {
		if _, err := build(); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

// --- 5.3 support and request mapping ---

func TestSupportsHostedTool(t *testing.T) {
	p := &ResponsesProvider{}
	var _ model.HostedToolProvider = p
	search := mustHosted(t)(WebSearchTool(WebSearch{SearchContextSize: SearchContextHigh}))
	if !p.SupportsHostedTool(search) {
		t.Fatal("web search unsupported")
	}
	// A hand-built tool is checked like a constructed one.
	if !p.SupportsHostedTool(model.HostedTool{Provider: "openai", Type: "web_search", Config: []byte(`{"type":"web_search"}`)}) {
		t.Fatal("hand-built web search unsupported")
	}
	unsupported := map[string]model.HostedTool{
		"other provider":  {Provider: "anthropic", Type: "web_search"},
		"no provider":     {Type: "web_search"},
		"computer":        {Provider: "openai", Type: "computer_use_preview"},
		"shell":           {Provider: "openai", Type: "shell"},
		"function":        {Provider: "openai", Type: "function", Config: []byte(`{"name":"f"}`)},
		"type mismatch":   {Provider: "openai", Type: "web_search", Config: []byte(`{"type":"shell"}`)},
		"type not string": {Provider: "openai", Type: "web_search", Config: []byte(`{"type":1}`)},
		"array config":    {Provider: "openai", Type: "web_search", Config: []byte(`[]`)},
		"null config":     {Provider: "openai", Type: "web_search", Config: []byte(`null`)},
		"file search":     {Provider: "openai", Type: "file_search", Config: []byte(`{"vector_store_ids":[]}`)},
		"interpreter":     {Provider: "openai", Type: "code_interpreter", Config: []byte(`{"container":7}`)},
		"mcp approvals":   {Provider: "openai", Type: "mcp", Config: []byte(`{"server_label":"d","server_url":"https://e.example"}`)},
	}
	for name, fnTool := range unsupported {
		if p.SupportsHostedTool(fnTool) {
			t.Errorf("%s: supported", name)
		}
	}
}

func TestBuildRequestWithHostedTools(t *testing.T) {
	search := mustHosted(t)(WebSearchTool(WebSearch{SearchContextSize: SearchContextLow}))
	images := mustHosted(t)(ImageGenerationTool(ImageGeneration{}))
	got := mustBuild(t, model.Request{
		Model:       "m",
		Tools:       []model.ToolDefinition{{Name: "get_weather", Description: "Weather"}},
		HostedTools: []model.HostedTool{search, images},
	})
	assertJSON(t, field(t, got, "tools"), `[
		{"type":"function","name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{}},"strict":false},
		{"type":"web_search","search_context_size":"low"},
		{"type":"image_generation"}]`)

	only := mustBuild(t, model.Request{
		Model:       "m",
		HostedTools: []model.HostedTool{search},
		Settings:    model.Settings{ToolChoice: model.ToolChoiceRequired},
	})
	assertJSON(t, field(t, only, "tools"), `[{"type":"web_search","search_context_size":"low"}]`)
	assertJSON(t, field(t, only, "tool_choice"), `"required"`)

	// A matching "type" inside a hand-built configuration is sent once.
	hand := mustBuild(t, model.Request{Model: "m", HostedTools: []model.HostedTool{
		{Provider: "openai", Type: "web_search", Config: []byte(`{"type":"web_search","external_web_access":false}`)}}})
	assertJSON(t, field(t, hand, "tools"), `[{"type":"web_search","external_web_access":false}]`)
}

func TestBuildRequestRejectsUnsupportedHostedTool(t *testing.T) {
	const marker = "SECRET-MARKER"
	bad := []model.HostedTool{
		{Provider: "other", Type: "web_search", Config: []byte(`{"k":"` + marker + `"}`)},
		{Provider: "openai", Type: "shell", Config: []byte(`{"k":"` + marker + `"}`)},
		{Provider: "openai", Type: "web_search", Config: []byte(`{"type":"mcp","k":"` + marker + `"}`)},
	}
	srv, rec := testServer(t, func(w http.ResponseWriter, _ *http.Request, _ int) { w.WriteHeader(http.StatusOK) })
	p, _ := newTestProvider(t, srv)
	for i, fnTool := range bad {
		req := model.Request{Model: "m", Items: []items.Item{userItem("hi")}, HostedTools: []model.HostedTool{fnTool}}
		_, err := p.Generate(context.Background(), req)
		if !errors.Is(err, ErrInvalidRequest) || strings.Contains(err.Error(), marker) {
			t.Errorf("tool %d: Generate err = %v", i, err)
		}
		for _, serr := range p.GenerateStream(context.Background(), req) {
			if !errors.Is(serr, ErrInvalidRequest) {
				t.Errorf("tool %d: stream err = %v", i, serr)
			}
		}
	}
	if rec.calls() != 0 {
		t.Fatalf("HTTP requests made: %d", rec.calls())
	}
}

// --- 5.4 MCP ---

func TestMCPTool(t *testing.T) {
	fnTool := mustHosted(t)(MCPTool(MCP{
		ServerLabel: "docs", ServerURL: "https://example.com/mcp", Authorization: "tok",
		Headers: map[string]string{"X-Team": "a"}, AllowedTools: []string{"search"}, ServerDescription: "Docs",
	}))
	if fnTool.Type != "mcp" {
		t.Fatalf("tool = %+v", fnTool)
	}
	assertJSON(t, fnTool.Config, `{"server_label":"docs","server_url":"https://example.com/mcp","authorization":"tok",
		"headers":{"X-Team":"a"},"allowed_tools":["search"],"server_description":"Docs","require_approval":"never"}`)
	connector := mustHosted(t)(MCPTool(MCP{ServerLabel: "drive", ConnectorID: "connector_googledrive"}))
	assertJSON(t, connector.Config, `{"server_label":"drive","connector_id":"connector_googledrive","require_approval":"never"}`)
}

func TestMCPToolRejects(t *testing.T) {
	const token = "SECRET-TOKEN"
	base := func(extra map[string]any) map[string]any {
		f := map[string]any{"server_label": "docs", "server_url": "https://example.com/mcp",
			"authorization": token, "headers": map[string]string{"X-Key": token}}
		for k, v := range extra {
			if v == nil {
				delete(f, k)
			} else {
				f[k] = v
			}
		}
		return f
	}
	generic := map[string]map[string]any{
		"approval missing": base(nil),
		"approval always":  base(map[string]any{"require_approval": "always"}),
		"approval filter":  base(map[string]any{"require_approval": map[string]any{"never": map[string]any{"tool_names": []string{"search"}}}}),
		"approval null":    base(map[string]any{"require_approval": json.RawMessage("null")}),
		"no label":         base(map[string]any{"require_approval": "never", "server_label": nil}),
		"empty label":      base(map[string]any{"require_approval": "never", "server_label": ""}),
		"no endpoint":      base(map[string]any{"require_approval": "never", "server_url": nil}),
	}
	for name, fields := range generic {
		_, err := HostedTool(ToolMCP, fields)
		if !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("%s: err = %v", name, err)
			continue
		}
		if msg := err.Error(); strings.Contains(msg, token) || !strings.Contains(msg, `"mcp"`) {
			t.Errorf("%s: message %q", name, msg)
		}
	}
	typed := map[string]MCP{
		"no label":    {ServerURL: "https://example.com/mcp", Authorization: token},
		"no endpoint": {ServerLabel: "docs", Authorization: token, Headers: map[string]string{"X-Key": token}},
	}
	for name, c := range typed {
		_, err := MCPTool(c)
		if !errors.Is(err, ErrInvalidRequest) || strings.Contains(err.Error(), token) {
			t.Errorf("typed %s: err = %v", name, err)
		}
	}
	// The same checks guard a hand-built tool at request time.
	hand := model.HostedTool{Provider: "openai", Type: "mcp",
		Config: []byte(`{"server_label":"docs","server_url":"https://example.com/mcp","authorization":"` + token + `","require_approval":"always"}`)}
	_, _, err := buildRequest(model.Request{Model: "m", HostedTools: []model.HostedTool{hand}}, false)
	if !errors.Is(err, ErrInvalidRequest) || strings.Contains(err.Error(), token) {
		t.Errorf("hand-built: err = %v", err)
	}
}

func TestRunWithMCPToolRejectsApprovalRequest(t *testing.T) {
	srv, rec := serveJSON(t, "mcp_approval.json")
	p, _ := newTestProvider(t, srv)
	fnTool := mustHosted(t)(MCPTool(MCP{ServerLabel: "docs", ServerURL: "https://example.com/mcp"}))
	a, err := agent.New("A", agent.WithModel("m"), agent.WithHostedTools(fnTool))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runWith(t, p, a, "hi"); !errors.Is(err, model.ErrUnsupportedAction) {
		t.Fatalf("err = %v", err)
	}
	assertJSON(t, field(t, rec.body(0), "tools"),
		`[{"type":"mcp","server_label":"docs","server_url":"https://example.com/mcp","require_approval":"never"}]`)
}

// --- 5.5 round trip ---

func TestRunWithWebSearchToolRoundTrip(t *testing.T) {
	srv, rec := serveJSON(t, "web_search.json", "text.json")
	p, _ := newTestProvider(t, srv)
	fnTool := mustHosted(t)(WebSearchTool(WebSearch{SearchContextSize: SearchContextLow}))
	settings := Settings{Include: []string{IncludeWebSearchSources}}.Apply(model.Settings{ToolChoice: model.ToolChoiceAuto})
	a, err := agent.New("Researcher", agent.WithModel("m"),
		agent.WithHostedTools(fnTool), agent.WithModelSettings(settings))
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(p))
	if err != nil {
		t.Fatal(err)
	}
	sess := session.NewMemory()
	first, err := r.Run(context.Background(), a, items.UserMessage("weather in oslo?"), runner.WithSession(sess))
	if err != nil {
		t.Fatal(err)
	}
	if first.FinalOutput != "It is sunny." || first.Turns != 1 {
		t.Fatalf("first = %+v", first)
	}
	if _, err := r.Run(context.Background(), a, items.UserMessage("and tomorrow?"), runner.WithSession(sess)); err != nil {
		t.Fatal(err)
	}
	if rec.calls() != 2 {
		t.Fatalf("calls = %d", rec.calls())
	}
	for i := range 2 {
		assertJSON(t, field(t, rec.body(i), "tools"), `[{"type":"web_search","search_context_size":"low"}]`)
		assertJSON(t, field(t, rec.body(i), "tool_choice"), `"auto"`)
		assertJSON(t, field(t, rec.body(i), "include"), `["web_search_call.action.sources"]`)
	}
	// The completed call is replayed byte for byte, in its place.
	var input []json.RawMessage
	if err := json.Unmarshal(field(t, rec.body(1), "input"), &input); err != nil {
		t.Fatal(err)
	}
	const item = `{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"oslo weather"}}`
	if len(input) != 4 || string(input[1]) != item {
		t.Fatalf("replayed input = %s", field(t, rec.body(1), "input"))
	}
}

func TestIncludeIsNotAddedForHostedTools(t *testing.T) {
	fnTool := mustHosted(t)(FileSearchTool(FileSearch{VectorStoreIDs: []string{"vs_1"}}))
	got := mustBuild(t, model.Request{Model: "m", HostedTools: []model.HostedTool{fnTool}})
	if field(t, got, "include") != nil {
		t.Fatalf("include added: %s", got)
	}
	with := mustBuild(t, model.Request{Model: "m", HostedTools: []model.HostedTool{fnTool},
		Settings: Settings{Include: []string{IncludeFileSearchResults, IncludeCodeInterpreterOutputs}}.Apply(model.Settings{})})
	assertJSON(t, field(t, with, "include"), `["file_search_call.results","code_interpreter_call.outputs"]`)
}

func TestRunnerRejectsUndeclarableHostedTool(t *testing.T) {
	srv, rec := serveJSON(t, "text.json")
	p, _ := newTestProvider(t, srv)
	a, err := agent.New("A", agent.WithModel("m"),
		agent.WithHostedTools(model.HostedTool{Provider: "openai", Type: "shell"}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runWith(t, p, a, "hi"); !errors.Is(err, runner.ErrUnsupportedHostedTool) || rec.calls() != 0 {
		t.Fatalf("err = %v, calls = %d", err, rec.calls())
	}
}
