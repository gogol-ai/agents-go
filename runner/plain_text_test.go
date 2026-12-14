package runner

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/internal/faketest"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/tool"
)

func plainTool(t *testing.T, name string, fn func() tool.PlainText, opts ...tool.Option) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, name, json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (tool.PlainText, error) { return fn(), nil }, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func resultOfRun(t *testing.T, fnTool *tool.Function) (*items.FunctionResult, error) {
	t.Helper()
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	// A provider without the tool content capability must be fine.
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", fnTool.Name(), `{}`))}, faketest.Response{Response: faketest.TextResponse("done")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		return nil, err
	}
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolResult {
			return it.ToolResult, nil
		}
	}
	t.Fatal("no result")
	return nil, nil
}

func TestPlainTextIsVerbatim(t *testing.T) {
	r, err := resultOfRun(t, plainTool(t, "p", func() tool.PlainText { return `a "quoted" line` + "\n" }))
	if err != nil {
		t.Fatal(err)
	}
	if r.Output != "a \"quoted\" line\n" || r.Content != nil || r.IsError {
		t.Errorf("result = %+v", r)
	}
}

func TestOrdinaryStringStaysEncoded(t *testing.T) {
	fnTool, err := tool.FunctionOf("s", "s", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (string, error) { return "x", nil })
	if err != nil {
		t.Fatal(err)
	}
	r, err := resultOfRun(t, fnTool)
	if err != nil || r.Output != `"x"` {
		t.Errorf("%+v %v", r, err)
	}
}

func TestPlainTextLimit(t *testing.T) {
	_, err := resultOfRun(t, plainTool(t, "p", func() tool.PlainText { return tool.PlainText(strings.Repeat("a", tool.MaxOutputBytes+1)) }))
	if !errors.Is(err, tool.ErrLimitExceeded) {
		t.Errorf("err = %v", err)
	}
}

func TestNativeFormConfig(t *testing.T) {
	cfg := []byte(`{"format":{"type":"text"}}`)
	rec := &recorder{}
	hinted := logTool(t, rec, "hinted", tool.WithNativeFormConfig("test", "native", cfg))
	cfg[2] = 'X' // the tool copied it
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(hinted))
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	n := fake.Requests()[0].Tools[0].Native
	if n == nil || n.Provider != "test" || string(n.Config) != `{"format":{"type":"text"}}` {
		t.Fatalf("native = %+v", n)
	}
	n.Config[2] = 'Y' // a provider mutating its copy
	fake2 := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake2)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	if got := string(fake2.Requests()[0].Tools[0].Native.Config); got != `{"format":{"type":"text"}}` {
		t.Errorf("config = %s", got)
	}
}

func TestNativeFormConfigValidation(t *testing.T) {
	for name, opt := range map[string]tool.Option{
		"invalid JSON":   tool.WithNativeFormConfig("p", "t", []byte(`{`)),
		"empty":          tool.WithNativeFormConfig("p", "t", nil),
		"empty provider": tool.WithNativeFormConfig("", "t", []byte(`{}`)),
		"empty type":     tool.WithNativeFormConfig("p", "", []byte(`{}`)),
	} {
		_, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
			func(context.Context, struct{}) (string, error) { return "", nil }, opt)
		if !errors.Is(err, tool.ErrInvalidTool) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	_, err := tool.FunctionOf("t", "d", json.RawMessage(`{"type":"object"}`),
		func(context.Context, struct{}) (string, error) { return "", nil },
		tool.WithNativeForm("p", "t"), tool.WithNativeFormConfig("p", "t", []byte(`{}`)))
	if !errors.Is(err, tool.ErrInvalidTool) {
		t.Errorf("a second hint: err = %v", err)
	}
}
