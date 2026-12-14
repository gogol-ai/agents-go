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
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/tool"
)

func nativeCall(id, name, args string) items.FunctionCall {
	c := fc(id, name, args)
	c.Native = &items.NativeCall{Provider: "test", Type: "native", Data: []byte(`{"type":"native_call","call_id":"` + id + `"}`)}
	return c
}

func TestNativeHintReachesTheRequest(t *testing.T) {
	rec := &recorder{}
	plain := logTool(t, rec, "plain")
	hinted := logTool(t, rec, "hinted", tool.WithNativeForm("test", "native"))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(plain, hinted))
	fake := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	tools := fake.Requests()[0].Tools
	if len(tools) != 2 || tools[0].Native != nil || tools[1].Native == nil || tools[1].Native.Provider != "test" || tools[1].Native.Type != "native" || tools[1].Native.Config != nil {
		t.Fatalf("tools = %+v", tools)
	}
	if len(tools[1].Parameters) == 0 {
		t.Error("the function form must stay present")
	}
	tools[1].Native.Type = "changed" // a provider mutating its copy
	fake2 := faketest.New(faketest.Response{Response: faketest.TextResponse("ok")})
	if _, err := mustRunner(t, WithProvider(fake2)).Run(context.Background(), ag, items.UserMessage("go")); err != nil {
		t.Fatal(err)
	}
	if got := fake2.Requests()[0].Tools[1].Native.Type; got != "native" {
		t.Errorf("hint type = %q after a provider changed its copy", got)
	}
}

func TestNativeCallExecutesFromArgumentsAndIsKept(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "hinted", tool.WithNativeForm("test", "native"))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(nativeCall("c1", "hinted", `{"n":2}`))},
		faketest.Response{Response: faketest.TextResponse("done")})
	res, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
	if err != nil {
		t.Fatal(err)
	}
	if got := rec.get(); len(got) != 1 || got[0] != "hinted:2" {
		t.Fatalf("ran %v", got)
	}
	var found bool
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolCall && it.ToolCall.Native != nil && string(it.ToolCall.Native.Data) == `{"type":"native_call","call_id":"c1"}` {
			found = true
		}
	}
	if !found {
		t.Error("the history lost the native call data")
	}
	// The second request replays the call with its native data.
	var replayed bool
	for _, it := range fake.Requests()[1].Items {
		if it.Kind == items.ItemToolCall && it.ToolCall.Native != nil {
			replayed = true
		}
	}
	if !replayed {
		t.Error("the next request did not carry the native call data")
	}
}

func TestInvalidNativeCallDataIsRejected(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "hinted")
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	for name, n := range map[string]*items.NativeCall{
		"no provider": {Type: "x", Data: []byte(`{}`)},
		"no type":     {Provider: "p", Data: []byte(`{}`)},
		"bad json":    {Provider: "p", Type: "x", Data: []byte(`SECRET-{`)},
		"empty data":  {Provider: "p", Type: "x"},
	} {
		c := fc("c1", "hinted", `{"n":1}`)
		c.Native = n
		fake := faketest.New(faketest.Response{Response: callsResp(c)})
		_, err := mustRunner(t, WithProvider(fake)).Run(context.Background(), ag, items.UserMessage("go"))
		if !errors.Is(err, model.ErrInvalidResponse) || strings.Contains(err.Error(), "SECRET") {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	if len(rec.get()) != 0 {
		t.Error("a tool ran for an invalid response")
	}
}

func TestNativeCallDataSurvivesApprovalRoundTrip(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()), tool.WithNativeForm("test", "native"))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(
		faketest.Response{Response: callsResp(nativeCall("c1", "risky", `{"n":1}`))},
		faketest.Response{Response: faketest.TextResponse("ok")})
	r := mustRunner(t, WithProvider(fake))
	ie := pausedRun(t, r, ag)
	if ie.Pending[0].Tool != "risky" {
		t.Fatalf("pending %+v", ie.Pending)
	}
	data, err := json.Marshal(ie.State)
	if err != nil {
		t.Fatal(err)
	}
	var loaded RunState
	if err := loaded.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	if err := loaded.Approve("c1"); err != nil {
		t.Fatal(err)
	}
	res, err := r.Resume(context.Background(), ag, &loaded)
	if err != nil {
		t.Fatal(err)
	}
	var data2 string
	for _, it := range res.NewItems() {
		if it.Kind == items.ItemToolCall && it.ToolCall.Native != nil {
			data2 = string(it.ToolCall.Native.Data)
		}
	}
	if data2 != `{"type":"native_call","call_id":"c1"}` {
		t.Errorf("native data after resume = %q", data2)
	}
	if got := rec.get(); len(got) != 1 {
		t.Errorf("ran %v", got)
	}
}

func TestStateWithoutNativeDataLoads(t *testing.T) {
	rec := &recorder{}
	fnTool := logTool(t, rec, "risky", tool.WithNeedsApproval(tool.RequireApproval()))
	ag := mustAgent(t, "a", agent.WithModel("m"), agent.WithTools(fnTool))
	fake := faketest.New(faketest.Response{Response: callsResp(fc("c1", "risky", `{"n":1}`))})
	ie := pausedRun(t, mustRunner(t, WithProvider(fake)), ag)
	data, _ := json.Marshal(ie.State)
	if strings.Contains(string(data), `"native"`) {
		t.Errorf("a call without native data must not write the key: %s", data)
	}
	var loaded RunState
	if err := loaded.UnmarshalJSON(data); err != nil {
		t.Fatalf("load: %v", err)
	}
}
