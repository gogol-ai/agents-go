package tool_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/gogol-ai/agents-go/tool"
)

var objSchema = json.RawMessage(`{"type":"object"}`)

type rawArgs struct {
	Payload json.RawMessage `json:"payload"`
	Tags    []string        `json:"tags"`
}

const rawArgsSchema = `{"type":"object","properties":{"payload":{},"tags":{"type":"array","items":{"type":"string"}}},"required":["payload","tags"],"additionalProperties":false}`

// Prepare decodes into memory of its own: the caller may reuse args at once.
func TestPrepareDoesNotKeepArguments(t *testing.T) {
	var seen rawArgs
	fn, err := tool.FunctionOf("t", "d", json.RawMessage(rawArgsSchema),
		func(_ context.Context, in rawArgs) (string, error) { seen = in; return "ok", nil })
	if err != nil {
		t.Fatal(err)
	}
	args := json.RawMessage(`{"payload":{"a":1},"tags":["x"]}`)
	inv, err := fn.Prepare(args)
	if err != nil {
		t.Fatal(err)
	}
	for i := range args {
		args[i] = 'X'
	}
	if _, err := inv(context.Background()); err != nil {
		t.Fatal(err)
	}
	if string(seen.Payload) != `{"a":1}` || len(seen.Tags) != 1 || seen.Tags[0] != "x" {
		t.Fatalf("handler saw %s %v: Prepare kept the caller's args", seen.Payload, seen.Tags)
	}
}

// Prepare errors: ErrArguments with an empty CallID and Tool, ErrLimitExceeded
// for oversized arguments, and nil args are invalid JSON.
func TestPrepareErrorTargets(t *testing.T) {
	fn, err := tool.FunctionOf("t", "d", objSchema, noopHandler)
	if err != nil {
		t.Fatal(err)
	}
	for name, args := range map[string]json.RawMessage{"nil": nil, "empty": {}, "array": json.RawMessage(`[]`), "trailing": json.RawMessage(`{} {}`)} {
		_, err := fn.Prepare(args)
		var ae *tool.ArgumentsError
		if !errors.Is(err, tool.ErrArguments) || !errors.As(fmt.Errorf("w: %w", err), &ae) {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if ae.CallID != "" || ae.Tool != "" || ae.Reason != tool.ArgumentsInvalidJSON {
			t.Errorf("%s: %+v, want empty CallID and Tool", name, ae)
		}
	}
	big := json.RawMessage(`{"a":"` + string(make([]byte, tool.MaxArgumentsBytes)) + `"}`)
	if _, err := fn.Prepare(big); !errors.Is(err, tool.ErrLimitExceeded) || errors.Is(err, tool.ErrArguments) {
		t.Fatalf("oversized arguments: %v", err)
	}
}

// Errors reach their causes through wrapping, with Is and As.
func TestErrorTypesUnwrap(t *testing.T) {
	cause := errors.New("policy failed")
	ace := &tool.ApprovalCheckError{CallID: "c", Tool: "t", Err: cause}
	wrapped := fmt.Errorf("run: %w", ace)
	var got *tool.ApprovalCheckError
	if !errors.Is(wrapped, tool.ErrApprovalCheckFailed) || !errors.Is(wrapped, cause) || !errors.As(wrapped, &got) || got != ace {
		t.Fatalf("ApprovalCheckError: %v", wrapped)
	}
	panicked := &tool.ApprovalCheckError{CallID: "c", Tool: "t"}
	if !errors.Is(panicked, tool.ErrApprovalCheckFailed) || len(panicked.Unwrap()) != 1 || panicked.Error() == "" {
		t.Fatalf("recovered panic: %v", panicked)
	}

	inner := errors.New("schema says no")
	ae := &tool.ArgumentsError{CallID: "c", Tool: "t", Reason: tool.ArgumentsSchemaViolation, Err: inner}
	var gotA *tool.ArgumentsError
	w := fmt.Errorf("x: %w", ae)
	if !errors.Is(w, tool.ErrArguments) || !errors.Is(w, inner) || !errors.As(w, &gotA) || gotA.Reason != tool.ArgumentsSchemaViolation {
		t.Fatalf("ArgumentsError: %v", w)
	}
	if errors.Is(ae, tool.ErrExecution) || errors.Is(ae, tool.ErrInvalidTool) {
		t.Fatal("ArgumentsError matches unrelated sentinels")
	}
	if (&tool.ArgumentsError{}).Error() == "" || tool.ArgumentsReason(99).String() == "" {
		t.Fatal("zero error values must still describe themselves")
	}

	te := &tool.TimeoutError{Tool: "t", CallID: "c", Timeout: time.Second}
	var gotT *tool.TimeoutError
	w = fmt.Errorf("x: %w", te)
	if !errors.Is(w, tool.ErrTimeout) || !errors.Is(w, tool.ErrExecution) || !errors.As(w, &gotT) || gotT.Timeout != time.Second {
		t.Fatalf("TimeoutError: %v", w)
	}
}

// A guardrail list on a tool fails with ErrInvalidTool, a guardrail
// definition with ErrInvalidGuardrail, and they are distinct.
func TestGuardrailErrorTargets(t *testing.T) {
	allow := func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	}
	if _, err := tool.NewInputGuardrail("", allow); !errors.Is(err, tool.ErrInvalidGuardrail) || errors.Is(err, tool.ErrInvalidTool) {
		t.Fatalf("definition: %v", err)
	}
	g, _ := tool.NewInputGuardrail("g", allow)
	_, err := tool.FunctionOf("t", "d", objSchema, noopHandler, tool.WithInputGuardrails(g, g))
	if !errors.Is(err, tool.ErrInvalidTool) || errors.Is(err, tool.ErrInvalidGuardrail) {
		t.Fatalf("list: %v", err)
	}
	// Zero guardrails are rejected on registration.
	_, err = tool.FunctionOf("t", "d", objSchema, noopHandler, tool.WithInputGuardrails(&tool.InputGuardrail{}))
	if !errors.Is(err, tool.ErrInvalidTool) {
		t.Fatalf("zero guardrail: %v", err)
	}
	_, err = tool.FunctionOf("t", "d", objSchema, noopHandler, tool.WithOutputGuardrails(&tool.OutputGuardrail{}))
	if !errors.Is(err, tool.ErrInvalidTool) {
		t.Fatalf("zero output guardrail: %v", err)
	}
}

// Guards.SetIn copies what it is given and keeps nothing of the caller's slice.
func TestGuardsSetCopiesAndCountsEmpty(t *testing.T) {
	allow := func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	}
	g1, _ := tool.NewInputGuardrail("a", allow)
	g2, _ := tool.NewInputGuardrail("b", allow)
	list := []*tool.InputGuardrail{g1, g2}
	var gs tool.Guards
	if gs.In != nil || gs.Out != nil {
		t.Fatal("zero Guards has no guardrails")
	}
	if err := gs.SetIn(list); err != nil {
		t.Fatal(err)
	}
	list[0] = nil
	*g2 = tool.InputGuardrail{}
	if len(gs.In) != 2 || gs.In[0] == nil || gs.In[0].Name() != "a" || gs.In[1].Name() != "b" || gs.In[0] == g1 {
		t.Fatalf("SetIn kept the caller's memory: %+v", gs.In)
	}
	if err := gs.SetIn(nil); err == nil {
		t.Fatal("second SetIn must fail")
	}
	var empty tool.Guards
	if err := empty.SetOut(nil); err != nil || empty.Out == nil || len(empty.Out) != 0 {
		t.Fatalf("SetOut(nil) = %v, Out = %#v: want an empty non-nil list", err, empty.Out)
	}
	if err := empty.SetOut(nil); err == nil {
		t.Fatal("an empty registration still counts as given")
	}
	if err := (&tool.Guards{}).SetIn([]*tool.InputGuardrail{nil}); err == nil {
		t.Fatal("nil guardrail must be rejected")
	}
	var zero *tool.InputGuardrail
	defer func() {
		if recover() == nil {
			t.Error("Name on a nil guardrail is documented to panic")
		}
	}()
	_ = zero.Name()
}

// A decision's info is held, not copied (documented).
func TestTripwireInfoIsShared(t *testing.T) {
	info := &struct{ N int }{1}
	d := tool.Tripwire(info)
	if d.Info() != any(info) || d.Kind() != tool.DecideTripwire {
		t.Fatal("Info must be the value given")
	}
	if tool.Tripwire(nil).Info() != nil {
		t.Fatal("nil info is valid")
	}
	var zero tool.GuardrailDecision
	if zero.Kind() != tool.DecideAllow || zero.Message() != "" || zero.Info() != nil {
		t.Fatal("zero decision allows")
	}
}

// The accessors return the very functions the tool was built with, and
// CloneApprovalRequest copies the arguments.
func TestCallbacksAreSharedAndRequestsCopied(t *testing.T) {
	called := 0
	pol := func(context.Context, tool.ApprovalInput) (bool, error) { called++; return true, nil }
	en := func(context.Context, tool.IsEnabledInput) (bool, error) { called++; return true, nil }
	fn, err := tool.FunctionOf("t", "d", objSchema, noopHandler, tool.WithNeedsApproval(pol), tool.WithIsEnabled(en))
	if err != nil {
		t.Fatal(err)
	}
	if reflect.ValueOf(fn.Approval()).Pointer() != reflect.ValueOf(tool.ApprovalPolicy(pol)).Pointer() ||
		reflect.ValueOf(fn.IsEnabled()).Pointer() != reflect.ValueOf(tool.IsEnabledFunc(en)).Pointer() {
		t.Fatal("accessors must return the functions given")
	}
	for name, err := range map[string]error{
		"nil approval": tool.CheckApprovalPolicy(nil, nil), "second approval": tool.CheckApprovalPolicy(pol, pol),
		"nil enabled": tool.CheckIsEnabled(nil, nil), "second enabled": tool.CheckIsEnabled(en, en),
	} {
		if err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if tool.CheckApprovalPolicy(pol, nil) != nil || tool.CheckIsEnabled(en, nil) != nil {
		t.Fatal("a first non-nil registration must be accepted")
	}
	if ok, err := tool.RequireApproval()(context.Background(), tool.ApprovalInput{}); !ok || err != nil {
		t.Fatal("RequireApproval")
	}

	r := tool.ApprovalRequest{CallID: "c", Arguments: json.RawMessage(`{"a":1}`)}
	c := tool.CloneApprovalRequest(r)
	c.Arguments[2] = 'X'
	if string(r.Arguments) != `{"a":1}` {
		t.Fatal("CloneApprovalRequest shares Arguments")
	}
}

// Options are reusable and a nil option is an error.
func TestOptionsReuseAndNil(t *testing.T) {
	opts := []tool.Option{tool.WithNativeFormConfig("p", "k", []byte(`{"a":1}`)), tool.WithTimeout(time.Second), tool.WithNeedsApproval(tool.RequireApproval())}
	a, err := tool.FunctionOf("a", "d", objSchema, noopHandler, opts...)
	if err != nil {
		t.Fatal(err)
	}
	b, err := tool.FunctionOf("b", "d", objSchema, noopHandler, opts...)
	if err != nil {
		t.Fatalf("reusing options: %v", err)
	}
	a.NativeForm().Config[0] = 'X'
	if a.NativeForm() == b.NativeForm() || string(b.NativeForm().Config) != `{"a":1}` {
		t.Fatal("tools built with the same option share their native form")
	}
	for _, build := range []func() error{
		func() error { _, err := tool.FunctionOf("a", "d", objSchema, noopHandler, nil); return err },
		func() error { _, err := tool.FunctionFor("a", "d", noopHandler, nil); return err },
	} {
		if err := build(); !errors.Is(err, tool.ErrInvalidTool) {
			t.Fatalf("nil option: %v", err)
		}
	}
	// A native form config given as raw bytes is copied when the tool is built.
	raw := []byte(`{"a":1}`)
	fn, err := tool.FunctionOf("c", "d", objSchema, noopHandler, tool.WithNativeFormConfig("p", "k", raw))
	if err != nil {
		t.Fatal(err)
	}
	raw[2] = 'X'
	if string(fn.NativeForm().Config) != `{"a":1}` {
		t.Fatal("tool kept the caller's raw config")
	}
}

// Construction errors: the result is nil, and FunctionFor matches both
// sentinels for a type without a schema.
func TestConstructionErrors(t *testing.T) {
	fn, err := tool.FunctionFor("t", "d", func(context.Context, int) (string, error) { return "", nil })
	if fn != nil || !errors.Is(err, tool.ErrInvalidTool) || !errors.Is(err, schema.ErrGeneration) {
		t.Fatalf("FunctionFor(int) = %v, %v", fn, err)
	}
	fn, err = tool.FunctionOf[map[string]any, string]("t", "d", objSchema, nil)
	if fn != nil || !errors.Is(err, tool.ErrInvalidTool) {
		t.Fatalf("nil handler: %v, %v", fn, err)
	}
	var zero tool.Function
	if zero.Valid() || zero.Name() != "" || zero.Timeout() != 0 || zero.Guards().In != nil {
		t.Fatal("zero Function reports zero values and is invalid")
	}
}

// Content is copied out of the handler's memory: the Outcome owns its parts.
func TestInvocationContentIsIndependent(t *testing.T) {
	data := []byte("png")
	fn, err := tool.FunctionOf("shot", "d", objSchema, func(context.Context, struct{}) (tool.Content, error) {
		return tool.Content{Text: "t", Parts: []items.ContentPart{items.ImageData("image/png", data)}}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !fn.ReturnsContent() {
		t.Fatal("ReturnsContent")
	}
	inv, err := fn.Prepare(json.RawMessage(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	out, err := inv(context.Background())
	if err != nil || out.Content == nil {
		t.Fatalf("outcome %+v, %v", out, err)
	}
	data[0] = 'X'
	if string(out.Content.Parts[0].Data) != "png" {
		t.Fatal("Outcome.Content aliases the handler's memory")
	}
	// Invalid content is an ErrResult.
	bad, _ := tool.FunctionOf("bad", "d", objSchema, func(context.Context, struct{}) (tool.Content, error) {
		return tool.Content{Parts: []items.ContentPart{{}}}, nil
	})
	inv, _ = bad.Prepare(json.RawMessage(`{}`))
	if _, err := inv(context.Background()); !errors.Is(err, tool.ErrResult) {
		t.Fatalf("invalid content: %v", err)
	}
	// Too large output is ErrLimitExceeded.
	huge, _ := tool.FunctionOf("huge", "d", objSchema, func(context.Context, struct{}) (tool.PlainText, error) {
		return tool.PlainText(make([]byte, tool.MaxOutputBytes+1)), nil
	})
	inv, _ = huge.Prepare(json.RawMessage(`{}`))
	if _, err := inv(context.Background()); !errors.Is(err, tool.ErrLimitExceeded) {
		t.Fatalf("huge output: %v", err)
	}
	// An unserializable output is ErrResult and keeps its cause.
	unser, _ := tool.FunctionOf("u", "d", objSchema, func(context.Context, struct{}) (chan int, error) { return make(chan int), nil })
	inv, _ = unser.Prepare(json.RawMessage(`{}`))
	var ute *json.UnsupportedTypeError
	if _, err := inv(context.Background()); !errors.Is(err, tool.ErrResult) || !errors.As(err, &ute) {
		t.Fatalf("unserializable output: %v", err)
	}
}

// WithDeadline: a call that outlives d is a timeout; a cancelled parent stays
// a cancellation; a non-positive d times out at once.
func TestWithDeadline(t *testing.T) {
	slow := func(ctx context.Context) (tool.Outcome, error) {
		<-ctx.Done()
		return tool.Outcome{Output: "late"}, nil
	}
	out, err := tool.WithDeadline(slow, 10*time.Millisecond)(context.Background())
	if err != nil || !out.TimedOut || out.Output != "" {
		t.Fatalf("timeout: %+v, %v", out, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	out, err = tool.WithDeadline(slow, time.Hour)(ctx)
	if err != nil || out.TimedOut || out.Output != "late" {
		t.Fatalf("cancelled parent: %+v, %v", out, err)
	}
	out, _ = tool.WithDeadline(slow, 0)(context.Background())
	if !out.TimedOut {
		t.Fatal("a zero deadline must time out")
	}
	fast := func(context.Context) (tool.Outcome, error) { return tool.Outcome{Output: "ok"}, nil }
	if out, _ := tool.WithDeadline(fast, time.Hour)(context.Background()); out.TimedOut || out.Output != "ok" {
		t.Fatalf("fast call: %+v", out)
	}
}

// A Function shared by goroutines: Prepare and Invocations of one Function,
// accessors, and guardrail Check run concurrently without races when the
// handler and callbacks are safe.
func TestFunctionConcurrentUse(t *testing.T) {
	var mu sync.Mutex
	total := 0
	g, _ := tool.NewInputGuardrail("g", func(_ context.Context, in tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		in.Arguments[0] = '{' // the input is the guardrail's own
		return tool.Allow(), nil
	})
	type args struct {
		N int `json:"n"`
	}
	fn, err := tool.FunctionFor("add", "d", func(_ context.Context, in args) (int, error) {
		mu.Lock()
		defer mu.Unlock()
		total += in.N
		return total, nil
	}, tool.WithInputGuardrails(g), tool.WithNativeFormConfig("p", "k", []byte(`{}`)), tool.WithTimeout(time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				inv, err := fn.Prepare(json.RawMessage(`{"n":1}`))
				if err != nil {
					t.Error(err)
					return
				}
				if _, err := inv(context.Background()); err != nil {
					t.Error(err)
					return
				}
				gs := fn.Guards()
				if _, err := gs.In[0].Check(context.Background(), tool.InputGuardrailInput{Arguments: json.RawMessage(`{}`)}); err != nil {
					t.Error(err)
				}
				fn.NativeForm().Config[0] = 'x' // own copy
				_ = fn.Schema()
				_ = fn.Name()
			}
		}()
	}
	wg.Wait()
	if total != 400 {
		t.Fatalf("total = %d, want 400", total)
	}
}

// An Invocation shares its decoded input between runs: preparing again
// gives an independent one (documented).
func TestPrepareGivesIndependentInputs(t *testing.T) {
	fn, err := tool.FunctionOf("t", "d", json.RawMessage(rawArgsSchema), func(_ context.Context, in rawArgs) (int, error) {
		in.Tags[0] += "!"
		return len(in.Tags[0]), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	args := json.RawMessage(`{"payload":1,"tags":["x"]}`)
	for i := 0; i < 2; i++ {
		inv, err := fn.Prepare(args)
		if err != nil {
			t.Fatal(err)
		}
		out, err := inv(context.Background())
		if err != nil || out.Output != "2" {
			t.Fatalf("run %d: %+v %v, want output 2 (a fresh input each time)", i, out, err)
		}
	}
}

// Options copy their arguments when they are created: changes made between
// creating the option and building the tool do not reach the tool.
func TestOptionsCopyWhenCreated(t *testing.T) {
	raw := []byte(`{"a":1}`)
	optNative := tool.WithNativeFormConfig("p", "k", raw)
	allow := func(context.Context, tool.InputGuardrailInput) (tool.GuardrailDecision, error) {
		return tool.Allow(), nil
	}
	g, err := tool.NewInputGuardrail("g", allow)
	if err != nil {
		t.Fatal(err)
	}
	guards := []*tool.InputGuardrail{g}
	optGuard := tool.WithInputGuardrails(guards...)

	raw[5] = '9'
	guards[0] = nil
	*g = tool.InputGuardrail{}

	fn, err := tool.FunctionOf("t", "d", objSchema, noopHandler, optNative, optGuard)
	if err != nil {
		t.Fatalf("guardrail changed between creating the option and building the tool: %v", err)
	}
	if got := string(fn.NativeForm().Config); got != `{"a":1}` {
		t.Fatalf("native form configuration = %s, want the value at creation", got)
	}
}
