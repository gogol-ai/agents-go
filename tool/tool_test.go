package tool

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
)

func TestSentinelRelations(t *testing.T) {
	if !errors.Is(ErrTimeout, ErrExecution) {
		t.Error("ErrTimeout must match ErrExecution")
	}
	te := &TimeoutError{Tool: "t", CallID: "c"}
	if !errors.Is(te, ErrTimeout) || !errors.Is(te, ErrExecution) {
		t.Errorf("TimeoutError matches: %v", te)
	}
	ae := &ArgumentsError{Tool: "t", CallID: "c", Reason: ArgumentsInvalidJSON}
	if !errors.Is(ae, ErrArguments) {
		t.Errorf("ArgumentsError does not match ErrArguments")
	}
}

func TestGuardrailDecisions(t *testing.T) {
	if d := Allow(); d.Kind() != DecideAllow {
		t.Errorf("Allow kind = %v", d.Kind())
	}
	if d := RejectContent("no"); d.Kind() != DecideReject || d.Message() != "no" {
		t.Errorf("RejectContent = %+v", d)
	}
	if d := Tripwire("x"); d.Kind() != DecideTripwire || d.Info() != "x" {
		t.Errorf("Tripwire = %+v", d)
	}
}

func TestFunctionOfValidates(t *testing.T) {
	h := func(context.Context, map[string]any) (string, error) { return "", nil }
	schema := json.RawMessage(`{"type":"object"}`)
	if _, err := FunctionOf("bad name", "d", schema, h); !errors.Is(err, ErrInvalidTool) {
		t.Errorf("bad name: %v", err)
	}
	f, err := FunctionOf("ok", "d", schema, h)
	if err != nil {
		t.Fatal(err)
	}
	if !f.Valid() || f.Name() != "ok" || f.Description() != "d" {
		t.Errorf("tool = %+v", f)
	}
	if (&Function{}).Valid() {
		t.Error("zero Function must be invalid")
	}
}

func TestOptionsAreRejectedTwice(t *testing.T) {
	h := func(context.Context, map[string]any) (string, error) { return "", nil }
	schema := json.RawMessage(`{"type":"object"}`)
	_, err := FunctionOf("ok", "d", schema, h, requireApprovalOption(), requireApprovalOption())
	if !errors.Is(err, ErrInvalidTool) {
		t.Errorf("duplicate approval: %v", err)
	}
}

// requireApprovalOption is a test shorthand for the approval option.
func requireApprovalOption() Option { return WithNeedsApproval(RequireApproval()) }
