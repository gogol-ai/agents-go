package runinfo_test

import (
	"testing"

	"github.com/gogol-ai/agents-go/runinfo"
)

func TestZeroValues(t *testing.T) {
	var info runinfo.ExecutionInfo
	if info.Agent != (runinfo.AgentInfo{}) || info.Depth != 0 || info.ParentCallID != "" {
		t.Fatalf("zero ExecutionInfo = %+v, want all fields zero", info)
	}
}

func TestComparable(t *testing.T) {
	a := runinfo.ExecutionInfo{Agent: runinfo.AgentInfo{ID: "a1", Name: "triage"}, Depth: 1, ParentCallID: "c1"}
	b := a
	if a != b {
		t.Fatalf("copy %+v != original %+v", b, a)
	}
	b.Agent.Name = "other"
	if a == b {
		t.Fatal("ExecutionInfo values with different Agent names compare equal")
	}
}
