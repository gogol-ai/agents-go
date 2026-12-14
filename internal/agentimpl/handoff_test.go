package agentimpl

import (
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/tool"
)

func TestHandoffOptionsRecordedLaterWins(t *testing.T) {
	target := mustAgent(t, "Billing", WithModel("m"))
	h := HandoffTo(target,
		WithHandoffName("first"), WithHandoffDescription("d1"),
		WithHandoffName("second"), WithHandoffDescription("d2"),
	)
	if h.cfg.name == nil || *h.cfg.name != "second" || h.cfg.description == nil || *h.cfg.description != "d2" {
		t.Fatalf("cfg = %+v", h.cfg)
	}
	if h.agent != target || h.ref != nil {
		t.Fatalf("target not recorded")
	}
	ref := NewRef("X")
	if hr := HandoffToRef(ref); hr.ref != ref || hr.agent != nil || hr.cfg.name != nil {
		t.Fatalf("ref handoff = %+v", hr)
	}
}

func TestAgentRefBindOnce(t *testing.T) {
	ref := NewRef("a")
	if ref.Agent() != nil || ref.Name() != "a" {
		t.Fatal("new ref must be unbound")
	}
	a := mustAgent(t, "a", WithModel("m"))
	b := mustAgent(t, "a", WithModel("m"))
	if err := ref.bind(a); err != nil {
		t.Fatal(err)
	}
	if err := ref.bind(b); !errors.Is(err, ErrInvalid) {
		t.Fatalf("second bind err = %v", err)
	}
	if ref.Agent() != a {
		t.Fatal("bound target changed")
	}
}

func TestAgentRefConcurrentReadsDuringBind(t *testing.T) {
	ref := NewRef("a")
	var wg sync.WaitGroup
	start := make(chan struct{})
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			for range 1000 {
				if got := ref.Agent(); got != nil && got.Name() != "a" {
					t.Error("observed a wrong target")
				}
			}
		}()
	}
	close(start)
	if _, err := New("a", WithModel("m"), WithRef(ref)); err != nil {
		t.Fatal(err)
	}
	wg.Wait()
	if ref.Agent() == nil {
		t.Fatal("ref not bound")
	}
}

func TestDefaultHandoffName(t *testing.T) {
	tests := []struct {
		in, want string
		ok       bool
	}{
		{"Billing", "transfer_to_billing", true},
		{"Tier 2 Support", "transfer_to_tier_2_support", true},
		{"  --Refunds & Returns--  ", "transfer_to_refunds_returns", true},
		{"ÜnïcodeOnly", "transfer_to_n_codeonly", true},
		{"Ünïcode-only", "transfer_to_n_code_only", true},
		{"Ünï", "transfer_to_n", true},
		{"Üï", "", false},
		{"日本語", "", false},
		{strings.Repeat("a", 70), "", false},
		{strings.Repeat("a", 64-len(handoffNamePrefix)), "transfer_to_" + strings.Repeat("a", 52), true},
	}
	for _, tt := range tests {
		got, err := defaultHandoffName(tt.in)
		if tt.ok {
			if err != nil || got != tt.want {
				t.Errorf("%q: got %q, %v; want %q", tt.in, got, err, tt.want)
			}
			if err := validateToolName(got); err != nil {
				t.Errorf("%q: derived name invalid: %v", tt.in, err)
			}
			continue
		}
		if !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "WithHandoffName") {
			t.Errorf("%q: err = %v, want ErrInvalid pointing to WithHandoffName", tt.in, err)
		}
	}
	if d := defaultHandoffDescription("Billing"); d != "Handoff to the Billing agent to handle the request." {
		t.Errorf("description = %q", d)
	}
}

func TestWithHandoffsRejectsInvalid(t *testing.T) {
	tests := map[string]*Handoff{
		"nil handoff":    nil,
		"nil target":     HandoffTo(nil),
		"nil ref":        HandoffToRef(nil),
		"empty ref name": HandoffToRef(NewRef("  ")),
		"zero agent":     HandoffTo(&Agent{}),
		"zero handoff":   {},
	}
	for name, h := range tests {
		if _, err := New("a", WithModel("m"), WithHandoffs(h)); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestNewAgentHandoffRegistration(t *testing.T) {
	billing := mustAgent(t, "Billing", WithModel("m"))
	support := mustAgent(t, "Support", WithModel("m"))
	a := mustAgent(t, "Triage", WithModel("m"),
		WithHandoffs(HandoffTo(billing)),
		WithHandoffs(HandoffTo(support, WithHandoffName("to-support"), WithHandoffDescription("custom"))),
	)
	if len(a.handoffs) != 2 || len(a.handoffIndex) != 2 {
		t.Fatalf("handoffs = %d, index = %d", len(a.handoffs), len(a.handoffIndex))
	}
	h0, h1 := a.handoffs[0], a.handoffs[1]
	if h0.name != "transfer_to_billing" || h0.description != "Handoff to the Billing agent to handle the request." || h0.target.resolve() != billing {
		t.Errorf("h0 = %+v", h0)
	}
	if h1.name != "to-support" || h1.description != "custom" || h1.target.resolve() != support {
		t.Errorf("h1 = %+v", h1)
	}
	if a.handoffIndex["to-support"] != h1 {
		t.Error("index mismatch")
	}
	if plain := mustAgent(t, "p", WithModel("m")); plain.handoffs != nil || plain.handoffIndex != nil {
		t.Error("agent without handoffs has handoff state")
	}
}

func TestNewAgentHandoffNameErrors(t *testing.T) {
	billing := mustAgent(t, "Billing", WithModel("m"))
	billing2 := mustAgent(t, "billing", WithModel("m"))
	fnTool := mustTool(t, "transfer_to_billing")
	tests := map[string][]Option{
		"invalid custom name": {WithHandoffs(HandoffTo(billing, WithHandoffName("bad name")))},
		"empty custom name":   {WithHandoffs(HandoffTo(billing, WithHandoffName("")))},
		"long custom name":    {WithHandoffs(HandoffTo(billing, WithHandoffName(strings.Repeat("x", 65))))},
		"underivable name":    {WithHandoffs(HandoffToRef(NewRef("日本")))},
		"duplicate same call": {WithHandoffs(HandoffTo(billing), HandoffTo(billing2))},
		"duplicate across calls": {
			WithHandoffs(HandoffTo(billing)),
			WithHandoffs(HandoffTo(billing, WithHandoffName("x")), HandoffTo(billing2, WithHandoffName("x"))),
		},
		"tool collision": {WithTools(fnTool), WithHandoffs(HandoffTo(billing))},
	}
	for name, opts := range tests {
		_, err := New("a", append([]Option{WithModel("m")}, opts...)...)
		if !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	// The collision check is order-independent.
	if _, err := New("a", WithModel("m"), WithHandoffs(HandoffTo(billing)), WithTools(fnTool)); !errors.Is(err, ErrInvalid) {
		t.Errorf("tool after handoff: err = %v", err)
	}
}

func TestWithRef(t *testing.T) {
	ref := NewRef("B")
	b := mustAgent(t, "B", WithModel("m"), WithRef(ref))
	if ref.Agent() != b {
		t.Fatal("ref not bound to constructed agent")
	}
	if _, err := New("B", WithModel("m"), WithRef(ref)); !errors.Is(err, ErrInvalid) {
		t.Errorf("rebind: err = %v", err)
	}
	if _, err := New("C", WithModel("m"), WithRef(NewRef("B"))); !errors.Is(err, ErrInvalid) {
		t.Errorf("name mismatch: err = %v", err)
	}
	if _, err := New("C", WithModel("m"), WithRef(nil)); !errors.Is(err, ErrInvalid) {
		t.Errorf("nil ref: err = %v", err)
	}
}

func TestWithRefNotBoundOnFailedConstruction(t *testing.T) {
	failures := map[string][]Option{
		"later option fails":   {WithModel("m"), WithID("")},
		"no model":             {},
		"bad handoff name":     {WithModel("m"), WithHandoffs(HandoffToRef(NewRef("X"), WithHandoffName("bad name")))},
		"name mismatch":        {WithModel("m")}, // constructed with a different name below
		"duplicate tool names": {WithModel("m"), WithTools(mustTool(t, "t"), mustTool(t, "t"))},
	}
	for name, opts := range failures {
		ref := NewRef("B")
		agentName := "B"
		if name == "name mismatch" {
			agentName = "C"
		}
		if _, err := New(agentName, append([]Option{WithRef(ref)}, opts...)...); err == nil {
			t.Fatalf("%s: construction succeeded", name)
		}
		if ref.Agent() != nil {
			t.Errorf("%s: ref bound by failed construction", name)
		}
		// The ref is still usable.
		if _, err := New("B", WithModel("m"), WithRef(ref)); err != nil || ref.Agent() == nil {
			t.Errorf("%s: ref unusable after failure: %v", name, err)
		}
	}
}

func TestWithHandoffsCopiesSlice(t *testing.T) {
	b := mustAgent(t, "B", WithModel("m"))
	c := mustAgent(t, "C", WithModel("m"))
	hs := []*Handoff{HandoffTo(b)}
	a := mustAgent(t, "A", WithModel("m"), WithHandoffs(hs...))
	hs[0] = HandoffTo(c)
	if len(a.handoffs) != 1 || a.handoffs[0].target.resolve() != b {
		t.Fatal("agent handoffs changed after mutating the caller's slice")
	}
}

func TestHandoffCyclesConstruct(t *testing.T) {
	bRef := NewRef("B")
	a := mustAgent(t, "A", WithModel("m"), WithHandoffs(HandoffToRef(bRef)))
	b := mustAgent(t, "B", WithModel("m"), WithRef(bRef), WithHandoffs(HandoffTo(a)))
	if a.handoffs[0].target.resolve() != b || b.handoffs[0].target.resolve() != a {
		t.Fatal("mutual handoffs do not resolve")
	}

	selfRef := NewRef("Self")
	s := mustAgent(t, "Self", WithModel("m"), WithRef(selfRef), WithHandoffs(HandoffToRef(selfRef)))
	if s.handoffs[0].target.resolve() != s || s.handoffs[0].name != "transfer_to_self" {
		t.Fatal("self handoff does not resolve")
	}
}

// mustTool returns a trivial function tool named name.
func mustTool(t *testing.T, name string) *tool.Function {
	t.Helper()
	fnTool, err := tool.FunctionOf(name, "d", json.RawMessage(`{"type":"object"}`), noopHandler)
	if err != nil {
		t.Fatal(err)
	}
	return fnTool
}

func TestWithRefGivenTwiceRejected(t *testing.T) {
	r1, r2 := NewRef("X"), NewRef("X")
	if _, err := New("X", WithModel("m"), WithRef(r1), WithRef(r2)); !errors.Is(err, ErrInvalid) {
		t.Fatalf("err = %v", err)
	}
	if r1.Agent() != nil || r2.Agent() != nil {
		t.Fatal("a ref was bound by a failed construction")
	}
	if _, err := New("X", WithModel("m"), WithRef(r1), WithRef(r1)); !errors.Is(err, ErrInvalid) {
		t.Fatalf("same ref twice: err = %v", err)
	}
}

func TestEmptyHandoffDescriptionRejected(t *testing.T) {
	b := mustAgent(t, "B", WithModel("m"))
	for _, d := range []string{"", "  \t"} {
		if _, err := New("A", WithModel("m"), WithHandoffs(HandoffTo(b, WithHandoffDescription(d)))); !errors.Is(err, ErrInvalid) {
			t.Errorf("%q: err = %v", d, err)
		}
	}
}

func TestNilHandoffOptionRejected(t *testing.T) {
	b := mustAgent(t, "B", WithModel("m"))
	for name, h := range map[string]*Handoff{
		"HandoffTo":    HandoffTo(b, WithHandoffName("x"), nil),
		"HandoffToRef": HandoffToRef(NewRef("C"), nil),
	} {
		if _, err := New("A", WithModel("m"), WithHandoffs(h)); !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}
