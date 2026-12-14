package runner

import (
	"testing"
)

// --- 1.1 / 1.2: Handoff options ---

// --- 1.3: agent.Ref ---

// --- 1.4: default name and description ---

// --- 2.1: WithHandoffs argument validation ---

// --- 2.2: names and index ---

// --- 2.3: WithRef ---

// --- 2.4: slice isolation ---

// --- 2.5: cycles ---

// --- review fixes ---

func TestTransferRecordNotHTMLEscaped(t *testing.T) {
	for name, want := range map[string]string{
		"B":          `{"assistant":"B"}`,
		"R&D <team>": `{"assistant":"R&D <team>"}`,
		`Q"uote`:     `{"assistant":"Q\"uote"}`,
	} {
		if got := transferRecord(name); got != want {
			t.Errorf("%q: got %s; want %s", name, got, want)
		}
	}
}
