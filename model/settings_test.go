package model

import (
	"errors"
	"testing"
)

func TestToolChoiceAccessors(t *testing.T) {
	c := ToolChoiceTool("lookup")
	if c.Mode() != ToolChoiceModeTool || c.Name() != "lookup" || !c.Forced() {
		t.Fatalf("choice = %+v", c)
	}
	var zero ToolChoice
	if zero.Mode() != ToolChoiceModeUnset || zero.Name() != "" || zero.Forced() || ToolChoiceAuto.Forced() || ToolChoiceNone.Forced() || !ToolChoiceRequired.Forced() {
		t.Fatal("unexpected forced/mode classification")
	}
}

// --- 2.1 Agent registration ---

func TestValidateSettingsUnknownToolChoiceMode(t *testing.T) {
	if err := ValidateSettings(Settings{ToolChoice: ToolChoice{mode: "sometimes"}}); !errors.Is(err, ErrInvalidSettings) {
		t.Fatalf("err = %v", err)
	}
}
