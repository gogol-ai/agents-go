package buildinfo

import (
	"runtime/debug"
	"testing"
)

func TestVersion(t *testing.T) {
	dep := func(version string, replace *debug.Module) *debug.BuildInfo {
		return &debug.BuildInfo{
			Main: debug.Module{Path: "example.com/app", Version: "v9.9.9"},
			Deps: []*debug.Module{
				{Path: "example.com/other", Version: "v1.0.0"},
				{Path: modulePath, Version: version, Replace: replace},
			},
		}
	}
	tests := []struct {
		name string
		info *debug.BuildInfo
		want string
	}{
		{"dependency", dep("v0.1.0", nil), "0.1.0"},
		{"pseudo-version", dep("v0.1.1-0.20260101000000-abcdefabcdef", nil), "0.1.1-0.20260101000000-abcdefabcdef"},
		{"replaced by a directory", dep("v0.1.0", &debug.Module{Path: "../agents-go"}), ""},
		{"replaced by a fork", dep("v0.1.0", &debug.Module{Path: "example.com/fork", Version: "v0.2.0"}), "0.2.0"},
		{"not a dependency", &debug.BuildInfo{Main: debug.Module{Path: "example.com/app", Version: "v1.0.0"}}, ""},
		{"this module's own test", &debug.BuildInfo{Main: debug.Module{Path: modulePath, Version: "(devel)"}}, ""},
		{"this module installed", &debug.BuildInfo{Main: debug.Module{Path: modulePath, Version: "v0.3.0"}}, "0.3.0"},
	}
	for _, tt := range tests {
		if got := version(tt.info); got != tt.want {
			t.Errorf("%s: version = %q, want %q", tt.name, got, tt.want)
		}
	}
}
