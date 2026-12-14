// Package buildinfo reports the version of this module in the running
// program, for the identification the openai and mcp packages send to
// servers (the User-Agent header, the MCP client information).
package buildinfo

import (
	"runtime/debug"
	"strings"
	"sync"
)

const modulePath = "github.com/gogol-ai/agents-go"

// Version returns the module's version without the leading "v", such as
// "0.1.0", or "" when the program does not know it: a build without module
// information, a test or tool of this module itself, or a local replacement.
// It is safe for concurrent use.
var Version = sync.OnceValue(func() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	return version(info)
})

func version(info *debug.BuildInfo) string {
	m := &info.Main
	if m.Path != modulePath {
		m = nil
		for _, dep := range info.Deps {
			if dep.Path == modulePath {
				m = dep
				break
			}
		}
	}
	if m == nil {
		return ""
	}
	if m.Replace != nil {
		m = m.Replace
	}
	if m.Version == "" || m.Version == "(devel)" {
		return ""
	}
	return strings.TrimPrefix(m.Version, "v")
}
