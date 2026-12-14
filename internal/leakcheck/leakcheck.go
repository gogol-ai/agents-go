// Package leakcheck finds goroutines that SDK code started and left running.
// Main is the package-wide safety net for TestMain functions; Check lets one
// test assert the same thing at its own end.
package leakcheck

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"
)

// module is the SDK's module path. A goroutine's "created by" line names the
// function that executed the go statement, as <import path>.<function>.
const module = "github.com/gogol-ai/agents-go"

// settle is how long a goroutine that is already finishing is given to exit.
const settle = 3 * time.Second

// Main runs the package's tests and then checks for leaked goroutines: any
// goroutine that non-test SDK code started and that is still running. Use it
// as
//
//	func TestMain(m *testing.M) { leakcheck.Main(m) }
func Main(m *testing.M) {
	code := m.Run()
	if code == 0 {
		if leaked := wait(settle); len(leaked) > 0 {
			fmt.Fprintf(os.Stderr, "FAIL: %d goroutine(s) started by SDK code are still running after the tests:\n\n%s\n",
				len(leaked), strings.Join(leaked, "\n\n"))
			code = 1
		}
	}
	os.Exit(code)
}

// Check fails t if a goroutine started by SDK code is still running after a
// short grace period. Call it at the end of a test whose goroutines must all
// be joined; Main only catches what outlives the whole package.
func Check(t testing.TB) {
	t.Helper()
	for _, g := range wait(settle) {
		t.Errorf("goroutine started by SDK code is still running:\n%s", g)
	}
}

// Goroutines returns the stacks of the goroutines that SDK code started and
// that are running now, without waiting.
func Goroutines() []string { return Parse(snapshot()) }

// wait polls until no SDK goroutine is left or the time is up, and returns
// the stacks of the ones that are.
func wait(d time.Duration) []string {
	deadline := time.Now().Add(d)
	for {
		leaked := Goroutines()
		if len(leaked) == 0 || time.Now().After(deadline) {
			return leaked
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// snapshot returns the stacks of all goroutines, as runtime.Stack formats them.
func snapshot() string {
	buf := make([]byte, 1<<16)
	for {
		n := runtime.Stack(buf, true)
		if n < len(buf) {
			return string(buf[:n])
		}
		buf = make([]byte, 2*len(buf))
	}
}

// Parse returns the goroutine stacks in a runtime.Stack(all) dump that were
// started by SDK code other than tests and test helpers.
func Parse(stacks string) []string {
	var out []string
	for _, g := range strings.Split(stacks, "\n\n") {
		lines := strings.Split(g, "\n")
		for i, line := range lines {
			if !startedBySDK(line) {
				continue
			}
			// The line after "created by" holds the file and line of the go
			// statement; a go statement in a test file is the test's.
			if i+1 < len(lines) && strings.Contains(lines[i+1], "_test.go:") {
				break
			}
			out = append(out, g)
			break
		}
	}
	return out
}

// startedBySDK reports whether a stack line is a "created by" line naming a
// function of the SDK module: a package of the module (module/pkg.F, or
// module.F for a package at its root), but not a module that merely shares the prefix.
func startedBySDK(line string) bool {
	rest, ok := strings.CutPrefix(line, "created by "+module)
	return ok && (strings.HasPrefix(rest, ".") || strings.HasPrefix(rest, "/"))
}
