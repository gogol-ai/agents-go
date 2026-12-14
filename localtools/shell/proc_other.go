//go:build !unix

package shell

import "os/exec"

// configureProcess keeps the default behavior: only the process itself is
// killed on timeout or cancellation.
func configureProcess(*exec.Cmd) {}

// reapGroup does nothing: without process groups, background processes the
// command started are not tracked.
func reapGroup(*exec.Cmd) {}
