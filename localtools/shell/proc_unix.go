//go:build unix

package shell

import (
	"os/exec"
	"syscall"
)

// configureProcess starts the command in its own process group and kills the
// whole group on timeout or cancellation.
func configureProcess(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}

// reapGroup kills what is left of the command's process group after the
// command itself exited, so background jobs (`server &`) do not outlive the
// call. An empty group is not an error.
func reapGroup(cmd *exec.Cmd) {
	if cmd.Process != nil {
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}
