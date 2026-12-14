//go:build unix

package shell

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/gogol-ai/agents-go/items"
)

func gone(pid int) bool {
	for range 100 {
		if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) {
			return true
		}
		time.Sleep(20 * time.Millisecond)
	}
	return false
}

func readPID(t *testing.T, file string) int {
	t.Helper()
	for range 100 {
		if b, err := os.ReadFile(file); err == nil && strings.TrimSpace(string(b)) != "" {
			pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
			if err != nil {
				t.Fatal(err)
			}
			return pid
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("the child never wrote its pid")
	return 0
}

func TestTimeoutKillsTheWholeProcessGroup(t *testing.T) {
	root := t.TempDir()
	// The shell starts a background sleep, records its pid, and waits.
	res := runCmd(t, root, `{"command":["sh","-c","sleep 60 & echo $! > child.pid; wait"],"timeout_ms":500}`)
	if !res.TimedOut || res.ExitCode != -1 {
		t.Fatalf("%+v", res)
	}
	if pid := readPID(t, filepath.Join(root, "child.pid")); !gone(pid) {
		t.Errorf("child process %d is still running", pid)
	}
}

func TestCancellationKillsTheCommand(t *testing.T) {
	root := t.TempDir()
	fnTool, err := Tool(root, WithoutApproval())
	if err != nil {
		t.Fatal(err)
	}
	r, agent := setup(t, fnTool, [][]items.FunctionCall{{call("c1", `{"command":["sh","-c","sleep 60 & echo $! > child.pid; wait"]}`)}})
	ctx, cancel := context.WithTimeout(context.Background(), 700*time.Millisecond)
	defer cancel()
	_, err = r.Run(ctx, agent, items.UserMessage("go"))
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if pid := readPID(t, filepath.Join(root, "child.pid")); !gone(pid) {
		t.Errorf("child process %d is still running", pid)
	}
}

func TestExitKillsBackgroundJobs(t *testing.T) {
	root := t.TempDir()
	// The shell starts a background sleep, records its pid, and exits at once.
	res := runCmd(t, root, `{"command":["sh","-c","sleep 60 >/dev/null 2>&1 & echo $! > child.pid"]}`)
	if res.TimedOut || res.ExitCode != 0 {
		t.Fatalf("%+v", res)
	}
	if pid := readPID(t, filepath.Join(root, "child.pid")); !gone(pid) {
		t.Errorf("background process %d is still running", pid)
	}
}
