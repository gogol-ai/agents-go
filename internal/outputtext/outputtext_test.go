package outputtext

import (
	"errors"
	"sync"
	"testing"
)

func mustPanic(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", what)
		}
	}()
	fn()
}

func TestRegisterOnce(t *testing.T) {
	var c channel
	if c.text(errors.New("x")) != "" {
		t.Fatal("text before register is not empty")
	}
	c.register(func(error) string { return "first" })
	if c.text(nil) != "first" {
		t.Fatal("registered read not used")
	}
	mustPanic(t, "second register", func() { c.register(func(error) string { return "second" }) })
	mustPanic(t, "nil register", func() { c.register(nil) })
	if c.text(nil) != "first" {
		t.Fatal("read was replaced")
	}
}

func TestRegisterConcurrent(t *testing.T) {
	var c channel
	const n = 8
	var wg sync.WaitGroup
	var mu sync.Mutex
	won, panicked := 0, 0
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() {
				mu.Lock()
				defer mu.Unlock()
				if recover() != nil {
					panicked++
				} else {
					won++
				}
			}()
			c.register(func(error) string { return string(rune('a' + i)) })
		}()
	}
	wg.Wait()
	if won != 1 || panicked != n-1 || c.text(nil) == "" {
		t.Fatalf("won=%d panicked=%d text=%q", won, panicked, c.text(nil))
	}
}

// TestPackageChannelUnregistered checks the package-level wrappers without
// registering, so the test can run any number of times in one process
// (package output, which registers, is not imported here).
func TestPackageChannelUnregistered(t *testing.T) {
	if Text(errors.New("x")) != "" {
		t.Fatal("Text without Register is not empty")
	}
	mustPanic(t, "nil Register", func() { Register(nil) })
}
