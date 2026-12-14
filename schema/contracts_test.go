package schema

import (
	"encoding/json"
	"errors"
	"reflect"
	"sync"
	"testing"
)

type contractArgs struct {
	City string `json:"city"`
	N    int    `json:"n"`
}

// Every call returns bytes the caller owns: changing one result changes
// nothing in later results.
func TestResultsAreIndependent(t *testing.T) {
	a, err := For[contractArgs]()
	if err != nil {
		t.Fatal(err)
	}
	want := string(a)
	for i := range a {
		a[i] = 'X'
	}
	b, err := For[contractArgs]()
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != want {
		t.Fatalf("second result %s, want %s", b, want)
	}
	c, err := OfType(reflect.TypeFor[*contractArgs]())
	if err != nil || string(c) != want {
		t.Fatalf("OfType = %s, %v; want %s", c, err, want)
	}
	if &b[0] == &c[0] {
		t.Fatal("results share memory")
	}
}

// Errors match ErrGeneration, and For adds context without hiding it; a
// failing call returns no schema.
func TestErrorsMatchErrGeneration(t *testing.T) {
	for name, fn := range map[string]func() (json.RawMessage, error){
		"For non-struct": For[int],
		"For chan":       For[struct{ C chan int }],
		"OfType nil":     func() (json.RawMessage, error) { return OfType(nil) },
		"OfType map":     func() (json.RawMessage, error) { return OfType(reflect.TypeFor[map[string]int]()) },
	} {
		b, err := fn()
		if !errors.Is(err, ErrGeneration) {
			t.Errorf("%s: err = %v, want ErrGeneration", name, err)
		}
		if b != nil {
			t.Errorf("%s: schema %s returned with an error", name, b)
		}
		if wrapped := errors.Join(errors.New("ctx"), err); !errors.Is(wrapped, ErrGeneration) {
			t.Errorf("%s: does not match through wrapping", name)
		}
	}
}

// The generator is stateless: concurrent calls agree and race with nothing.
func TestConcurrentGeneration(t *testing.T) {
	want, err := For[contractArgs]()
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				got, err := For[contractArgs]()
				if err != nil || string(got) != string(want) {
					t.Errorf("For = %s, %v", got, err)
					return
				}
				got[0] = 'X'
			}
		}()
	}
	wg.Wait()
}
