package runinfo_test

import (
	"reflect"
	"sync"
	"testing"

	"github.com/gogol-ai/agents-go/runinfo"
)

// The package documents its types as immutable values that alias nothing:
// no field may be a pointer, slice, map, interface, func, or channel.
func TestTypesHoldOnlyValues(t *testing.T) {
	var check func(reflect.Type)
	check = func(typ reflect.Type) {
		switch typ.Kind() {
		case reflect.String, reflect.Int, reflect.Bool:
		case reflect.Struct:
			for i := 0; i < typ.NumField(); i++ {
				check(typ.Field(i).Type)
			}
		default:
			t.Errorf("%s has kind %s, which can alias memory", typ, typ.Kind())
		}
	}
	check(reflect.TypeFor[runinfo.ExecutionInfo]())
	check(reflect.TypeFor[runinfo.AgentID]())
}

// A value may be shared and copied between goroutines.
func TestConcurrentCopies(t *testing.T) {
	info := runinfo.ExecutionInfo{Agent: runinfo.AgentInfo{ID: "a", Name: "n"}, Depth: 2, ParentCallID: "c"}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			cp := info
			cp.Depth++
			if cp == info || info.Depth != 2 {
				t.Error("copy is not independent")
			}
		}()
	}
	wg.Wait()
}
