// Package clone holds the copying helper shared by the Agent configuration
// and the execution engine.
package clone

// All returns a new slice whose elements are shallow copies of the
// objects src points to: each non-nil element is copied by value, so that
// changing an object after it was handed over (or one returned by an
// accessor) changes nothing in the copy, while values the object itself
// points to stay shared. A nil slice stays nil and a nil element stays nil.
func All[T any](src []*T) []*T {
	if src == nil {
		return nil
	}
	out := make([]*T, len(src))
	for i, p := range src {
		if p != nil {
			c := *p
			out[i] = &c
		}
	}
	return out
}
