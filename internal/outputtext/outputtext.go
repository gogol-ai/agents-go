// Package outputtext carries the text of a rejected structured final answer
// from package output to the Runner, outside the public API.
//
// An output.Error keeps the rejected text in an unexported field: neither its
// message, its Err, nor its Unwrap chain contains it. The Runner hands that
// text to an invalid-final-output handler, so it needs one read the public
// API does not offer. Package output calls [Register] once, when it is
// initialized, before any package importing output runs; a second call
// panics, so the read cannot be replaced afterwards. Only output and runner
// may import this package (the layering test enforces it), so code
// outside the module cannot reach the text through it.
package outputtext

import "sync"

// channel is a write-once read of rejected text. The package uses one
// instance, std; tests build their own.
type channel struct {
	once sync.Once
	read func(err error) string
}

// register installs fn, or panics if fn is nil or a read is already
// installed. Concurrent calls install exactly one fn; the others panic.
func (c *channel) register(fn func(err error) string) {
	if fn == nil {
		panic("outputtext: Register with a nil function")
	}
	registered := false
	c.once.Do(func() { c.read, registered = fn, true })
	if !registered {
		panic("outputtext: Register called twice")
	}
}

// text returns what the installed read gives for err, or "" before
// register.
func (c *channel) text(err error) string {
	if c.read == nil {
		return ""
	}
	return c.read(err)
}

var std channel

// Register installs fn as the one way to obtain the rejected text of an
// *output.Error. Package output calls it from its initialization. A nil fn,
// or any call after the first, panics.
func Register(fn func(err error) string) { std.register(fn) }

// Text returns the rejected text held by err, which must be an
// *output.Error, and "" for any other value or before [Register].
func Text(err error) string { return std.text(err) }
