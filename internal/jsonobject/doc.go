// Package jsonobject checks and decodes JSON objects against a JSON Schema
// and a Go type: schema compilation without external references, exact
// field-name matching, strict decoding, and failure causes that never echo
// input values. Function tool arguments, structured outputs, and handoff
// inputs share it.
package jsonobject
