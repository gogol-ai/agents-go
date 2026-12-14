package schema

import "errors"

// ErrGeneration reports a Go type that [For] (or tool.FunctionFor and
// output.TypeFor) cannot describe with a JSON Schema: a root that is not
// a struct, an unsupported field type, or an invalid `jsonschema` tag. The
// constructors' errors match it together with tool.ErrInvalidTool or
// output.ErrInvalidType. Match it with [errors.Is]; the error carries no
// other fields. It is a sentinel and immutable.
var ErrGeneration = errors.New("schema generation failed")
