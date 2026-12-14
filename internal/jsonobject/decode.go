package jsonobject

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// Reason classifies a Decode failure. Its values line up with
// tool.ArgumentsReason and output.Reason.
type Reason uint8

const (
	InvalidJSON Reason = iota + 1
	SchemaViolation
	DecodeFailure
)

// Failure is a rejected JSON object: a reason and a cause that never
// echoes the input's values.
type Failure struct {
	Reason Reason
	Cause  error
}

// Decode checks that raw is a single JSON object in which no object, at any
// depth, repeats a key (InvalidJSON otherwise), validates it
// against validator, requires exact field names (keys), and decodes it into
// a fresh T with unknown fields rejected. noun ("arguments" or "output")
// names the input in causes.
func Decode[T any](validator *jsonschema.Schema, keys *KeyPlan, raw []byte, noun string) (T, *Failure) {
	var v T
	trimmed := bytes.TrimSpace(raw)
	if !json.Valid(trimmed) {
		return v, &Failure{InvalidJSON, syntaxCause(trimmed)}
	}
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return v, &Failure{InvalidJSON, errors.New(noun + " must be a JSON object")}
	}
	// A repeated key would let the schema validator and encoding/json see
	// different values (see duplicateKey), so it is rejected before either.
	if loc, dup := duplicateKey(trimmed); dup {
		return v, &Failure{InvalidJSON, fmt.Errorf("object key repeated at %q", truncate(loc, maxKindInError))}
	}

	inst, err := jsonschema.UnmarshalJSON(bytes.NewReader(trimmed))
	if err != nil {
		return v, &Failure{InvalidJSON, errors.New(noun + " could not be parsed")}
	}
	if err := validator.Validate(inst); err != nil {
		return v, &Failure{SchemaViolation, schemaCause(err, noun)}
	}
	// encoding/json matches keys case-insensitively, so a key the schema saw
	// as some other (unconstrained) property could land in a constrained
	// field. Require exact field names before decoding.
	if err := keys.Check(inst); err != nil {
		return v, &Failure{DecodeFailure, err}
	}

	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return v, &Failure{DecodeFailure, decodeCause(err, reflect.TypeFor[T](), noun)}
	}
	return v, nil
}

// The *Cause helpers build causes that never echo argument values.

func syntaxCause(b []byte) error {
	var se *json.SyntaxError
	if err := json.Unmarshal(b, new(any)); errors.As(err, &se) {
		return fmt.Errorf("malformed JSON at offset %d", se.Offset)
	}
	return errors.New("malformed JSON")
}

func schemaCause(err error, noun string) error {
	var ve *jsonschema.ValidationError
	if !errors.As(err, &ve) {
		if noun == "arguments" {
			return errors.New("arguments do not match the schema")
		}
		return errors.New(noun + " does not match the schema")
	}
	for len(ve.Causes) > 0 {
		ve = ve.Causes[0]
	}
	loc := "/" + strings.Join(ve.InstanceLocation, "/")
	kw := strings.Join(ve.ErrorKind.KeywordPath(), "/")
	return fmt.Errorf("value at %q fails schema keyword %q", truncate(loc, maxKindInError), kw)
}

func decodeCause(err error, t reflect.Type, noun string) error {
	var te *json.UnmarshalTypeError
	if errors.As(err, &te) {
		return fmt.Errorf("field %q cannot be decoded into %s", truncate(te.Field, maxKindInError), te.Type)
	}
	if strings.HasPrefix(err.Error(), "json: unknown field ") {
		return fmt.Errorf("unknown field for %s", t)
	}
	return fmt.Errorf("%s cannot be decoded into %s", noun, t)
}

// maxKindInError bounds how much of a caller-supplied string is echoed into
// an error cause.
const maxKindInError = 32

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
