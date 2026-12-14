package output

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/jsonobject"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/schema"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

// defaultSchemaName is the schema name sent to providers when none is set.
const defaultSchemaName = "final_output"

// schemaSubject labels output type schemas in errors and resource URLs.
var schemaSubject = jsonobject.Subject{
	Label:    "output type",
	Resource: "outputs",
	Sentinel: ErrInvalidType,
}

// Type declares the typed final answer of an Agent: a Go type and the JSON
// Schema describing it. Create one with [TypeOf] or [TypeFor] and register
// it with `agent.WithOutputType`; the zero value is not valid.
//
// A Type is application API. Concurrency: immutable. One value may be
// shared by any number of Agents and Runs. It is not single-use and holds no
// resources. The zero value and a nil pointer are rejected by
// `agent.WithOutputType` with `agent.ErrInvalid`; [Type.GoType] of the
// zero value is nil. Nothing it hands out aliases its state: [Type.Schema]
// and [Type.ModelSchema] return copies, the schema given to [TypeOf] is
// copied, and every value [Type.Decode] returns is freshly allocated, so
// values with pointers, maps, or slices are never shared between Runs or
// between callers.
type Type struct {
	name      string
	schema    json.RawMessage
	strict    bool
	goType    reflect.Type
	validator *jsonschema.Schema
	// decode validates and decodes raw text into a fresh value of the
	// declared type, boxed in any.
	decode func(raw []byte) (any, *jsonobject.Failure)
}

// Option customizes a [Type]. Options are applied once by the constructors
// and hold no state that applying them changes (immutable); a nil option, or
// an invalid value, fails construction with [ErrInvalidType].
type Option func(*config) error

type config struct {
	name   string
	strict bool
}

// WithSchemaName sets the schema name sent to providers in
// [model.OutputSchema.Name]. It must match ^[a-zA-Z0-9_-]{1,64}$. The
// default is "final_output".
func WithSchemaName(name string) Option {
	return func(c *config) error {
		if err := validateSchemaName(name); err != nil {
			return err
		}
		c.name = name
		return nil
	}
}

// WithStrict sets the strict-mode hint sent to providers in
// [model.OutputSchema.Strict]. The default is true. The SDK never rewrites
// the schema and does not check that it fits a provider's strict-mode
// subset.
func WithStrict(strict bool) Option {
	return func(c *config) error {
		c.strict = strict
		return nil
	}
}

// TypeOf declares T as an Agent's final answer type, described by schema.
//
// schema is a JSON Schema (Draft 2020-12 unless it declares another
// supported $schema) whose root must be {"type": "object", ...}. Only local
// "#..." references are allowed; remote and file references are rejected and
// never fetched. The schema is copied and compiled once, so the caller may
// modify or reuse its slice afterwards. Keep schema and T in sync, or use
// [TypeFor] to generate the schema from T.
//
// T must be a struct, a pointer to a struct, a map with string keys, or an
// interface type, since the answer is always a JSON object.
//
// When an Agent with this output type produces a final answer, the text must
// be a JSON object in which no object repeats a key, that satisfies schema,
// and that decodes into T with exact field names (unlike plain encoding/json,
// which matches case-insensitively) and no unknown fields. Otherwise the Run fails with an [*Error] (errors.As).
//
// Every construction error (a nil, invalid, or non-object schema, a T that
// cannot be decoded from an object, an invalid option) matches
// [ErrInvalidType] with errors.Is. It does no I/O and takes no context.
//
//	type Weather struct {
//		City  string  `json:"city"`
//		TempC float64 `json:"temp_c"`
//	}
//	weather, err := output.TypeOf[Weather](json.RawMessage(`{
//		"type": "object",
//		"properties": {
//			"city":   {"type": "string"},
//			"temp_c": {"type": "number"}
//		},
//		"required": ["city", "temp_c"],
//		"additionalProperties": false
//	}`))
func TypeOf[T any](schema json.RawMessage, opts ...Option) (*Type, error) {
	cfg, err := newConfig(opts)
	if err != nil {
		return nil, err
	}
	goType := reflect.TypeFor[T]()
	if !jsonobject.Compatible(goType) {
		return nil, fmt.Errorf("agents: %w: output type %q: Go type %s cannot be decoded from a JSON object",
			ErrInvalidType, cfg.name, goType)
	}
	keys := jsonobject.NewKeyPlan(goType)
	own := bytes.Clone(schema)
	validator, err := jsonobject.Compile(schemaSubject, cfg.name, own)
	if err != nil {
		return nil, err
	}
	return &Type{
		name:      cfg.name,
		schema:    own,
		strict:    cfg.strict,
		goType:    goType,
		validator: validator,
		decode: func(raw []byte) (any, *jsonobject.Failure) {
			v, fail := jsonobject.Decode[T](validator, keys, raw, "output")
			if fail != nil {
				return nil, fail
			}
			return v, nil
		},
	}, nil
}

// TypeFor declares T as an Agent's final answer type, with a schema
// generated from T by [schema.For]. T must be a struct or a pointer to one.
// It accepts the same options as [TypeOf] and has the same defaults,
// validation, and decoding as a Type built from the generated schema.
//
//	type Weather struct {
//		City  string  `json:"city"`
//		TempC float64 `json:"temp_c"`
//	}
//	weather, err := output.TypeFor[Weather]()
//
// If T has no generated schema, construction fails with an error matching
// both [ErrInvalidType] and [schema.ErrGeneration].
func TypeFor[T any](opts ...Option) (*Type, error) {
	cfg, err := newConfig(opts)
	if err != nil {
		return nil, err
	}
	schema, err := schema.OfType(reflect.TypeFor[T]())
	if err != nil {
		return nil, fmt.Errorf("agents: %w: output type %q: %w", ErrInvalidType, cfg.name, err)
	}
	return TypeOf[T](schema, opts...)
}

func newConfig(opts []Option) (config, error) {
	cfg := config{name: defaultSchemaName, strict: true}
	if err := errfmt.ApplyOptions(&cfg, opts, ErrInvalidType, ""); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func validateSchemaName(name string) error {
	return errfmt.ValidateName(ErrInvalidType, "schema name", name, errfmt.MaxNameLen)
}

// The accessors below, [Type.ModelSchema] and [Type.Decode] are application
// API: applications and extensions may inspect a
// Type, build the provider-facing schema, or validate and decode a final
// answer on their own. The Runner uses the same methods.

// Name returns the schema name sent to providers (a string; immutable).
func (t *Type) Name() string { return t.name }

// Schema returns a copy of the JSON Schema.
func (t *Type) Schema() json.RawMessage { return bytes.Clone(t.schema) }

// Strict reports the strict-mode hint sent to providers.
func (t *Type) Strict() bool { return t.strict }

// GoType returns the declared Go type, or nil for the zero value. A
// reflect.Type is immutable.
func (t *Type) GoType() reflect.Type { return t.goType }

// ModelSchema returns the provider-facing description of t with its own copy
// of the schema, or nil for a nil t (a plain-text answer). Application API:
// the Runner sends it in model.Request.Output, and providers or extensions
// may build the same description.
func (t *Type) ModelSchema() *model.OutputSchema {
	if t == nil {
		return nil
	}
	return &model.OutputSchema{Name: t.name, Schema: bytes.Clone(t.schema), Strict: t.strict}
}

// Decode validates text, a final answer produced by the Agent agentID,
// against t's schema and Go type, and returns a freshly allocated value of
// [Type.GoType] boxed in any: each call returns a value shared with no other
// caller. A rejected answer gives an [*Error] for agentID whose message and
// cause never contain text. A nil or zero t gives an error matching
// [ErrInvalidType]. Decode only reads t and is safe for concurrent use.
// Application API: the Runner calls it once for a final answer, once per
// output guardrail, and once for the Agent-end hook, so no two of them share
// a value.
func (t *Type) Decode(text string, agentID runinfo.AgentID) (any, error) {
	if t == nil || t.decode == nil {
		return nil, fmt.Errorf("agents: %w: output type is nil or zero", ErrInvalidType)
	}
	v, fail := t.decode([]byte(text))
	if fail != nil {
		return nil, &Error{AgentID: agentID, Reason: Reason(fail.Reason), Err: fail.Cause, output: &text}
	}
	return v, nil
}
