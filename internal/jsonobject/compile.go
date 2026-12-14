package jsonobject

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// denyLoader refuses every external schema resource. Built-in metaschemas
// are resolved by the library without consulting the loader.
type denyLoader struct{}

func (denyLoader) Load(url string) (any, error) {
	return nil, errors.New("external schema references are not allowed")
}

// Subject names what an object schema belongs to, for error messages
// and the private resource URL it is compiled under.
type Subject struct {
	Label    string // "tool" or "output type"
	Resource string // URL path segment
	Sentinel error  // construction error sentinel
}

// Compile compiles a JSON Schema whose root must be
// {"type": "object"}. External references are rejected and never fetched.
func Compile(subj Subject, name string, schema []byte) (*jsonschema.Schema, error) {
	if len(schema) == 0 || !json.Valid(schema) {
		return nil, fmt.Errorf("agents: %w: %s %q: schema is not valid JSON", subj.Sentinel, subj.Label, name)
	}
	var root struct {
		Type any `json:"type"`
	}
	if err := json.Unmarshal(schema, &root); err != nil || root.Type != "object" {
		return nil, fmt.Errorf("agents: %w: %s %q: schema root must be an object with \"type\": \"object\"", subj.Sentinel, subj.Label, name)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(schema))
	if err != nil {
		return nil, fmt.Errorf("agents: %w: %s %q: schema: %w", subj.Sentinel, subj.Label, name, err)
	}
	c := jsonschema.NewCompiler()
	c.DefaultDraft(jsonschema.Draft2020)
	c.UseLoader(denyLoader{})
	// A hierarchical base URL makes relative references resolve to distinct
	// URLs, which denyLoader then rejects. (An opaque urn: base would make
	// them resolve back to this document.) The .invalid TLD is never fetched.
	loc := "https://agents-go.invalid/" + subj.Resource + "/" + name + ".json"
	if err := c.AddResource(loc, doc); err != nil {
		return nil, fmt.Errorf("agents: %w: %s %q: schema: %w", subj.Sentinel, subj.Label, name, err)
	}
	v, err := c.Compile(loc)
	if err != nil {
		return nil, fmt.Errorf("agents: %w: %s %q: schema: %w", subj.Sentinel, subj.Label, name, err)
	}
	return v, nil
}
