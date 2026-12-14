package session

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/gogol-ai/agents-go/internal/itemdoc"
	"github.com/gogol-ai/agents-go/items"
)

// sessionItemFormat is the format version [EncodeItem] writes and the
// only one [DecodeItem] accepts.
const sessionItemFormat = 1

// sessionItemDoc is the stored form of one Item: the item document of the
// runner.RunState JSON format with a leading format version.
type sessionItemDoc struct {
	Format int `json:"format"`
	itemdoc.Doc
}

// EncodeItem returns the stable JSON encoding of one Item, for
// [Session] implementations that store items as bytes (SQL rows, key-value
// stores, files). [DecodeItem] turns it back into an equal Item.
//
// The encoding is a JSON object with a "format" version and every Item
// field; byte fields are base64 and JSON payloads ([items.FunctionCall.Arguments],
// reasoning, provider, native, and annotation data) are embedded as JSON
// values, so they come back equal as JSON values but possibly compacted.
// Later SDK versions keep decoding what earlier ones encoded.
//
// An item with missing or unrelated fields for its kind, or with a JSON
// payload that is not valid JSON, fails with an error matching
// [ErrInvalidHistory]; the message never includes item content.
//
// EncodeItem does not modify or keep it, and the returned bytes are owned by
// the caller. It is a pure function, safe for concurrent use as long as
// nobody modifies it meanwhile. The zero Item is not valid and fails with
// [ErrInvalidHistory].
func EncodeItem(it items.Item) ([]byte, error) {
	if reason := items.ShapeError(it); reason != "" {
		return nil, fmt.Errorf("agents: %w: %s", ErrInvalidHistory, reason)
	}
	doc := sessionItemDoc{Format: sessionItemFormat, Doc: itemdoc.Encode([]items.Item{it})[0]}
	data, err := json.Marshal(doc)
	if err != nil {
		return nil, fmt.Errorf("agents: %w: %s item has a payload that is not valid JSON", ErrInvalidHistory, it.Kind)
	}
	return data, nil
}

// DecodeItem decodes data written by [EncodeItem]. The
// returned Item shares no memory with data, and DecodeItem does not modify or
// keep data. It is a pure function, safe for concurrent use. Nil or empty
// data is not an encoding and fails like any other malformed data.
//
// Data that is not such an encoding (malformed JSON, an unknown field,
// trailing data, an unknown format version) or that decodes to an item with
// missing or unrelated fields for its kind fails with an error matching
// [ErrInvalidHistory]; the message never includes the data.
func DecodeItem(data []byte) (items.Item, error) {
	bad := func(reason string) (items.Item, error) {
		return items.Item{}, fmt.Errorf("agents: %w: %s", ErrInvalidHistory, reason)
	}
	var doc sessionItemDoc
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		return bad("malformed item data")
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return bad("trailing data after the item")
	}
	if doc.Format != sessionItemFormat {
		return bad(fmt.Sprintf("unsupported item format version %d", doc.Format))
	}
	it := itemdoc.Decode([]itemdoc.Doc{doc.Doc})[0]
	if reason := items.ShapeError(it); reason != "" {
		return bad(reason)
	}
	return it, nil
}
