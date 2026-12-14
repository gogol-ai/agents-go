package items

import (
	"bytes"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// ContentPartKind identifies what a [ContentPart] holds.
//
// The set of kinds is closed: a part of any other kind is rejected wherever
// parts enter the SDK. ContentPartKind is immutable.
type ContentPartKind string

// Supported content part kinds.
const (
	// ContentImage is an image the model should look at.
	ContentImage ContentPartKind = "image"
	// ContentFile is a document, such as a PDF, the model should read.
	ContentFile ContentPartKind = "file"
)

// ImageDetail is a hint for how closely a model should look at an image.
//
// The SDK defines the values below but does not check the hint: any other
// non-empty value is passed to the provider unchanged, so new provider values
// work without an SDK update. ImageDetail is immutable.
type ImageDetail string

// Defined image detail hints.
const (
	DetailAuto ImageDetail = "auto"
	DetailLow  ImageDetail = "low"
	DetailHigh ImageDetail = "high"
)

// Message is a user message: text, possibly empty, followed by zero or
// more images and files. Build one with [UserMessage] and run it with
// runner.Runner.Run or runner.Runner.RunStreamed. A Message without parts
// runs exactly like its text alone.
//
// A Message holds the Parts slice, the parts' data, and the History slice
// with its items as the caller gave them, without copying; the Runner copies
// them when the Run starts. Concurrency: not concurrent-safe (plain data).
type Message struct {
	Text  string
	Parts []ContentPart
	// PreviousResponseID, when not empty, continues the conversation that
	// the provider's service stores up to that response, such as an earlier
	// agent.Result.LastResponseID. The Run's first request names it and
	// carries only this message, and every later root request continues
	// from the latest response, as with runner.WithResponseChaining. It needs a
	// provider that supports chaining (model.ResponseChainingProvider) and
	// cannot be used with a Session; either fails with runner.ErrInvalidInput.
	// The SDK does not check the identifier.
	PreviousResponseID string
	// History, when not empty, holds the items that precede this message in
	// the conversation, such as an earlier agent.Result.History. The Run sends
	// them before the new user item and records them in its history, as a
	// Session-backed Run does with loaded items, without loading or
	// committing anything: they consume no turns, tool calls, or depth,
	// their call IDs count as already used, and input guardrails check only
	// the new message. The history is validated by the rules for Session
	// history and copied before any I/O when the Run starts; an invalid
	// history fails with runner.ErrInvalidInput, naming the item by index
	// only. It cannot be used
	// with a Session or with PreviousResponseID; either fails with
	// runner.ErrInvalidInput.
	History []Item
}

// UserMessage returns a Message with text followed by parts, in order. The
// Message holds the parts slice itself and the data of each part, without
// copying them; the Runner copies them when the Run starts, so do not
// modify them until the Run method has been called. A Message is plain data:
// concurrency category not concurrent-safe. The zero Message holds empty
// text and no parts.
func UserMessage(text string, parts ...ContentPart) Message {
	return Message{Text: text, Parts: parts}
}

// UserContent holds the content parts of a user [Item], in order. The
// item's Text precedes them. A non-nil UserContent must hold at least one
// part, and every part must be valid; an item without parts has a nil
// Content.
//
// Parts and their Data are shared by plain copies; [CloneUserContent]
// copies them. Concurrency: not concurrent-safe (plain data). The zero
// value has no parts and is not valid content.
type UserContent struct {
	Parts []ContentPart
}

// ContentPart is an image or a file sent to the model with a user's text,
// in provider-neutral form. Build one with [ImageURL], [ImageData],
// [ImageFileID], [FileURL], [FileData], or [FileID], and pass it to
// [UserMessage].
//
// A part has exactly one source: URL, Data (with MediaType), or FileID.
// URL must be an absolute http or https URL; inline content is supplied as
// Data, never as a data: URL. MediaType is set only with Data, and an
// image's must start with "image/". Filename is for files only and is
// required with Data. Detail is for images only. Constructors do not
// validate; a part is validated when it enters a Run or a Session, and an
// invalid one fails with runner.ErrInvalidInput there.
//
// The SDK never decodes, inspects, fetches, or limits the size of a part's
// content; the provider's service enforces its own limits. Parts are copied
// wherever the SDK copies items, including their Data bytes.
//
// Data is shared by plain copies and by the constructors, which keep the
// caller's slice; [CloneParts] copies it. A nil Data and an empty non-nil
// Data differ: the latter is a source of zero bytes and invalid.
// Concurrency: not concurrent-safe (plain data). The zero value has no kind
// and is invalid.
//
// Parts are deep-copied wherever items are (requests, hooks, events,
// Sessions), so a large inline file sent over many turns is copied many times:
// prefer a URL or a provider file ID for large or repeated files.
type ContentPart struct {
	Kind ContentPartKind
	// URL is an absolute http or https URL the provider fetches.
	URL string
	// Data is the inline content, described by MediaType.
	Data []byte
	// MediaType is the IANA media type of Data, for example "image/png" or
	// "application/pdf".
	MediaType string
	// FileID identifies a file already stored with the provider.
	FileID string
	// Filename names a file part; required when Data is set.
	Filename string
	// Detail is an optional hint for image parts.
	Detail ImageDetail
}

// ImageURL returns an image part fetched by the provider from url.
func ImageURL(url string) ContentPart {
	return ContentPart{Kind: ContentImage, URL: url}
}

// ImageData returns an image part holding data, an image of mediaType (for
// example "image/png"). The part keeps data itself, without copying it; the
// SDK copies it when a Run starts, so do not modify it until then.
func ImageData(mediaType string, data []byte) ContentPart {
	return ContentPart{Kind: ContentImage, Data: data, MediaType: mediaType}
}

// ImageFileID returns an image part referring to a file the provider already
// stores under id.
func ImageFileID(id string) ContentPart {
	return ContentPart{Kind: ContentImage, FileID: id}
}

// FileURL returns a file part fetched by the provider from url.
func FileURL(url string) ContentPart {
	return ContentPart{Kind: ContentFile, URL: url}
}

// FileData returns a file part named filename holding data of mediaType
// (for example "application/pdf"). The part keeps data itself, without
// copying it; the SDK copies it when a Run starts, so do not modify it until
// then.
func FileData(filename, mediaType string, data []byte) ContentPart {
	return ContentPart{Kind: ContentFile, Data: data, MediaType: mediaType, Filename: filename}
}

// FileID returns a file part referring to a file the provider already stores
// under id.
func FileID(id string) ContentPart {
	return ContentPart{Kind: ContentFile, FileID: id}
}

// WithDetail returns a copy of p with the detail hint d. Detail is valid
// only on image parts. The copy shares p's Data.
func (p ContentPart) WithDetail(d ImageDetail) ContentPart {
	p.Detail = d
	return p
}

// contentPartError returns why p is not a valid content part, or "" if it
// is. The reason never includes the part's URL, file ID, filename, or data.
func contentPartError(p ContentPart) string {
	if p.Kind != ContentImage && p.Kind != ContentFile {
		return "unsupported content part kind"
	}
	kind := string(p.Kind)
	sources := 0
	if p.URL != "" {
		sources++
	}
	if p.Data != nil {
		sources++
	}
	if p.FileID != "" {
		sources++
	}
	switch {
	case sources == 0:
		return kind + " part has no source"
	case sources > 1:
		return kind + " part has more than one source"
	}
	switch {
	case p.URL != "" && !webURL(p.URL):
		return kind + " part URL is not an absolute http or https URL"
	case p.Data != nil && len(p.Data) == 0:
		return kind + " part has empty data"
	case p.Data != nil && p.MediaType == "":
		return kind + " part data has no media type"
	case p.Data == nil && p.MediaType != "":
		return kind + " part has a media type without data"
	}
	if p.Kind == ContentImage {
		if p.Filename != "" {
			return "image part has a filename"
		}
		if p.Data != nil && !strings.HasPrefix(p.MediaType, "image/") {
			return "image part data does not have an image media type"
		}
		return ""
	}
	if p.Detail != "" {
		return "file part has a detail hint"
	}
	if p.Data != nil && p.Filename == "" {
		return "file part data has no filename"
	}
	return ""
}

// webURL reports whether s is an absolute http or https URL with a host.
func webURL(s string) bool {
	u, err := url.Parse(s)
	return err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Host != ""
}

// PartsError returns why parts are not all valid, naming the first invalid
// part by index, or "" if they are. Nil and empty parts are valid (no part
// is invalid); callers that need at least one part check that themselves. It
// does not modify or keep parts.
func PartsError(parts []ContentPart) string {
	for i, p := range parts {
		if reason := contentPartError(p); reason != "" {
			return "part " + strconv.Itoa(i) + ": " + reason
		}
	}
	return ""
}

// CloneParts returns an independent copy of parts, including their data, or
// nil when there are none. It does not modify parts.
func CloneParts(parts []ContentPart) []ContentPart {
	if len(parts) == 0 {
		return nil
	}
	out := slices.Clone(parts)
	for i := range out {
		out[i].Data = bytes.Clone(out[i].Data)
	}
	return out
}
