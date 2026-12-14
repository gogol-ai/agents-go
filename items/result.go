package items

import "strconv"

const (
	// MaxResultParts bounds the content parts of one tool result.
	MaxResultParts = 16
	// MaxResultInlineBytes bounds the inline data of one tool result.
	MaxResultInlineBytes = 8 << 20
)

// ResultContentError returns why c is not valid tool result content, or ""
// if it is. The reason never includes content. A nil c is valid (a result
// without content); a non-nil c without parts is not. It does not modify or
// keep c.
func ResultContentError(c *UserContent) string {
	if c == nil {
		return ""
	}
	if len(c.Parts) == 0 {
		return "has content without parts"
	}
	if len(c.Parts) > MaxResultParts {
		return "has " + strconv.Itoa(len(c.Parts)) + " content parts, limit " + strconv.Itoa(MaxResultParts)
	}
	if reason := PartsError(c.Parts); reason != "" {
		return reason
	}
	total := 0
	for _, p := range c.Parts {
		total += len(p.Data)
	}
	if total > MaxResultInlineBytes {
		return "has " + strconv.Itoa(total) + " bytes of inline content, limit " + strconv.Itoa(MaxResultInlineBytes)
	}
	return ""
}

// CloneResult returns r with its own copy of the content, including the
// parts and their data. It does not modify r.
func CloneResult(r FunctionResult) FunctionResult {
	r.Content = CloneUserContent(r.Content)
	return r
}
