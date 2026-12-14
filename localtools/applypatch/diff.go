package applypatch

import (
	"strings"
)

// parseCreateDiff turns a create diff, in which every line starts with "+",
// into file content. It reports false for any other line.
func parseCreateDiff(diff string) (string, bool) {
	lines := splitLines(diff)
	if len(lines) == 0 {
		return "", false
	}
	var b strings.Builder
	for _, l := range lines {
		if !strings.HasPrefix(l, "+") {
			return "", false
		}
		b.WriteString(l[1:])
		b.WriteByte('\n')
	}
	return b.String(), true
}

// parseUpdateDiff turns an update diff into edits, one per hunk. A hunk
// starts at a line beginning with "@@" (the rest of that line is ignored);
// lines before the first such line form the first hunk. Every other line
// starts with " " (context), "-" (removed), or "+" (added); an empty line is
// read as an empty context line, because models often drop the space. The
// edits match whole lines (see [Edit]). It reports false for a diff without
// hunks, a line with another prefix, an empty hunk, and a hunk that has no
// context or removed lines.
func parseUpdateDiff(diff string) ([]Edit, bool) {
	var edits []Edit
	var oldL, newL []string
	started := false
	flush := func() bool {
		if !started {
			return true
		}
		if len(oldL) == 0 {
			return false // nothing to anchor the hunk to
		}
		edits = append(edits, Edit{oldLines: oldL, newLines: newL, lineAligned: true})
		oldL, newL, started = nil, nil, false
		return true
	}
	for _, l := range splitLines(diff) {
		switch {
		case strings.HasPrefix(l, "@@"):
			if !flush() {
				return nil, false
			}
		case l == "":
			oldL, newL = append(oldL, ""), append(newL, "")
		case l[0] == ' ':
			oldL, newL = append(oldL, l[1:]), append(newL, l[1:])
		case l[0] == '-':
			oldL = append(oldL, l[1:])
		case l[0] == '+':
			newL = append(newL, l[1:])
		default:
			return nil, false
		}
		started = true
	}
	if !flush() {
		return nil, false
	}
	return edits, len(edits) > 0
}

// splitLines splits s at "\n" and drops one trailing empty element, so a
// diff that ends with a newline has no extra empty line. A trailing "\r" of
// each line is removed.
func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	lines := strings.Split(strings.TrimSuffix(s, "\n"), "\n")
	for i, l := range lines {
		lines[i] = strings.TrimSuffix(l, "\r")
	}
	return lines
}

// applyEdit applies one edit to text. The edit must match exactly once; it
// reports false otherwise. Whole-line edits (from diffs) match only at line
// boundaries and use the line ending of the file.
func applyEdit(text string, e Edit) (string, bool) {
	if !e.lineAligned {
		if e.Old == "" || strings.Count(text, e.Old) != 1 {
			return "", false
		}
		return strings.Replace(text, e.Old, e.New, 1), true
	}
	eol := "\n"
	if strings.Contains(text, "\r\n") {
		eol = "\r\n"
	}
	old := strings.Join(e.oldLines, eol)
	start, found := -1, 0
	for from := 0; from <= len(text)-len(old); {
		i := strings.Index(text[from:], old)
		if i < 0 {
			break
		}
		i += from
		end := i + len(old)
		if (i == 0 || text[i-1] == '\n') && (end == len(text) || text[end] == '\n' || strings.HasPrefix(text[end:], "\r\n")) {
			start = i
			found++
			if found > 1 {
				return "", false
			}
		}
		from = i + 1
	}
	if found != 1 {
		return "", false
	}
	end := start + len(old)
	if len(e.newLines) == 0 {
		// Removing whole lines also removes one line ending.
		switch {
		case strings.HasPrefix(text[end:], eol):
			end += len(eol)
		case start >= len(eol) && strings.HasSuffix(text[:start], eol):
			start -= len(eol)
		}
		return text[:start] + text[end:], true
	}
	return text[:start] + strings.Join(e.newLines, eol) + text[end:], true
}
