package applypatch

import (
	"strings"
	"testing"
)

func TestUpdateByDiff(t *testing.T) {
	cases := []struct {
		name, file, diff, want string
	}{
		{"replace a line", "a\nb\nc\n", "@@\n a\n-b\n+B\n c\n", "a\nB\nc\n"},
		{"add after context", "a\nb\n", "@@ some anchor\n a\n+x\n b\n", "a\nx\nb\n"},
		{"remove a line", "a\nb\nc\n", "@@\n a\n-b\n c\n", "a\nc\n"},
		{"remove the last line", "a\nb", "@@\n-b\n", "a"},
		{"two hunks", "a\nb\nc\nd\n", "@@\n-a\n+A\n@@\n-d\n+D\n", "A\nb\nc\nD\n"},
		{"no leading @@", "a\nb\n", " a\n-b\n+B\n", "a\nB\n"},
		{"blank context line without the space", "a\n\nb\n", "@@\n a\n\n-b\n+B\n", "a\n\nB\n"},
		{"CRLF file", "a\r\nb\r\nc\r\n", "@@\n a\n-b\n+B\n c\n", "a\r\nB\r\nc\r\n"},
		{"CRLF in the diff", "a\nb\n", "@@\r\n a\r\n-b\r\n+B\r\n", "a\nB\n"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			root := t.TempDir()
			write(t, root, "f.txt", c.file)
			res, _ := patch(t, root, []m{{"type": "update_file", "path": "f.txt", "diff": c.diff}})
			if res.Error != "" {
				t.Fatalf("%+v", res)
			}
			if got, _ := read(t, root, "f.txt"); got != c.want {
				t.Errorf("file = %q, want %q", got, c.want)
			}
		})
	}
}

func TestDiffMatchesWholeLinesExactlyOnce(t *testing.T) {
	cases := map[string]struct{ file, diff string }{
		"twice":               {"a\nx\na\nx\n", "@@\n a\n x\n"},
		"substring of a line": {"foobar\n", "@@\n-foo\n+FOO\n"},
		"missing":             {"a\nb\n", "@@\n-zzz\n+y\n"},
		"no old lines":        {"a\n", "@@\n+x\n"},
		"bad prefix":          {"a\n", "@@\n?a\n"},
		"empty hunk":          {"a\n", "@@\n"},
		"empty hunk between":  {"a\n", "@@\n-a\n@@\n@@\n+x\n"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			write(t, root, "f.txt", c.file)
			res, out := patch(t, root, []m{{"type": "update_file", "path": "f.txt", "diff": c.diff}})
			if res.Error == "" || len(res.Applied) != 0 {
				t.Fatalf("%+v", res)
			}
			if strings.Contains(out, "zzz") || strings.Contains(out, "foobar") {
				t.Errorf("result quotes content: %s", out)
			}
			if got, _ := read(t, root, "f.txt"); got != c.file {
				t.Errorf("file changed to %q", got)
			}
		})
	}
}

func TestCreateByDiff(t *testing.T) {
	root := t.TempDir()
	res, _ := patch(t, root, []m{{"type": "create_file", "path": "d/new.txt", "diff": "+one\n+two\n+\n+three"}})
	if res.Error != "" {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "d/new.txt"); got != "one\ntwo\n\nthree\n" {
		t.Errorf("file = %q", got)
	}
	res, out := patch(t, root, []m{{"type": "create_file", "path": "bad.txt", "diff": "+ok\nnot-plus SECRET-LINE"}})
	if res.Error == "" || strings.Contains(out, "SECRET-LINE") {
		t.Errorf("malformed create diff: %s", out)
	}
	if _, ok := read(t, root, "bad.txt"); ok {
		t.Error("a malformed diff created a file")
	}
}

func TestDiffCannotBeCombined(t *testing.T) {
	root := t.TempDir()
	write(t, root, "f.txt", "a\n")
	for name, op := range map[string]m{
		"content and diff": {"type": "create_file", "path": "n.txt", "content": "x", "diff": "+x"},
		"edits and diff":   {"type": "update_file", "path": "f.txt", "diff": "@@\n-a\n+b\n", "edits": []m{{"old": "a", "new": "c"}}},
	} {
		if res, _ := patch(t, root, []m{op}); res.Error == "" {
			t.Errorf("%s was accepted", name)
		}
	}
	if got, _ := read(t, root, "f.txt"); got != "a\n" {
		t.Errorf("f.txt = %q", got)
	}
}

func TestDiffWithMove(t *testing.T) {
	root := t.TempDir()
	write(t, root, "old.txt", "a\nb\n")
	res, _ := patch(t, root, []m{{"type": "update_file", "path": "old.txt", "move_to": "new/dir.txt", "diff": "@@\n a\n-b\n+B\n"}})
	if res.Error != "" {
		t.Fatalf("%+v", res)
	}
	if got, _ := read(t, root, "new/dir.txt"); got != "a\nB\n" {
		t.Errorf("moved file = %q", got)
	}
	if _, ok := read(t, root, "old.txt"); ok {
		t.Error("old path remains")
	}
}
