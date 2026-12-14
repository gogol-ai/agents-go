package items

import (
	"bytes"
	"strings"
	"testing"
)

func TestContentPartError(t *testing.T) {
	png := []byte{0x89, 'P', 'N', 'G'}
	pdf := []byte("%PDF-1.7")
	tests := []struct {
		name string
		p    ContentPart
		ok   bool
	}{
		{"image URL", ImageURL("https://example.com/cat.png"), true},
		{"image http URL", ImageURL("http://example.com/cat.png"), true},
		{"image data", ImageData("image/png", png), true},
		{"image file ID", ImageFileID("file-1"), true},
		{"image detail", ImageURL("https://example.com/a.png").WithDetail(DetailHigh), true},
		{"image unknown detail", ImageFileID("file-1").WithDetail("original"), true},
		{"file URL", FileURL("https://example.com/r.pdf"), true},
		{"file data", FileData("r.pdf", "application/pdf", pdf), true},
		{"file ID", FileID("file-2"), true},
		{"file ID with filename", ContentPart{Kind: ContentFile, FileID: "file-2", Filename: "r.pdf"}, true},
		{"file URL with filename", ContentPart{Kind: ContentFile, URL: "https://example.com/r", Filename: "r.pdf"}, true},

		{"unknown kind", ContentPart{Kind: "audio", URL: "https://example.com/a.mp3"}, false},
		{"empty kind", ContentPart{URL: "https://example.com/a.png"}, false},
		{"no source", ContentPart{Kind: ContentImage}, false},
		{"URL and file ID", ContentPart{Kind: ContentImage, URL: "https://example.com/a.png", FileID: "f"}, false},
		{"URL and data", ContentPart{Kind: ContentImage, URL: "https://example.com/a.png", Data: png, MediaType: "image/png"}, false},
		{"data and file ID", ContentPart{Kind: ContentFile, FileID: "f", Data: pdf, MediaType: "application/pdf", Filename: "r.pdf"}, false},
		{"empty data", ImageData("image/png", []byte{}), false},
		{"data without media type", ImageData("", png), false},
		{"media type without data", ContentPart{Kind: ContentImage, URL: "https://example.com/a.png", MediaType: "image/png"}, false},
		{"image non-image media type", ImageData("application/pdf", pdf), false},
		{"image with filename", ContentPart{Kind: ContentImage, URL: "https://example.com/a.png", Filename: "a.png"}, false},
		{"file data without filename", FileData("", "application/pdf", pdf), false},
		{"file with detail", FileID("f").WithDetail(DetailLow), false},
		{"relative URL", ImageURL("/cat.png"), false},
		{"data URL", ImageURL("data:image/png;base64,iVBORw0KGgo="), false},
		{"ftp URL", FileURL("ftp://example.com/r.pdf"), false},
		{"URL without host", ImageURL("https:///cat.png"), false},
		{"unparsable URL", ImageURL("https://exa mple.com/%zz"), false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reason := contentPartError(tc.p)
			if (reason == "") != tc.ok {
				t.Fatalf("contentPartError = %q, want ok=%v", reason, tc.ok)
			}
		})
	}
}

func TestContentPartErrorOmitsContent(t *testing.T) {
	const secret = "s3cr3t-value"
	parts := []ContentPart{
		ImageURL("ftp://" + secret + ".example.com/x"),
		{Kind: ContentImage, URL: "https://" + secret + ".example.com/x", FileID: secret},
		{Kind: ContentImage, URL: "https://example.com/x", Filename: secret},
		FileData("", secret, []byte(secret)),
		{Kind: ContentFile, FileID: secret, Detail: secret},
	}
	for i, p := range parts {
		reason := contentPartError(p)
		if reason == "" {
			t.Fatalf("part %d: expected an error", i)
		}
		if strings.Contains(reason, secret) {
			t.Fatalf("part %d: reason %q leaks content", i, reason)
		}
	}
}

func TestPartsErrorNamesIndex(t *testing.T) {
	reason := PartsError([]ContentPart{ImageURL("https://example.com/a.png"), {Kind: ContentImage}})
	if reason != "part 1: image part has no source" {
		t.Fatalf("PartsError = %q", reason)
	}
	if PartsError(nil) != "" {
		t.Fatal("nil parts must be valid")
	}
}

func TestClonePartsIsIndependent(t *testing.T) {
	if CloneParts(nil) != nil || CloneParts([]ContentPart{}) != nil {
		t.Fatal("cloneParts of no parts must be nil")
	}
	data := []byte("abc")
	orig := []ContentPart{ImageData("image/png", data), FileID("f")}
	cp := CloneParts(orig)
	cp[0].Data[0] = 'x'
	cp[1].FileID = "g"
	if !bytes.Equal(data, []byte("abc")) || orig[1].FileID != "f" {
		t.Fatal("clone shares data with the original")
	}
}
