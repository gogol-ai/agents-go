package checks

import (
	"context"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"
)

// Regex reports matches of application patterns. Create one with
// [NewRegex]. It is immutable and concurrent-safe, and the zero value is not
// usable (it has no name). The methods of a nil *Regex panic.
type Regex struct {
	name      string
	detectors []detector
}

// NewRegex returns a check named name that reports every non-empty match of
// each pattern as a finding of kind. Patterns use the syntax of package
// regexp (RE2), which matches in linear time. kind follows the rules of a
// check name. At least one pattern is required. An invalid name, kind or
// pattern, or no pattern, is an error that matches
// [guardrail.ErrInvalid]. The patterns are compiled; nothing of the
// arguments is retained.
func NewRegex(name, kind string, patterns ...string) (*Regex, error) {
	if err := validateName("check name", name); err != nil {
		return nil, err
	}
	if err := validateName("finding kind", kind); err != nil {
		return nil, err
	}
	if len(patterns) == 0 {
		return nil, invalid("check %q: at least one pattern is required", name)
	}
	r := &Regex{name: name}
	for i, p := range patterns {
		re, err := regexp.Compile(p)
		if err != nil {
			return nil, invalid("check %q: pattern %d: %v", name, i, err)
		}
		r.detectors = append(r.detectors, detector{kind: kind, re: re})
	}
	return r, nil
}

// Name returns the check's name.
func (r *Regex) Name() string { return r.name }

// Scan returns the matches found in text, in a new slice owned by the
// caller. It returns the context's error if ctx is done at the start or
// between patterns.
func (r *Regex) Scan(ctx context.Context, text string) ([]Finding, error) {
	fs, err := runDetectors(ctx, r.name, text, r.detectors)
	return slices.Compact(fs), err
}

// Kinds of findings of the [Length] check.
const (
	KindTooShort = "too_short"
	KindTooLong  = "too_long"
)

// Length reports a text shorter or longer than its limits. Create one with
// [NewLength]. It is immutable and concurrent-safe; the zero value is not
// usable (it has no name), and the methods of a nil *Length panic.
type Length struct {
	name     string
	min, max int
}

// NewLength returns a check named name that reports a text of fewer than
// min or more than max characters (Unicode code points) with one finding,
// of kind [KindTooShort] or [KindTooLong], covering the whole text. A limit
// of 0 is unset; at least one must be set, neither may be negative, and min
// may not exceed max. A violation of these rules, or an invalid name, is an
// error that matches [guardrail.ErrInvalid].
func NewLength(name string, min, max int) (*Length, error) {
	if err := validateName("check name", name); err != nil {
		return nil, err
	}
	switch {
	case min < 0 || max < 0:
		return nil, invalid("check %q: limits must not be negative", name)
	case min == 0 && max == 0:
		return nil, invalid("check %q: set a minimum or a maximum", name)
	case max > 0 && min > max:
		return nil, invalid("check %q: minimum %d exceeds maximum %d", name, min, max)
	}
	return &Length{name: name, min: min, max: max}, nil
}

// Name returns the check's name.
func (l *Length) Name() string { return l.name }

// Scan reports text if its length is outside the limits, in a new slice. It
// returns the context's error if ctx is done at the start.
func (l *Length) Scan(ctx context.Context, text string) ([]Finding, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n := utf8.RuneCountInString(text)
	switch {
	case l.min > 0 && n < l.min:
		return []Finding{{Check: l.name, Kind: KindTooShort, Start: 0, End: len(text)}}, nil
	case l.max > 0 && n > l.max:
		return []Finding{{Check: l.name, Kind: KindTooLong, Start: 0, End: len(text)}}, nil
	}
	return nil, nil
}

// Kinds of findings of the [URLs] check.
const (
	KindDisallowedScheme = "disallowed_scheme"
	KindDeniedHost       = "denied_host"
	KindUnlistedHost     = "unlisted_host"
)

// URLOption configures [NewURLs]. A nil URLOption is an error that matches
// [guardrail.ErrInvalid]. The host and scheme lists given to the
// options are copied.
type URLOption func(*URLs) error

// AllowHosts sets the allow list: when it is set, a URL whose host matches
// no entry is reported. An entry matches the host and its subdomains,
// ignoring case.
func AllowHosts(hosts ...string) URLOption {
	return func(u *URLs) error { return addHosts(&u.allow, hosts) }
}

// DenyHosts adds hosts whose URLs are reported, matched like [AllowHosts].
// Deny entries win over allow entries.
func DenyHosts(hosts ...string) URLOption {
	return func(u *URLs) error { return addHosts(&u.deny, hosts) }
}

// AllowSchemes replaces the allowed schemes, which default to http and
// https.
func AllowSchemes(schemes ...string) URLOption {
	return func(u *URLs) error {
		if len(schemes) == 0 {
			return invalid("at least one scheme is required")
		}
		u.schemes = map[string]bool{}
		for _, s := range schemes {
			s = strings.ToLower(s)
			if !schemeRE.MatchString(s) {
				return invalid("invalid scheme %q", truncate(s, maxNameLen))
			}
			u.schemes[s] = true
		}
		return nil
	}
}

var (
	schemeRE = regexp.MustCompile(`^[a-z][a-z0-9+.-]*$`)
	hostRE   = regexp.MustCompile(`^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*$|^[0-9a-f:.]+$`)
	urlRE    = regexp.MustCompile(`(?i)\b[a-z][a-z0-9+.-]*://[^\s<>"'` + "`" + `]+`)
)

func addHosts(dst *[]string, hosts []string) error {
	if len(hosts) == 0 {
		return invalid("at least one host is required")
	}
	for _, h := range hosts {
		h = strings.TrimSuffix(strings.ToLower(strings.TrimSpace(h)), ".")
		if !hostRE.MatchString(h) {
			return invalid("invalid host %q", truncate(h, maxNameLen))
		}
		*dst = append(*dst, h)
	}
	return nil
}

// URLs reports URLs whose scheme or host is not allowed. Create one with
// [NewURLs].
//
// It finds absolute URLs (scheme://...) and reports each at most once, with
// the first applicable kind: [KindDisallowedScheme], [KindDeniedHost], or
// [KindUnlistedHost]. The host is read from the text after "://" up to the
// first '/', '?', or '#', without user information or port, so a malformed
// URL cannot hide its host.
//
// It is immutable and concurrent-safe once built; the zero value is not
// usable (it has no name), and the methods of a nil *URLs panic.
type URLs struct {
	name    string
	schemes map[string]bool
	allow   []string
	deny    []string
}

// NewURLs returns a check named name. Without options it reports only URLs
// whose scheme is not http or https. An invalid name or option value is an
// error that matches [guardrail.ErrInvalid].
func NewURLs(name string, opts ...URLOption) (*URLs, error) {
	if err := validateName("check name", name); err != nil {
		return nil, err
	}
	u := &URLs{name: name, schemes: map[string]bool{"http": true, "https": true}}
	for _, opt := range opts {
		if opt == nil {
			return nil, invalid("check %q: nil option", name)
		}
		if err := opt(u); err != nil {
			return nil, err
		}
	}
	return u, nil
}

// Name returns the check's name.
func (u *URLs) Name() string { return u.name }

// Scan returns the URLs in text that are not allowed, in a new slice. It
// returns the context's error if ctx is done at the start.
func (u *URLs) Scan(ctx context.Context, text string) ([]Finding, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var out []Finding
	for _, m := range urlRE.FindAllStringIndex(text, -1) {
		start, end := m[0], m[1]
		for end > start && strings.ContainsRune(".,;:!?)]}", rune(text[end-1])) {
			end--
		}
		raw := text[start:end]
		scheme, rest, _ := strings.Cut(raw, "://")
		kind := ""
		switch host := urlHost(rest); {
		case !u.schemes[strings.ToLower(scheme)]:
			kind = KindDisallowedScheme
		case matchHost(host, u.deny):
			kind = KindDeniedHost
		case len(u.allow) > 0 && !matchHost(host, u.allow):
			kind = KindUnlistedHost
		}
		if kind != "" {
			out = append(out, Finding{Check: u.name, Kind: kind, Start: start, End: end})
		}
	}
	return out, nil
}

// urlHost extracts the lower-cased host from the part of a URL after "://".
func urlHost(rest string) string {
	if i := strings.IndexAny(rest, "/?#\\"); i >= 0 {
		rest = rest[:i]
	}
	if i := strings.LastIndexByte(rest, '@'); i >= 0 {
		rest = rest[i+1:]
	}
	if strings.HasPrefix(rest, "[") {
		if i := strings.IndexByte(rest, ']'); i >= 0 {
			return strings.ToLower(rest[1:i])
		}
	}
	if i := strings.LastIndexByte(rest, ':'); i >= 0 {
		rest = rest[:i]
	}
	return strings.TrimSuffix(strings.ToLower(rest), ".")
}

func matchHost(host string, entries []string) bool {
	for _, e := range entries {
		if host == e || strings.HasSuffix(host, "."+e) {
			return true
		}
	}
	return false
}
