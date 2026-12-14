package checks

import (
	"context"
	"net/netip"
	"regexp"
	"strings"
)

// PIIKind is a kind of personal data the [PII] check detects. It is also
// the Kind of the check's findings.
type PIIKind string

// PII kinds.
const (
	// PIIEmail is an email address.
	PIIEmail PIIKind = "email"
	// PIIPhone is a phone number in international form (+ and 8-15 digits)
	// or in the grouped North American form (555-123-4567, (555) 123-4567).
	PIIPhone PIIKind = "phone"
	// PIIPaymentCard is a 13-19 digit card number, optionally grouped with
	// spaces or dashes, that passes the Luhn check.
	PIIPaymentCard PIIKind = "payment_card"
	// PIIIBAN is an international bank account number, optionally grouped
	// with spaces, that passes the mod-97 check.
	PIIIBAN PIIKind = "iban"
	// PIIUSSSN is a US social security number written as AAA-GG-SSSS with
	// valid area, group, and serial numbers.
	PIIUSSSN PIIKind = "us_ssn"
	// PIIIPAddress is an IPv4 or IPv6 address.
	PIIIPAddress PIIKind = "ip_address"
)

var allPIIKinds = []PIIKind{PIIEmail, PIIPhone, PIIPaymentCard, PIIIBAN, PIIUSSSN, PIIIPAddress}

var piiDetectors = map[PIIKind][]detector{
	PIIEmail: {{
		re:    regexp.MustCompile(`[A-Za-z0-9._%+-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}`),
		valid: accept(standalone),
	}},
	PIIPhone: {
		{
			re: regexp.MustCompile(`\+[0-9](?:[ .-]?\(?[0-9]+\)?)+`),
			valid: accept(func(text string, start, end int) bool {
				n := len(digitsOf(text[start:end]))
				return n >= 8 && n <= 15 && standalone(text, start, end)
			}),
		},
		{
			re:    regexp.MustCompile(`(?:\([0-9]{3}\) ?|\b[0-9]{3}[ .-])[0-9]{3}[ .-][0-9]{4}\b`),
			valid: accept(notAfterPlus),
		},
	},
	PIIPaymentCard: {{
		re: regexp.MustCompile(`\b[0-9](?:[ -]?[0-9]){12,18}\b`),
		valid: accept(func(text string, start, end int) bool {
			return luhn(digitsOf(text[start:end]))
		}),
	}},
	PIIIBAN: {{
		re:    regexp.MustCompile(`\b[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]){11,30}\b`),
		valid: ibanSpan,
	}},
	PIIUSSSN: {{
		re: regexp.MustCompile(`\b[0-9]{3}-[0-9]{2}-[0-9]{4}\b`),
		valid: accept(func(text string, start, end int) bool {
			s := text[start:end]
			area, group, serial := s[0:3], s[4:6], s[7:11]
			return area != "000" && area != "666" && area[0] != '9' && group != "00" && serial != "0000"
		}),
	}},
	PIIIPAddress: {
		{
			re:    regexp.MustCompile(`\b[0-9]{1,3}(?:\.[0-9]{1,3}){3}\b`),
			valid: ipValid(true),
		},
		{
			re:    regexp.MustCompile(`[0-9A-Fa-f:]*:[0-9A-Fa-f]*:[0-9A-Fa-f:.]*`),
			valid: ipValid(false),
		},
	},
}

func init() {
	for kind, ds := range piiDetectors {
		for i := range ds {
			ds[i].kind = string(kind)
		}
	}
}

// notAfterPlus rejects a national-form phone match that is the tail of an
// international number, which the international detector reports. It looks
// back a bounded distance so scanning stays linear.
func notAfterPlus(text string, start, _ int) bool {
	for i, n := start-1, 0; i >= 0 && n < 8; i, n = i-1, n+1 {
		switch c := text[i]; {
		case c == '+':
			return false
		case c == ' ' || c == '-' || c == '.' || c >= '0' && c <= '9':
		default:
			return true
		}
	}
	return true
}

// ipValid trims trailing dots and colons from a candidate and keeps it if it
// parses as an address of the wanted family and stands alone.
func ipValid(v4 bool) func(string, int, int) (int, bool) {
	return func(text string, start, end int) (int, bool) {
		for end > start && (text[end-1] == '.' || text[end-1] == ':' && !strings.HasSuffix(text[start:end], "::")) {
			end--
		}
		s := text[start:end]
		if !standalone(text, start, end) {
			return 0, false
		}
		addr, err := netip.ParseAddr(s)
		if err != nil {
			return 0, false
		}
		if v4 {
			return end, addr.Is4()
		}
		return end, addr.Is6() && strings.ContainsAny(s, "0123456789abcdefABCDEF")
	}
}

// ibanSpan keeps the longest prefix of a candidate, ending at a group
// boundary, that is a valid IBAN; a candidate may run into the next word.
func ibanSpan(text string, start, end int) (int, bool) {
	var compact []byte
	var ends []int // ends[i] is the text offset after compact[i]
	for i := start; i < end; i++ {
		if text[i] != ' ' {
			compact = append(compact, text[i])
			ends = append(ends, i+1)
		}
	}
	for n := len(compact); n >= 15; n-- {
		e := ends[n-1]
		if e != end && text[e] != ' ' {
			continue
		}
		if ibanValid(string(compact[:n])) {
			return e, true
		}
	}
	return 0, false
}

func luhn(d []byte) bool {
	if len(d) < 13 || len(d) > 19 {
		return false
	}
	sum := 0
	for i := len(d) - 1; i >= 0; i-- {
		n := int(d[i] - '0')
		if (len(d)-1-i)%2 == 1 {
			n *= 2
			if n > 9 {
				n -= 9
			}
		}
		sum += n
	}
	return sum%10 == 0
}

func ibanValid(s string) bool {
	if len(s) < 15 || len(s) > 34 {
		return false
	}
	rearranged := s[4:] + s[:4]
	rem := 0
	for i := 0; i < len(rearranged); i++ {
		c := rearranged[i]
		switch {
		case c >= '0' && c <= '9':
			rem = (rem*10 + int(c-'0')) % 97
		case c >= 'A' && c <= 'Z':
			rem = (rem*100 + int(c-'A'+10)) % 97
		default:
			return false
		}
	}
	return rem == 1
}

// PII detects personal data. Create one with [NewPII]. It is immutable and
// concurrent-safe; the zero value is not usable (it has no name), and the
// methods of a nil *PII panic.
type PII struct {
	name      string
	detectors []detector
}

// NewPII returns a check named name that detects the given kinds, or all
// kinds when none are given. An unknown or repeated kind, or an invalid
// name, is an error that matches [guardrail.ErrInvalid]. The kinds
// slice is not retained.
func NewPII(name string, kinds ...PIIKind) (*PII, error) {
	if err := validateName("check name", name); err != nil {
		return nil, err
	}
	if len(kinds) == 0 {
		kinds = allPIIKinds
	}
	seen := map[PIIKind]bool{}
	var ds []detector
	for _, k := range kinds {
		d, ok := piiDetectors[k]
		if !ok {
			return nil, invalid("check %q: unknown PII kind %q", name, truncate(string(k), maxNameLen))
		}
		if seen[k] {
			return nil, invalid("check %q: PII kind %q given twice", name, k)
		}
		seen[k] = true
		ds = append(ds, d...)
	}
	return &PII{name: name, detectors: ds}, nil
}

// Name returns the check's name.
func (p *PII) Name() string { return p.name }

// Scan returns the personal data found in text, in a new slice. It returns
// the context's error if ctx is done at the start or between detector passes.
func (p *PII) Scan(ctx context.Context, text string) ([]Finding, error) {
	return runDetectors(ctx, p.name, text, p.detectors)
}
