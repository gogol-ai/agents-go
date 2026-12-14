// Package checks provides ready-made text checks and adapters that
// register them as guardrails of an Agent or a tool.
//
// A [Check] scans a text and returns [Finding]s: the check's name, a kind
// (for example "email" or "aws_access_key"), and the byte span of the match.
// A finding never contains the matched text, so findings and the [Report]
// built from them are safe to log; use the span with the text you already
// hold, for example with [Redact].
//
// Built-in checks:
//
//   - [NewPII]: email addresses, phone numbers, payment card numbers (Luhn),
//     IBANs (mod-97), US social security numbers, and IP addresses.
//   - [NewSecrets]: well-known credential formats and assignments of a value
//     to a secret-looking name.
//   - [NewRegex], [NewLength], and [NewURLs]: application patterns, size
//     limits, and URL scheme and host policies.
//
// Adapters turn checks into the core's guardrails: [Input], [Output],
// [ToolInput], and [ToolOutput]. Any finding trips the guardrail (or, for a
// tool guardrail with [Reject], rejects the call or its result) and the
// guardrail's diagnostic information is a *[Report] listing every finding of
// every check.
//
// Detection is best effort. The detectors use validators where a format has
// one (card and IBAN checksums, IP parsing) to keep false positives low, but
// they will miss values written in unusual ways.
//
// Every check and adapter is validated at construction, is immutable and safe
// for concurrent use, scans in time linear in the size of the text, and
// starts no goroutines. The package depends only on the standard library and
// the core package.
//
// # Contracts
//
// Ownership. Texts are immutable strings. A check's findings slice is read
// by the adapters, which copy each [Finding] before setting its Check and
// Path and never modify or keep the check's slice; a check may therefore
// return a slice it owns, but must not change it after returning. The
// slice of checks given to a constructor is copied (shallowly: the Check
// values themselves are shared with the caller and must not change). A
// [Report] built by an adapter is fresh for each evaluation, shares nothing
// with the checks, and belongs to whoever receives the tripwire; [Redact]
// reads its findings and modifies nothing of the caller's.
//
// Concurrency. Built-in checks and the guardrails built here are immutable
// and concurrent-safe. A guardrail is only as safe as its checks: it is
// conditionally safe on every [Check] being safe for concurrent use, which
// the Check contract demands.
//
// Zero values and nil. The zero value of a built-in check type is not
// usable: build checks with their constructors (an unnamed check is
// rejected by every adapter). A nil [Check] or nil option passed to a
// constructor is an error. Methods of a nil *[Report] are safe; methods of
// the other nil pointers panic.
//
// Errors. Every construction error (invalid name, pattern, kind, action,
// option, nil check) matches [guardrail.ErrInvalid] with errors.Is. An
// error of a check fails the guardrail and is wrapped with %w, so errors.Is
// and errors.As reach the check's own error, including the context's error;
// [Redact] reports an invalid span with a plain error that matches no
// sentinel.
//
// Lifecycle and cancellation. Nothing here holds a resource or needs to be
// closed. Scan methods check the context when they start and between their
// detector passes, and return its error (errors.Is(err, context.Canceled));
// a single pass over a text is not interrupted. The adapters pass the
// context of the guardrail's evaluation to every check.
package checks
