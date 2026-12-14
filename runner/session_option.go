package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/session"
)

// WithSession makes a call of [Runner.Run], [Runner.RunStreamed],
// [Runner.Resume], or [Runner.ResumeStreamed] Session-backed: the Run
// continues the conversation stored in sess and persists the new items when
// it succeeds. A call without it never touches a Session. Like every
// [RunOption], it applies to the one call it is passed to: a state paused by
// a Session-backed Run is resumed with WithSession again. A nil sess (also
// an interface holding a typed nil), or WithSession given twice, fails the
// call with [ErrInvalidRunOption].
//
// A Session-backed Run validates its arguments, the Runner, and the Agent
// graph exactly as any Run does, before any Session operation. Its message
// cannot carry a history or a previous response ID ([ErrInvalidInput]). It
// then:
//
//  1. Loads the history. A failure fails the Run with [ErrSessionLoad],
//     wrapping the Session's error, before any model call.
//  2. Validates it; inconsistent history fails with
//     [session.ErrInvalidHistory] before any model call. Call IDs in the
//     history count as used, so a model response reusing one fails with
//     [ErrDuplicateToolCall].
//  3. Runs agent on the loaded history followed by the message, with a fresh
//     execution budget: loaded history consumes no turns, tool calls, or
//     depth, and the result counts only this Run's turns.
//  4. If the Run fails for any reason, returns its error unchanged and
//     writes nothing.
//  5. Otherwise appends the user item, with the message's text and parts,
//     and every item the root execution produced, in order, with one call
//     to [session.Session.Append] conditioned on the loaded version. An
//     AgentTool's call and result are persisted; its nested execution's own
//     history is not.
//
// The result is returned only after the append succeeds. If it fails,
// including because ctx is done or another writer changed the Session
// ([session.ErrConflict]), the call returns a nil result and a
// [*SessionCommitError] carrying the completed result and the unpersisted
// items. The Runner never retries or re-runs: re-running would repeat tool
// side effects. Applications that want to avoid conflicts serialize Runs of
// one conversation themselves.
//
// Streaming: [Runner.RunStreamed] validates immediately, the nil check
// included, and loads the Session when iteration starts, before the first
// event; a load failure is reported by the [RunFinishedEvent] alone. Item
// events mean an item was accepted into the Run, not that it was persisted.
// The single commit happens after the final item event and before the
// RunFinishedEvent, which reports the commit's outcome: a failed commit
// yields a [*SessionCommitError], never a result. A failed or cancelled Run,
// or a consumer that stops early, writes nothing, and model deltas are never
// persisted.
//
// Resume: a paused Session-backed Run wrote nothing; the resumed Run commits
// when it completes, with one append conditioned on the Session version the
// original Run loaded. The state must come from a Session-backed Run, and a
// state from one must be resumed with WithSession ([ErrInvalidRunState]
// otherwise). After the local validation of the state, and before anything
// of the paused batch runs, the Resume loads the Session and checks it is
// the one the Run paused on: a Session at another version fails with
// [session.ErrConflict], and a Session at the same version whose history
// differs fails with [ErrInvalidRunState], so approved calls do not run, and
// another user's Session is not appended to, for a state that cannot be
// committed. Both leave the state unconsumed, and so does a failed Load
// ([ErrSessionLoad]); the error of each carries the usage the paused Run had
// accumulated ([UsageFromError]). A state without a Session digest is not
// accepted by [RunState.UnmarshalJSON]. The check is by version and history
// only: two Sessions with the same version and the same history, such as two
// empty ones, are interchangeable, so the application still pairs states
// with Sessions. A Session that changes after the check fails the commit
// with [session.ErrConflict] inside a [*SessionCommitError], as for any Run.
// [Runner.ResumeStreamed] makes this check when the stream's events are
// first ranged over, before the first event, not when the stream is created.
//
// The Session stores no Agent: after a handoff, pass [agent.Result.LastAgent]
// to continue with the destination Agent. Passing the starting Agent again
// replays the transfer record but runs the starting Agent. The session
// remains owned by the caller and is never closed.
//
// Ownership: the Session is shared with the caller, not copied. The Runner
// copies the items it loads before using them and the items it appends
// before passing them to the Session, so a Session that keeps or later
// changes the slices it received or returned does not affect the Run, and
// the Run does not change them. Concurrency: concurrent Runs on one Session
// are the Session's own business; the Runner takes no lock (see
// [session.ErrConflict]). If ctx is done while the Session loads or
// appends, the Run stops as described above and the Session is responsible
// for honoring ctx; a cancelled commit returns a [*SessionCommitError]
// matching the context error. The duration limit ([WithMaxDuration]) covers
// the Session's Load and Append and the session input filter too.
func WithSession(sess session.Session) RunOption {
	return func(o *runOptions) error {
		if isNilValue(sess) {
			return fmt.Errorf("agents: %w: session is nil", ErrInvalidRunOption)
		}
		if o.session != nil {
			return fmt.Errorf("agents: %w: session given more than once", ErrInvalidRunOption)
		}
		o.session = sess
		return nil
	}
}
