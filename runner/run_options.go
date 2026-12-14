package runner

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/gogol-ai/agents-go/hooks"

	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/model"
	"github.com/gogol-ai/agents-go/session"
)

// ErrInvalidRunOption reports an invalid [RunOption]: nil, given twice, or
// with an invalid value. The call fails before any I/O. Run methods return
// errors that match it with [errors.Is].
var ErrInvalidRunOption = errors.New("invalid run option")

// RunOption configures a single call of [Runner.Run], [Runner.RunStreamed],
// [Runner.Resume], or [Runner.ResumeStreamed]: it overrides part of the
// Runner's configuration for that call, or gives the call a parameter of its
// own, such as its Session ([WithSession]). Options never change the
// Runner, so concurrent Runs of one Runner may use different options. Each
// kind of option may be given once per call. Application API.
//
// A RunOption is immutable once built and may be reused for several calls,
// also from several goroutines. Options that take hooks or settings copy
// them when the option is built, so later changes to the caller's values
// have no effect. A nil option fails the call with [ErrInvalidRunOption]. An
// option applies to the one call it is passed to, and not to a later Resume
// of a state that call returned. A provider passed to [OverrideProvider], a
// Session passed to [WithSession], and the callbacks in hooks are shared
// with the caller and must be safe for the concurrency of the calls they are
// used in.
type RunOption func(*runOptions) error

// runOptions collects the options of one call.
type runOptions struct {
	model          string
	provider       model.Provider
	settings       *model.Settings
	maxTurns       int
	maxTotalTokens int64
	hooks          []hooks.Hooks
	hooksSet       bool
	session        session.Session
}

// OverrideModel makes every model request of the Run, in every Agent it
// executes, after handoffs and in nested AgentTool executions, use model
// instead of the Agent's own. Route lookup through a [model.MultiProvider] uses
// it too. model must not be empty.
func OverrideModel(modelName string) RunOption {
	return func(o *runOptions) error {
		if strings.TrimSpace(modelName) == "" {
			return fmt.Errorf("agents: %w: model must not be empty", ErrInvalidRunOption)
		}
		if o.model != "" {
			return fmt.Errorf("agents: %w: model override given more than once", ErrInvalidRunOption)
		}
		o.model = modelName
		return nil
	}
}

// OverrideProvider makes p serve every model call of the Run instead of the
// Runner's provider. Hosted tool, tool content, route, streaming, and
// response chaining checks use p. A Runner with [WithResponseChaining]
// rejects a p that does not support chaining. A nil p, or an interface
// holding a typed nil, fails the call with [ErrInvalidRunOption]. p is
// shared, not copied, and remains owned by the caller, which closes it.
func OverrideProvider(p model.Provider) RunOption {
	return func(o *runOptions) error {
		if isNilValue(p) {
			return fmt.Errorf("agents: %w: provider is nil", ErrInvalidRunOption)
		}
		if o.provider != nil {
			return fmt.Errorf("agents: %w: provider override given more than once", ErrInvalidRunOption)
		}
		o.provider = p
		return nil
	}
}

// OverrideModelSettings applies s to every model request of the Run, above
// the Agent's settings, which are above the Runner's defaults: each field s
// sets wins, and Extra and ExtraHeaders merge by key with s winning. s is
// validated and copied, including what its pointer, map, and slice fields
// reference, when the option is built; later changes to the caller's values
// have no effect.
func OverrideModelSettings(s model.Settings) RunOption {
	s = model.CloneSettings(s)
	return func(o *runOptions) error {
		if err := model.ValidateSettings(s); err != nil {
			return fmt.Errorf("agents: %w: %w", ErrInvalidRunOption, err)
		}
		if o.settings != nil {
			return fmt.Errorf("agents: %w: model settings override given more than once", ErrInvalidRunOption)
		}
		c := model.CloneSettings(s)
		o.settings = &c
		return nil
	}
}

// OverrideMaxTurns replaces the root execution's turn limit ([WithMaxTurns])
// for the Run. When the Runner's total turn limit or tool-call limit was not
// set explicitly, it is derived from n as the Runner derives it. n must be
// at least 1.
func OverrideMaxTurns(n int) RunOption {
	return func(o *runOptions) error {
		if n < 1 {
			return fmt.Errorf("agents: %w: max turns must be at least 1, got %d", ErrInvalidRunOption, n)
		}
		if o.maxTurns != 0 {
			return fmt.Errorf("agents: %w: max turns override given more than once", ErrInvalidRunOption)
		}
		o.maxTurns = n
		return nil
	}
}

// OverrideMaxTotalTokens sets the token limit ([WithMaxTotalTokens]) for
// the Run, replacing the Runner's or setting one on a Runner without it. On
// a Resume it applies to the usage the paused Run already spent. n must be
// greater than zero.
func OverrideMaxTotalTokens(n int64) RunOption {
	return func(o *runOptions) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: max total tokens must be greater than zero, got %d", ErrInvalidRunOption, n)
		}
		if o.maxTotalTokens != 0 {
			return fmt.Errorf("agents: %w: max total tokens override given more than once", ErrInvalidRunOption)
		}
		o.maxTotalTokens = n
		return nil
	}
}

// AddRunHooks adds lifecycle hooks that observe this Run only, like the
// Runner's hooks: for each event they run after the Runner's hooks and
// before the Agent's. The slice and the [hooks.Hooks] values are copied when the
// option is built; the callbacks are shared with the caller. See [hooks.Hooks].
func AddRunHooks(h ...hooks.Hooks) RunOption {
	h = slices.Clone(h)
	return func(o *runOptions) error {
		if o.hooksSet {
			return fmt.Errorf("agents: %w: run hooks given more than once", ErrInvalidRunOption)
		}
		o.hooks, o.hooksSet = h, true
		return nil
	}
}

// withRunOptions returns the executor of a call with opts, the Runner's own
// when no option overrides its configuration or a copy with the overrides
// applied, and the call's Session ([WithSession]), or nil. r is never
// modified. A nil Runner yields a nil executor, which checkRun rejects.
func (r *Runner) withRunOptions(opts []RunOption) (*executor, session.Session, error) {
	if r == nil {
		return nil, nil, nil
	}
	if len(opts) == 0 {
		return &r.executor, nil, nil
	}
	var o runOptions
	if err := errfmt.ApplyOptions(&o, opts, ErrInvalidRunOption, ""); err != nil {
		return nil, nil, err
	}
	eff, changed := r.executor, false
	if o.provider != nil {
		if eff.chaining && !supportsChaining(o.provider) {
			return nil, nil, fmt.Errorf("agents: %w: the runner uses response chaining and the provider does not support it", ErrInvalidRunOption)
		}
		eff.provider, changed = o.provider, true
	}
	if o.model != "" {
		eff.model, changed = o.model, true
	}
	if o.settings != nil {
		eff.runSettings, changed = o.settings, true
	}
	if o.maxTurns != 0 {
		eff.config.MaxTurns, changed = o.maxTurns, true
		if !eff.explicitTotal {
			eff.config.MaxTotalTurns = o.maxTurns
		}
		if !eff.explicitToolCalls {
			eff.config.MaxToolCalls = defaultMaxToolCalls(eff.config.MaxTotalTurns)
		}
	}
	if o.maxTotalTokens != 0 {
		eff.config.MaxTotalTokens, changed = o.maxTotalTokens, true
	}
	if len(o.hooks) > 0 {
		eff.hooks, changed = slices.Concat(eff.hooks, o.hooks), true
	}
	if !changed {
		// Options that only add per-call parameters, such as a Session,
		// leave the Runner's executor as it is.
		return &r.executor, o.session, nil
	}
	return &eff, o.session, nil
}
