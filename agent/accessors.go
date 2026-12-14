package agent

import "github.com/gogol-ai/agents-go/internal/agentimpl"

// HandoffView is the read-only view of a handoff registered on an Agent:
// its resolved operation name and description, its target, and the
// customization applied when the handoff is taken.
//
// Obtain one from [Agent.Handoffs] or [Agent.Handoff]. It is a small value
// that holds the registered handoff, which nothing changes, so it is safe
// for concurrent use. Functions and the target Agent are shared under their
// own contracts; the parameters schema is copied. The zero value has no
// handoff, and its methods panic.
type HandoffView = agentimpl.HandoffView
