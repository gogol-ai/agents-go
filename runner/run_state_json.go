package runner

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/gogol-ai/agents-go/internal/jsonobject"

	"github.com/gogol-ai/agents-go/guardrail"
	"github.com/gogol-ai/agents-go/internal/errfmt"
	"github.com/gogol-ai/agents-go/internal/itemdoc"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/runinfo"
	"github.com/gogol-ai/agents-go/session"
	"github.com/gogol-ai/agents-go/tool"
)

// runStateVersion is the format version [RunState.MarshalJSON] writes and
// the only one [RunState.UnmarshalJSON] accepts.
const runStateVersion = 2

// MaxRunStateBytes is the size limit of a RunState's JSON: 256 MiB.
// [RunState.MarshalJSON] does not write, and [RunState.UnmarshalJSON] does
// not accept, more bytes than this, so every state that marshals also
// loads. Both fail with an error matching [ErrRunStateTooLarge]. A store
// that holds less can check the length of the marshaled data itself.
const MaxRunStateBytes = 256 << 20

// The doc types are the wire form of a RunState. The checkpoint is plain
// data and is written as it is; the rest holds items, raw JSON, and pointers
// that need a wire form of their own.
type (
	stateDoc struct {
		Version int `json:"version"`
		checkpoint
		Items    []itemdoc.Doc `json:"items"`
		Registry []registryDoc `json:"registry"`
		Chain    *chainDoc     `json:"chain,omitempty"`
		View     *viewDoc      `json:"view,omitempty"`
		InputG   []outcomeDoc  `json:"input_guardrails,omitempty"`
		OutputG  []outcomeDoc  `json:"output_guardrails,omitempty"`
		Pending  pendingDoc    `json:"pending"`
		Session  *sessionDoc   `json:"session,omitempty"`
	}
	registryDoc struct {
		ID        string          `json:"id"`
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Completed bool            `json:"completed"`
	}
	chainDoc struct {
		ID   string `json:"id"`
		Base int    `json:"base"`
	}
	viewDoc struct {
		Prefix []itemdoc.Doc `json:"prefix"`
		From   int           `json:"from"`
	}
	outcomeDoc struct {
		Guardrail string          `json:"guardrail"`
		AgentID   string          `json:"agent_id"`
		Info      json.RawMessage `json:"info,omitempty"`
	}
	pendingDoc struct {
		Calls      []pendingCallDoc `json:"calls"`
		Items      []itemdoc.Doc    `json:"items"`
		ResponseID string           `json:"response_id,omitempty"`
	}
	// pendingCallDoc is one paused call. Rejection is set only for status
	// "rejected" and Decision only for a decided "needs_approval" call.
	pendingCallDoc struct {
		Call      itemdoc.CallDoc `json:"call"`
		Type      tool.Type       `json:"type"`
		Status    string          `json:"status"`
		Rejection string          `json:"rejection,omitempty"`
		Decision  *decisionDoc    `json:"decision,omitempty"`
	}
	decisionDoc struct {
		Approved bool   `json:"approved"`
		Reason   string `json:"reason,omitempty"`
	}
	sessionDoc struct {
		Base    int    `json:"base"`
		Version uint64 `json:"version"`
		Digest  string `json:"digest"`
	}
)

// callStatusNames are the wire names of the call statuses, by status.
var callStatusNames = [...]string{
	callReady:         "ready",
	callNeedsApproval: "needs_approval",
	callUnresolved:    "unresolved",
	callRejected:      "rejected",
}

func pendingToDoc(p pendingBatch) pendingDoc {
	d := pendingDoc{Calls: make([]pendingCallDoc, len(p.calls)), Items: itemdoc.Encode(p.items), ResponseID: p.responseID}
	for i, c := range p.calls {
		cd := pendingCallDoc{Call: *itemdoc.EncodeCall(c.call), Type: c.toolType, Status: callStatusNames[c.status], Rejection: c.rejection}
		if c.decision != nil {
			cd.Decision = &decisionDoc{Approved: c.decision.approved, Reason: c.decision.reason}
		}
		d.Calls[i] = cd
	}
	return d
}

// docToPending decodes the paused batch. It checks what the in-memory form
// cannot hold, the status names; validate checks the rest.
func docToPending(d pendingDoc) (pendingBatch, error) {
	p := pendingBatch{calls: make([]pendingCall, len(d.Calls)), items: itemdoc.Decode(d.Items), responseID: d.ResponseID}
	for i, cd := range d.Calls {
		status := slices.Index(callStatusNames[:], cd.Status)
		if status < 0 {
			return pendingBatch{}, badRunState("pending call %d has an unknown status", i)
		}
		c := pendingCall{call: itemdoc.DecodeCall(cd.Call), toolType: cd.Type, status: callStatus(status), rejection: cd.Rejection}
		if cd.Decision != nil {
			c.decision = &decision{approved: cd.Decision.Approved, reason: cd.Decision.Reason}
		}
		p.calls[i] = c
	}
	return p, nil
}

func outcomesToDocs(os []guardrail.Outcome) ([]outcomeDoc, error) {
	var out []outcomeDoc
	for _, o := range os {
		d := outcomeDoc{Guardrail: o.Guardrail, AgentID: string(o.AgentID)}
		if o.Result.Info != nil {
			b, err := json.Marshal(o.Result.Info)
			if err != nil {
				return nil, fmt.Errorf("agents: %w: the info of guardrail %q cannot be encoded as JSON", ErrInvalidRunState, errfmt.Truncate(o.Guardrail, errfmt.MaxKindInError))
			}
			d.Info = b
		}
		out = append(out, d)
	}
	return out, nil
}

func docsToOutcomes(ds []outcomeDoc) ([]guardrail.Outcome, error) {
	var out []guardrail.Outcome
	for _, d := range ds {
		o := guardrail.Outcome{Guardrail: d.Guardrail, AgentID: runinfo.AgentID(d.AgentID)}
		if len(d.Info) > 0 {
			var info any
			if err := json.Unmarshal(d.Info, &info); err != nil {
				return nil, err
			}
			o.Result.Info = info
		}
		out = append(out, o)
	}
	return out, nil
}

// MarshalJSON encodes the state as JSON in a versioned format. Raw JSON the
// state carries (call arguments, native and provider items, annotations)
// comes back as equal JSON values, not always the same bytes: whitespace is
// compacted and, when the caller's encoder escapes HTML, <, >, and & become
// \u escapes. It fails with
// [ErrInvalidRunState] for a nil or consumed state, and when the info of a
// passed guardrail cannot be encoded, and with [ErrRunStateTooLarge] (and
// not [ErrInvalidRunState]) when the encoded state would exceed
// [MaxRunStateBytes], which [RunState.UnmarshalJSON] would refuse to load. Guardrail info comes back from
// [RunState.UnmarshalJSON] as generic JSON values (maps, slices, numbers,
// strings), not as the original Go types.
//
// The result is a new slice that the caller owns, shares no memory with the
// state, and holds the Run's whole content. Marshaling does not consume or
// change the state, may be repeated, and is not safe to run concurrently
// with any other use of the state. A zero RunState marshals, but its JSON is
// rejected by [RunState.UnmarshalJSON].
func (s *RunState) MarshalJSON() ([]byte, error) {
	return s.marshalLimited(MaxRunStateBytes)
}

// marshalLimited is MarshalJSON with the size limit as a parameter, so tests
// can check the boundary without encoding hundreds of megabytes.
func (s *RunState) marshalLimited(limit int) ([]byte, error) {
	if s == nil || s.consumed {
		return nil, fmt.Errorf("agents: %w: the state is nil or was already resumed", ErrInvalidRunState)
	}
	d := stateDoc{
		Version: runStateVersion, checkpoint: s.cp,
		Items:    itemdoc.Encode(s.items),
		Registry: make([]registryDoc, 0, len(s.registry)),
		Pending:  pendingToDoc(s.pending),
	}
	for _, r := range s.registry {
		d.Registry = append(d.Registry, registryDoc{ID: r.id, Name: r.name, Arguments: r.arguments, Completed: r.completed})
	}
	if s.chained {
		d.Chain = &chainDoc{ID: s.chainID, Base: s.chainBase}
	}
	if s.viewed {
		d.View = &viewDoc{Prefix: itemdoc.Encode(s.viewPrefix), From: s.viewFrom}
	}
	var err error
	if d.InputG, err = outcomesToDocs(s.inputOutcomes); err != nil {
		return nil, err
	}
	if d.OutputG, err = outcomesToDocs(s.outputOutcomes); err != nil {
		return nil, err
	}
	if s.session != nil {
		d.Session = &sessionDoc{Base: s.session.base, Version: uint64(s.session.version), Digest: s.session.digest}
	}
	// No HTML escaping: raw provider items keep their <, >, and & as
	// written. Whitespace inside them is still compacted, and a caller's
	// json.Marshal of the state escapes HTML again (encode with an Encoder
	// and SetEscapeHTML(false) to avoid that).
	data, err := encodeJSON(d)
	if err != nil {
		return nil, err
	}
	if len(data) > limit {
		return nil, fmt.Errorf("agents: %w: the encoded state is %d bytes, limit %d", ErrRunStateTooLarge, len(data), limit)
	}
	return data, nil
}

// UnmarshalJSON loads a state written by [RunState.MarshalJSON], replacing
// the receiver's contents. It runs no model call, hook, or tool. It fails
// with an error matching [ErrInvalidRunState] for data that is larger than
// [MaxRunStateBytes] (also matching [ErrRunStateTooLarge]) or malformed, has unknown fields or trailing data, has another format
// version, holds a history that breaks the history rules (a tool result
// without its call, a call without a result), or whose counters, call
// registry, paused batch, or decisions are inconsistent. The error never
// includes the content of the data.
//
// data is only read and is not retained: the state holds copies, so the
// caller may reuse or change data afterwards. On failure the receiver is left
// unchanged; on success its previous contents, a consumed flag included, are
// replaced, so a decoded state is never consumed. The receiver must not be
// nil (a nil receiver panics, as with encoding/json). It is not safe to call
// concurrently with any other use of the receiver.
func (s *RunState) UnmarshalJSON(data []byte) error {
	return s.unmarshalLimited(data, MaxRunStateBytes)
}

// unmarshalLimited is UnmarshalJSON with the size limit as a parameter.
func (s *RunState) unmarshalLimited(data []byte, limit int) error {
	if len(data) > limit {
		return fmt.Errorf("agents: %w: %w: the data is %d bytes, limit %d", ErrInvalidRunState, ErrRunStateTooLarge, len(data), limit)
	}
	var d stateDoc
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&d); err != nil {
		return badRunState("malformed state data")
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return badRunState("trailing data after the state")
	}
	if d.Version != runStateVersion {
		return badRunState("unsupported format version %d", d.Version)
	}
	// Both identities are required: a copy without the Run ID could not
	// keep the Run's identity, and one without the pause ID could not be
	// claimed.
	if !validID(string(d.RunID)) || !validID(d.PauseID) {
		return badRunState("the Run ID or the pause ID is missing or not 32 lowercase hex characters")
	}
	st := &RunState{cp: d.checkpoint, items: itemdoc.Decode(d.Items)}
	for _, r := range d.Registry {
		st.registry = append(st.registry, registryRecord{id: r.ID, name: r.Name, arguments: r.Arguments, completed: r.Completed})
	}
	if d.Chain != nil {
		st.chained, st.chainID, st.chainBase = true, d.Chain.ID, d.Chain.Base
	}
	if d.View != nil {
		st.viewed, st.viewPrefix, st.viewFrom = true, itemdoc.Decode(d.View.Prefix), d.View.From
	}
	var err error
	if st.inputOutcomes, err = docsToOutcomes(d.InputG); err != nil {
		return badRunState("malformed guardrail info")
	}
	if st.outputOutcomes, err = docsToOutcomes(d.OutputG); err != nil {
		return badRunState("malformed guardrail info")
	}
	if st.pending, err = docToPending(d.Pending); err != nil {
		return err
	}
	if d.Session != nil {
		if !validHistoryDigest(d.Session.Digest) {
			return badRunState("the session digest is missing or malformed")
		}
		st.session = &sessionInfo{base: d.Session.Base, version: session.Version(d.Session.Version), digest: d.Session.Digest}
	}
	if err := st.validate(); err != nil {
		return err
	}
	*s = *st
	return nil
}

// validate checks the invariants every state built by the SDK has, so that a
// loaded state cannot make a resume misbehave.
func (s *RunState) validate() error {
	if s.cp.Agent == "" {
		return badRunState("no agent name")
	}
	if s.cp.Turn < 0 || s.cp.Turns < 0 || s.cp.ToolCalls < 0 || s.cp.ModelAttempts < 0 || s.cp.OutputRetries < 0 || s.cp.Elapsed < 0 || s.cp.Turn > s.cp.Turns {
		return badRunState("inconsistent counters")
	}
	if err := s.cp.Usage.usage().Validate(); err != nil {
		return badRunState("negative usage")
	}
	n := len(s.items)
	if s.cp.InputIndex < 0 || s.cp.InputIndex >= n || s.items[s.cp.InputIndex].Kind != items.ItemUser {
		return badRunState("the input position does not point at the user item")
	}
	if s.chainBase < 0 || s.chainBase > n || (!s.chained && (s.chainID != "" || s.chainBase != 0)) {
		return badRunState("inconsistent response chain")
	}
	if s.viewed && (s.viewFrom < 0 || s.viewFrom > n) {
		return badRunState("inconsistent handoff view")
	}
	if !s.viewed && (len(s.viewPrefix) > 0 || s.viewFrom != 0) {
		return badRunState("inconsistent handoff view")
	}
	for i, it := range s.viewPrefix {
		if reason := items.ShapeError(it); reason != "" {
			return badRunState("view item %d: %s", i, reason)
		}
	}
	if _, err := validateHistory(s.items, ErrInvalidRunState, "state "); err != nil {
		return err
	}
	// A Session-backed Run persists from its user item on, so the commit
	// position is always the input index; anything else would append
	// history the Session already holds, or drop items.
	if s.session != nil && s.session.base != s.cp.InputIndex {
		return badRunState("inconsistent session position")
	}

	reg := make(map[string]registryRecord, len(s.registry))
	for _, r := range s.registry {
		if r.id == "" {
			return badRunState("a registry entry has no call ID")
		}
		if _, dup := reg[r.id]; dup {
			return badRunState("a call ID is registered twice")
		}
		reg[r.id] = r
	}
	for _, it := range s.items {
		if it.Kind != items.ItemToolCall {
			continue
		}
		if r, ok := reg[it.ToolCall.ID]; !ok || !r.completed {
			return badRunState("a call in the history is not registered as completed")
		}
	}

	p := s.pending
	if len(p.calls) == 0 {
		return badRunState("the paused batch is malformed")
	}
	needing := 0
	seen := map[string]items.FunctionCall{}
	for i, pc := range p.calls {
		c := pc.call
		if c.ID == "" || c.Name == "" || !json.Valid(c.Arguments) {
			return badRunState("pending call %d is malformed", i)
		}
		if _, dup := seen[c.ID]; dup {
			return badRunState("a pending call ID appears twice")
		}
		seen[c.ID] = c
		if r, ok := reg[c.ID]; !ok || r.completed || r.name != c.Name || !jsonobject.SameJSON(r.arguments, c.Arguments) {
			return badRunState("pending call %d does not match the registry", i)
		}
		if pc.toolType != tool.TypeFunction && pc.toolType != tool.TypeAgent {
			return badRunState("pending call %d has an unknown tool type", i)
		}
		if pc.decision != nil && pc.status != callNeedsApproval {
			return badRunState("a decision names a call that does not need approval")
		}
		if (pc.rejection != "") != (pc.status == callRejected) {
			return badRunState("pending call %d has a rejection output that does not match its status", i)
		}
		switch pc.status {
		case callNeedsApproval:
			needing++
		case callUnresolved:
			if pc.toolType != tool.TypeFunction {
				return badRunState("unresolved pending call %d is not a function tool", i)
			}
		case callRejected:
			if len(pc.rejection) > tool.MaxOutputBytes || !json.Valid([]byte(pc.rejection)) {
				return badRunState("the rejection output of pending call %d is malformed", i)
			}
		}
	}
	if needing == 0 {
		return badRunState("no pending call needs approval")
	}
	callItems := 0
	itemCalls := map[string]bool{}
	for i, it := range p.items {
		if err := validateItem(it); err != nil {
			return badRunState("pending item %d is invalid", i)
		}
		switch it.Kind {
		case items.ItemToolCall:
			c, ok := seen[it.ToolCall.ID]
			if !ok || c.Name != it.ToolCall.Name || !jsonobject.SameJSON(c.Arguments, it.ToolCall.Arguments) {
				return badRunState("a pending item does not match its call")
			}
			if itemCalls[it.ToolCall.ID] {
				return badRunState("a pending call appears twice in the batch's items")
			}
			itemCalls[it.ToolCall.ID] = true
			callItems++
		case items.ItemToolResult, items.ItemUser:
			return badRunState("a pending item has an unexpected kind")
		}
	}
	if callItems != len(p.calls) {
		return badRunState("the paused batch's items do not hold exactly its calls")
	}
	return nil
}

// validHistoryDigest reports whether s is a lowercase hex SHA-256, the one
// form historyDigest produces.
func validHistoryDigest(s string) bool {
	if len(s) != sha256.Size*2 {
		return false
	}
	b, err := hex.DecodeString(s)
	return err == nil && hex.EncodeToString(b) == s
}

// badRunState returns an error matching ErrInvalidRunState.
func badRunState(format string, args ...any) error {
	return fmt.Errorf("agents: %w: %s", ErrInvalidRunState, fmt.Sprintf(format, args...))
}
