package runner

import (
	"fmt"

	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/output"
)

// WithInvalidFinalOutputRetries lets the Runner ask the model to answer again,
// at most n times per Run, when the root execution's final answer does not
// satisfy the Agent's output type (a [*output.Error]): not a JSON
// object, a schema violation, or an object that cannot be decoded. A model
// that gets told what was wrong can usually fix it, which failing the Run
// does not allow.
//
// A retry records the rejected response's outputs as the model gave them
// (the answer with its ID and annotations, reasoning, provider items) and
// then a user item that names the reason and the sanitized cause (a JSON location or
// keyword, never a value) and asks for a single JSON object that fits the
// schema; the model is called again with that history. Both items are part
// of the Run's history, so a streaming Run emits the response's items, and
// a Session-backed Run commits them. A retry is made only if the next turn
// can be admitted by the turn and attempt limits. The rejected answer's turn stays
// counted, and so do its usage and model attempts: a retry is an ordinary
// turn, bounded by [WithMaxTurns], [WithMaxTotalTurns], [WithMaxModelAttempts],
// and [WithMaxDuration], and it fires the LLM hooks again. The output guardrails and the
// Agent end hooks see only the accepted answer. [agent.Result.OutputRetries]
// reports how many retries the Run used, and a paused [RunState] carries the
// count.
//
// Only a model's own final answer is retried, only in the root execution:
// a final output that comes from a tool result, a nested AgentTool
// execution, and a refusal fail as before. When the retries are used up, the
// next rejection goes to [WithRecoveryHandler], if there is one,
// and otherwise fails the Run with the [*output.Error]. n must be
// greater than zero. Without this option an answer is never retried.
func WithInvalidFinalOutputRetries(n int) Option {
	return func(c *runnerConfig) error {
		if n <= 0 {
			return fmt.Errorf("agents: %w: invalid final output retries must be greater than zero, got %d",
				ErrInvalidConfig, n)
		}
		c.invalidOutputRetries = n
		return nil
	}
}

// retryInvalidOutput prepares a corrective turn when err is the rejection, by
// the output type, of the root execution's own final answer, and a retry is
// left. It records the response's outputs as the model gave them (the
// rejected answer with its ID and annotations, reasoning, and provider
// items) and then the correction, and reports whether the loop should call
// the model again. res and err come from the model turn: an error that
// merely wraps a [*output.Error], such as one a provider took from a
// Run of its own, is not a rejection and is never retried. A retry is made
// only if the next turn can be admitted, so nothing is recorded or counted
// for one that the turn, attempt, or total-turn limit forbids; the
// rejection then goes on as it would without retries. An error means the
// consumer of a stream left, which stops the Run.
func (r *executor) retryInvalidOutput(state *runState, res stepResult, err error) (bool, error) {
	fe, ok := err.(*output.Error)
	if !ok || fe != res.rejected || state.depth != 0 || state.outputRetries >= r.invalidOutputRetries {
		return false, nil
	}
	if state.budget.checkModelTurn(state) != nil {
		return false, nil
	}
	correction := items.Item{Kind: items.ItemUser, Text: invalidOutputCorrection(fe)}
	if validateItem(correction) != nil {
		return false, nil
	}
	for _, it := range res.items {
		if validateItem(it) != nil {
			return false, nil
		}
	}
	for _, it := range res.items {
		state.items = append(state.items, it)
		if eerr := state.emitItem(outputEventName(it), it, ""); eerr != nil {
			return false, eerr
		}
	}
	// With response chaining the provider already holds the rejected
	// response: the correction is what it has not seen.
	state.anchor(res.responseID)
	state.items = append(state.items, correction)
	state.outputRetries++
	return true, nil
}

// invalidOutputCorrection is the user message that asks for another answer.
func invalidOutputCorrection(fe *output.Error) string {
	msg := "Your last answer was not accepted: " + fe.Reason.String()
	if fe.Err != nil {
		msg += " (" + fe.Err.Error() + ")"
	}
	return msg + ". Answer again with only a single JSON object that matches the required schema."
}
