package runner

import "github.com/gogol-ai/agents-go/model"

// supportsChaining reports whether p is a ResponseChainingProvider that
// supports chaining.
func supportsChaining(p model.Provider) bool {
	c, ok := p.(model.ResponseChainingProvider)
	return ok && c.SupportsResponseChaining()
}
