package runner

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"

	"github.com/gogol-ai/agents-go/runinfo"
)

// idLen is the length of a Run ID, a pause ID, and a nested execution ID:
// 128 bits in lowercase hex.
const idLen = 32

// newRandomID returns 128 random bits in lowercase hex.
func newRandomID() string {
	var b [idLen / 2]byte
	_, _ = rand.Read(b[:]) // crypto/rand.Read never fails (Go 1.24).
	return hex.EncodeToString(b[:])
}

// childExecutionID derives a nested execution's ID from its parent's ID and
// the AgentTool call ID, as [runinfo.ExecutionID] documents.
func childExecutionID(parent runinfo.ExecutionID, callID string) runinfo.ExecutionID {
	h := sha256.New()
	var n [8]byte
	for _, f := range []string{string(parent), callID} {
		binary.BigEndian.PutUint64(n[:], uint64(len(f)))
		h.Write(n[:])
		h.Write([]byte(f))
	}
	return runinfo.ExecutionID(hex.EncodeToString(h.Sum(nil)[:idLen/2]))
}

// validID reports whether id is 32 lowercase hex characters.
func validID(id string) bool {
	if len(id) != idLen {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if !('0' <= c && c <= '9' || 'a' <= c && c <= 'f') {
			return false
		}
	}
	return true
}
