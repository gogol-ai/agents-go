package mcp

import "encoding/json"

// answerRequest answers a server ping or reports an unsupported method.
func answerRequest(m *rpcMessage) *rpcMessage {
	resp := &rpcMessage{JSONRPC: "2.0", ID: m.ID}
	if m.Method == "ping" {
		resp.Result = json.RawMessage(`{}`)
	} else {
		resp.Error = &RPCError{Code: -32601, Message: "method not found"}
	}
	return resp
}
