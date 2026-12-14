package mcp

import "time"

// closeTimeout is how long a stdio server may take to exit after its stdin is
// closed before it is killed.
func closeTimeout() <-chan time.Time { return time.After(5 * time.Second) }

// httpCloseTimeout bounds the request that ends a Streamable HTTP session.
const httpCloseTimeout = 5 * time.Second
