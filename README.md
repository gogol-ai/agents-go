# agents-go

[![Go Reference](https://pkg.go.dev/badge/github.com/gogol-ai/agents-go.svg)](https://pkg.go.dev/github.com/gogol-ai/agents-go)
[![CI](https://github.com/gogol-ai/agents-go/actions/workflows/ci.yml/badge.svg)](https://github.com/gogol-ai/agents-go/actions/workflows/ci.yml)

A Go-native SDK for running AI agents: tools, handoffs, agents as tools,
guardrails, structured output, sessions, and streaming around a model-agnostic
agent loop.

Its concepts will be familiar from the OpenAI Agents SDK. This is an
independent project, not affiliated with or endorsed by OpenAI.

## Why this SDK

- **Provider-neutral core with one dependency.** The core imports no model
  client; applications inject a `model.Provider`. Its only dependency is a JSON
  Schema validator. The OpenAI providers add no dependency, and the
  OpenTelemetry adapter is a separate module.
- **Bounded by construction.** Turns, tool calls, nesting depth, and tokens are
  budgeted for the whole Run tree; limits and cancellation always fail the Run.
- **Validated before anything runs.** Agents, tools, handoffs, and Runner
  options are immutable and checked at construction; a whole tool-call batch is
  validated before any handler runs.
- **No hidden concurrency.** `Run` is synchronous. The only goroutines are the
  ones you opt into, and they are joined before `Run` returns. MCP clients over
  stdio run background goroutines until you close them.

## Installation

```bash
go get github.com/gogol-ai/agents-go
```

Requires Go 1.26 or later. Before 1.0 the API may change between minor
versions; see [`CHANGELOG.md`](CHANGELOG.md).

## Quick start

A complete program: one function tool, one agent, OpenAI as the provider.

```go
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"

	"github.com/gogol-ai/agents-go/agent"
	"github.com/gogol-ai/agents-go/items"
	"github.com/gogol-ai/agents-go/openai"
	"github.com/gogol-ai/agents-go/runner"
	"github.com/gogol-ai/agents-go/tool"
)

type WeatherInput struct {
	City string `json:"city"`
}

type WeatherOutput struct {
	Temperature int `json:"temperature"`
}

func main() {
	weather, err := tool.FunctionOf(
		"get_weather",
		"Get the current temperature for a city",
		json.RawMessage(`{
			"type": "object",
			"properties": {"city": {"type": "string"}},
			"required": ["city"],
			"additionalProperties": false
		}`),
		func(ctx context.Context, in WeatherInput) (WeatherOutput, error) {
			return WeatherOutput{Temperature: 4}, nil
		},
	)
	if err != nil {
		log.Fatal(err)
	}

	ag, err := agent.New("weather",
		agent.WithModel("gpt-5-mini"),
		agent.WithInstructions("Use get_weather to answer weather questions."),
		agent.WithTools(weather),
	)
	if err != nil {
		log.Fatal(err)
	}

	provider, err := openai.NewResponsesProvider(openai.WithAPIKey(os.Getenv("OPENAI_API_KEY")))
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.WithProvider(provider))
	if err != nil {
		log.Fatal(err)
	}

	result, err := r.Run(context.Background(), ag, items.UserMessage("How cold is Oslo?"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(result.FinalOutput)
}
```

For any other model service, implement `model.Provider` (one method,
`Generate`) and, for streamed deltas, `model.StreamingProvider`.

## Packages

| Package | What it is |
| --- | --- |
| `runner` | The execution engine: Runs, streaming, Sessions, approvals and resume |
| `agent` | Agent configuration: agents, agent tools, handoffs, tool use behavior, results |
| `tool`, `output`, `schema` | Function tools, structured outputs, schemas from Go types |
| `model`, `items` | The provider boundary, model settings, usage; conversation items |
| `guardrail` | Contracts for Agent guardrails |
| `guardrail/checks` | Ready-made checks for PII, secrets, regex patterns, text length, and URLs, with adapters for Agent and tool guardrails |
| `hooks`, `tracing` | Lifecycle hooks; Runs as span trees on any backend |
| `runinfo` | Agent and execution identifiers and metadata passed to callbacks |
| `session`, `sqlsession`, `sessiontest` | The Session contract; PostgreSQL and SQLite Sessions; contract tests |
| `openai` | OpenAI Responses and Chat Completions providers, hosted and native tools, moderation |
| `mcp` | MCP client for tools, prompts, and resources, with a server manager |
| `localtools/shell`, `localtools/applypatch` | Local action tools with approval required by default |
| `tracing/otel` | OpenTelemetry exporter (separate module) |

All packages except `tracing/otel` belong to the core module and add no
dependency.

## Documentation

- Package documentation (`go doc -all ./runner`, or
  [pkg.go.dev](https://pkg.go.dev/github.com/gogol-ai/agents-go)): how to use
  each package. The `runner` documentation describes execution semantics and
  lists current limitations.
- Runnable examples (`example_*_test.go`) cover every feature, including
  OpenTelemetry, MCP, SQL Sessions, multimodal input, response chaining, and
  provider routing: `go test -run Example ./...`.

## Development

```bash
go vet ./...
go test -race ./...
golangci-lint run ./...
```

The `tracing/otel` module is tested on its own
(`cd tracing/otel && go test -race ./...`). The OpenAI live tests run only with
`OPENAI_AGENTS_LIVE=1` and `OPENAI_API_KEY`.

## Security

See [`SECURITY.md`](SECURITY.md) for how to report a vulnerability and for
what the SDK does and does not protect against.

## License

[MIT](LICENSE)
