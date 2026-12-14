# Security policy

## Supported versions

Security fixes are released for the latest minor version of each module
(`github.com/gogol-ai/agents-go` and
`github.com/gogol-ai/agents-go/tracing/otel`). The SDK supports the Go
releases the Go project itself supports.

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it privately
through GitHub: on the repository's **Security** tab choose **Report a
vulnerability**. Include the affected package and version, what an attacker
can do, and steps to reproduce if you have them.

You can expect an acknowledgement within a week. Once a fix is released, the
advisory is published with credit to the reporter unless you prefer
otherwise.

## What the SDK does and does not protect

An agent acts on model output, and model output is untrusted input: a model
can be steered by the text it reads (prompt injection) into calling any tool
it was given, with any arguments the tool's schema allows. The SDK validates
calls and bounds Runs; deciding what a tool may do is the application's job.

- **Tools run with the application's privileges.** A tool handler is
  ordinary Go code in your process. Give an agent only the tools it needs,
  and validate arguments inside handlers that touch anything sensitive.
- **`localtools/shell` is not a sandbox.** It runs commands as the
  application's user. Every call needs approval by default; if you remove
  that, isolate the process yourself (a container, a restricted user, no
  credentials in the environment).
- **`localtools/applypatch` confines paths to a root directory**, including
  through symbolic links, and needs approval by default. Within the root it
  can create, change, and delete any file the process can.
- **Approvals are a decision point, not a boundary.** A paused `RunState`
  carries the Run's history and the approvals. Treat stored states as
  trusted, sensitive data: keep them where only your service can read and
  write them.
- **MCP servers are code you chose to trust.** Their tool descriptions and
  results reach the model, and their tools run with whatever access the
  server has. Use tool filters and approval policies for servers you do not
  fully control.
- **Guardrails reduce risk and do not remove it.** The ready-made checks in
  `guardrail/checks` are pattern-based and can miss or over-match.
- **Limits bound cost, not behavior.** Turn, tool-call, depth, token, and
  duration budgets stop a runaway Run; they do not make a tool call safe.

Reports about the points above as designed (for example, "the shell tool can
run commands") are not vulnerabilities. A way around a documented guarantee,
such as escaping the apply-patch root, running a handler before its approval,
or exceeding a configured limit, is.
