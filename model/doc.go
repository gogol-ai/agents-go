// Package model defines the provider-neutral boundary between the SDK and a
// language model service: the [Provider] interface with its [Request] and
// [Response], optional streaming ([StreamingProvider], [StreamEvent]),
// generation [Settings] and [ToolChoice], per-call [Retry] policy, token
// [Usage], tool definitions ([ToolDefinition], [NativeForm]), hosted tools
// ([HostedTool], [HostedToolProvider]), and [MultiProvider], which routes a
// request to one of several providers by model name.
//
// The package imports only the items and run packages of this module, the
// internal errfmt helper, and the standard library. The Runner in package runner calls a Provider; the
// openai package implements it for the OpenAI APIs.
//
// # Contracts
//
// Classification: Provider and its optional capability interfaces, [Request],
// [Response], [Output], [StreamEvent], [Consume] and [Interpret] are API for
// provider authors (extension API); [Settings], [Retry], [ToolChoice], [Usage],
// [MultiProvider] and the errors are also API for applications.
//
// Ownership: the data types (Request, Response, Output, Turn, StreamEvent,
// Settings, Retry, HostedTool, ToolDefinition, NativeForm, OutputSchema,
// Usage) are plain structs. Assigning one copies the struct and shares every
// pointer, slice, map, and json.RawMessage inside it. Where the SDK hands a
// value to a Provider or keeps one an application registered, it copies it
// deeply with [CloneSettings], [CloneHostedTools], [CloneNativeForm] and
// [items.Clone], so neither side can change the other's state; the functions
// of this package that return such copies say so. Values a Provider returns
// belong to the Provider until it returns them, and it must not modify them
// afterwards.
//
// Concurrency: the plain data types are not concurrent-safe (concurrent reads
// are fine, a write needs external synchronization); [ToolChoice] and
// [ToolChoiceMode] are immutable; the functions of this package keep no state
// and are safe for concurrent use. [MultiProvider] and the provider
// interfaces are conditionally safe: they depend on the providers behind
// them, which the Runner requires to be safe for concurrent calls.
//
// Zero values: every plain data type's zero value is valid Go and means "unset";
// [Settings]{} is valid and means no settings, a zero [Request] has no model
// and is rejected by providers, a zero [Response] has no outputs and is
// rejected by [Interpret], and a zero [MultiProvider] has no routes.
package model
