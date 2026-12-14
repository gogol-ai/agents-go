// Package items defines the provider-neutral conversation items that make up
// a Run's history: [Item] and its parts, function calls and results,
// annotations, reasoning, and provider-specific items. It also holds the
// checks and deep-copy helpers the SDK applies to them. It has no
// dependencies outside the standard library.
//
// # Contracts
//
// The types of this package are plain data. Unless a type says otherwise,
// its concurrency category is not concurrent-safe: any number of goroutines
// may read a value that none modifies, and a value that one goroutine
// modifies needs external synchronization. Assigning or passing an Item,
// Message, FunctionCall, or any other struct of this package copies the
// struct but shares the pointers, slices, and byte slices inside it; only
// [Clone] and the Clone functions copy what is reachable. The zero value of
// every type is valid Go but not necessarily a valid conversation value:
// the Is/Error checks say which. The functions of this package keep no state
// and are safe for concurrent use; those that take values never modify them,
// and those that return copies share nothing with their arguments. None of
// them takes a context, performs I/O, or blocks.
package items
