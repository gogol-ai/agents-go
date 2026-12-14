package model

import (
	"context"
	"fmt"
	"iter"
	"reflect"
	"strings"
	"unicode"

	"github.com/gogol-ai/agents-go/internal/errfmt"
)

// isNilProvider reports whether p is nil or an interface holding a nil
// pointer, map, slice, func, or channel: a provider that cannot serve.
func isNilProvider(p Provider) bool {
	if p == nil {
		return true
	}
	switch rv := reflect.ValueOf(p); rv.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Func, reflect.Chan, reflect.Slice, reflect.Interface:
		return rv.IsNil()
	}
	return false
}

// maxRouteDepth bounds how many routers a model name may pass through
// before it reaches a provider that serves it.
const maxRouteDepth = 8

// Router is a [Provider] that serves a request by passing it to
// another provider chosen by the model name. [MultiProvider] is the SDK's
// router; a provider that wraps one should implement Router by
// delegation.
//
// RouteModel reports which provider serves model and the model name that
// provider receives, or an error matching [ErrNoRoute]. It must be
// cheap and free of side effects, must give the same answer for the same
// model, and must agree with what Generate does. The provider it returns
// may itself be a Router.
//
// The Runner calls RouteModel only before a Run's first model call, once
// per reachable Agent, to fail early for a model without a route and to ask
// the provider that will serve an Agent about its hosted tools (see
// [HostedToolProvider]). Model calls always go through the Runner's own
// provider. RouteModel must be safe for concurrent calls; the category of the
// interface is conditionally safe, on the implementation.
//
// Without delegation a wrapper of a router hides it, and the Runner cannot look ahead: models without a route fail at
// their first call, and Agents with hosted tools are rejected, since the
// wrapper itself reports support for none.
type Router interface {
	Provider
	RouteModel(modelName string) (Provider, string, error)
}

// Resolve follows routers from p until a provider that is not one, and
// returns it with the model name it receives. A provider that is not a
// router is returned as is. A nil provider, including a typed nil, has no
// route, so a successful result always holds a provider. A chain longer than
// maxRouteDepth, or a router that names no provider, has no route. Every error
// matches [ErrNoRoute], and so does an error a router returns for it; any
// other error a router returns is passed on unchanged. Resolve does not
// modify its arguments and is safe for concurrent use when the routers are.
func Resolve(p Provider, modelName string) (Provider, string, error) {
	if isNilProvider(p) {
		return nil, "", fmt.Errorf("agents: %w: no provider", ErrNoRoute)
	}
	for range maxRouteDepth {
		r, ok := p.(Router)
		if !ok {
			return p, modelName, nil
		}
		next, name, err := r.RouteModel(modelName)
		if err != nil {
			return nil, "", err
		}
		if isNilProvider(next) {
			return nil, "", fmt.Errorf("agents: %w: router named no provider", ErrNoRoute)
		}
		p, modelName = next, name
	}
	if _, ok := p.(Router); ok {
		return nil, "", fmt.Errorf("agents: %w: more than %d routers in a row", ErrNoRoute, maxRouteDepth)
	}
	return p, modelName, nil
}

// MultiProvider is a [Provider] that serves the Agents of one Runner
// from several providers, chosen by each request's model name.
//
// A route is a prefix and a provider. A model name "prefix/rest" whose
// prefix is a registered route goes to that route's provider, which
// receives the model name "rest". Every other name, with or without a
// slash, goes to the default route unchanged; without a default route it
// has no route ([ErrNoRoute]). Only the text before the first slash is
// a prefix, and it is compared exactly. A registered prefix with nothing
// after the slash has no route.
//
// So a mistyped prefix is not an error when there is a default route: the
// default provider receives the whole name and its service rejects it as an
// unknown model. Register no default route to make every unknown prefix
// fail before the Run starts.
//
// The chosen provider receives the request as the Runner built it, with
// only the model name changed; hooks see the Agent's own model name. A
// MultiProvider streams when the chosen provider is a
// [StreamingProvider], and otherwise delivers the complete response
// without deltas.
//
// Concurrency category: conditionally safe. A MultiProvider is immutable once
// built and keeps no per-call state, so it adds no synchronization and is safe
// for concurrent use exactly when the providers behind its routes are. It
// owns none of them: nothing to close or release, and no Close method; the
// application releases the providers. Route providers are shared, not copied.
// Generate and GenerateStream follow the context rules of the chosen provider:
// the context is passed on unchanged, and the MultiProvider itself neither
// blocks nor reacts to cancellation. The zero value (and a nil *MultiProvider)
// has no routes, so every model fails with [ErrNoRoute]; build one with
// [NewMultiProvider].
//
// The SDK registers no route on its own. Provider-specific settings in a
// Runner default reach every provider; put them on the Agent instead. A
// MultiProvider cannot chain responses because a response ID belongs to one
// service.
type MultiProvider struct {
	routes   map[string]Provider
	fallback Provider
}

// MultiProviderOption configures a [MultiProvider]. Create options with
// [WithRoute] and [WithDefaultRoute]; an option holds no state of its own, so
// it is immutable, may be reused for several [NewMultiProvider] calls, and
// may be used concurrently. A nil option is ignored.
type MultiProviderOption func(*multiProviderConfig)

type multiProviderConfig struct {
	routes   map[string]Provider
	fallback Provider
	err      error
}

func (c *multiProviderConfig) fail(format string, args ...any) {
	if c.err == nil {
		c.err = fmt.Errorf("agents: %w: "+format, append([]any{ErrInvalidRoute}, args...)...)
	}
}

// WithRoute sends models named "prefix/..." to provider, without the
// prefix. A prefix must not be empty, contain a slash or white space, or be
// registered twice, and provider must not be nil (a typed nil pointer, map,
// func, chan, or slice counts as nil); otherwise [NewMultiProvider] fails
// with [ErrInvalidRoute]. The provider is kept, not copied, and stays owned by
// the application.
func WithRoute(prefix string, provider Provider) MultiProviderOption {
	return func(c *multiProviderConfig) {
		switch {
		case prefix == "":
			c.fail("route has an empty prefix")
		case strings.ContainsRune(prefix, '/') || strings.ContainsFunc(prefix, unicode.IsSpace):
			c.fail("route prefix %q contains a slash or white space", errfmt.Truncate(prefix, errfmt.MaxKindInError))
		case isNilProvider(provider):
			c.fail("route %q has no provider", errfmt.Truncate(prefix, errfmt.MaxKindInError))
		case c.routes[prefix] != nil:
			c.fail("route %q is registered twice", errfmt.Truncate(prefix, errfmt.MaxKindInError))
		default:
			c.routes[prefix] = provider
		}
	}
}

// WithDefaultRoute sends every model that selects no named route to
// provider, with its name unchanged. At most one default route is allowed, and
// provider must not be nil (as for [WithRoute]); otherwise [NewMultiProvider]
// fails with [ErrInvalidRoute].
func WithDefaultRoute(provider Provider) MultiProviderOption {
	return func(c *multiProviderConfig) {
		switch {
		case isNilProvider(provider):
			c.fail("default route has no provider")
		case c.fallback != nil:
			c.fail("default route is set twice")
		default:
			c.fallback = provider
		}
	}
}

// NewMultiProvider returns a MultiProvider with the given routes. It needs
// at least one route or a default route, and fails with
// [ErrInvalidRoute] for an invalid route (the result is then nil). Options
// apply in order and the first problem is reported. Nil options are
// skipped. The result is independent of the option list: later changes to
// the slice have no effect.
func NewMultiProvider(opts ...MultiProviderOption) (*MultiProvider, error) {
	cfg := multiProviderConfig{routes: map[string]Provider{}}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.err != nil {
		return nil, cfg.err
	}
	if len(cfg.routes) == 0 && cfg.fallback == nil {
		return nil, fmt.Errorf("agents: %w: multi provider has no route", ErrInvalidRoute)
	}
	return &MultiProvider{routes: cfg.routes, fallback: cfg.fallback}, nil
}

// RouteModel implements [Router]: it reports the provider that serves
// model and the model name that provider receives. Errors match
// [ErrNoRoute], also for a nil receiver. It is a pure lookup, safe for
// concurrent use, and the provider it returns is the registered one, not a
// copy.
func (m *MultiProvider) RouteModel(modelName string) (Provider, string, error) {
	if m == nil {
		return nil, "", fmt.Errorf("agents: %w: nil multi provider", ErrNoRoute)
	}
	if prefix, rest, found := strings.Cut(modelName, "/"); found {
		if p, ok := m.routes[prefix]; ok {
			if rest == "" {
				return nil, "", fmt.Errorf("agents: %w: model %q names no model after its prefix",
					ErrNoRoute, errfmt.Truncate(modelName, errfmt.MaxKindInError))
			}
			return p, rest, nil
		}
	}
	if m.fallback == nil || modelName == "" {
		return nil, "", fmt.Errorf("agents: %w: model %q", ErrNoRoute, errfmt.Truncate(modelName, errfmt.MaxKindInError))
	}
	return m.fallback, modelName, nil
}

// Generate passes the request to the provider its model selects. The
// provider receives a copy of the Request struct with only Model changed; the
// slices, maps, and pointers inside it are the caller's and stay shared, so the
// provider treats them as read-only (see [Provider]). The error of a model
// without a route matches [ErrNoRoute]; every other error is the provider's,
// unchanged. ctx is passed on as is.
func (m *MultiProvider) Generate(ctx context.Context, request Request) (Response, error) {
	p, modelName, err := m.RouteModel(request.Model)
	if err != nil {
		return Response{}, err
	}
	request.Model = modelName
	return p.Generate(ctx, request)
}

// GenerateStream passes the request to the provider its model selects. When
// that provider cannot stream, the sequence holds only the completed event
// with the response of its Generate; that fallback calls Generate when the
// sequence is first ranged over, not before. A model without a route yields
// one error matching [ErrNoRoute]. The Request is passed as for [MultiProvider.Generate].
// The sequence is single-use, as for [StreamingProvider].
func (m *MultiProvider) GenerateStream(ctx context.Context, request Request) iter.Seq2[StreamEvent, error] {
	p, modelName, err := m.RouteModel(request.Model)
	if err != nil {
		return func(yield func(StreamEvent, error) bool) { yield(StreamEvent{}, err) }
	}
	request.Model = modelName
	if sp, ok := p.(StreamingProvider); ok {
		return sp.GenerateStream(ctx, request)
	}
	return func(yield func(StreamEvent, error) bool) {
		resp, err := p.Generate(ctx, request)
		if err != nil {
			yield(StreamEvent{}, err)
			return
		}
		yield(StreamEvent{Kind: StreamCompleted, Response: &resp}, nil)
	}
}
