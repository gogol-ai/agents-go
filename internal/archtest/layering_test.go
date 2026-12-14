package archtest

import (
	"fmt"
	"go/parser"
	"go/token"
	"io/fs"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const (
	modulePath    = "github.com/gogol-ai/agents-go"
	validatorPath = "github.com/santhosh-tekuri/jsonschema/v6"
)

// layers orders the core packages. A core package imports only packages of
// a strictly lower layer, the internal helper packages, and the standard
// library. The runner holds the execution engine and is the top layer; the
// module root holds no package (see layeringViolations). Every other package of the
// module that is not listed here and is not an internal helper is an
// extension, which the core never imports.
var layers = map[string]int{
	"items":               0,
	"schema":              0,
	"runinfo":             0,
	"internal/outputtext": 0, // the rejected text of an output.Error, read only by the Runner; see internalUsers
	"internal/itemdoc":    1, // the wire form of items; see internalUsers
	"internal/callctx":    1, // a function tool call's information in its handler's context; see internalUsers
	"guardrail":           1, // guardrail contracts and errors; imports items and run
	"session":             2,
	"model":               2,
	"tool":                3,
	"output":              3, // structured outputs; imports model, run, schema and the validator
	"hooks":               4, // lifecycle callbacks; imports guardrail, items, model, run, tool
	"internal/agentimpl":  5, // Agent configuration, results, and access for the engine
	"agent":               6, // public API for Agent configuration and results
	"runner":              7, // the execution engine; reaches the validator only through the packages below it
}

// internalUsers lists, per internal core package, the packages allowed to
// import it. Such a package sits in the layer table because it imports a
// core package, or, like internal/outputtext, because it is a closed channel
// between two core packages rather than a shared helper. It is not part of
// the public API and only the packages named here may use it.
var internalUsers = map[string][]string{
	"internal/itemdoc":    {"session", "runner"},
	"internal/outputtext": {"output", "runner"},
	"internal/callctx":    {"tool", "runner"},
	"internal/agentimpl":  {"agent", "runner"},
}

// helpers are the internal packages the core packages may share. They
// import only the standard library and each other, plus the validator for
// jsonobject, which backs argument validation in tool.
var helpers = map[string]bool{
	"internal/clone":      true,
	"internal/errfmt":     true,
	"internal/jsonfields": true,
	"internal/jsonobject": true,
}

// helperUsers lists, per helper, the packages allowed to import it, core or
// extension; every other package is denied it. A helper that reaches the
// validator is open only to packages that may use the validator themselves,
// so a lower layer cannot pick it up through a helper.
var helperUsers = map[string][]string{
	"internal/clone":      {"internal/agentimpl", "runner"},
	"internal/errfmt":     {"guardrail", "model", "tool", "output", "hooks", "internal/agentimpl", "runner"},
	"internal/jsonfields": {"schema", "internal/jsonobject"},
	"internal/jsonobject": {"tool", "output", "internal/agentimpl", "runner"},
}

// validatorUsers are the packages allowed to reach the JSON Schema
// validator, directly or through the packages they import: the tool and
// output layers, agent, the runner, and the helper that wraps it.
var validatorUsers = map[string]bool{
	"tool":                true,
	"output":              true,
	"internal/agentimpl":  true,
	"hooks":               true, // through tool, whose function types its events name
	"agent":               true, // through internal/agentimpl
	"runner":              true, // through tool, output, agent and internal/jsonobject
	"internal/jsonobject": true,
}

// validatorImporters are the packages that import the validator themselves; a
// package such as hooks or the runner may reach it only through others.
var validatorImporters = map[string]bool{
	"tool":                true,
	"output":              true,
	"internal/agentimpl":  true,
	"internal/jsonobject": true,
}

// reachesValidator reports whether pkg imports the validator directly or
// through any package of the module.
func reachesValidator(imports map[string][]string, pkg string, seen map[string]bool) bool {
	if seen[pkg] {
		return false
	}
	seen[pkg] = true
	for _, imp := range imports[pkg] {
		if imp == validatorPath {
			return true
		}
		if rel, ok := moduleRel(imp); ok && reachesValidator(imports, rel, seen) {
			return true
		}
	}
	return false
}

// moduleRel returns the path of a module package relative to the module root.
func moduleRel(imp string) (string, bool) {
	if imp != modulePath && !strings.HasPrefix(imp, modulePath+"/") {
		return "", false
	}
	return strings.TrimPrefix(strings.TrimPrefix(imp, modulePath), "/"), true
}

// extensionDenied lists, per extension, module packages it must not import
// even though extensions may otherwise use the core: the ready-made
// guardrails build on the guardrail and tool contracts, not on the engine.
var extensionDenied = map[string][]string{
	"guardrail/checks": {"runner"},
}

// layeringViolations checks the imports of every package (relative path to
// its imports) and describes each rule that is broken.
func layeringViolations(imports map[string][]string) []string {
	var out []string
	for pkg, list := range imports {
		if pkg == "" {
			out = append(out, "the module root holds a package; it holds none")
		}
		for _, imp := range list {
			rel, inModule := moduleRel(imp)
			if rel == "" && inModule {
				out = append(out, fmt.Sprintf("%s imports the module root, which holds no package", name(pkg)))
				continue
			}
			if inModule && internalUsers[rel] != nil && !slices.Contains(internalUsers[rel], pkg) {
				out = append(out, fmt.Sprintf("%s imports the internal package %s, which is not open to it", name(pkg), rel))
			}
			// A helper is closed to every package it does not list,
			// extensions included.
			if inModule && helpers[rel] && !slices.Contains(helperUsers[rel], pkg) {
				out = append(out, fmt.Sprintf("%s imports the helper %s, which is not open to it", name(pkg), rel))
			}
			if inModule && slices.Contains(extensionDenied[pkg], rel) {
				out = append(out, fmt.Sprintf("%s imports %s, which is denied to it", name(pkg), name(rel)))
			}
		}
		_, core := layers[pkg]
		if !core && !helpers[pkg] {
			continue // an extension or a test double: it may import the core
		}
		if !validatorUsers[pkg] && reachesValidator(imports, pkg, map[string]bool{}) {
			out = append(out, fmt.Sprintf("%s reaches the JSON Schema validator", name(pkg)))
		}
		for _, imp := range list {
			rel, inModule := moduleRel(imp)
			switch {
			case imp == validatorPath:
				if !validatorImporters[pkg] && validatorUsers[pkg] {
					out = append(out, fmt.Sprintf("%s imports the JSON Schema validator directly", name(pkg)))
				}
			case inModule:
				switch {
				case helpers[rel], rel == "":
					// Checked above for every package.
				case !isCore(rel):
					out = append(out, fmt.Sprintf("%s imports the extension %s", name(pkg), name(rel)))
				case helpers[pkg]:
					out = append(out, fmt.Sprintf("helper %s imports the core package %s", name(pkg), name(rel)))
				case layers[rel] >= layers[pkg]:
					out = append(out, fmt.Sprintf("%s (layer %d) imports %s (layer %d)", name(pkg), layers[pkg], name(rel), layers[rel]))
				}
			case isStdlib(imp):
			default:
				out = append(out, fmt.Sprintf("%s imports the external package %s", name(pkg), imp))
			}
		}
	}
	slices.Sort(out)
	return out
}

func isCore(rel string) bool { _, ok := layers[rel]; return ok }

func name(rel string) string {
	if rel == "" {
		return "the module root"
	}
	return rel
}

// isStdlib reports whether an import path belongs to the standard library:
// its first element has no dot.
func isStdlib(imp string) bool {
	first, _, _ := strings.Cut(imp, "/")
	return !strings.Contains(first, ".")
}

// moduleImports parses the non-test files of every package of this module,
// including those of nested modules (which have their own tests, but must not
// import a closed internal package either), and returns the imports of each
// by relative package path ("" is the module root, which must hold none).
func moduleImports(t *testing.T) map[string][]string {
	t.Helper()
	imports := map[string][]string{}
	fset := token.NewFileSet()
	err := filepath.WalkDir(".", func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			base := d.Name()
			if p != "." && (strings.HasPrefix(base, ".") || base == "testdata" || base == "docs") {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			return nil
		}
		f, err := parser.ParseFile(fset, p, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		pkg := path.Dir(filepath.ToSlash(p))
		if pkg == "." {
			pkg = ""
		}
		for _, spec := range f.Imports {
			imp, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				return err
			}
			if !slices.Contains(imports[pkg], imp) {
				imports[pkg] = append(imports[pkg], imp)
			}
		}
		if _, ok := imports[pkg]; !ok {
			imports[pkg] = nil
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return imports
}

func TestLayering(t *testing.T) {
	imports := moduleImports(t)
	for pkg := range layers {
		if _, ok := imports[pkg]; !ok {
			t.Fatalf("core package %s has no source files: the layer table is stale", name(pkg))
		}
	}
	for pkg := range helpers {
		if _, ok := imports[pkg]; !ok {
			t.Fatalf("helper package %s has no source files: the helper table is stale", pkg)
		}
	}
	for _, v := range layeringViolations(imports) {
		t.Error(v)
	}
}

// TestLayeringDetectsViolations runs the checker over deliberately broken
// graphs, so a rule that stops firing is noticed.
func TestLayeringDetectsViolations(t *testing.T) {
	tests := []struct {
		name    string
		imports map[string][]string
		want    string
	}{
		{"lower layer imports the module root", map[string][]string{"model": {modulePath}}, "model imports the module root, which holds no package"},
		{"same layer", map[string][]string{"session": {modulePath + "/model"}}, "session (layer 2) imports model (layer 2)"},
		{"leaf imports upward", map[string][]string{"items": {modulePath + "/tool"}}, "items (layer 0) imports tool (layer 3)"},
		{"core imports an extension", map[string][]string{"runner": {modulePath + "/openai"}}, "runner imports the extension openai"},
		{"package in the module root", map[string][]string{"": {"fmt"}}, "the module root holds a package; it holds none"},
		{"runner imports the validator directly", map[string][]string{"runner": {validatorPath}}, "runner imports the JSON Schema validator directly"},
		{"runner imports the module root", map[string][]string{"runner": {modulePath}}, "runner imports the module root, which holds no package"},
		{"hooks imports the runner", map[string][]string{"hooks": {modulePath + "/runner"}}, "hooks (layer 4) imports runner (layer 7)"},
		{"ready-made guardrails import the runner", map[string][]string{"guardrail/checks": {modulePath + "/runner", modulePath + "/guardrail"}}, "guardrail/checks imports runner, which is denied to it"},
		{"clone not open to tracing", map[string][]string{"tracing": {modulePath + "/internal/clone"}}, "tracing imports the helper internal/clone, which is not open to it"},
		{"validator below tool", map[string][]string{"model": {validatorPath}}, "model reaches the JSON Schema validator"},
		{"validator through a helper", map[string][]string{
			"items":               {modulePath + "/internal/jsonobject"},
			"internal/jsonobject": {validatorPath},
		}, "items imports the helper internal/jsonobject, which is not open to it\nitems reaches the JSON Schema validator"},
		{"helper not open to the package", map[string][]string{"schema": {modulePath + "/internal/errfmt"}}, "schema imports the helper internal/errfmt, which is not open to it"},
		{"helper imports the core", map[string][]string{"internal/errfmt": {modulePath + "/items"}}, "helper internal/errfmt imports the core package items"},
		{"internal package not open", map[string][]string{"tool": {modulePath + "/internal/itemdoc"}}, "tool imports the internal package internal/itemdoc, which is not open to it"},
		{"internal package not open to an extension", map[string][]string{"openai": {modulePath + "/internal/itemdoc"}}, "openai imports the internal package internal/itemdoc, which is not open to it"},
		{"hooks imports the module root", map[string][]string{"hooks": {modulePath}}, "hooks imports the module root, which holds no package"},
		{"guardrail imports hooks", map[string][]string{"guardrail": {modulePath + "/hooks"}}, "guardrail (layer 1) imports hooks (layer 4)"},
		{"guardrail imports the module root", map[string][]string{"guardrail": {modulePath}}, "guardrail imports the module root, which holds no package"},
		{"guardrail imports a same-layer package", map[string][]string{"guardrail": {modulePath + "/internal/itemdoc"}}, "guardrail (layer 1) imports internal/itemdoc (layer 1)\nguardrail imports the internal package internal/itemdoc, which is not open to it"},
		{"guardrail reaches the validator", map[string][]string{"guardrail": {validatorPath}}, "guardrail reaches the JSON Schema validator"},
		{"model imports hooks", map[string][]string{"model": {modulePath + "/hooks"}}, "model (layer 2) imports hooks (layer 4)"},
		{"tool imports hooks", map[string][]string{"tool": {modulePath + "/hooks"}}, "tool (layer 3) imports hooks (layer 4)"},
		{"hooks imports a helper not open to it", map[string][]string{"hooks": {modulePath + "/internal/jsonobject"}}, "hooks imports the helper internal/jsonobject, which is not open to it"},
		{"hooks imports the validator directly", map[string][]string{"hooks": {validatorPath}}, "hooks imports the JSON Schema validator directly"},
		{"output imports the module root", map[string][]string{"output": {modulePath}}, "output imports the module root, which holds no package"},
		{"output imports hooks", map[string][]string{"output": {modulePath + "/hooks"}}, "output (layer 3) imports hooks (layer 4)"},
		{"output imports tool", map[string][]string{"output": {modulePath + "/tool"}}, "output (layer 3) imports tool (layer 3)"},
		{"output imports the runner", map[string][]string{"output": {modulePath + "/runner"}}, "output (layer 3) imports runner (layer 7)"},
		{"output imports the item wire form", map[string][]string{"output": {modulePath + "/internal/itemdoc"}}, "output imports the internal package internal/itemdoc, which is not open to it"},
		{"lower layer imports output", map[string][]string{"model": {modulePath + "/output"}}, "model (layer 2) imports output (layer 3)"},
		{"tool imports output", map[string][]string{"tool": {modulePath + "/output"}}, "tool (layer 3) imports output (layer 3)"},
		{"guardrail imports tool", map[string][]string{"guardrail": {modulePath + "/tool"}}, "guardrail (layer 1) imports tool (layer 3)"},
		{"guardrail imports model", map[string][]string{"guardrail": {modulePath + "/model"}}, "guardrail (layer 1) imports model (layer 2)"},
		{"guardrail imports agent", map[string][]string{"guardrail": {modulePath + "/agent"}}, "guardrail (layer 1) imports agent (layer 6)"},
		{"guardrail imports the runner", map[string][]string{"guardrail": {modulePath + "/runner"}}, "guardrail (layer 1) imports runner (layer 7)"},
		{"guardrail imports a helper not open to it", map[string][]string{"guardrail": {modulePath + "/internal/jsonobject"}}, "guardrail imports the helper internal/jsonobject, which is not open to it"},
		{"guardrail imports the rejected-text channel", map[string][]string{"guardrail": {modulePath + "/internal/outputtext"}}, "guardrail imports the internal package internal/outputtext, which is not open to it"},
		{"ready-made guardrails import the module root", map[string][]string{"guardrail/checks": {modulePath, modulePath + "/guardrail"}}, "guardrail/checks imports the module root, which holds no package"},
		{"guardrail imports output", map[string][]string{"guardrail": {modulePath + "/output"}}, "guardrail (layer 1) imports output (layer 3)"},
		{"rejected-text channel not open", map[string][]string{"hooks": {modulePath + "/internal/outputtext"}}, "hooks imports the internal package internal/outputtext, which is not open to it"},
		{"rejected-text channel not open to an extension", map[string][]string{"openai": {modulePath + "/internal/outputtext"}}, "openai imports the internal package internal/outputtext, which is not open to it"},
		{"agent imports the module root", map[string][]string{"agent": {modulePath}}, "agent imports the module root, which holds no package"},
		{"extension imports the agent implementation", map[string][]string{"openai": {modulePath + "/internal/agentimpl"}}, "openai imports the internal package internal/agentimpl, which is not open to it"},
		{"agent imports the runner", map[string][]string{"agent": {modulePath + "/runner"}}, "agent (layer 6) imports runner (layer 7)"},
		{"agent imports an extension", map[string][]string{"agent": {modulePath + "/openai"}}, "agent imports the extension openai"},
		{"agent imports the item wire form", map[string][]string{"agent": {modulePath + "/internal/itemdoc"}}, "agent imports the internal package internal/itemdoc, which is not open to it"},
		{"agent imports the rejected-text channel", map[string][]string{"agent": {modulePath + "/internal/outputtext"}}, "agent imports the internal package internal/outputtext, which is not open to it"},
		{"hooks imports agent", map[string][]string{"hooks": {modulePath + "/agent"}}, "hooks (layer 4) imports agent (layer 6)"},
		{"clone not open to an extension", map[string][]string{"openai": {modulePath + "/internal/clone"}}, "openai imports the helper internal/clone, which is not open to it"},
		{"errfmt not open to an extension", map[string][]string{"mcp": {modulePath + "/internal/errfmt"}}, "mcp imports the helper internal/errfmt, which is not open to it"},
		{"clone not open to a contract package", map[string][]string{"tool": {modulePath + "/internal/clone"}}, "tool imports the helper internal/clone, which is not open to it"},
		{"third-party dependency", map[string][]string{"items": {"example.com/x"}}, "items imports the external package example.com/x"},
	}
	for _, tt := range tests {
		got := strings.Join(layeringViolations(tt.imports), "\n")
		if got != tt.want {
			t.Errorf("%s: violations = %q, want %q", tt.name, got, tt.want)
		}
	}
	ok := map[string][]string{
		"internal/itemdoc": {modulePath + "/items"}, "session": {modulePath + "/internal/itemdoc"},
		"items": {"fmt"}, "model": {modulePath + "/items", modulePath + "/internal/errfmt"},
		"tool":                {validatorPath, modulePath + "/model", modulePath + "/internal/jsonobject"},
		"internal/jsonobject": {validatorPath, modulePath + "/internal/jsonfields"},
		"guardrail":           {"fmt", modulePath + "/items", modulePath + "/runinfo", modulePath + "/internal/errfmt"},
		"guardrail/checks":    {modulePath + "/guardrail", modulePath + "/tool"},
		"output":              {validatorPath, modulePath + "/model", modulePath + "/runinfo", modulePath + "/schema", modulePath + "/internal/errfmt", modulePath + "/internal/jsonobject", modulePath + "/internal/outputtext"},
		"hooks":               {modulePath + "/guardrail", modulePath + "/items", modulePath + "/model", modulePath + "/runinfo", modulePath + "/tool", modulePath + "/internal/errfmt"},
		"runner":              {modulePath + "/tool", modulePath + "/hooks", modulePath + "/guardrail", modulePath + "/output", modulePath + "/agent", modulePath + "/internal/agentimpl", modulePath + "/internal/outputtext", modulePath + "/internal/itemdoc", modulePath + "/internal/jsonobject"},
		"agent":               {modulePath + "/internal/agentimpl", modulePath + "/tool", modulePath + "/hooks", modulePath + "/output"},
		"internal/agentimpl":  {validatorPath, modulePath + "/tool", modulePath + "/hooks", modulePath + "/output", modulePath + "/internal/clone"},
		"openai":              {modulePath + "/runner", modulePath + "/agent"},
	}
	if got := layeringViolations(ok); len(got) != 0 {
		t.Errorf("valid graph reported: %q", got)
	}
}
