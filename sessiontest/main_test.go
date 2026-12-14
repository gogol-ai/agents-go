package sessiontest_test

import (
	"testing"

	"github.com/gogol-ai/agents-go/internal/leakcheck"
)

func TestMain(m *testing.M) { leakcheck.Main(m) }
