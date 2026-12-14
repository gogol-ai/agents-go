package sqlsession

import (
	"context"
	"database/sql/driver"
	"errors"
)

// noConnector is a driver.Connector whose connections always fail, for
// tests that build a Store but never reach the database.
type noConnector struct{}

func (noConnector) Connect(context.Context) (driver.Conn, error) {
	return nil, errors.New("no database in unit tests")
}

func (noConnector) Driver() driver.Driver { return noDriver{} }

type noDriver struct{}

func (noDriver) Open(string) (driver.Conn, error) {
	return nil, errors.New("no database in unit tests")
}
