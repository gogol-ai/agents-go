package output_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/output"
)

type Weather struct {
	City  string  `json:"city"`
	TempC float64 `json:"temp_c"`
}

func ExampleTypeFor() {
	weather, err := output.TypeFor[Weather](output.WithSchemaName("weather"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(weather.Name(), weather.GoType())

	v, err := weather.Decode(`{"city":"Oslo","temp_c":3.5}`, "forecaster")
	if err != nil {
		log.Fatal(err)
	}
	w := v.(Weather)
	fmt.Printf("%s %.1f\n", w.City, w.TempC)

	_, err = weather.Decode(`{"city":"Oslo"}`, "forecaster")
	var oe *output.Error
	fmt.Println(errors.As(err, &oe), oe.Reason, errors.Is(err, output.ErrInvalidFinal))
	// Output:
	// weather output_test.Weather
	// Oslo 3.5
	// true schema violation true
}
