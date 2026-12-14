package schema_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log"

	"github.com/gogol-ai/agents-go/schema"
)

// WeatherArgs are the arguments of a get_weather tool. The schema the model
// sees is generated from this type.
type WeatherArgs struct {
	City string  `json:"city" jsonschema:"description=City name"`
	Unit *string `json:"unit" jsonschema:"enum=celsius|fahrenheit"`
}

func ExampleFor() {
	s, err := schema.For[WeatherArgs]()
	if err != nil {
		log.Fatal(err)
	}
	var pretty bytes.Buffer
	if err := json.Indent(&pretty, s, "", "  "); err != nil {
		log.Fatal(err)
	}
	fmt.Println(pretty.String())
	// Output:
	// {
	//   "type": "object",
	//   "properties": {
	//     "city": {
	//       "type": "string",
	//       "description": "City name"
	//     },
	//     "unit": {
	//       "type": [
	//         "string",
	//         "null"
	//       ],
	//       "enum": [
	//         "celsius",
	//         "fahrenheit",
	//         null
	//       ]
	//     }
	//   },
	//   "required": [
	//     "city",
	//     "unit"
	//   ],
	//   "additionalProperties": false
	// }
}
