package ocr

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// OpenAIHTTPClientWithExtraBody is OpenAIHTTPClient plus extraBody, a JSON
// object whose top-level fields are set on every request body. They replace
// fields of the same name. An empty extraBody adds nothing.
func OpenAIHTTPClientWithExtraBody(extraBody string) (*http.Client, error) {
	client := OpenAIHTTPClient()
	if strings.TrimSpace(extraBody) == "" {
		return client, nil
	}
	fields, err := parseJSONObject([]byte(extraBody))
	if err != nil {
		return nil, fmt.Errorf("extra request body: %w", err)
	}
	transport := client.Transport.(*headerTransport)
	transport.base = &extraBodyTransport{base: transport.base, fields: fields}
	return client, nil
}

type extraBodyTransport struct {
	base   http.RoundTripper
	fields map[string]json.RawMessage
}

func (t *extraBodyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body == nil || req.Body == http.NoBody {
		return t.base.RoundTrip(req)
	}
	original, err := io.ReadAll(req.Body)
	_ = req.Body.Close()
	if err != nil {
		return nil, err
	}
	payload, err := parseJSONObject(original)
	if err != nil {
		return nil, fmt.Errorf("adding the extra request body: %w", err)
	}
	for name, value := range t.fields {
		payload[name] = value
	}
	merged, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("adding the extra request body: %w", err)
	}

	req = req.Clone(req.Context())
	req.ContentLength = int64(len(merged))
	req.Body = io.NopCloser(bytes.NewReader(merged))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(merged)), nil
	}
	return t.base.RoundTrip(req)
}

func parseJSONObject(data []byte) (map[string]json.RawMessage, error) {
	var object map[string]json.RawMessage
	if err := json.Unmarshal(data, &object); err != nil {
		return nil, fmt.Errorf("not a JSON object: %w", err)
	}
	if object == nil {
		return nil, errors.New("not a JSON object: null")
	}
	return object, nil
}
