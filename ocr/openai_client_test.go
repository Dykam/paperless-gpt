package ocr

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func postJSON(t *testing.T, client *http.Client, url, body string) error {
	t.Helper()
	resp, err := client.Post(url, "application/json", strings.NewReader(body))
	if err == nil {
		resp.Body.Close()
	}
	return err
}

func TestExtraBodyIsMergedIntoRequests(t *testing.T) {
	var body []byte
	var length int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		length = r.ContentLength
		body, _ = io.ReadAll(r.Body)
	}))
	defer server.Close()

	client, err := OpenAIHTTPClientWithExtraBody(`{"reasoning_effort": "none", "temperature": 0.5, "nested": {"a": [1]}}`)
	require.NoError(t, err)
	require.NoError(t, postJSON(t, client, server.URL, `{"model":"m","temperature":1,"seed":12345678901234567890}`))

	assert.JSONEq(t, `{"model":"m","temperature":0.5,"seed":12345678901234567890,"reasoning_effort":"none","nested":{"a":[1]}}`, string(body))
	assert.Contains(t, string(body), "12345678901234567890", "numbers keep their precision")
	assert.Equal(t, int64(len(body)), length)
}

// Repeated because http.Client reports this timeout with one of two errors.
func TestTimeoutWhileConnectingIsUnreachable(t *testing.T) {
	client := &http.Client{
		Timeout: 50 * time.Millisecond,
		Transport: &unreachableTransport{base: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
		}},
	}
	var wg sync.WaitGroup
	for range 100 {
		wg.Go(func() {
			resp, err := client.Post("http://studio.test", "application/json", strings.NewReader(`{}`))
			if assert.NoError(t, err) {
				assert.Equal(t, http.StatusServiceUnavailable, resp.StatusCode)
				resp.Body.Close()
			}
		})
	}
	wg.Wait()
}

// http.Transport calls GetBody to resend a request after a stale pooled connection.
func TestExtraBodyIsInTheResentBody(t *testing.T) {
	var resent []byte
	transport := &extraBodyTransport{
		fields: map[string]json.RawMessage{"reasoning_effort": json.RawMessage(`"none"`)},
		base: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			again, err := req.GetBody()
			require.NoError(t, err)
			resent, err = io.ReadAll(again)
			require.NoError(t, err)
			assert.Equal(t, req.ContentLength, int64(len(resent)))
			return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
		}),
	}
	require.NoError(t, postJSON(t, &http.Client{Transport: transport}, "http://studio.test", `{"model":"m"}`))
	assert.JSONEq(t, `{"model":"m","reasoning_effort":"none"}`, string(resent))
}

func TestOpenAIOCRGivesUpSoonOnAnUnreachableServer(t *testing.T) {
	var calls int
	previous := http.DefaultTransport
	http.DefaultTransport = roundTripperFunc(func(*http.Request) (*http.Response, error) {
		calls++
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	})
	t.Cleanup(func() { http.DefaultTransport = previous })
	t.Setenv("OPENAI_API_KEY", "test")
	t.Setenv("OPENAI_BASE_URL", "http://studio.test/v1")
	t.Setenv("VISION_LLM_BACKOFF_MAX_WAIT", "1ms")

	provider, err := newLLMProvider(Config{VisionLLMProvider: "openai", VisionLLMModel: "m", VisionLLMPrompt: "read"})
	require.NoError(t, err)
	_, err = provider.ProcessImage(context.Background(), testJPEG(t), 1)
	require.ErrorContains(t, err, "status code: 503")
	assert.Equal(t, 1+maxUnreachableRetries, calls)
}

func TestOpenAIOCRBridgesADropAfterOtherRetries(t *testing.T) {
	answer := func(status int, body string) (*http.Response, error) {
		return &http.Response{StatusCode: status, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body))}, nil
	}
	var calls int
	previous := http.DefaultTransport
	http.DefaultTransport = roundTripperFunc(func(*http.Request) (*http.Response, error) {
		calls++
		switch calls {
		case 1, 2:
			return answer(http.StatusConflict, `{"error":{"message":"another model is loading"}}`)
		case 3:
			return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
		}
		return answer(http.StatusOK, `{"choices":[{"message":{"content":"page text"},"finish_reason":"stop"}]}`)
	})
	t.Cleanup(func() { http.DefaultTransport = previous })
	t.Setenv("OPENAI_API_KEY", "test")
	t.Setenv("OPENAI_BASE_URL", "http://studio.test/v1")
	t.Setenv("VISION_LLM_BACKOFF_MAX_WAIT", "1ms")

	provider, err := newLLMProvider(Config{VisionLLMProvider: "openai", VisionLLMModel: "m", VisionLLMPrompt: "read"})
	require.NoError(t, err)
	result, err := provider.ProcessImage(context.Background(), testJPEG(t), 1)
	require.NoError(t, err)
	assert.Equal(t, "page text", result.Text)
}

func TestExtraBodySurvivesARedirect(t *testing.T) {
	var body []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/old" {
			http.Redirect(w, r, "/new", http.StatusTemporaryRedirect)
			return
		}
		body, _ = io.ReadAll(r.Body)
	}))
	defer server.Close()

	client, err := OpenAIHTTPClientWithExtraBody(`{"reasoning_effort":"none"}`)
	require.NoError(t, err)
	require.NoError(t, postJSON(t, client, server.URL+"/old", `{"model":"m"}`))
	assert.JSONEq(t, `{"model":"m","reasoning_effort":"none"}`, string(body))
}

func TestExtraBodyCannotOverrideZDR(t *testing.T) {
	t.Setenv("OPENROUTER_ENFORCE_ZDR", "true")
	rec := &recordingRoundTripper{}
	previous := http.DefaultTransport
	http.DefaultTransport = rec
	t.Cleanup(func() { http.DefaultTransport = previous })

	client, err := OpenAIHTTPClientWithExtraBody(`{"provider":{"zdr":false,"order":["x"]}}`)
	require.NoError(t, err)
	require.NoError(t, postJSON(t, client, "https://openrouter.ai/api/v1/chat/completions", `{"model":"m"}`))
	assert.JSONEq(t, `{"model":"m","provider":{"zdr":true,"data_collection":"deny","order":["x"]}}`, string(rec.body))
}

func TestExtraBodyEmptyLeavesRequestsAlone(t *testing.T) {
	var body []byte
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
	}))
	defer server.Close()

	client, err := OpenAIHTTPClientWithExtraBody("  ")
	require.NoError(t, err)
	require.NoError(t, postJSON(t, client, server.URL, `{"model": "m"}`))
	assert.Equal(t, `{"model": "m"}`, string(body))
}

func TestExtraBodyRejectsAnythingButAnObject(t *testing.T) {
	for _, raw := range []string{`{"a":`, `[1]`, `null`, `"x"`, `{"a":1}{"b":2}`, `reasoning_effort=none`} {
		_, err := OpenAIHTTPClientWithExtraBody(raw)
		assert.Error(t, err, raw)
	}
}

func TestOpenAITimeout(t *testing.T) {
	for raw, want := range map[string]time.Duration{"": 0, "0": 0, "-5": 0, "nonsense": 0, "600": 10 * time.Minute} {
		t.Setenv("OPENAI_TIMEOUT_SECONDS", raw)
		client, err := OpenAIHTTPClientWithExtraBody(`{"a":1}`)
		require.NoError(t, err)
		assert.Equal(t, want, client.Timeout, "OPENAI_TIMEOUT_SECONDS=%q", raw)
	}
}

func TestOpenAIOCRSendsExtraBodyAndRetriesWhileTheServerIsBusy(t *testing.T) {
	var calls atomic.Int32
	var sent map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if calls.Add(1) == 1 {
			w.WriteHeader(http.StatusConflict)
			_, _ = w.Write([]byte(`{"error":{"message":"another model is loading","code":"gpu_busy"}}`))
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&sent)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"page text"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()
	t.Setenv("OPENAI_API_KEY", "test")
	t.Setenv("OPENAI_BASE_URL", server.URL)
	t.Setenv("VISION_LLM_EXTRA_BODY", `{"reasoning_effort":"none"}`)

	provider, err := newLLMProvider(Config{VisionLLMProvider: "openai", VisionLLMModel: "m", VisionLLMPrompt: "read"})
	require.NoError(t, err)
	result, err := provider.ProcessImage(context.Background(), testJPEG(t), 1)
	require.NoError(t, err)
	assert.Equal(t, "page text", result.Text)
	assert.Equal(t, int32(2), calls.Load())
	assert.Equal(t, "none", sent["reasoning_effort"])
	assert.Equal(t, "m", sent["model"])
}

func TestOpenAIOCRRejectsInvalidExtraBody(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "test")
	t.Setenv("VISION_LLM_EXTRA_BODY", "reasoning_effort=none")
	_, err := newLLMProvider(Config{VisionLLMProvider: "openai", VisionLLMModel: "m"})
	require.ErrorContains(t, err, "VISION_LLM_EXTRA_BODY")
}
