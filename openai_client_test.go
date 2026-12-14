package main

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/jpeg"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
	"paperless-gpt/ocr"
)

func setOpenAIModels(t *testing.T) {
	t.Helper()
	provider, model, visionProvider, visionModel, key := llmProvider, llmModel, visionLlmProvider, visionLlmModel, openaiAPIKey
	llmProvider, llmModel, visionLlmProvider, visionLlmModel, openaiAPIKey = "openai", "shared", "openai", "shared", "test"
	t.Cleanup(func() {
		llmProvider, llmModel, visionLlmProvider, visionLlmModel, openaiAPIKey = provider, model, visionProvider, visionModel, key
	})
}

func TestExtraBodyDiffersBetweenMetadataAndVision(t *testing.T) {
	setOpenAIModels(t)
	var sent map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sent = nil
		_ = json.NewDecoder(r.Body).Decode(&sent)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer server.Close()
	t.Setenv("OPENAI_BASE_URL", server.URL)
	t.Setenv("LLM_EXTRA_BODY", `{"reasoning_effort":"high"}`)
	t.Setenv("VISION_LLM_EXTRA_BODY", `{"reasoning_effort":"none"}`)

	for want, create := range map[string]func() (llms.Model, error){"high": createLLM, "none": createVisionLLM} {
		model, err := create()
		require.NoError(t, err)
		_, err = model.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
		require.NoError(t, err)
		assert.Equal(t, want, sent["reasoning_effort"])
		assert.Equal(t, "shared", sent["model"])
	}
}

func TestInvalidExtraBodyStopsStartup(t *testing.T) {
	setOpenAIModels(t)
	t.Setenv("LLM_EXTRA_BODY", "{")
	t.Setenv("VISION_LLM_EXTRA_BODY", "{")
	_, err := createLLM()
	require.ErrorContains(t, err, "LLM_EXTRA_BODY")
	_, err = createVisionLLM()
	require.ErrorContains(t, err, "VISION_LLM_EXTRA_BODY")
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

type dialTimeout struct{}

func (dialTimeout) Error() string   { return "i/o timeout" }
func (dialTimeout) Timeout() bool   { return true }
func (dialTimeout) Temporary() bool { return true }

// Goes through langchaingo's real client, which hides the cause of connection
// errors, for both the metadata and the OCR path.
func TestOpenAIOutagesAreToldApartFromSlowDocuments(t *testing.T) {
	dial := func(err error) roundTripperFunc {
		return func(*http.Request) (*http.Response, error) {
			return nil, &net.OpError{Op: "dial", Net: "tcp", Err: err}
		}
	}
	release := make(chan struct{})
	slow := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { <-release }))
	t.Cleanup(func() {
		close(release)
		slow.Close()
	})
	cases := []struct {
		name            string
		transport       http.RoundTripper
		wantUnavailable bool
	}{
		{"server closed", dial(syscall.ECONNREFUSED), true},
		{"machine off", dial(dialTimeout{}), true},
		{"connection dropped", roundTripperFunc(func(*http.Request) (*http.Response, error) { return nil, io.EOF }), true},
		{"machine went to sleep during the request", roundTripperFunc(func(*http.Request) (*http.Response, error) {
			return nil, &net.OpError{Op: "read", Net: "tcp", Err: syscall.ETIMEDOUT}
		}), true},
		{"machine off, request timeout fires before the dial timeout", &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			},
		}, true},
		{"answer takes too long", &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, "tcp", slow.Listener.Addr().String())
			},
		}, false},
	}
	var img bytes.Buffer
	require.NoError(t, jpeg.Encode(&img, image.NewGray(image.Rect(0, 0, 1, 1)), nil))

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			setOpenAIModels(t)
			previous := http.DefaultTransport
			http.DefaultTransport = tc.transport
			t.Cleanup(func() { http.DefaultTransport = previous })
			t.Setenv("OPENAI_API_KEY", "test")
			t.Setenv("OPENAI_BASE_URL", "http://studio.test/v1")
			t.Setenv("OPENAI_TIMEOUT_SECONDS", "1")
			t.Setenv("LLM_MAX_RETRIES", "1")
			t.Setenv("LLM_BACKOFF_MAX_WAIT", "1ms")
			t.Setenv("VISION_LLM_MAX_RETRIES", "0")

			model, err := createLLM()
			require.NoError(t, err)
			_, err = model.GenerateContent(context.Background(), []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
			require.Error(t, err)
			assert.Equal(t, tc.wantUnavailable, isServiceUnavailable(err), "metadata: %v", err)

			provider, err := ocr.NewProvider(ocr.Config{Provider: "llm", VisionLLMProvider: "openai", VisionLLMModel: "m", VisionLLMPrompt: "read"})
			require.NoError(t, err)
			_, err = provider.ProcessImage(context.Background(), img.Bytes(), 1)
			require.Error(t, err)
			assert.Equal(t, tc.wantUnavailable, isServiceUnavailable(err), "OCR: %v", err)
		})
	}
}

func TestCancelledOpenAIRequestIsNotAnOutage(t *testing.T) {
	setOpenAIModels(t)
	ctx, cancel := context.WithCancel(context.Background())
	previous := http.DefaultTransport
	http.DefaultTransport = roundTripperFunc(func(*http.Request) (*http.Response, error) {
		cancel()
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: context.Canceled}
	})
	t.Cleanup(func() { http.DefaultTransport = previous })
	t.Setenv("OPENAI_BASE_URL", "http://studio.test/v1")

	model, err := createLLM()
	require.NoError(t, err)
	_, err = model.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "hi")})
	require.Error(t, err)
	assert.False(t, isServiceUnavailable(err), "got: %v", err)
}
