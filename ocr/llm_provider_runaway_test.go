package ocr

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/openai"
)

// scriptedVisionLLM returns one reply per call: an error or a choice.
type scriptedVisionLLM struct {
	replies   []any
	penalties []float64
}

func (s *scriptedVisionLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	var opts llms.CallOptions
	for _, o := range options {
		o(&opts)
	}
	reply := s.replies[len(s.penalties)]
	s.penalties = append(s.penalties, opts.RepetitionPenalty)
	if err, ok := reply.(error); ok {
		return nil, err
	}
	choice := reply.(llms.ContentChoice)
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{&choice}}, nil
}

func (s *scriptedVisionLLM) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("not used")
}

func answer(text string) llms.ContentChoice {
	return llms.ContentChoice{Content: text}
}

func answerWithTokens(text string, total int) llms.ContentChoice {
	return llms.ContentChoice{Content: text, GenerationInfo: map[string]any{"TotalTokens": total}}
}

func TestProcessImage_BlankPageMarker(t *testing.T) {
	for name, tc := range map[string]struct{ marker, content, want string }{
		"marker":                  {"[EMPTY]", "[EMPTY]", ""},
		"surrounding whitespace":  {"[EMPTY]", "\n [EMPTY] \n", ""},
		"lower case":              {"[EMPTY]", "[empty]", ""},
		"code fence":              {"[EMPTY]", "```\n[EMPTY]\n```", ""},
		"after reasoning":         {"[EMPTY]", "<think>Only grey bars.</think>[EMPTY]", ""},
		"part of the page's text": {"[EMPTY]", "Field A: [EMPTY]\nField B: 12", "Field A: [EMPTY]\nField B: 12"},
		"word without brackets":   {"[EMPTY]", "EMPTY", "EMPTY"},
		"custom marker":           {"<blank page>", "<blank page>", ""},
		"default when customised": {"<blank page>", "[EMPTY]", "[EMPTY]"},
		"disabled":                {"", "[EMPTY]", "[EMPTY]"},
	} {
		t.Run(name, func(t *testing.T) {
			llm := &scriptedVisionLLM{replies: []any{answer(tc.content)}}
			p := retryTestProvider(llm)
			p.blankPageMarker = tc.marker
			result, err := p.WithPrompt("per-document prompt").ProcessImage(context.Background(), testJPEG(t), 1)
			require.NoError(t, err)
			assert.Equal(t, tc.want, result.Text)
			assert.Len(t, llm.penalties, 1)
		})
	}
}

func TestProcessImage_RunawayOutput(t *testing.T) {
	t.Setenv("VISION_LLM_MAX_RETRIES", "1")
	t.Setenv("VISION_LLM_BACKOFF_MAX_WAIT", "1ms")
	repeated := answer(strings.Repeat("[?]\n", 1365))
	contextFull := answerWithTokens("Total "+strings.Repeat("0", 4088), 8192)
	abort := errors.New("prediction aborted, token repeat limit reached")
	unavailable := errors.New("API returned unexpected status code: 503")

	for name, tc := range map[string]struct {
		replies   []any
		penalty   float64
		provider  string
		penalties []float64
		wantErr   string
	}{
		"repeated line recovers":            {replies: []any{repeated, answer("ok")}, penalties: []float64{0, 1.3}},
		"full context recovers":             {replies: []any{contextFull, answer("ok")}, penalties: []float64{0, 1.3}},
		"fails when the retry runs away":    {replies: []any{repeated, contextFull}, penalties: []float64{0, 1.3}, wantErr: "filled the 8192-token context"},
		"fails when the retry is aborted":   {replies: []any{repeated, abort}, penalties: []float64{0, 1.3}, wantErr: "token repeat limit reached"},
		"fails when an abort's retry runs":  {replies: []any{abort, repeated}, penalties: []float64{0, 1.3}, wantErr: "1365 times in a row"},
		"keeps the transient retry budget":  {replies: []any{repeated, unavailable, answer("ok")}, penalties: []float64{0, 1.3, 1.3}},
		"still detected after a transient":  {replies: []any{unavailable, repeated, answer("ok")}, penalties: []float64{0, 0, 1.3}},
		"fails at once without a penalty":   {replies: []any{repeated}, penalty: -1, penalties: []float64{0}, wantErr: "1365 times in a row"},
		"fails at once on other providers":  {replies: []any{repeated}, provider: "openai", penalties: []float64{0}, wantErr: "1365 times in a row"},
		"other providers' context is their": {replies: []any{answerWithTokens("ok", 9000)}, provider: "openai", penalties: []float64{0}},
	} {
		t.Run(name, func(t *testing.T) {
			llm := &scriptedVisionLLM{replies: tc.replies}
			p := retryTestProvider(llm)
			p.provider, p.loopRepeatPenalty, p.ollamaContextLength = "ollama", 1.3, 8192
			if tc.provider != "" {
				p.provider = tc.provider
			}
			if tc.penalty < 0 {
				p.loopRepeatPenalty = 0
			}
			result, err := p.ProcessImage(context.Background(), testJPEG(t), 1)
			assert.Equal(t, tc.penalties, llm.penalties)
			if tc.wantErr != "" {
				assert.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, "ok", result.Text)
		})
	}
}

func TestRunawayReason(t *testing.T) {
	cutOff := llms.ContentChoice{StopReason: "length"}
	for name, tc := range map[string]struct {
		maxTokens, contextLength int
		choice                   llms.ContentChoice
		text                     string
		runaway                  bool
	}{
		"normal page":                     {contextLength: 8192, choice: answerWithTokens("", 2000), text: "a\nb"},
		"one token below the context":     {contextLength: 8192, choice: answerWithTokens("", 8191), text: "a\nb"},
		"context filled":                  {contextLength: 8192, choice: answerWithTokens("", 8192), text: "a\nb", runaway: true},
		"unknown context length":          {choice: answerWithTokens("", 9000), text: "a\nb"},
		"no token counts":                 {contextLength: 8192, text: "a\nb"},
		"repeats up to the limit":         {text: strings.Repeat("0,00\n", maxRepeatedLines)},
		"repeats past the limit":          {text: strings.Repeat("0,00\n", maxRepeatedLines+1), runaway: true},
		"blank lines between repeats":     {text: strings.Repeat("[?]\n\n", maxRepeatedLines+1), runaway: true},
		"loop cut off halfway a line":     {text: strings.Repeat("[?]\n", maxRepeatedLines+1) + "[", runaway: true},
		"long table followed by text":     {text: strings.Repeat("0,00\n", 500) + "Total\n0,00"},
		"many repeats, not consecutive":   {text: strings.Repeat("a\nb\n", 500)},
		"cut off":                         {choice: cutOff, text: "a\nb", runaway: true},
		"cut off at the configured limit": {maxTokens: 4096, choice: cutOff, text: "a\nb"},
		"cut off without text":            {choice: cutOff},
	} {
		t.Run(name, func(t *testing.T) {
			p := &LLMProvider{provider: "ollama", maxTokens: tc.maxTokens, ollamaContextLength: tc.contextLength}
			assert.Equal(t, tc.runaway, p.runawayReason(&tc.choice, tc.text) != "")
		})
	}
}

func TestProcessImage_OpenAICutOff(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":"first half of the page"},"finish_reason":"length"}]}`))
	}))
	defer srv.Close()
	llm, err := openai.New(openai.WithModel("test-model"), openai.WithToken("test-key"), openai.WithBaseURL(srv.URL))
	require.NoError(t, err)

	p := retryTestProvider(llm)
	_, err = p.ProcessImage(context.Background(), testJPEG(t), 1)
	assert.ErrorContains(t, err, "cut off at the model's length limit")

	p.maxTokens = 4096
	result, err := p.ProcessImage(context.Background(), testJPEG(t), 1)
	require.NoError(t, err)
	assert.Equal(t, "first half of the page", result.Text)
}

// Goes through the real Ollama client, because that is what decides which
// token counts reach the runaway check.
func TestProcessImage_OllamaContextFull(t *testing.T) {
	calls := 0
	var requests []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		request, _ := io.ReadAll(r.Body)
		requests = append(requests, string(request))
		w.Header().Set("Content-Type", "application/x-ndjson")
		body := `{"message":{"role":"assistant","content":"000000"},"done":true,"done_reason":"length","prompt_eval_count":1300,"eval_count":6892}`
		if calls > 1 {
			body = `{"message":{"role":"assistant","content":"[EMPTY]"},"done":true,"done_reason":"stop","prompt_eval_count":1300,"eval_count":4}`
		}
		_, _ = w.Write([]byte(body + "\n"))
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)

	provider, err := newLLMProvider(Config{
		VisionLLMProvider: "ollama", VisionLLMModel: "test-model", VisionLLMPrompt: "OCR this",
		OllamaContextLength: 8192, OllamaOcrLoopRepeatPenalty: 1.3,
		BlankPageMarker: DefaultBlankPageMarker,
	})
	require.NoError(t, err)
	result, err := provider.ProcessImage(context.Background(), testJPEG(t), 1)

	require.NoError(t, err)
	assert.Empty(t, result.Text)
	require.Len(t, requests, 2)
	assert.NotContains(t, requests[0], "repeat_penalty")
	assert.Contains(t, requests[1], `"repeat_penalty":1.3`)
}
