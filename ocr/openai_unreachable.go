package ocr

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync/atomic"
	"syscall"
)

const unreachableMessage = "cannot reach the server"

// unreachableTransport answers with a 503 when the server cannot be reached.
// langchaingo's OpenAI client replaces connection errors with generic text in
// which a server that is off looks the same as a page that takes too long. An
// HTTP status gets through, so the outage is not held against the document.
type unreachableTransport struct {
	base http.RoundTripper
}

func (t *unreachableTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	var connected atomic.Bool
	trace := &httptrace.ClientTrace{
		GetConn: func(string) { connected.Store(false) },
		GotConn: func(httptrace.GotConnInfo) { connected.Store(true) },
	}
	resp, err := t.base.RoundTrip(req.WithContext(httptrace.WithClientTrace(req.Context(), trace)))
	if err == nil || errors.Is(req.Context().Err(), context.Canceled) {
		return resp, err
	}
	// A request timeout shorter than the dial timeout hides the dial error.
	// http.Client signals it in two ways at once, so either error can win.
	timedOut := errors.Is(err, context.DeadlineExceeded) || strings.HasPrefix(err.Error(), "net/http: request canceled")
	if !(timedOut && !connected.Load()) && !isConnectionError(err) {
		return resp, err
	}
	body, marshalErr := json.Marshal(map[string]any{"error": map[string]string{"message": unreachableMessage + ": " + err.Error()}})
	if marshalErr != nil {
		return nil, err
	}
	return &http.Response{
		Status:        "503 Service Unavailable",
		StatusCode:    http.StatusServiceUnavailable,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        http.Header{"Content-Type": []string{"application/json"}},
		Body:          io.NopCloser(strings.NewReader(string(body))),
		ContentLength: int64(len(body)),
		Request:       req,
	}, nil
}

func isConnectionError(err error) bool {
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	for _, target := range []error{
		syscall.ECONNREFUSED, syscall.ECONNRESET, syscall.EPIPE, syscall.EHOSTUNREACH, syscall.ENETUNREACH,
		syscall.ETIMEDOUT, // TCP keepalive gave up: the machine went away during the request
		io.EOF, io.ErrUnexpectedEOF,
	} {
		if errors.Is(err, target) {
			return true
		}
	}
	return strings.Contains(err.Error(), "TLS handshake timeout")
}
