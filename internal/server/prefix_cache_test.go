package server

import (
	"reflect"
	"testing"

	"billioncontext/internal/core"
	"billioncontext/internal/imgtokens"
	"billioncontext/internal/jsonkit"
	"billioncontext/internal/wire/openai"
)

func testOpenAIServer() *Server {
	return &Server{
		flatStore:    newFlatStore(nil, func(string, ...any) {}),
		logf:         func(string, ...any) {},
		imageBilling: imgtokens.BillingAuto,
		prefixCache:  newPrefixCache(),
	}
}

func decodeOpenAIBody(t *testing.T, body string) *openai.OpenAIRequestBody {
	t.Helper()
	req, _, err := openai.DecodeRequest([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return req
}

func freshCoreForTest(req *openai.OpenAIRequestBody) []core.CoreMessage {
	conv := openai.NewCoreConverter()
	msgs := conv.ConvertRange(req, 0)
	digests, ok := rawDigestsFor(req)
	if ok {
		assignWireDigests(msgs, digests)
		for i := range msgs {
			msgs[i] = cloneRawSidecars(msgs[i])
		}
	}
	return msgs
}

func TestOpenAIPrefixCacheAppendMatchesFull(t *testing.T) {
	s := testOpenAIServer()
	body1 := `{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]}`
	req1 := decodeOpenAIBody(t, body1)
	conv1 := s.convertOpenAIRequest("scope", req1)
	if conv1.cacheHit {
		t.Fatal("first request unexpectedly hit cache")
	}
	if turn := s.prepareFlatTurn("scope", "dsh", conv1.flat.Msgs); turn == nil || turn.Flat == nil {
		t.Fatal("first request did not prepare")
	}
	s.cacheOpenAIRequest("scope", conv1)

	body2 := `{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hello"},{"role":"assistant","content":"hi"},{"role":"user","content":"next"}]}`
	req2 := decodeOpenAIBody(t, body2)
	conv2 := s.convertOpenAIRequest("scope", req2)
	if !conv2.cacheHit {
		t.Fatal("appended request did not hit the prefix cache")
	}
	full := freshCoreForTest(req2)
	if !reflect.DeepEqual(conv2.flat.Msgs, full) {
		t.Fatal("cached prefix conversion differs from full conversion")
	}
	turnCached := s.prepareFlatTurnCached("scope", "dsh", conv2.flat.Msgs)
	fullServer := testOpenAIServer()
	turnFull := fullServer.prepareFlatTurn("scope", "dsh", full)
	if turnCached == nil || turnFull == nil {
		t.Fatal("prepare returned nil")
	}
	if turnCached.SourceTokens != turnFull.SourceTokens || turnCached.TokenCount != turnFull.TokenCount {
		t.Fatalf("cached tokens %d/%d differ from full %d/%d", turnCached.SourceTokens, turnCached.TokenCount, turnFull.SourceTokens, turnFull.TokenCount)
	}
	if !reflect.DeepEqual(turnCached.Messages, turnFull.Messages) {
		t.Fatal("cached rendered view differs from full render")
	}
}

func TestOpenAIPrefixCacheFallsBackOnChangedPrefix(t *testing.T) {
	s := testOpenAIServer()
	req1 := decodeOpenAIBody(t, `{"model":"m","messages":[{"role":"user","content":"hello"}]}`)
	conv1 := s.convertOpenAIRequest("scope", req1)
	s.prepareFlatTurn("scope", "dsh", conv1.flat.Msgs)
	s.cacheOpenAIRequest("scope", conv1)

	req2 := decodeOpenAIBody(t, `{"model":"m","messages":[{"role":"user","content":"changed"},{"role":"assistant","content":"hi"}]}`)
	conv2 := s.convertOpenAIRequest("scope", req2)
	if conv2.cacheHit {
		t.Fatal("changed prefix must not hit the cache")
	}
	full := freshCoreForTest(req2)
	if !reflect.DeepEqual(conv2.flat.Msgs, full) {
		t.Fatal("fallback conversion differs from full conversion")
	}
}

func TestPrefixCacheEvictsLeastRecentlyUsed(t *testing.T) {
	cache := newPrefixCache()
	snapshot := func() *prefixSnapshot {
		return &prefixSnapshot{rawCount: 1, rawDigests: []rawDigest{{1, 1}}}
	}
	for _, scope := range []string{"a", "b", "c", "d", "e"} {
		cache.put(scope, snapshot())
	}
	// Touch "a" so "b" becomes the least recently used entry.
	if cache.match("a", []rawDigest{{1, 1}}) == nil {
		t.Fatal("expected a cache hit for scope a")
	}
	cache.put("f", snapshot())
	if len(cache.entries) != prefixCacheMaxEntries {
		t.Fatalf("cache size = %d, want %d", len(cache.entries), prefixCacheMaxEntries)
	}
	if _, ok := cache.entries["b"]; ok {
		t.Fatal("least recently used scope b was not evicted")
	}
	if _, ok := cache.entries["a"]; !ok {
		t.Fatal("recently used scope a was evicted")
	}
	if _, ok := cache.entries["f"]; !ok {
		t.Fatal("new scope f was not cached")
	}
}

func TestCloneRawSidecarsDetachesBodyBuffer(t *testing.T) {
	original := core.CoreMessage{RenderHints: core.RenderHints{
		RawOpenaiContent:      jsonkit.RawMessage(`{"type":"image_url"}`),
		RawOpenaiContentParts: []jsonkit.RawMessage{jsonkit.RawMessage("part-1")},
	}}
	cloned := cloneRawSidecars(original)
	original.RawOpenaiContent[0] = 'X'
	original.RawOpenaiContentParts[0][0] = 'X'
	if string(cloned.RawOpenaiContent) != `{"type":"image_url"}` {
		t.Fatal("cloned RawOpenaiContent aliases the request body")
	}
	if string(cloned.RawOpenaiContentParts[0]) != "part-1" {
		t.Fatal("cloned RawOpenaiContentParts aliases the request body")
	}
}
