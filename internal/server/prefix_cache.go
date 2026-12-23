package server

import (
	"hash/maphash"
	"sync"

	"billioncontext/internal/core"
	"billioncontext/internal/jsonkit"
	"billioncontext/internal/wire/openai"
)

const prefixCacheMaxEntries = 5

type rawDigest [2]uint64

var prefixDigestSeeds = [2]maphash.Seed{maphash.MakeSeed(), maphash.MakeSeed()}

func digestRawMessage(raw []byte) rawDigest {
	return rawDigest{
		maphash.Bytes(prefixDigestSeeds[0], raw),
		maphash.Bytes(prefixDigestSeeds[1], raw),
	}
}

type prefixSnapshot struct {
	rawCount   int
	rawDigests []rawDigest
	core       []core.CoreMessage
	converter  *openai.CoreConverter
	lastUsed   uint64
}

type prefixCache struct {
	mu      sync.Mutex
	entries map[string]*prefixSnapshot
	clock   uint64
}

func newPrefixCache() *prefixCache {
	return &prefixCache{entries: make(map[string]*prefixSnapshot, prefixCacheMaxEntries)}
}

// match returns the cached snapshot whose complete prefix equals the incoming
// raw message digests, if any. The returned snapshot is immutable apart from
// its LRU stamp, which is only touched under the cache lock.
func (c *prefixCache) match(scope string, digests []rawDigest) *prefixSnapshot {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	entry := c.entries[scope]
	if entry == nil || entry.rawCount <= 0 || len(digests) < entry.rawCount {
		return nil
	}
	for i := 0; i < entry.rawCount; i++ {
		if entry.rawDigests[i] != digests[i] {
			return nil
		}
	}
	c.clock++
	entry.lastUsed = c.clock
	return entry
}

func (c *prefixCache) put(scope string, snapshot *prefixSnapshot) {
	if c == nil || snapshot == nil || snapshot.rawCount <= 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clock++
	snapshot.lastUsed = c.clock
	c.entries[scope] = snapshot
	for len(c.entries) > prefixCacheMaxEntries {
		var oldestScope string
		var oldest uint64
		for name, entry := range c.entries {
			if oldestScope == "" || entry.lastUsed < oldest {
				oldestScope = name
				oldest = entry.lastUsed
			}
		}
		if oldestScope == "" {
			break
		}
		delete(c.entries, oldestScope)
	}
}

func rawDigestsFor(req *openai.OpenAIRequestBody) ([]rawDigest, bool) {
	digests := make([]rawDigest, len(req.Messages))
	for i := range req.Messages {
		raw := req.Messages[i].Raw
		if len(raw) == 0 {
			return nil, false
		}
		digests[i] = digestRawMessage(raw)
	}
	return digests, true
}

func assignWireDigests(messages []core.CoreMessage, digests []rawDigest) {
	for i := range messages {
		idx := messages[i].WireIndex
		if idx == nil || *idx < 0 || *idx >= len(digests) {
			messages[i].WireDigest = [2]uint64{}
			continue
		}
		messages[i].WireDigest = [2]uint64(digests[*idx])
	}
}

func cloneRawBytes(raw jsonkit.RawMessage) jsonkit.RawMessage {
	if len(raw) == 0 {
		return raw
	}
	return append(jsonkit.RawMessage(nil), raw...)
}

// cloneRawSidecars detaches raw JSON slices that otherwise alias the request
// body buffer (which is returned to its pool after the request).
func cloneRawSidecars(message core.CoreMessage) core.CoreMessage {
	message.RawUnchangedBlock = cloneRawBytes(message.RawUnchangedBlock)
	message.RawAnthropicBlock = cloneRawBytes(message.RawAnthropicBlock)
	message.RawAnthropicMessage = cloneRawBytes(message.RawAnthropicMessage)
	message.RawOpenaiContent = cloneRawBytes(message.RawOpenaiContent)
	message.RawResponsesItem = cloneRawBytes(message.RawResponsesItem)
	if len(message.RawOpenaiContentParts) > 0 {
		parts := make([]jsonkit.RawMessage, len(message.RawOpenaiContentParts))
		for i, part := range message.RawOpenaiContentParts {
			parts[i] = cloneRawBytes(part)
		}
		message.RawOpenaiContentParts = parts
	}
	if len(message.RawGoogleParts) > 0 {
		parts := make([]jsonkit.RawMessage, len(message.RawGoogleParts))
		for i, part := range message.RawGoogleParts {
			parts[i] = cloneRawBytes(part)
		}
		message.RawGoogleParts = parts
	}
	return message
}

type openAIConversion struct {
	flat       openai.Flat
	converter  *openai.CoreConverter
	rawDigests []rawDigest
	cacheable  bool
	cacheHit   bool
}

func (s *Server) convertOpenAIRequest(scope string, req *openai.OpenAIRequestBody) *openAIConversion {
	digests, cacheable := rawDigestsFor(req)
	var snapshot *prefixSnapshot
	if s.prefixCache != nil && cacheable {
		snapshot = s.prefixCache.match(scope, digests)
	}
	if snapshot != nil {
		converter := snapshot.converter.Clone()
		tail := converter.ConvertRange(req, snapshot.rawCount)
		assignWireDigests(tail, digests)
		for i := range tail {
			tail[i] = cloneRawSidecars(tail[i])
		}
		core := make([]core.CoreMessage, 0, len(snapshot.core)+len(tail))
		core = append(core, snapshot.core...)
		core = append(core, tail...)
		return &openAIConversion{
			flat:       openai.Flat{Msgs: core, SystemText: converter.SystemText()},
			converter:  converter,
			rawDigests: digests,
			cacheable:  cacheable,
			cacheHit:   true,
		}
	}
	converter := openai.NewCoreConverter()
	messages := converter.ConvertRange(req, 0)
	if cacheable {
		assignWireDigests(messages, digests)
		for i := range messages {
			messages[i] = cloneRawSidecars(messages[i])
		}
	}
	return &openAIConversion{
		flat:       openai.Flat{Msgs: messages, SystemText: converter.SystemText()},
		converter:  converter,
		rawDigests: digests,
		cacheable:  cacheable,
	}
}

func (s *Server) cacheOpenAIRequest(scope string, conversion *openAIConversion) {
	if s.prefixCache == nil || conversion == nil || !conversion.cacheable || len(conversion.rawDigests) == 0 {
		return
	}
	if conversion.converter == nil || len(conversion.flat.Msgs) == 0 {
		return
	}
	s.prefixCache.put(scope, &prefixSnapshot{
		rawCount:   len(conversion.rawDigests),
		rawDigests: conversion.rawDigests,
		core:       conversion.flat.Msgs,
		converter:  conversion.converter,
	})
}
