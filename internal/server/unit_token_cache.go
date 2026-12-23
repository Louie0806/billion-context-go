package server

import (
	"sync"

	"billioncontext/internal/core"
	"billioncontext/internal/unit"
)

const unitTokenCacheMaxEntries = 100000

type unitTokenCacheKey struct {
	unitKey  [32]byte
	billing  string
	imageCap int
}

var unitTokenCache = struct {
	mu      sync.RWMutex
	entries map[unitTokenCacheKey]int
}{entries: make(map[unitTokenCacheKey]int)}

func lookupUnitTokens(key unitTokenCacheKey) (int, bool) {
	unitTokenCache.mu.RLock()
	tokens, ok := unitTokenCache.entries[key]
	unitTokenCache.mu.RUnlock()
	return tokens, ok
}

func storeUnitTokens(key unitTokenCacheKey, tokens int) {
	unitTokenCache.mu.Lock()
	if len(unitTokenCache.entries) >= unitTokenCacheMaxEntries {
		for existing := range unitTokenCache.entries {
			delete(unitTokenCache.entries, existing)
			break
		}
	}
	unitTokenCache.entries[key] = tokens
	unitTokenCache.mu.Unlock()
}

// cachedUnitTokens reuses a unit's token estimate across requests when its
// source messages carry wire digests and all inputs (billing/image cap) match.
func cachedUnitTokens(source []core.CoreMessage, table unit.Table, unitIndex int, billing string, imageCap int) int {
	if key, ok := table.UnitKey(unitIndex); ok {
		entryKey := unitTokenCacheKey{unitKey: key, billing: billing, imageCap: imageCap}
		if tokens, hit := lookupUnitTokens(entryKey); hit {
			return tokens
		}
		tokens := 0
		for _, at := range table.Messages(unitIndex) {
			if at < 0 || at >= len(source) {
				continue
			}
			tokens += unitMessageTokens(source[at], billing, imageCap)
		}
		storeUnitTokens(entryKey, tokens)
		return tokens
	}
	tokens := 0
	for _, at := range table.Messages(unitIndex) {
		if at < 0 || at >= len(source) {
			continue
		}
		tokens += unitMessageTokens(source[at], billing, imageCap)
	}
	return tokens
}
