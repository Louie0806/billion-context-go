package unit

import (
	"crypto/sha256"
	"encoding/binary"
	"sync"

	"billioncontext/internal/core"
)

const unitHashCacheMaxEntries = 100000

type unitHashEntry struct {
	id       string
	legacyID string
}

var unitHashCache = struct {
	mu      sync.RWMutex
	entries map[[32]byte]unitHashEntry
}{entries: make(map[[32]byte]unitHashEntry)}

// unitHashKey identifies one unit's identity hash inputs by the ordered raw
// wire digests of its source messages. A unit hash depends only on those
// source messages and the unit kind/placeholder shape, so unchanged units can
// reuse their canonical and legacy identities without re-canonicalizing text.
func unitHashKey(unit Unit, sources []int, messages []core.CoreMessage) ([32]byte, bool) {
	if len(sources) == 0 {
		return [32]byte{}, false
	}
	var header [6]byte
	if unit.Kind == KindTool {
		header[0] = 1
	} else if unit.Message.ID == "unit_placeholder" {
		header[1] = 1
	}
	binary.BigEndian.PutUint32(header[2:], uint32(len(sources)))
	h := sha256.New()
	h.Write(header[:])
	var digestBytes [16]byte
	for _, at := range sources {
		if at < 0 || at >= len(messages) {
			return [32]byte{}, false
		}
		digest := messages[at].WireDigest
		if digest[0] == 0 && digest[1] == 0 {
			return [32]byte{}, false
		}
		binary.LittleEndian.PutUint64(digestBytes[0:8], digest[0])
		binary.LittleEndian.PutUint64(digestBytes[8:16], digest[1])
		h.Write(digestBytes[:])
	}
	var key [32]byte
	copy(key[:], h.Sum(nil))
	return key, true
}

func lookupUnitHash(key [32]byte) (unitHashEntry, bool) {
	unitHashCache.mu.RLock()
	entry, ok := unitHashCache.entries[key]
	unitHashCache.mu.RUnlock()
	return entry, ok
}

func storeUnitHash(key [32]byte, entry unitHashEntry) {
	unitHashCache.mu.Lock()
	if len(unitHashCache.entries) >= unitHashCacheMaxEntries {
		for existing := range unitHashCache.entries {
			delete(unitHashCache.entries, existing)
			break
		}
	}
	unitHashCache.entries[key] = entry
	unitHashCache.mu.Unlock()
}
