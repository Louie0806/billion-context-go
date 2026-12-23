package unit

import (
	"reflect"
	"testing"

	"billioncontext/internal/core"
)

func textMessage(id, text string, digest [2]uint64) core.CoreMessage {
	value := text
	return core.CoreMessage{
		ID:          id,
		Role:        core.RoleUser,
		ContentType: core.ContentText,
		Text:        &value,
		WireDigest:  digest,
	}
}

func TestBuildTableUsesUnitHashCache(t *testing.T) {
	messages := []core.CoreMessage{
		textMessage("a", "hello   world", [2]uint64{1, 2}),
		textMessage("b", "second message", [2]uint64{3, 4}),
		textMessage("a", "hello   world", [2]uint64{1, 2}),
	}
	first, err := BuildTable(messages)
	if err != nil {
		t.Fatal(err)
	}
	key, ok := first.UnitKey(0)
	if !ok {
		t.Fatal("wire digests should yield a unit cache key")
	}
	unitHashCache.mu.Lock()
	if len(unitHashCache.entries) == 0 {
		unitHashCache.mu.Unlock()
		t.Fatal("BuildTable did not populate the unit hash cache")
	}
	unitHashCache.mu.Unlock()
	second, err := BuildTable(messages)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first.IDs, second.IDs) || !reflect.DeepEqual(first.LegacyIDs, second.LegacyIDs) {
		t.Fatal("cached unit hashes changed")
	}
	if gotKey, _ := second.UnitKey(0); gotKey != key {
		t.Fatal("unit cache key changed")
	}

	// Clear the cache and verify the cached path matches recomputation exactly.
	unitHashCache.mu.Lock()
	unitHashCache.entries = make(map[[32]byte]unitHashEntry)
	unitHashCache.mu.Unlock()
	fresh, err := BuildTable(messages)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first.IDs, fresh.IDs) || !reflect.DeepEqual(first.LegacyIDs, fresh.LegacyIDs) {
		t.Fatal("cached unit hashes differ from fresh computation")
	}

	// A changed digest must miss the cache and produce the new unit identity.
	changed := append([]core.CoreMessage(nil), messages...)
	changed[0] = textMessage("a2", "different message", [2]uint64{5, 6})
	changedTable, err := BuildTable(changed)
	if err != nil {
		t.Fatal(err)
	}
	if changedTable.IDs[0] == first.IDs[0] {
		t.Fatal("changed wire message reused stale unit hash")
	}
}

func TestBuildTableCacheSkipsMessagesWithoutDigest(t *testing.T) {
	messages := []core.CoreMessage{textMessage("a", "hello", [2]uint64{})}
	table, err := BuildTable(messages)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := table.UnitKey(0); ok {
		t.Fatal("unit without a wire digest must not advertise a cache key")
	}
	if table.IDs[0] == "" {
		t.Fatal("missing digest still needs a unit hash")
	}
}
