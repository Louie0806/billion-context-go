package tokenize

import "testing"

func TestDefaultCountTokensFittedRatio(t *testing.T) {
	cases := []struct {
		text string
		want int
	}{
		{"", 0},
		{"1234", 2},
		{"123456", 3},
		{"你好", 2},
		{"abcd你好", 4},
	}
	for _, tc := range cases {
		if got := DefaultCountTokens(tc.text); got != tc.want {
			t.Fatalf("DefaultCountTokens(%q) = %d, want %d", tc.text, got, tc.want)
		}
	}
}
