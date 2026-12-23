//! Small string helpers shared across the workspace.

/// Truncate `s` to at most `max_bytes`, snapping the cut down to the nearest
/// UTF-8 character boundary so a multi-byte character is never split.
///
/// Byte-index slicing like `&s[..s.len().min(n)]` panics when byte `n` lands in
/// the middle of a multi-byte character (Cyrillic, CJK, emoji, accents). This
/// returns a valid `&str` in every case, at the cost of up to three fewer bytes.
pub fn truncate_on_char_boundary(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Split `s` into consecutive windows of at most `max_bytes`, losing nothing:
/// the windows joined give `s` back. Cuts fall on a line break, else on a
/// space, in the second half of the window when there is one, and never inside
/// a character. A character wider than `max_bytes` gets its own window.
pub fn split_windows(s: &str, max_bytes: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s;
    while rest.len() > max_bytes.max(1) {
        let fits = truncate_on_char_boundary(rest, max_bytes.max(1));
        let end = [fits.rfind('\n'), fits.rfind(' ')]
            .into_iter()
            .flatten()
            .map(|i| i + 1)
            .find(|end| *end * 2 >= fits.len() && *end > 0)
            .unwrap_or(fits.len());
        let end = if end == 0 {
            rest.chars().next().map_or(rest.len(), char::len_utf8)
        } else {
            end
        };
        let (window, tail) = rest.split_at(end);
        out.push(window);
        rest = tail;
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_lose_nothing_and_respect_the_limit() {
        let text = "one two three\nfour five six\nПривет мир, 你好\n".repeat(20);
        for max in [3, 7, 40, 200, 10_000] {
            let parts = split_windows(&text, max);
            assert_eq!(parts.concat(), text, "max {max}");
            assert!(parts.iter().all(|p| p.len() <= max), "max {max}");
        }
        assert!(split_windows("", 5).is_empty());
        assert_eq!(split_windows("你好", 1), vec!["你", "好"]);
    }

    #[test]
    fn ascii_truncates_exactly() {
        assert_eq!(truncate_on_char_boundary("hello world", 5), "hello");
    }

    #[test]
    fn short_strings_pass_through() {
        assert_eq!(truncate_on_char_boundary("hi", 100), "hi");
        assert_eq!(truncate_on_char_boundary("", 5), "");
    }

    #[test]
    fn never_splits_a_multibyte_char() {
        // Each Cyrillic char is 2 bytes; boundaries fall on even byte offsets.
        // Naive `&s[..5]` would panic; we snap down to 4.
        let s = "Привет";
        let out = truncate_on_char_boundary(s, 5);
        assert_eq!(out, "Пр");
        assert!(s.starts_with(out));
    }

    #[test]
    fn handles_emoji_boundaries() {
        // 'a'(1) + emoji(4) + 'b'(1) = 6 bytes; boundaries at 0,1,5,6.
        let s = "a😀b";
        assert_eq!(truncate_on_char_boundary(s, 1), "a");
        assert_eq!(truncate_on_char_boundary(s, 3), "a"); // mid-emoji -> snap to 1
        assert_eq!(truncate_on_char_boundary(s, 5), "a😀");
        assert_eq!(truncate_on_char_boundary(s, 6), "a😀b");
    }

    #[test]
    fn cjk_at_a_splitting_offset_does_not_panic() {
        // Each CJK char is 3 bytes; a 500-byte cut lands mid-char two times in
        // three. This is the exact prod case behind the enrichment fix.
        let s = "记忆".repeat(400); // 2400 bytes, boundaries every 3
        let out = truncate_on_char_boundary(&s, 500);
        assert!(out.len() <= 500);
        assert!(s.starts_with(out));
        assert!(s.is_char_boundary(out.len()));
    }
}
