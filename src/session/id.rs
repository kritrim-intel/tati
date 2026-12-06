//! Validated session ids.

use std::fmt;
use std::str::FromStr;

use super::SessionError;

const MAX_LEN: usize = 128;

/// A session id that is safe to use as a file name: 1 to 128 characters from
/// `A-Z a-z 0-9 - _ .`, not starting with a dot. Path separators, `..` prefixes and control
/// characters cannot occur, so an id never escapes a store's directory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionId(String);

impl SessionId {
    /// Validate and wrap an id.
    pub fn new(id: impl Into<String>) -> Result<Self, SessionError> {
        let id = id.into();
        let reason = if id.is_empty() {
            Some("must not be empty")
        } else if id.len() > MAX_LEN {
            Some("must be at most 128 characters")
        } else if id.starts_with('.') {
            Some("must not start with a dot")
        } else if !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            Some("may contain only letters, digits, '-', '_' and '.'")
        } else {
            None
        };
        match reason {
            Some(reason) => Err(SessionError::InvalidId { id, reason }),
            None => Ok(Self(id)),
        }
    }

    /// The id as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for SessionId {
    type Err = SessionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl AsRef<str> for SessionId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_plain_ids() {
        for id in ["a", "user-42", "Chat_2026.05.01", &"x".repeat(128)] {
            assert_eq!(SessionId::new(id).unwrap().as_str(), id);
        }
    }

    #[test]
    fn rejects_unsafe_ids() {
        let long = "x".repeat(129);
        for id in [
            "",
            "..",
            "../x",
            ".hidden",
            "a/b",
            "a\\b",
            "a\0b",
            "a b",
            "é",
            "C:x",
            long.as_str(),
        ] {
            assert!(
                matches!(SessionId::new(id), Err(SessionError::InvalidId { .. })),
                "{id:?} was accepted"
            );
        }
    }
}
