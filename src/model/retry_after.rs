//! Parsing of the `Retry-After` header: delta-seconds or an HTTP date (RFC 9110).

use std::time::{Duration, SystemTime};

/// The wait a `Retry-After` value asks for, relative to `now`. Accepts integer seconds or
/// any of the three HTTP-date forms of RFC 9110 5.6.7 (IMF-fixdate
/// `Sun, 06 Nov 1994 08:49:37 GMT`, RFC 850 `Sunday, 06-Nov-94 08:49:37 GMT`, asctime
/// `Sun Nov  6 08:49:37 1994`); a date in the past is a zero wait. Anything else, including
/// years outside 1970..=9999, is `None`.
pub(crate) fn parse(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let now_secs = now
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let target = SystemTime::UNIX_EPOCH + Duration::from_secs(http_date_epoch(value, now_secs)?);
    Some(target.duration_since(now).unwrap_or(Duration::ZERO))
}

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Fifty years, the RFC 9110 window for reading a two-digit year.
const FIFTY_YEARS: u64 = 50 * 365 * 86_400 + 12 * 86_400;

fn month_number(name: &str) -> Option<u32> {
    Some(u32::try_from(MONTHS.iter().position(|m| *m == name)?).ok()? + 1)
}

/// Seconds since the Unix epoch for an HTTP date in any of the three forms.
fn http_date_epoch(value: &str, now_secs: u64) -> Option<u64> {
    let parts: Vec<&str> = value.split_whitespace().collect();
    let (day, month, year, time) = match parts.as_slice() {
        // IMF-fixdate
        [weekday, day, month, year, time, "GMT"] if weekday.ends_with(',') => (
            day.parse().ok()?,
            month_number(month)?,
            year.parse().ok()?,
            *time,
        ),
        // RFC 850
        [weekday, date, time, "GMT"] if weekday.ends_with(',') => {
            let mut fields = date.split('-');
            let day = fields.next()?.parse().ok()?;
            let month = month_number(fields.next()?)?;
            let short = fields.next()?;
            if fields.next().is_some() || short.len() != 2 {
                return None;
            }
            let short: i64 = short.parse().ok()?;
            let year = full_year(short, month, day, time, now_secs)?;
            (day, month, year, *time)
        }
        // asctime
        [_, month, day, time, year] => (
            day.parse().ok()?,
            month_number(month)?,
            year.parse().ok()?,
            *time,
        ),
        _ => return None,
    };
    epoch(year, month, day, time)
}

/// Resolve a two-digit year: 20yy unless that lands more than 50 years after `now`.
fn full_year(short: i64, month: u32, day: u32, time: &str, now_secs: u64) -> Option<i64> {
    let modern = 2000 + short;
    match epoch(modern, month, day, time) {
        Some(secs) if secs <= now_secs.saturating_add(FIFTY_YEARS) => Some(modern),
        _ => Some(1900 + short),
    }
}

/// Seconds since the Unix epoch, or `None` when any field is out of range.
fn epoch(year: i64, month: u32, day: u32, time: &str) -> Option<u64> {
    let mut clock = time.split(':');
    let hour: u64 = clock.next()?.parse().ok()?;
    let minute: u64 = clock.next()?.parse().ok()?;
    let second: u64 = clock.next()?.parse().ok()?;
    if clock.next().is_some() || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    if !(1970..=9999).contains(&year) {
        return None;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day == 0 || day > month_days {
        return None;
    }
    let days = u64::try_from(days_from_civil(year, month, day)).ok()?;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// Days from 1970-01-01 to the given proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let shifted_month = i64::from((month + 9) % 12);
    let day_of_year = (153 * shifted_month + 2) / 5 + i64::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
    }

    // 1994-11-06T08:49:37Z
    const RFC_EXAMPLE: u64 = 784_111_777;

    #[test]
    fn integer_seconds_parse() {
        assert_eq!(parse(" 7 ", at(0)), Some(Duration::from_secs(7)));
        assert_eq!(parse("0", at(0)), Some(Duration::ZERO));
    }

    #[test]
    fn an_imf_fixdate_is_the_distance_from_now() {
        let date = "Sun, 06 Nov 1994 08:49:37 GMT";
        assert_eq!(
            parse(date, at(RFC_EXAMPLE - 30)),
            Some(Duration::from_secs(30))
        );
        assert_eq!(parse(date, at(RFC_EXAMPLE)), Some(Duration::ZERO));
    }

    #[test]
    fn a_date_in_the_past_is_a_zero_wait() {
        let date = "Sun, 06 Nov 1994 08:49:37 GMT";
        assert_eq!(parse(date, at(RFC_EXAMPLE + 500)), Some(Duration::ZERO));
    }

    #[test]
    fn leap_days_and_far_dates_are_exact() {
        // 2024-02-29T12:00:00Z = 1709208000, 2100-01-01T00:00:00Z = 4102444800
        assert_eq!(
            parse("Thu, 29 Feb 2024 12:00:00 GMT", at(1_709_208_000 - 5)),
            Some(Duration::from_secs(5))
        );
        assert_eq!(
            parse("Fri, 01 Jan 2100 00:00:00 GMT", at(4_102_444_800 - 60)),
            Some(Duration::from_secs(60))
        );
    }

    #[test]
    fn rfc_850_dates_parse_with_a_two_digit_year_near_now() {
        let date = "Sunday, 06-Nov-94 08:49:37 GMT";
        assert_eq!(
            parse(date, at(RFC_EXAMPLE - 30)),
            Some(Duration::from_secs(30))
        );
        // 2024-02-29T12:00:00Z: "24" is 2024, not 1924
        assert_eq!(
            parse("Thursday, 29-Feb-24 12:00:00 GMT", at(1_709_208_000 - 5)),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn asctime_dates_parse_with_a_padded_day() {
        assert_eq!(
            parse("Sun Nov  6 08:49:37 1994", at(RFC_EXAMPLE - 30)),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse("Thu Feb 29 12:00:00 2024", at(1_709_208_000 - 5)),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn absurd_years_are_ignored_without_panicking() {
        for bad in [
            "Sun, 06 Nov 9223372036854775807 08:49:37 GMT",
            "Sun, 06 Nov 10000 08:49:37 GMT",
            "Sun Nov  6 08:49:37 9223372036854775807",
            "Sun, 06 Nov 99999999999999999999 08:49:37 GMT",
        ] {
            assert_eq!(parse(bad, at(0)), None, "{bad:?}");
        }
    }

    #[test]
    fn garbage_is_ignored() {
        for bad in [
            "",
            "soon",
            "-3",
            "1.5",
            "Sun, 06 Nov 1994 08:49:37",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 31 Feb 1994 08:49:37 GMT",
            "Sun, 06 Foo 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 25:49:37 GMT",
        ] {
            assert_eq!(parse(bad, at(0)), None, "{bad:?}");
        }
    }
}
