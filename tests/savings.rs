//! `Usage::cost` against hand-worked numbers.

use tati::message::{TokenPrice, Usage};

fn usage(input_tokens: u64, output_tokens: u64, cached_tokens: u64) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        cached_tokens,
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} != {b}");
}

#[test]
fn input_and_output_are_priced_per_million() {
    let price = TokenPrice::new(3.0, 15.0).unwrap();
    close(usage(2_000_000, 500_000, 0).cost(&price), 13.5);
    close(usage(1_000, 100, 0).cost(&price), 0.0045);
    close(Usage::default().cost(&price), 0.0);
}

#[test]
fn cached_input_is_charged_once_at_its_own_price() {
    let full = TokenPrice::new(4.0, 0.0).unwrap();
    let discounted = full.cached_input(1.0).unwrap();
    let used = usage(1_000_000, 0, 250_000);
    close(used.cost(&full), 4.0);
    close(used.cost(&discounted), 3.25);
}

#[test]
fn a_cached_count_above_the_input_count_is_capped() {
    let price = TokenPrice::new(4.0, 0.0)
        .unwrap()
        .cached_input(1.0)
        .unwrap();
    close(usage(1_000_000, 0, 9_000_000).cost(&price), 1.0);
}

#[test]
fn a_sum_of_runs_costs_the_sum() {
    let price = TokenPrice::new(1.0, 2.0).unwrap();
    let (a, b) = (usage(10, 20, 5), usage(30, 40, 0));
    close((a + b).cost(&price), a.cost(&price) + b.cost(&price));
    assert!(usage(u64::MAX, u64::MAX, 0).cost(&price).is_finite());
}

#[test]
fn negative_and_non_finite_prices_are_refused() {
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(TokenPrice::new(bad, 1.0).is_err());
        assert!(TokenPrice::new(1.0, bad).is_err());
        assert!(
            TokenPrice::new(1.0, 1.0)
                .unwrap()
                .cached_input(bad)
                .is_err()
        );
    }
    assert!(TokenPrice::new(0.0, 0.0).is_ok());
}
