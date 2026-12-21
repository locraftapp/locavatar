use std::time::Duration;
use tokio::{
    sync::mpsc,
    time::{self, Interval, MissedTickBehavior},
};

pub(crate) fn idle_clock(period: Duration) -> Interval {
    let mut clock = time::interval(period);
    // Idle is a lossy visual feed. Replaying overdue ticks only creates
    // higher transport load and frames the canvas will never present.
    clock.set_missed_tick_behavior(MissedTickBehavior::Delay);
    clock
}

pub(crate) fn try_idle_slot<T>(tx: &mpsc::Sender<T>) -> Option<mpsc::Permit<'_, T>> {
    // One idle producer per connection: keep at most one pending in the
    // shared channel, in addition to a WebSocket send already in flight.
    // Reliable status/speech producers retain the full queue and backpressure.
    if tx.capacity() != tx.max_capacity() {
        return None;
    }
    tx.try_reserve().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn idle_clock_sends_no_catch_up_burst_after_stall() {
        let period = Duration::from_micros(41_666);
        let mut ticker = idle_clock(period);
        ticker.tick().await;
        // A busy UI/transport hid four normal tick deadlines.
        time::advance(period * 4 + Duration::from_millis(1)).await;
        ticker.tick().await;
        let resumed = time::Instant::now();
        assert!(
            time::timeout(period / 2, ticker.tick()).await.is_err(),
            "resumption emitted two RGB pictures before the next nominal frame"
        );
        ticker.tick().await;
        assert!(resumed.elapsed() >= period - Duration::from_millis(1));
    }

    #[tokio::test]
    async fn an_idle_producer_cannot_fill_the_shared_control_and_audio_queue() {
        let (tx, mut rx) = mpsc::channel(64);
        try_idle_slot(&tx).expect("open socket").send("idle 1");
        for _ in 0..30 {
            assert!(try_idle_slot(&tx).is_none(), "queued an obsolete idle frame");
        }
        // The reliable traffic still goes through immediately; idle does
        // not wait for capacity or risk getting in front of a queued reply.
        tx.try_send("speaking").unwrap();
        assert_eq!(rx.recv().await, Some("idle 1"));
        assert!(try_idle_slot(&tx).is_none());
        assert_eq!(rx.recv().await, Some("speaking"));
        try_idle_slot(&tx).expect("drained socket").send("idle 2");
        assert_eq!(rx.recv().await, Some("idle 2"));
        drop(rx);
        assert!(try_idle_slot(&tx).is_none());
    }
}
