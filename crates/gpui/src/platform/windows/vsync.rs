use std::{
    sync::LazyLock,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use util::ResultExt;
use windows::Win32::{
    Foundation::HWND,
    Graphics::Dwm::{DWM_TIMING_INFO, DwmFlush, DwmGetCompositionTimingInfo},
    System::Performance::QueryPerformanceFrequency,
};

/// Paused vsync: the VSyncProvider thread stops invalidating windows and sleeps until
/// resumed (Quiet: an idle-frozen app must not wake 60 times a second).
static VSYNC_PAUSED: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// Pause or resume the vsync-driven redraw of every window. While paused, windows only
/// repaint when the system invalidates them (WM_PAINT from resizing, uncovering, etc.);
/// resume (pass false) before any content change must reach the screen.
pub fn set_vsync_paused(paused: bool) {
    let (lock, wake) = &VSYNC_PAUSED;
    if let Ok(mut current) = lock.lock()
        && *current != paused
    {
        *current = paused;
        if !paused {
            wake.notify_all();
        }
    }
    if !paused {
        // A window may have been dirtied while paused and its paint dropped by a closed
        // gate; resuming must draw it without waiting for the next change.
        request_vsync();
    }
}

/// Whether the vsync-driven redraw is paused right now.
pub(crate) fn vsync_paused() -> bool {
    VSYNC_PAUSED.0.lock().map(|paused| *paused).unwrap_or(false)
}

/// Block the calling (VSyncProvider) thread while vsync is paused.
pub(crate) fn wait_while_vsync_paused() {
    let (lock, wake) = &VSYNC_PAUSED;
    if let Ok(mut paused) = lock.lock() {
        while *paused {
            match wake.wait(paused) {
                Ok(next) => paused = next,
                Err(_) => return,
            }
        }
    }
}

/// Whether a window asked for a frame since the vsync thread last redrew the windows.
/// Quiet: without a request the thread sleeps instead of waking every window 60 times a
/// second; a window that becomes dirty or wants a next-frame callback asks for one.
struct FrameDemand {
    requested: std::sync::Mutex<bool>,
    wake: std::sync::Condvar,
}

impl FrameDemand {
    const fn new() -> Self {
        Self {
            requested: std::sync::Mutex::new(true),
            wake: std::sync::Condvar::new(),
        }
    }

    fn request(&self) {
        if let Ok(mut requested) = self.requested.lock()
            && !*requested
        {
            *requested = true;
            self.wake.notify_all();
        }
    }

    /// Wait up to `timeout` for a request; whether one is pending.
    fn wait(&self, timeout: Duration) -> bool {
        let Ok(requested) = self.requested.lock() else {
            return true;
        };
        match self
            .wake
            .wait_timeout_while(requested, timeout, |requested| !*requested)
        {
            Ok((requested, _)) => *requested,
            Err(_) => true,
        }
    }

    fn take(&self) {
        if let Ok(mut requested) = self.requested.lock() {
            *requested = false;
        }
    }
}

static VSYNC_DEMAND: FrameDemand = FrameDemand::new();

#[cfg(test)]
thread_local! {
    /// Requests made on this thread, so a test can see that a call site asks for a frame.
    static REQUESTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Requests made on the calling thread so far.
#[cfg(test)]
pub(crate) fn vsync_requests_on_this_thread() -> u32 {
    REQUESTS.with(std::cell::Cell::get)
}

/// Ask the vsync thread to redraw the windows at the next vsync.
pub(crate) fn request_vsync() {
    #[cfg(test)]
    REQUESTS.with(|requests| requests.set(requests.get() + 1));
    VSYNC_DEMAND.request();
}

/// Block the calling (VSyncProvider) thread until a window asks for a frame, at most
/// `timeout`; whether one is pending.
pub(crate) fn wait_for_vsync_demand(timeout: Duration) -> bool {
    VSYNC_DEMAND.wait(timeout)
}

/// Consume the request right before the windows are invalidated; a request made after
/// this point is served by the next vsync.
pub(crate) fn take_vsync_demand() {
    VSYNC_DEMAND.take();
}

static QPC_TICKS_PER_SECOND: LazyLock<u64> = LazyLock::new(|| {
    let mut frequency = 0;
    // On systems that run Windows XP or later, the function will always succeed and
    // will thus never return zero.
    unsafe { QueryPerformanceFrequency(&mut frequency).unwrap() };
    frequency as u64
});

const VSYNC_INTERVAL_THRESHOLD: Duration = Duration::from_millis(1);
const DEFAULT_VSYNC_INTERVAL: Duration = Duration::from_micros(16_666); // ~60Hz

pub(crate) struct VSyncProvider {
    interval: Duration,
    f: Box<dyn Fn() -> bool>,
}

impl VSyncProvider {
    pub(crate) fn new() -> Self {
        let interval = get_dwm_interval()
            .context("Failed to get DWM interval")
            .log_err()
            .unwrap_or(DEFAULT_VSYNC_INTERVAL);
        let f = Box::new(|| unsafe { DwmFlush().is_ok() });
        Self { interval, f }
    }

    /// The display's refresh interval when the provider was made. Quiet: it only tells
    /// whether two frames follow each other closely; the frames themselves are paced by
    /// `wait_for_vsync`, which follows the compositor.
    pub(crate) fn interval(&self) -> Duration {
        self.interval
    }

    pub(crate) fn wait_for_vsync(&self) {
        let vsync_start = Instant::now();
        let wait_succeeded = (self.f)();
        let elapsed = vsync_start.elapsed();
        // DwmFlush and DCompositionWaitForCompositorClock returns very early
        // instead of waiting until vblank when the monitor goes to sleep or is
        // unplugged (nothing to present due to desktop occlusion). We use 1ms as
        // a threshold for the duration of the wait functions and fallback to
        // Sleep() if it returns before that. This could happen during normal
        // operation for the first call after the vsync thread becomes non-idle,
        // but it shouldn't happen often.
        if !wait_succeeded || elapsed < VSYNC_INTERVAL_THRESHOLD {
            log::trace!("VSyncProvider::wait_for_vsync() took less time than expected");
            std::thread::sleep(self.interval);
        }
    }
}

fn get_dwm_interval() -> Result<Duration> {
    let mut timing_info = DWM_TIMING_INFO {
        cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32,
        ..Default::default()
    };
    unsafe { DwmGetCompositionTimingInfo(HWND::default(), &mut timing_info) }?;
    let interval = retrieve_duration(timing_info.qpcRefreshPeriod, *QPC_TICKS_PER_SECOND);
    // Check for interval values that are impossibly low. A 29 microsecond
    // interval was seen (from a qpcRefreshPeriod of 60).
    if interval < VSYNC_INTERVAL_THRESHOLD {
        Ok(retrieve_duration(
            timing_info.rateRefresh.uiDenominator as u64,
            timing_info.rateRefresh.uiNumerator as u64,
        ))
    } else {
        Ok(interval)
    }
}

#[inline]
fn retrieve_duration(counts: u64, ticks_per_second: u64) -> Duration {
    let ticks_per_microsecond = ticks_per_second / 1_000_000;
    Duration::from_micros(counts / ticks_per_microsecond)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAppContext, window::WindowInvalidator};

    const LONG: Duration = Duration::from_secs(5);

    #[test]
    fn the_vsync_thread_sleeps_until_a_window_asks_for_a_frame() {
        let demand: &'static FrameDemand = Box::leak(Box::new(FrameDemand::new()));
        // A new provider starts with one request, so the first windows get drawn.
        assert!(demand.wait(LONG));
        demand.take();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            done_tx.send(demand.wait(LONG)).unwrap();
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(100)).is_err(),
            "the thread must wait while nothing asked for a frame"
        );
        demand.request();
        assert!(
            done_rx
                .recv_timeout(LONG)
                .expect("a request wakes the thread")
        );
        waiter.join().unwrap();
        // The request stays until the thread consumes it, so one made during the vsync
        // wait is not lost.
        assert!(demand.wait(LONG));
        demand.take();
    }

    #[test]
    fn an_idle_wait_ends_without_a_request_so_the_device_can_be_checked() {
        let demand = FrameDemand::new();
        demand.take();
        let started = Instant::now();
        assert!(!demand.wait(Duration::from_millis(50)));
        assert!(started.elapsed() >= Duration::from_millis(50));
    }

    /// The requests `action` makes on this thread.
    fn requests(action: impl FnOnce()) -> u32 {
        let before = vsync_requests_on_this_thread();
        action();
        vsync_requests_on_this_thread() - before
    }

    #[test]
    fn a_new_or_dirtied_window_asks_for_a_frame() {
        assert_eq!(requests(|| drop(WindowInvalidator::new())), 1);
        let invalidator = WindowInvalidator::new();
        assert_eq!(requests(|| invalidator.set_dirty(true)), 1);
        assert_eq!(requests(|| invalidator.set_dirty(false)), 0);
    }

    #[test]
    fn a_notified_view_and_a_next_frame_callback_ask_for_a_frame() {
        struct Counter;
        impl crate::Render for Counter {
            fn render(
                &mut self,
                _: &mut crate::Window,
                _: &mut crate::Context<Self>,
            ) -> impl crate::IntoElement {
                crate::div()
            }
        }
        let mut cx = TestAppContext::single();
        let (view, cx) = cx.add_window_view(|_, _| Counter);
        cx.run_until_parked();
        assert_eq!(
            requests(|| cx.update(|_, cx| view.update(cx, |_, cx| cx.notify()))),
            1
        );
        cx.run_until_parked();
        assert_eq!(
            requests(|| cx.update(|window, _| window.on_next_frame(|_, _| {}))),
            1
        );
    }

    #[test]
    fn resuming_asks_for_a_frame() {
        set_vsync_paused(true);
        assert_eq!(requests(|| set_vsync_paused(false)), 1);
    }
}
