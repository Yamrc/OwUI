//! Main-thread desktop event-loop verification (`harness = false` so `winit` runs on the OS main thread).
//!
//! Verifies zero-window startup, 4-thread × 4,000 cross-thread `Dispatcher::post` wakeups (16,000
//! tasks) against our edge-triggered single-lock mailbox, timer deadline fallback, and orderly `quit()`.

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use owui::application::Application;

fn main() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 4;
    const TASKS_PER_THREAD: usize = 4_000;
    const TOTAL_TASKS: usize = THREADS * TASKS_PER_THREAD;

    let executed = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executed);

    Application::new().run(move |app| {
        let mut workers = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let dispatcher = app.dispatcher();
            let counter = Arc::clone(&observed);
            workers.push(thread::spawn(move || {
                // Allow the main thread to enter `Wait` / `WaitUntil` sleep before flooding tasks.
                thread::sleep(Duration::from_millis(60));
                for _ in 0..TASKS_PER_THREAD {
                    let counter = Arc::clone(&counter);
                    if dispatcher
                        .post(move |app| {
                            if counter.fetch_add(1, Ordering::Relaxed) + 1 == TOTAL_TASKS {
                                app.quit();
                            }
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }));
        }

        // Watchdog timer in case a wake-up were ever lost.
        let _watchdog = app.schedule_after(Duration::from_secs(8), |app| {
            app.quit();
        });
        Ok(())
    })?;

    let final_count = executed.load(Ordering::Relaxed);
    assert_eq!(
        final_count, TOTAL_TASKS,
        "desktop event loop exited before draining all {TOTAL_TASKS} cross-thread mailbox tasks (ran {final_count})"
    );
    Ok(())
}
