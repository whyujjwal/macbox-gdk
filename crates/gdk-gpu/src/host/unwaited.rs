//! Title submissions the host GPU is not waited for
//! (`MACBOX_ASYNC_SUBMIT=1`; off by default, and then nothing here runs
//! but the submission lock, [`Host::submissions`], and the counting of
//! [`lines`]).
//!
//! The idea and its settle points are upstream's (fork commits 2bfe95a,
//! a049b48, eebcf07, 9b89ec2, bdecda3, cf57ca3, a59f3e5), written again for
//! this line's submissions.
//!
//! [`Host::run`] prepares a submission of the title's, gives it to the host
//! GPU and returns ([`Host::leave`]), so the title's thread goes on while
//! the GPU runs it. What the submission still owes (the check that it ran,
//! what its shaders wrote copied back into title memory, its lists' work
//! for after, their bottom-of-pipe writes, the retired resources, its lists
//! given back) is done by [`Host::finish`], the same code as for a
//! submission that was waited for, when something waits for it:
//!
//! - the next submission, the title's or ours (the present's copy, texture
//!   uploads, captures), before anything of it is prepared
//!   ([`Host::submissions`]): one submission at a time from preparation to
//!   copy-back, as before, and ours always wait, as they read or free what
//!   they made as soon as they return;
//! - a queue's Signal, before the title's fence moves (`crate::queue`),
//!   if the submission is that queue's ([`settle_signal`]); or, with
//!   `MACBOX_ASYNC_SIGNALS=1`, the Signal returns and the fence moves when
//!   the submission is finished by something else ([`signal_behind`]);
//! - a queue's head whose wait does not hold, if the submission owes a
//!   bottom-of-pipe write where the wait reads (`crate::hold::World::owed`,
//!   [`settle_waits`]); with `MACBOX_ASYNC_SETTLE_ALL=1` every Signal and
//!   every such head, as in the fork;
//! - a present, before the picture is looked at (`crate::queue`);
//! - a queue's page mapping (`CopyPageMappingsBatchX`), which the console
//!   does after the queue's work before it: what that work owes title
//!   memory goes where the pages still are;
//! - [`Host::quiet`], which waits for the GPU alone ([`Host::stand`]): the
//!   rest is left to the next of the above, as its caller holds locks;
//! - failing all of those, a thread of ours ([`idle`]) once the GPU has
//!   run it: the title may read memory for a bottom-of-pipe write (or for
//!   what its shaders wrote) without calling us, as it may on the console,
//!   where the GPU writes it with nobody waiting.
//!
//! At most one submission is left so, and the submission lock is taken by
//! nobody without one of these, so everything that says "the last
//! submission has run" under that lock still holds. Its lists stay held
//! here until it is finished: a title list reset or released meanwhile
//! leaves its host list to us (`crate::list::restart`), as for a list a
//! queue holds.
//!
//! The fork also refreshes the next submission's buffer copies while the
//! one before runs. There `Shadow::update` goes around the ranges a running
//! submission's shaders write; here it copies under them and into their
//! snapshot, which is right only once that submission has been copied back
//! (`crate::shadow::Shadow::update_tracked`). So only the copies the
//! running submission cannot write are refreshed early, and only with
//! `MACBOX_ASYNC_PREWARM=1` ([`Host::prewarm`]).

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};

use super::*;

/// mac: the next submission prepared while this one runs (`MACBOX_FLIGHTS`).
pub(crate) mod flights;
/// mac: the overlap line's counts.
pub(crate) mod lines;

/// Whether the title's submissions may return before the host GPU has run
/// them (`MACBOX_ASYNC_SUBMIT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if tests::FORCED.load(Relaxed) && tests::ours() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_ASYNC_SUBMIT");
        if on {
            tracing::info!(
                "MACBOX_ASYNC_SUBMIT: the title's submissions return before the host GPU has run them, \
                 and are finished when something waits for them"
            );
        }
        on
    })
}

/// Whether every Signal and every wait that does not hold finishes the
/// submission left, whatever queue it is of and whatever it owes
/// (`MACBOX_ASYNC_SETTLE_ALL=1`): the fork's rule, to compare with.
fn all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| {
        let all = crate::switch::on("MACBOX_ASYNC_SETTLE_ALL");
        if all {
            tracing::info!(
                "MACBOX_ASYNC_SETTLE_ALL: every queue Signal and every wait that does not hold \
                 finishes the submission left to the host GPU"
            );
        }
        all
    })
}

/// Whether, while a submission left to the host GPU still runs and the
/// lists that run next are known, their buffer copies are brought up to
/// date ([`Host::prewarm`]; `MACBOX_ASYNC_PREWARM=1`, off by default, and
/// nothing without `MACBOX_ASYNC_SUBMIT=1`).
pub(crate) fn prewarms() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on() && *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_ASYNC_PREWARM");
        if on {
            tracing::info!(
                "MACBOX_ASYNC_PREWARM: while the host GPU runs a submission left to it, the buffer copies \
                 of the lists that run next are brought up to date, but for those it may write"
            );
        }
        on
    })
}

/// Whether a queue's Signal behind a submission left to the host GPU
/// returns at once, the title's fence moving when that submission is
/// finished ([`signal_behind`]; `MACBOX_ASYNC_SIGNALS=1`, off by default,
/// and nothing without `MACBOX_ASYNC_SUBMIT=1`, nor with
/// `MACBOX_ASYNC_SETTLE_ALL=1`, which asks for every Signal to wait).
/// Needs our thread: with nothing else waiting, it is what finishes the
/// submission.
fn signals() -> bool {
    #[cfg(test)]
    if flights::FORCED.load(Relaxed) && tests::ours() {
        return on() && idler().is_some();
    }
    // mac: with the lander a Signal goes behind the submission and its
    // landing, which tells it (`super::lander::tell`), whatever else is set.
    if super::lander::on() {
        return on() && idler().is_some();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    on() && *ON.get_or_init(|| {
        // mac: with flights, also with `MACBOX_ASYNC_SETTLE_ALL=1`.
        let asked = (crate::switch::on("MACBOX_ASYNC_SIGNALS") && !all()) || flights::on();
        let on = asked && idler().is_some();
        if on {
            tracing::info!(
                "MACBOX_ASYNC_SIGNALS: a queue's Signal does not wait for the submission left to the host GPU; \
                 its fence moves when that submission is finished"
            );
        }
        on
    })
}

/// Whether a prepared submission of the title's may be left: not one whose
/// lists run one by one (`MACBOX_GPU_TIMING`), nor in a listed frame, nor
/// while frames are captured (diagnostics builds; the dumps submit lists of
/// their own under their own locks).
pub(super) fn may(groups: usize, traced: bool) -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::capture::folder().is_some() {
        return false;
    }
    on() && groups == 1 && !traced
}

/// What finished a submission left to the host GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) enum By {
    /// The title's next submission.
    Next,
    /// A submission of ours.
    Ours,
    /// A queue's Signal.
    Signal,
    /// A queue's head whose wait did not hold.
    Wait,
    /// A present.
    Present,
    /// A queue's page mapping.
    Mapping,
    /// A view heap being made (the wait for the GPU alone).
    Quiet,
    /// Nothing: our thread, once the host GPU had run it.
    Idle,
}

const WAYS: usize = 8;

/// A submission given to the host GPU and not waited for.
struct Left {
    /// Its value on the host fence.
    value: u64,
    /// Whether the fence was told to reach it (else nothing is waited for,
    /// as for a waited submission whose signal failed).
    signalled: bool,
    /// The host GPU was already waited for ([`Host::stand`]).
    stood: bool,
    /// The title's lists, held until it is finished.
    lists: Vec<std::sync::Arc<HostList>>,
    /// Where their bottom-of-pipe writes go (address, bytes), and where
    /// the fences of `signals` are.
    writes: Vec<(u64, u64)>,
    /// Signals of the title's that follow it, in order: the fence (held),
    /// its value, and since when ([`signal_behind`]).
    signals: Vec<(usize, u64, Instant)>,
    /// Whether one of them runs programs that use title memory, which
    /// write host copies at addresses they compute (`crate::memory`).
    memory: bool,
    /// mac: with [`flights`] (else empty): title memory its shaders may
    /// write as its lists declared, and that its work for after lands in
    /// (address, end); its bottom-of-pipe writes in order (address, the
    /// value if it is one, bytes); whether it runs an upload list of ours.
    declared: Vec<(usize, usize)>,
    values: Vec<(usize, Option<u64>, usize)>,
    uploads: bool,
    ran: Ran,
    /// mac (`super::relay`): it was given with the submission mark.
    marked: bool,
}

/// The submission left, under the submission lock.
static LEFT: Mutex<Option<Left>> = Mutex::new(None);

/// mac (`super::relay`, `MACBOX_LANDER=2`): the flights in the air not
/// looked at yet, in send order, with their numbers (`LEFT` and `VALUE`
/// stay empty).
static RELAY_LEFT: Mutex<std::collections::VecDeque<(u64, Left)>> = Mutex::new(std::collections::VecDeque::new());

/// Its fence value while it is not finished, else 0: read without a lock.
static VALUE: AtomicU64 = AtomicU64::new(0);

/// The title queue it is of (meaningful while [`VALUE`] is not 0), or
/// [`MIXED`].
static QUEUE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// mac: the queue of a piece joined across several queues
/// (`MACBOX_COALESCE_PIECES`): it is every queue's.
pub(crate) const MIXED: usize = usize::MAX;

/// Whether the submission left is `queue`'s (or several queues').
fn of_queue(queue: usize) -> bool {
    let left = QUEUE.load(Acquire);
    left == queue || left == MIXED
}

/// Since the last frame line: Signals of other queues, and waits it owed
/// no write to, that went on without finishing it.
static SPARED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Lists of finished submissions, to give back (`crate::list::recycle`) by
/// a thread that does not hold the submission lock, as before.
static DONE: Mutex<Vec<std::sync::Arc<HostList>>> = Mutex::new(Vec::new());

/// Submissions left and finished so far.
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame line: submissions left; then, by what finished
/// them ([`By`]), how many and the microseconds it waited for the host GPU.
static LEAVES: AtomicU64 = AtomicU64::new(0);
/// And the microseconds it took to give them to the host GPU (the calls
/// that submit, which a runtime may do much of its own work in).
static GIVING_US: AtomicU64 = AtomicU64::new(0);
static FINISHES: [AtomicU64; WAYS] = [const { AtomicU64::new(0) }; WAYS];
static WAITED_US: [AtomicU64; WAYS] = [const { AtomicU64::new(0) }; WAYS];

fn take_done() -> Vec<std::sync::Arc<HostList>> {
    std::mem::take(&mut *DONE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Submissions left and finished so far ([`settle_waits`]).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Acquire)
}

/// Finishes the submission left to the host GPU, if there is one: waits
/// for it and does what it owes. Whether there was one. Nothing on a thread
/// that holds the submission lock (inside a submission none is left).
pub(crate) fn settle(by: By) -> bool {
    settle_before(by, &[])
}

/// [`settle`], when the lists that run next are known (`next`, else none).
fn settle_before(by: By, next: &[&HostList]) -> bool {
    // mac (`super::relay`): everything in the air lands first.
    if super::relay::on() {
        return lander_why(by).is_some_and(relay_settle);
    }
    if VALUE.load(Acquire) == 0 || HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
        // mac: with the lander, what tells the title or reads what the
        // submission wrote waits for its landing too.
        return lander_why(by).is_some_and(super::lander::wait);
    }
    let Some(host) = host() else { return false };
    #[cfg(test)]
    let shared = shared();
    drop(host.submissions(by, next));
    #[cfg(test)]
    drop(shared);
    take_done().into_iter().for_each(crate::list::recycle);
    true
}

/// Before `queue`'s Signal moves the title's fence: [`settle`], if the
/// submission left is that queue's. A fence says the queue's own work
/// before the Signal has run, and all of it but the submission left has
/// been finished; another queue's is not what the fence is about.
pub(crate) fn settle_signal(queue: usize) -> bool {
    // mac (`super::relay`): a Signal goes behind the flights.
    if super::relay::on() {
        return false;
    }
    if VALUE.load(Acquire) == 0 && !super::lander::landing() {
        return false;
    }
    // Read after the value: a submission of `queue` cannot be left
    // meanwhile, as its Signal and its submissions come one at a time.
    // mac: with flights, every queue's Signal goes behind it (`signal_after`).
    if !of_queue(queue) && !(all() && !flights::on()) {
        SPARED[0].fetch_add(1, Relaxed);
        return false;
    }
    settle(By::Signal)
}

/// `queue`'s Signal of `fence` to `value`, when the queue holds nothing:
/// if the submission left to the host GPU is that queue's, the Signal is
/// put behind it and the call returns (true): the fence, held meanwhile,
/// moves when the submission is finished ([`Host::finish_left`]), by the
/// next thing that waits for it or, with nothing waiting, by our thread
/// once the GPU has run it. As on the console, where a Signal does not
/// wait for the queue's work either. False (nothing done) with the switch
/// off, with nothing of the queue's left, or while it is being finished.
pub(crate) fn signal_behind(queue: usize, fence: usize, value: u64) -> bool {
    // mac: with flights, any queue's (hyphennn 578d459: a fence signalled
    // while flights are in the air is set behind them).
    // mac: with the lander also while one lands, and any queue's.
    let lander = super::lander::on();
    if !signals()
        || (VALUE.load(Acquire) == 0 && !(lander && super::lander::landing()))
        || (!of_queue(queue) && !flights::on() && !lander)
    {
        return false;
    }
    crate::fence::keep(fence as crate::object::This);
    if signal_after(fence, value) {
        return true;
    }
    crate::fence::let_go(fence as crate::object::This);
    false
}

/// A Signal the queues deliver (it stood behind held work, which has been
/// given to the host GPU by now), its fence held already: put behind the
/// submission left, whichever queue's, as [`signal_behind`] puts one.
pub(crate) fn signal_after(fence: usize, value: u64) -> bool {
    if !signals() {
        return false;
    }
    // mac: with the lander, behind the landing if one is under way (its
    // Signals not told yet), else set at once.
    if VALUE.load(Acquire) == 0 {
        return super::lander::on() && super::lander::signal_behind(fence, value);
    }
    let mut left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(left) = left.as_mut() else {
        // Being finished right now (with the lander: its look; its caller
        // then settles, which waits for the landing).
        return false;
    };
    left.signals.push((fence, value, Instant::now()));
    // A list's wait may read the fence's value in memory.
    left.writes
        .push((crate::fence::address(fence as crate::object::This), 8));
    SIGNALS[0].fetch_add(1, Relaxed);
    true
}

/// Since the last frame line: Signals put behind a submission left, and
/// the microseconds until their fences moved, summed.
static SIGNALS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For a queue's head whose `waits` do not all hold: [`settle`], if the
/// submission left owes a bottom-of-pipe write where one of them reads
/// (`next`: the lists that run once the waits hold, if asked for).
/// Whether any submission left was finished since `seen` ([`finished`],
/// brought up to date), by this call or by another thread: the waits are
/// then to be looked at again.
///
/// A wait for memory the submission changes some other way (what its
/// shaders write, a read-back) is not seen here: its head is held until
/// the submission is finished by something else ([`idle`] at the latest),
/// and runs at the queues' next look (their timer's, within 2 ms).
pub(crate) fn settle_waits(
    waits: &[crate::hold::ValueWait],
    next: &[&std::sync::Arc<HostList>],
    seen: &mut u64,
) -> bool {
    // mac (`super::relay`): a wait a flight's bottom-of-pipe write meets is
    // held until that flight lands (the queues look again then); one a
    // flight may write otherwise settles; one nothing in the air writes is
    // held as without flights (`relay::value_waits`, after staged-copy's
    // `late_met`).
    if super::relay::on() && super::relay::in_air() && super::relay::value_waits(waits) {
        relay_settle(super::lander::Why::Value);
    }
    if VALUE.load(Acquire) != 0 {
        let flights = flights::on();
        // mac (`verify2`): the waits the relay would meet ahead, read back
        // after the finish (`relay::verify_ahead`).
        let mut ahead = Vec::new();
        let owed = match LEFT.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            // mac: with flights, not for a value its writes are known to
            // leave there: the pump read that already ([`pending_value`]),
            // and finishing it first would not change what the wait sees.
            Some(left) => {
                if super::relay::verifying() {
                    ahead = super::relay::verify_ahead(waits, &left.values);
                }
                left.writes.iter().any(|&(at, n)| {
                    waits.iter().any(|w| {
                        w.reads(at, n)
                            && !(flights
                                && matches!(
                                    crate::flights::after_writes(&left.values, w.address as usize, usize::from(w.bytes)),
                                    Some(Some(_))
                                ))
                    })
                })
            }
            // Being finished right now: `settle` waits for that.
            None => true,
        };
        if owed || (all() && !flights) {
            let next: Vec<&HostList> = next.iter().map(|l| &***l).collect();
            settle_before(By::Wait, &next);
            super::relay::verify_ahead_found(&ahead);
        } else {
            SPARED[1].fetch_add(1, Relaxed);
        }
    }
    let now = finished();
    std::mem::replace(seen, now) != now
}

/// mac: with [`flights`], what the `bytes` at `address` (a held wait's
/// value) will hold once the submission left is finished, if one of its
/// bottom-of-pipe writes stores all of them and its value is known (else
/// `None`: memory says). The wait's work is then prepared beside it, and
/// goes to the GPU behind it, which is the order the wait asks for
/// (hyphennn 578d459, `late_met`).
pub(crate) fn pending_value(address: u64, bytes: u8) -> Option<u64> {
    if VALUE.load(Acquire) == 0 || !flights::on() {
        return None;
    }
    let left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
    let value = crate::flights::after_writes(&left.as_ref()?.values, address as usize, usize::from(bytes))??;
    flights::MET.fetch_add(1, Relaxed);
    Some(value)
}

/// The thread that finishes a submission left to the host GPU when nothing
/// else has by the time the GPU has run it; `None` if it could not be made
/// (then only the callers of [`settle`] and the submission lock finish it).
fn idler() -> Option<&'static std::thread::Thread> {
    static IDLER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    IDLER
        .get_or_init(|| {
            std::thread::Builder::new()
                .name("macbox unwaited".into())
                .spawn(idle)
                .map(|made| made.thread().clone())
                .inspect_err(|e| tracing::warn!(error = %e, "no thread to finish host submissions nothing waits for"))
                .ok()
        })
        .as_ref()
}

/// An event of our thread's own on the host fence, asked for each
/// submission left while Signals stand behind them (`signals`): the thread
/// is then what moves the title's fences, and a millisecond's sleep would
/// be added to each. None if it could not be made (the thread sleeps).
fn idle_event() -> Option<HANDLE> {
    static EVENT: OnceLock<usize> = OnceLock::new();
    let event = *EVENT.get_or_init(|| {
        // SAFETY: a plain auto-reset event, kept for the run.
        let made = unsafe { CreateEventW(None, false, false, None) };
        made.map_or(0, |e| e.0 as usize)
    });
    (event != 0).then_some(HANDLE(event as *mut core::ffi::c_void))
}

/// [`idler`]'s work: sleeps while no submission is left; while one is,
/// looks at the host fence every millisecond (or when its event wakes it)
/// and finishes the submission once the GPU has run it.
///
/// With the heap sync ahead on (`crate::descriptor::ahead`), it also does
/// rounds of that sync while the GPU runs the submission and nothing else
/// holds the submission lock ([`Host::round_if_free`]): a title thread that
/// went on after its submission or its Signal does none, as it does not
/// wait here. The first a millisecond after the submission was left (the
/// title's next submission, which knows what runs next, comes first if it
/// comes at once), the next a pause after the last ended.
fn idle() {
    #[cfg(test)]
    tests::IS_IDLER.with(|f| f.set(true));
    // The submission rounds are paced for, and when the next one is due.
    let mut round = (0, Instant::now());
    loop {
        let value = VALUE.load(Acquire);
        if value == 0 {
            // Woken by `Host::leave`, after it set the value.
            std::thread::park();
            continue;
        }
        let Some(host) = host() else { return };
        // A test that needs the submission left to stay left.
        #[cfg(test)]
        if tests::IDLE_HELD.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        // SAFETY: a plain query of our fence.
        if unsafe { host.fence.GetCompletedValue() } >= value {
            // mac: with flights the lock may be held by the next
            // submission's preparation, which finishes it itself.
            if !flights::on() {
                settle(By::Idle);
            } else if !host.settle_if_free(value) {
                std::thread::sleep(Duration::from_millis(1));
            }
            continue;
        }
        if let Some(pause) = crate::descriptor::ahead::pause() {
            if round.0 != value {
                round = (value, Instant::now() + Duration::from_millis(1));
            } else if Instant::now() >= round.1 {
                host.round_if_free(value);
                round.1 = Instant::now() + pause;
                continue;
            }
        }
        if let Some(event) = idle_event().filter(|_| signals()) {
            // SAFETY: our event; the fence decides, above.
            unsafe { WaitForSingleObject(event, 1) };
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Since the last frame line, of [`Host::prewarm`]: times it had a
/// running submission and lists to look at; of those, times it did nothing
/// as a running list uses title memory, and times the GPU finished first;
/// copies brought up to date and their bytes; copies left alone as the
/// running submission may write them, and as their memory is not tracked;
/// microseconds.
static EARLY: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The copies that took pages early, held until the submission that ran
/// meanwhile is finished (`crate::shadow::forget_early`).
static EARLY_HELD: Mutex<Vec<std::sync::Arc<crate::shadow::Shadow>>> = Mutex::new(Vec::new());

/// What [`Host::prewarm`] gathers: the ranges of each copy to bring up to
/// date (ranges less than [`JOIN`] apart as one, as a submission's own
/// refreshes), and the copies left alone.
#[derive(Default)]
struct Early {
    wanted: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    /// Where each copy is in `wanted`, by copy.
    index: std::collections::HashMap<usize, usize>,
    /// Copies the running lists' heaps view for unordered access.
    written: std::collections::HashSet<usize>,
    /// Title memory whose copies hold shader writes kept from it: where
    /// each stretch starts and ends, in order, none touching the next.
    kept: Vec<(usize, usize)>,
    /// Copies decided against, and how many: as the running submission may
    /// write them, as their memory is not tracked.
    left: std::collections::HashSet<usize>,
    alone: [u64; 2],
}

impl Early {
    fn add(&mut self, copy: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        // Nothing to copy, as for a submission's own refreshes.
        if len == 0 || copy.clean() {
            return;
        }
        let key = std::sync::Arc::as_ptr(copy) as usize;
        if self.left.contains(&key) {
            return;
        }
        let i = match self.index.get(&key) {
            Some(&i) => i,
            None => {
                let (start, bytes) = copy.range();
                let (start, end) = (start as usize, (start + bytes) as usize);
                let why = if copy.dirty_bit().is_none() {
                    Some(1)
                } else if !copy.idle()
                    || self.written.contains(&key)
                    || self
                        .kept
                        .get(self.kept.partition_point(|&(_, e)| e <= start))
                        .is_some_and(|&(s, _)| s < end)
                {
                    Some(0)
                } else {
                    None
                };
                if let Some(why) = why {
                    self.left.insert(key);
                    self.alone[why] += 1;
                    return;
                }
                self.wanted.push((copy.clone(), Default::default()));
                self.index.insert(key, self.wanted.len() - 1);
                self.wanted.len() - 1
            }
        };
        self.wanted[i].1.insert(address, address + len, JOIN);
    }
}

/// The frame line of submissions left to the host GPU (`frames` since the
/// last one).
pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let left = LEAVES.swap(0, Relaxed) as f64 / frames;
    let giving = GIVING_US.swap(0, Relaxed) as f64 / 1000.0 / frames;
    let by: [f64; WAYS] = std::array::from_fn(|i| FINISHES[i].swap(0, Relaxed) as f64 / frames);
    let ms: [f64; WAYS] =
        std::array::from_fn(|i| WAITED_US[i].swap(0, Relaxed) as f64 / 1000.0 / frames);
    let spared: [f64; 2] = std::array::from_fn(|i| SPARED[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "unwaited submissions: {left:.1}/frame left to the host GPU, which took {giving:.1} ms/frame to give them \
         to it; finished by (the title's next submission, \
         one of ours, a queue's signal, a held queue's wait, the present, a page mapping, a view heap being made, \
         nothing but our thread once it had run): \
         {by:.1?} per frame, after waiting {ms:.1?} ms/frame for the host GPU (the frame line's GPU time is these, \
         the giving, and our own submissions' waits); {spared:.1?} per frame went on without finishing it \
         (Signals of other queues, waits it owed no write to)"
    );
    if signals() {
        let [n, us] = [0, 1].map(|i| SIGNALS[i].swap(0, Relaxed) as f64);
        tracing::info!(
            "signals: {:.1}/frame returned without waiting for the submission left to the host GPU; their fences \
             moved {:.1} ms later on average, when it was finished",
            n / frames,
            if n > 0.0 { us / n / 1000.0 } else { 0.0 },
        );
    }
    crate::descriptor::ahead::log(frames);
    flights::log(frames);
    lines::log(frames);
    if !prewarms() {
        return;
    }
    let early: [f64; 8] = std::array::from_fn(|i| EARLY[i].swap(0, Relaxed) as f64 / frames);
    let marked = crate::shadow::EARLY_MARKED.swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "prewarm: {:.1} ms/frame of the next lists' preparation done while the host GPU ran, in {:.1} goes/frame \
         ({:.1} of them did nothing: a running list uses title memory; {:.1} stopped as the GPU finished first): \
         {:.0} buffer copies/frame brought up to date early ({:.2} MB/frame), {:.0} left alone as the running \
         submission may write them and {:.0} as their memory is not tracked; {marked:.1} pages/frame taken early \
         were marked as written by the running shaders all the same (the title's bytes kept; 0 if the rule holds)",
        early[7] / 1000.0,
        early[0],
        early[1],
        early[2],
        early[3],
        early[4] / 1e6,
        early[5],
        early[6],
    );
}

/// Tests: taken by what waits for the submission lock ([`Host::run`],
/// [`settle`], [`Host::quiet`]), so that it stays out while a test here has
/// the submissions to itself.
#[cfg(test)]
pub(super) use tests::{Shared, shared};

impl Host {
    /// The submission lock, once the submission left to the host GPU (if
    /// any) is finished: the holder prepares or submits with none running.
    /// `next`: the lists that run next, if known ([`Host::prewarm`]).
    pub(super) fn submissions(&self, by: By, next: &[&HostList]) -> std::sync::MutexGuard<'_, u64> {
        let mut submitted = lines::lock_submitted(&self.submitted, matches!(by, By::Next | By::Ours));
        self.settle_held(&mut submitted, by, next);
        // mac: with the lander, all but the title's next submission (which
        // waits where it would see what the landing owes, `super::lander`)
        // and our idle thread wait for the landing. The lander never takes
        // the submission lock.
        if let Some(why) = lander_why(by) {
            // mac (`super::relay`): as the lock's holder, which looks.
            let _holding = super::relay::on().then(Holding::enter);
            super::lander::wait(why);
        }
        submitted
    }

    /// [`Host::submissions`]' part under the lock: the submission left, if
    /// any, is finished (its next lists' copies brought up to date first
    /// with the prewarm).
    fn settle_held(&self, submitted: &mut u64, by: By, next: &[&HostList]) {
        if VALUE.load(Acquire) != 0 {
            if !next.is_empty() && prewarms() {
                self.prewarm(next);
            }
            self.finish_left(submitted, by);
        }
    }

    /// mac: our thread's finish with [`flights`]: only if nothing holds the
    /// submission lock and the submission left is still the one with fence
    /// value `value` (which the GPU has run). Whether the lock was had.
    fn settle_if_free(&self, value: u64) -> bool {
        let mut submitted = match self.submitted.try_lock() {
            Ok(submitted) => submitted,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        if VALUE.load(Acquire) == value {
            self.finish_left(&mut submitted, By::Idle);
        }
        drop(submitted);
        take_done().into_iter().for_each(crate::list::recycle);
        true
    }

    /// Runs the title's own lists (a queue's piece, `crate::queue`), and
    /// returns the lists that have run, to give back: these when they were
    /// waited for, else those of submissions finished since.
    pub(crate) fn execute_title(
        &self,
        queue: usize,
        lists: Vec<std::sync::Arc<HostList>>,
    ) -> Vec<std::sync::Arc<HostList>> {
        self.execute_title_with(queue, lists, &[])
    }

    /// [`Host::execute_title`], mac: with a UAV barrier before each list
    /// `barriers` names (a piece joined across queues, `crate::hold::joined`;
    /// `queue` is [`MIXED`] for several).
    pub(crate) fn execute_title_with(
        &self,
        queue: usize,
        lists: Vec<std::sync::Arc<HostList>>,
        barriers: &[bool],
    ) -> Vec<std::sync::Arc<HostList>> {
        let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
        if !on() {
            self.run(&runs, None, barriers);
            drop(runs);
            return lists;
        }
        let left = self.run(&runs, Some((queue, &lists)), barriers);
        drop(runs);
        let mut done = take_done();
        if !left {
            done.extend(lists);
        }
        done
    }

    /// Gives a prepared submission (`lists`, then the mark) to the host
    /// GPU and leaves it there. Under the submission lock, with none left.
    pub(super) fn leave(
        &self,
        submitted: &mut u64,
        lists: &[Option<ID3D12CommandList>],
        mark: Option<&Mark>,
        (title_queue, title): (usize, &[std::sync::Arc<HostList>]),
        ran: Ran,
        uploads: bool,
        relay: Option<super::relay::Plan>,
    ) {
        // mac (`super::relay`): the mark only with nothing else in the air
        // (it is one word, which the next would overwrite).
        let mark = mark.filter(|_| relay.is_none() || !super::relay::in_air());
        *submitted += 1;
        let started = Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::SUBMITTED, *submitted, 0);
        // Last, the list that shows the submission ran.
        let mut group = lists.to_vec();
        // mac (`MACBOX_RELAY_MARKS`, `super::relay::marks`): with a marks
        // slot, the slot's tail (and the mark) in a call of their own after
        // the lists: the bitmaps are in the common state there, and every
        // mark the lists set is in them.
        let mut tail: Vec<Option<ID3D12CommandList>> = relay
            .as_ref()
            .and_then(|p| p.marks_slot)
            .and_then(super::relay::marks::tail)
            .map(Some)
            .into_iter()
            .collect();
        if let Some(mark) = mark {
            mark.arm(*submitted);
            (if tail.is_empty() { &mut group } else { &mut tail }).push(mark.list());
        }
        let queue = self.queue();
        // mac: stage 2's tile changes (`MACBOX_ALIAS_PHYSICAL=gpu`), on the
        // queue before the lists; the submission before has been finished.
        crate::alias_physical::flush(&queue);
        // SAFETY: closed lists; the fence is ours.
        let signalled = unsafe {
            queue.ExecuteCommandLists(&group);
            if !tail.is_empty() {
                queue.ExecuteCommandLists(&tail);
            }
            queue.Signal(&self.fence, *submitted)
        };
        match &signalled {
            // The event is asked for now, as for a waited submission, and
            // only wakes the wait: the fence's value decides
            // ([`Host::wait_left`]).
            Ok(()) => {
                // SAFETY: the fence and event are ours.
                let asked = unsafe { self.fence.SetEventOnCompletion(*submitted, self.event) };
                if let Err(e) = asked {
                    tracing::warn!(error = %e, "no event for a host submission: its fence is polled");
                }
                // Our thread's wake-up too, if Signals may stand behind it.
                if signals()
                    && let Some(event) = idle_event()
                {
                    // SAFETY: the fence and event are ours.
                    let _ = unsafe { self.fence.SetEventOnCompletion(*submitted, event) };
                }
            }
            Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
        }
        // Time on the host GPU's side, as when the submission is waited
        // for: the frame line's GPU time.
        let giving = started.elapsed().as_micros() as u64;
        GIVING_US.fetch_add(giving, Relaxed);
        SUBMISSION_US[1].fetch_add(giving, Relaxed);
        LEAVES.fetch_add(1, Relaxed);
        let writes = title
            .iter()
            .flat_map(|l| {
                let writes = &l.deferred().writes;
                writes
                    .iter()
                    .map(|&(at, _, bytes)| (at as u64, bytes as u64))
                    .collect::<Vec<_>>()
            })
            .collect();
        let memory = (prewarms() || flights::on())
            && title.iter().any(|l| {
                l.deferred()
                    .copies
                    .iter()
                    .any(|s| matches!(s, Step::Memory(_)))
            });
        // mac: what flights need to know of it (`flights::Footprint`).
        let (mut declared, mut values) = (Vec::new(), Vec::new());
        // mac (`verify2`): the bottom-of-pipe values too, for the waits the
        // relay would meet ahead (`relay::verify_ahead`).
        let verifying = super::relay::verifying();
        if flights::on() || verifying {
            for l in title {
                let deferred = l.deferred();
                if flights::on() {
                    for step in &deferred.copies {
                        if let &Step::GpuWrite(_, at, n, _, _) = step {
                            declared.push((at, at + n));
                        }
                    }
                    declared.extend(deferred.lands.iter().map(|&(at, n)| (at, at + n)));
                    declared.extend(deferred.texture_backs.iter().map(|b| b.lands()));
                }
                values.extend(deferred.writes.iter().map(|&(at, what, n)| {
                    let value = match what {
                        crate::queue::Written::Value(v) => Some(v),
                        _ => None,
                    };
                    (at, value, n)
                }));
            }
        }
        let left = Left {
            value: *submitted,
            signalled: signalled.is_ok(),
            stood: false,
            lists: title.to_vec(),
            writes,
            signals: Vec::new(),
            memory,
            declared,
            values,
            uploads,
            ran,
            marked: mark.is_some(),
        };
        // mac (`super::relay`): it joins the line of flights.
        if let Some(plan) = relay {
            let mut waiting = RELAY_LEFT.lock().unwrap_or_else(|e| e.into_inner());
            let seq = super::relay::fly(*submitted, plan);
            waiting.push_back((seq, left));
            return;
        }
        *LEFT.lock().unwrap_or_else(|e| e.into_inner()) = Some(left);
        QUEUE.store(title_queue, Release);
        VALUE.store(*submitted, Release);
        if let Some(idler) = idler() {
            idler.unpark();
        }
    }

    /// Waits until the host fence reaches `value`: how long. As
    /// [`Host::wait_for`], the fence decides and the event only wakes; the
    /// event was asked for when the submission was left, so it may be set
    /// already, or (under D3DMetal) never: the fence is looked at
    /// first and then every 2 ms.
    ///
    /// `working`: the wait does rounds of the heap sync meanwhile
    /// (`crate::descriptor::ahead`), the first at once.
    fn wait_left(&self, value: u64, working: bool) -> Duration {
        let started = Instant::now();
        // mac: what the lock's holder does, and a round's tail from the
        // GPU's finish (`crate::serial_clocks`), log only.
        let _holder = crate::serial_clocks::hold(crate::serial_clocks::Holder::GpuWait);
        let mut seconds = 1;
        let pause = crate::descriptor::ahead::pause().filter(|_| working);
        let mut round = pause.map(|_| started);
        // mac: how the wait ends (`MACBOX_WAIT_PROBE`; one load without it).
        let mut probe = crate::wait_probe::Wait::start();
        let ran = || {
            // SAFETY: a plain query of our fence.
            let ran = unsafe { self.fence.GetCompletedValue() } >= value;
            if ran {
                crate::serial_clocks::gpu_ran();
            }
            ran
        };
        // SAFETY: our fence and event.
        while unsafe { self.fence.GetCompletedValue() } < value {
            if round.is_some_and(|at| Instant::now() >= at) {
                let at = Instant::now();
                crate::descriptor::sync_heaps_ahead(&ran);
                probe.round(at.elapsed());
                round = pause.map(|pause| Instant::now() + pause);
                continue;
            }
            let slept = Instant::now();
            // SAFETY: as above.
            let woke = unsafe { WaitForSingleObject(self.event, 2) };
            probe.slept(slept.elapsed(), woke == windows::Win32::Foundation::WAIT_OBJECT_0);
            if started.elapsed().as_secs() >= seconds {
                seconds *= 2;
                // SAFETY: as above.
                let completed = unsafe { self.fence.GetCompletedValue() };
                tracing::warn!(
                    seconds = started.elapsed().as_secs(),
                    value,
                    completed,
                    "still waiting for the host GPU (a submission left to it)"
                );
            }
        }
        let took = started.elapsed();
        probe.done(took);
        took
    }

    /// A round of the heap sync ahead by our thread, if nothing holds the
    /// submission lock and the submission left is still the one with fence
    /// value `value`: for 4 ms at most, so that a title thread that comes
    /// to wait for the submission (and then does the rounds itself) is not
    /// kept long.
    fn round_if_free(&self, value: u64) {
        let _submitted = match self.submitted.try_lock() {
            Ok(submitted) => submitted,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        // Finished, or another one left, meanwhile (both under the lock).
        if VALUE.load(Acquire) != value {
            return;
        }
        let _holding = Holding::enter();
        let started = Instant::now();
        let ran = || {
            // SAFETY: a plain query of our fence.
            let completed = unsafe { self.fence.GetCompletedValue() };
            // mac: a round's tail from the GPU's finish (`crate::serial_clocks`).
            if completed >= value {
                crate::serial_clocks::gpu_ran();
            }
            completed >= value || started.elapsed() >= Duration::from_millis(4)
        };
        crate::descriptor::sync_heaps_ahead(&ran);
    }

    /// [`Host::quiet`]'s part: the host GPU has run the submission left to
    /// it, which stays to be finished. Under the submission lock.
    pub(super) fn stand(&self) {
        // mac (`super::relay`): the GPU has run every flight in the air.
        if super::relay::on()
            && let Some(value) = super::relay::last_value()
        {
            let waited = self.wait_left(value, false).as_micros() as u64;
            WAITED_US[By::Quiet as usize].fetch_add(waited, Relaxed);
            FINISHES[By::Quiet as usize].fetch_add(1, Relaxed);
            return;
        }
        if VALUE.load(Acquire) == 0 {
            return;
        }
        let left = || LEFT.lock().unwrap_or_else(|e| e.into_inner());
        let value = left()
            .as_ref()
            .filter(|l| l.signalled && !l.stood)
            .map(|l| l.value);
        if let Some(value) = value {
            let waited = self.wait_left(value, false).as_micros() as u64;
            // The same one: it is only finished under the lock we hold.
            if let Some(left) = left().as_mut() {
                left.stood = true;
            }
            WAITED_US[By::Quiet as usize].fetch_add(waited, Relaxed);
            FINISHES[By::Quiet as usize].fetch_add(1, Relaxed);
            SUBMISSION_US[1].fetch_add(waited, Relaxed);
        }
    }

    /// While the submission left to the host GPU still runs: brings up to
    /// date the buffer copies `next` (the lists that run next) will ask
    /// for, as their own preparation does after it (their refresh steps,
    /// and what their heaps' views and title-memory tables reach), so that
    /// preparation finds them done. Under the submission lock, before the
    /// submission left is finished; stops when the GPU has run it.
    ///
    /// A copy is left alone, for the lists' own preparation, if the running
    /// submission may write it or its early refresh could differ from the
    /// one after it:
    ///
    /// - a list submitted declared that its shaders write it (a range
    ///   pending or a snapshot kept, [`Shadow::idle`]): title memory there
    ///   is older than the copy until the copy-back;
    /// - a heap the running lists take views from views it for unordered
    ///   access: their shaders may write it with no list declaring it;
    /// - every copy, if a running list uses title memory: its programs
    ///   write copies at addresses they compute;
    /// - it holds shader writes kept out of title memory until the frame's
    ///   end (`crate::memory::kept`): a refresh drops them from the pages
    ///   the title wrote, and the running lists may read them;
    /// - its memory is not tracked: it is copied whole at each use, and
    ///   would only be copied twice.
    ///
    /// The others take the pages the title wrote since they last took them.
    /// What the running submission reads of them it read from pages its
    /// own preparation took; a page the title writes after that, while the
    /// GPU reads it, is a race on the console too, where the GPU reads
    /// title memory itself. A page taken early that the running shaders
    /// marked as written all the same is counted and keeps the title's
    /// bytes ([`Shadow::update_early`]).
    ///
    /// Not done early: steps that write title memory or the list's upload
    /// memory (their order with the running submission's copy-back counts),
    /// the texture uploads (the running submission's upload list and
    /// staging buffers are reused by the next), the heaps' descriptor sync
    /// and the title-memory tables (the running shaders read both).
    fn prewarm(&self, next: &[&HostList]) {
        // mac: what the lock's holder does (`crate::serial_clocks`), log only.
        let _holder = crate::serial_clocks::hold(crate::serial_clocks::Holder::Prewarm);
        let left = {
            let left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
            let Some(left) = left.as_ref().filter(|l| l.signalled && !l.stood) else {
                return;
            };
            (left.value, left.memory, left.ran.heaps.clone())
        };
        let (value, memory, heaps) = left;
        // SAFETY: a plain query of our fence.
        let ran = || unsafe { self.fence.GetCompletedValue() } >= value;
        if ran() {
            return;
        }
        let started = Instant::now();
        let _holding = Holding::enter();
        EARLY[0].fetch_add(1, Relaxed);
        if memory {
            EARLY[1].fetch_add(1, Relaxed);
            return;
        }
        let mut early = Early::default();
        for heap in &heaps {
            crate::bindless::written(heap, |copy| {
                early.written.insert(std::sync::Arc::as_ptr(copy) as usize);
            });
        }
        // In order and joined, to be searched once per copy.
        let mut kept = crate::memory::kept();
        kept.sort_unstable();
        for (at, n) in kept {
            match early.kept.last_mut() {
                Some((_, end)) if at <= *end => *end = (*end).max(at + n),
                _ => early.kept.push((at, at + n)),
            }
        }
        let mut cut = false;
        for list in next {
            if ran() {
                cut = true;
                break;
            }
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(copy, address, len) => early.add(copy, *address, *len),
                    Step::Slot(viewed, index) => {
                        crate::bindless::refresh_slot(viewed, *index, |c, a, l| early.add(c, a, l))
                    }
                    Step::Heap(viewed) => {
                        crate::bindless::refresh(viewed, |c, a, l| early.add(c, a, l))
                    }
                    &Step::Memory(heap) => crate::memory::due(heap, |c, a, l| early.add(c, a, l)),
                    _ => {}
                }
            }
        }
        let (mut copies, mut bytes) = (0, 0);
        let mut held = Vec::with_capacity(early.wanted.len());
        // The fence is asked at most every 200 microseconds.
        let mut asked = Instant::now();
        for (copy, ranges) in early.wanted {
            if cut {
                break;
            }
            if asked.elapsed() >= Duration::from_micros(200) {
                asked = Instant::now();
                if ran() {
                    cut = true;
                    break;
                }
            }
            let mut taken = Some(0);
            for (from, to) in ranges.iter() {
                taken = taken.and_then(|n| Some(n + copy.update_early(from, to - from)?));
            }
            match taken {
                Some(n) => {
                    copies += 1;
                    bytes += n as u64;
                    held.push(copy);
                }
                None => early.alone[0] += 1,
            }
        }
        // Held until the submission is finished: the pages they took are
        // noted by their addresses.
        EARLY_HELD
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(held);
        EARLY[2].fetch_add(u64::from(cut), Relaxed);
        EARLY[3].fetch_add(copies, Relaxed);
        EARLY[4].fetch_add(bytes, Relaxed);
        EARLY[5].fetch_add(early.alone[0], Relaxed);
        EARLY[6].fetch_add(early.alone[1], Relaxed);
        EARLY[7].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    }

    /// Waits for the submission left to the host GPU and finishes it, as
    /// [`Host::run`] does one it waited for. Under the submission lock.
    /// How long it waited for the GPU.
    fn finish_left(&self, submitted: &mut u64, by: By) -> Duration {
        let Some(left) = LEFT.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            // None is being finished either: that is done under our lock.
            VALUE.store(0, Release);
            return Duration::ZERO;
        };
        let _holding = Holding::enter();
        let Left {
            value,
            signalled,
            stood,
            lists,
            signals,
            mut ran,
            ..
        } = left;
        let mut waited = Duration::ZERO;
        if signalled && !stood {
            ran.gpu = self.wait_left(value, crate::descriptor::ahead::on());
            waited = ran.gpu;
            WAITED_US[by as usize].fetch_add(ran.gpu.as_micros() as u64, Relaxed);
            SUBMISSION_US[1].fetch_add(ran.gpu.as_micros() as u64, Relaxed);
        }
        if !stood {
            FINISHES[by as usize].fetch_add(1, Relaxed);
        }
        if signalled
            && let Some(mark) = self.mark()
            && !mark.saw(value)
            // SAFETY: a plain query.
            && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
        {
            self.lost(submitted, mark);
        }
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::RAN, value, 0);
        // mac: the look here, the landing on the lander's thread.
        if super::lander::on()
            && let Some(host) = host()
        {
            self.hand_landing(host, lists, signals, ran);
            VALUE.store(0, Release);
            return waited;
        }
        {
            let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
            if super::relay::verifying() {
                // mac (`MACBOX_LANDER=verify2`): `Host::finish`, with the
                // look's write set handed to the relay's bookkeeping.
                let holder = crate::serial_clocks::hold(crate::serial_clocks::Holder::Finish);
                let look = self.finish_look(&runs, ran);
                let set = Host::write_set(&runs, &look);
                let landing = Instant::now();
                self.finish_land(&runs, look, true);
                drop(holder);
                super::relay::verify_landed(value, set, landing.elapsed());
            } else {
                self.finish(None, &runs, ran);
            }
        }
        // The Signals behind it: the work before them has run, and what it
        // owes title memory is there.
        for (fence, value, since) in signals {
            crate::fence::set(fence as crate::object::This, value);
            crate::fence::let_go(fence as crate::object::This);
            SIGNALS[1].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
        }
        // What copies took early while it ran is as anything else now.
        crate::shadow::forget_early();
        EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner()).clear();
        DONE.lock().unwrap_or_else(|e| e.into_inner()).extend(lists);
        FINISHED.fetch_add(1, AcqRel);
        // Last: until now a thread that asks ([`settle`]) waits for our lock.
        VALUE.store(0, Release);
        waited
    }

    /// mac (`super::lander`): [`Host::finish_left`]'s finish when the lander
    /// is on. Here, under the submission lock: the look (and the reads and
    /// retired objects that came between the copy-backs), N's write set
    /// published. On the lander's thread: the copy-backs, the work for
    /// after, the bottom-of-pipe writes, then the Signals behind N, then
    /// what the plain finish did after them.
    fn hand_landing(
        &self,
        host: &'static Host,
        lists: Vec<std::sync::Arc<HostList>>,
        signals: Vec<(usize, u64, Instant)>,
        ran: Ran,
    ) {
        let looking = Instant::now();
        let holder = crate::serial_clocks::hold(crate::serial_clocks::Holder::Finish);
        let (look, set) = {
            let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
            let look = self.finish_look(&runs, ran);
            self.finish_reads();
            release_retired();
            let set = Host::write_set(&runs, &look);
            (look, set)
        };
        drop(holder);
        // The frame line's copying back: what of it is still on this path.
        COPY_BACK[0].fetch_add(looking.elapsed().as_micros() as u64, Relaxed);
        super::lander::looked(looking);
        super::lander::hand(
            set,
            Box::new(move || {
                {
                    let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
                    host.finish_land(&runs, look, false);
                }
                // Verify: what the copy-back left, before the title is told.
                super::lander::verify_at_end();
                // Title memory holds what N wrote: now the title is told.
                super::lander::tell(signals, |fence, value, since| {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::fence::let_go(fence as crate::object::This);
                    SIGNALS[1].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
                });
                crate::shadow::forget_early();
                EARLY_HELD.lock().unwrap_or_else(|e| e.into_inner()).clear();
                DONE.lock().unwrap_or_else(|e| e.into_inner()).extend(lists);
                FINISHED.fetch_add(1, AcqRel);
            }),
        );
    }
}

/// mac (`super::relay`): a settle for `why` by any thread: as the
/// submission lock's holder (which looks at the flights the GPU has run),
/// taking the lock if this thread does not hold it. Whether it waited.
fn relay_settle(why: super::lander::Why) -> bool {
    if !super::relay::in_air() {
        return false;
    }
    if HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
        return super::relay::settle(why);
    }
    let Some(host) = host() else { return false };
    #[cfg(test)]
    let shared = shared();
    let waited = {
        let mut submitted = lines::lock_submitted(&host.submitted, false);
        let _holding = Holding::enter();
        let waited = super::relay::settle(why);
        host.relay_lost(&mut submitted);
        waited
    };
    #[cfg(test)]
    drop(shared);
    take_done().into_iter().for_each(crate::list::recycle);
    waited
}

impl Host {
    /// mac (`super::relay`): what is known of a submission about to be
    /// given (`runs`, its title lists `title`; `uploads`: it runs an upload
    /// list of ours; `reads`: what its shaders read through copies).
    pub(super) fn relay_plan(
        title: &[std::sync::Arc<HostList>],
        uploads: bool,
        reads: Vec<(usize, usize)>,
    ) -> super::relay::Plan {
        let mut plan = super::relay::Plan {
            lists: title.iter().map(|l| std::sync::Arc::as_ptr(l) as usize).collect(),
            host_lists: title.len(),
            uploads,
            reads,
            ..Default::default()
        };
        let mut heaps: Vec<std::sync::Arc<crate::bindless::Viewed>> = Vec::new();
        // mac (`super::relay::heaps`): of them, those a
        // pipeline may write through.
        let mut writers: Vec<std::sync::Arc<crate::bindless::Viewed>> = Vec::new();
        let mut marked_reach: super::relay::ByCopy = Vec::new();
        // mac (a heavy test scene's pages outside the plan): the table
        // slots the lists' draws read, by heap, and what they declared.
        let mut slots: Vec<(std::sync::Arc<crate::bindless::Viewed>, Vec<u32>)> = Vec::new();
        let mut declared: Vec<(usize, usize)> = Vec::new();
        // A write shaders may make: `[at, at + n)` of `copy`, marked or not.
        let mut write = |plan: &mut super::relay::Plan, copy: &std::sync::Arc<crate::shadow::Shadow>, at: usize, n: usize, marked: bool| {
            plan.marks |= marked;
            // mac (the marked-write plan): until the look reads
            // the marks, what a marked write reaches: its view's range (a
            // view's mark entry names the pages of the bytes written through
            // it from its first byte, `Shadow::mark_entry`), in the whole
            // pages the marks name, cut to the copy. The copy whole before:
            // on the console textures and buffers share memory, and the
            // texture and title-copy gates met it far from the write.
            // verify2's (b) counts a marked page outside it.
            if marked {
                let (from, len) = copy.page_range(at as u64, n as u64);
                let range = (from as usize, (from + len) as usize);
                match marked_reach.iter_mut().find(|(c, _)| std::sync::Arc::ptr_eq(c, copy)) {
                    Some((_, list)) => list.push(range),
                    None => marked_reach.push((copy.clone(), vec![range])),
                }
                return;
            }
            let range = (at, at + n);
            plan.kinds.push((range.0, range.1, super::relay::KIND_DECLARED));
            match plan.copies.iter_mut().find(|(c, _)| std::sync::Arc::ptr_eq(c, copy)) {
                Some((_, list)) => list.push(range),
                None => plan.copies.push((copy.clone(), vec![range])),
            }
        };
        // mac (title-memory programs): per page table their
        // reach (`crate::memory::reach`); `None` once a table is not found.
        let mut programs: Option<Vec<std::sync::Arc<Vec<(usize, usize)>>>> = Some(Vec::new());
        for l in title {
            let deferred = l.deferred();
            for viewed in &deferred.heap_writers {
                if !writers.iter().any(|h| std::sync::Arc::ptr_eq(h, viewed)) {
                    writers.push(viewed.clone());
                }
            }
            for step in &deferred.copies {
                match step {
                    Step::GpuWrite(copy, at, n, marked, _) => {
                        declared.push((*at, at + n));
                        write(&mut plan, copy, *at, *n, *marked);
                    }
                    Step::Slot(viewed, index) => match slots.iter_mut().find(|(v, _)| std::sync::Arc::ptr_eq(v, viewed)) {
                        Some((_, list)) => list.push(*index),
                        None => slots.push((viewed.clone(), vec![*index])),
                    },
                    &Step::Memory(heap) => {
                        plan.memory = true;
                        plan.marks = true;
                        match (programs.as_mut(), crate::memory::reach(heap)) {
                            (Some(reach), Some(more)) => {
                                if !reach.iter().any(|r| std::sync::Arc::ptr_eq(r, &more)) {
                                    reach.push(more);
                                }
                            }
                            _ => programs = None,
                        }
                    }
                    Step::Heap(viewed) => {
                        if !heaps.iter().any(|h| std::sync::Arc::ptr_eq(h, viewed)) {
                            heaps.push(viewed.clone());
                        }
                    }
                    _ => {}
                }
            }
            plan.lands.extend(deferred.lands.iter().map(|&(at, n)| (at, at + n)));
            plan.lands.extend(deferred.texture_backs.iter().map(|b| b.lands()));
            plan.kinds.extend(deferred.lands.iter().map(|&(at, n)| (at, at + n, super::relay::KIND_DECLARED)));
            plan.kinds.extend(deferred.texture_backs.iter().map(|b| {
                let (from, to) = b.lands();
                (from, to, super::relay::KIND_DECLARED)
            }));
            plan.values.extend(deferred.writes.iter().map(|&(at, what, n)| {
                let value = match what {
                    crate::queue::Written::Value(v) => Some(v),
                    _ => None,
                };
                (at, value, n)
            }));
        }
        // mac (a heavy test scene's pages outside the plan): a table
        // slot's view now, where the title wrote the slot again after the
        // draw that declared the view it read (a heavy test scene's verify2: 89 marked
        // pages of an aliased region outside the plan, one submission):
        // shaders write through the view now. Planned as the draw would have
        // declared it (`crate::draw`'s `readable`; marked where its copy
        // marks); views a list declares already add nothing.
        if !slots.is_empty() {
            let started = Instant::now();
            super::lander::join(&mut declared, std::iter::empty());
            let mut looked = 0u64;
            let mut now = Vec::new();
            for (viewed, indices) in &slots {
                looked += indices.len() as u64;
                crate::bindless::slot_writes(viewed, indices, |copy, at, n| {
                    let n = n.min(copy.left(at)) as usize;
                    let at = at as usize;
                    if n > 0 && !super::lander::covers(&declared, at, at + n) {
                        now.push((copy.clone(), at, n));
                    }
                });
            }
            let changed = now.len() as u64;
            for (copy, at, n) in now {
                write(&mut plan, &copy, at, n, copy.marked());
            }
            super::relay::slots_planned(looked, changed, started);
        }
        // Per copy: the marked writes' pages joined, their hull past
        // `MARKED_MOST` ranges (as `crate::bindless::written_reach`). A copy
        // whose writes reach nothing stays planned (a declaration on it
        // waits, `super::relay::declare`).
        const MARKED_MOST: usize = 4096;
        for (copy, mut reach) in marked_reach {
            super::lander::join(&mut reach, std::iter::empty());
            if reach.len() > MARKED_MOST {
                reach = vec![(reach[0].0, reach[reach.len() - 1].1)];
            }
            plan.kinds.extend(reach.iter().map(|&(a, b)| (a, b, super::relay::KIND_MARKED)));
            match plan.copies.iter_mut().find(|(c, _)| std::sync::Arc::ptr_eq(c, &copy)) {
                Some((_, list)) => list.extend(reach),
                None => plan.copies.push((copy, reach)),
            }
        }
        if plan.memory {
            plan.programs = programs;
        }
        if super::relay::verifying() {
            super::lander::join(&mut plan.declared, plan.lands.iter().copied());
            super::lander::join(&mut plan.declared, plan.copies.iter().flat_map(|(_, l)| l.iter().copied()));
        }
        // mac (verify2 runs): shaders that take views from the
        // heap itself write through its unordered views with no list
        // declaring it (`crate::bindless::written`), and marked views mark
        // the pages they write. Until the look: what those views reach in
        // each such copy (a view reaches only its range: `written_ranges`),
        // in whole pages (the first `=2` runs took each copy whole; the
        // texture and value-wait gates then met most of title memory),
        // as a marked declaration. mac (, `super::relay::heaps`):
        // only for heaps a pipeline may write through (verify2: the others
        // kept apart, `Plan::heaps_left`).
        let (heaps, left) = super::relay::heaps::split(heaps, &writers);
        if super::relay::verifying() {
            for heap in &left {
                crate::bindless::written_reach(heap, crate::watch::PAGE, |_, reach| plan.heaps_left.extend(reach));
            }
            super::lander::join(&mut plan.heaps_left, std::iter::empty());
        }
        let started = Instant::now();
        for heap in &heaps {
            crate::bindless::written_reach(heap, crate::watch::PAGE, |copy, reach| {
                plan.marks |= copy.marked();
                plan.kinds.extend(reach.iter().map(|&(a, b)| (a, b, super::relay::KIND_HEAPS)));
                match plan.copies.iter_mut().find(|(c, _)| std::sync::Arc::ptr_eq(c, copy)) {
                    Some((_, list)) => list.extend(reach),
                    None => plan.copies.push((copy.clone(), reach)),
                }
            });
        }
        if !heaps.is_empty() {
            super::relay::heaps_planned(started);
        }
        // mac (marks past a view's end in heavy test scenes): what
        // verify2's detail of a page outside looks up.
        if super::relay::verifying() {
            plan.censuses = super::relay::outside_views::censuses(slots, heaps);
        }
        plan
    }

    /// mac (`super::relay`): under the submission lock, the looks of the
    /// flights in send order the GPU has run, and of those up to `upto`
    /// (waiting for the GPU): as [`Host::hand_landing`], each one's landing
    /// handed to the relay's thread.
    pub(super) fn relay_looks(&self, upto: u64) {
        debug_assert!(HOLDS_SUBMISSIONS.with(std::cell::Cell::get), "looks under the submission lock");
        while let Some((seq, value)) = super::relay::next_unlooked() {
            // SAFETY: a plain query of our fence.
            let ran = unsafe { self.fence.GetCompletedValue() } >= value;
            if !ran && seq > upto {
                return;
            }
            let Some((at, left)) = RELAY_LEFT.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
                return;
            };
            debug_assert_eq!(at, seq, "flights are looked at in send order");
            let Some(host) = host() else { return };
            let Left { value, signalled, lists, mut ran, marked, .. } = left;
            if signalled {
                let waited = self.wait_left(value, false);
                ran.gpu = waited;
                WAITED_US[By::Next as usize].fetch_add(waited.as_micros() as u64, Relaxed);
                SUBMISSION_US[1].fetch_add(waited.as_micros() as u64, Relaxed);
            }
            FINISHES[By::Next as usize].fetch_add(1, Relaxed);
            let lost = signalled
                && marked
                && self.mark().is_some_and(|m| !m.saw(value))
                // SAFETY: a plain query.
                && unsafe { self.device.GetDeviceRemovedReason() }.is_ok();
            self.relay_look(host, seq, lists, ran, lost);
        }
    }

    /// mac (`super::relay`): flight `seq`'s look, as [`Host::hand_landing`]'s;
    /// the retired objects are released only if no flight after it is in the
    /// air (they may be what a later one reads).
    fn relay_look(&self, host: &'static Host, seq: u64, lists: Vec<std::sync::Arc<HostList>>, ran: Ran, lost: bool) {
        let looking = Instant::now();
        let holder = crate::serial_clocks::hold(crate::serial_clocks::Holder::Finish);
        let (look, set) = {
            let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
            // mac (`super::relay::marks`): the shared marks, or left set
            // for a later flight's look.
            let taking = super::relay::marks::before_look(seq);
            let look = self.finish_look(&runs, ran);
            taking.after(&look.marked);
            self.finish_reads();
            if !super::relay::any_after(seq) {
                release_retired();
            }
            let set = Host::write_set(&runs, &look);
            (look, set)
        };
        drop(holder);
        COPY_BACK[0].fetch_add(looking.elapsed().as_micros() as u64, Relaxed);
        super::relay::looked(
            seq,
            set,
            Box::new(move || {
                {
                    let runs: Vec<&HostList> = lists.iter().map(|l| &**l).collect();
                    host.finish_land(&runs, look, false);
                }
                // Title memory holds what it wrote: now the title is told.
                super::relay::tell(seq, |fence, value, since| {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::fence::let_go(fence as crate::object::This);
                    SIGNALS[1].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
                });
                crate::shadow::forget_early();
                DONE.lock().unwrap_or_else(|e| e.into_inner()).extend(lists);
                FINISHED.fetch_add(1, AcqRel);
            }),
            lost,
            looking,
        );
    }

    /// mac (`super::relay`): the relay thread's looks, if nothing holds the
    /// submission lock. Whether it was had.
    pub(super) fn relay_looks_if_free(&self) -> bool {
        let mut submitted = match self.submitted.try_lock() {
            Ok(submitted) => submitted,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        {
            let _holding = Holding::enter();
            self.relay_looks(0);
            self.relay_lost(&mut submitted);
            if !super::relay::in_air() {
                release_retired();
            }
        }
        drop(submitted);
        take_done().into_iter().for_each(crate::list::recycle);
        true
    }

    /// mac (`super::relay`): on the relay's thread, whether the host GPU
    /// has run up to fence value `value`, waiting for it 2 ms at most.
    pub(super) fn relay_wait_gpu(&self, value: u64) -> bool {
        // SAFETY: plain queries of our fence.
        if unsafe { self.fence.GetCompletedValue() } >= value {
            return true;
        }
        static EVENT: OnceLock<usize> = OnceLock::new();
        let event = *EVENT.get_or_init(|| {
            // SAFETY: a plain auto-reset event, kept for the run.
            unsafe { CreateEventW(None, false, false, None) }.map_or(0, |e| e.0 as usize)
        });
        let event = HANDLE(event as *mut core::ffi::c_void);
        // SAFETY: our fence and event; the event only wakes, the fence decides.
        if event.0.is_null() || unsafe { self.fence.SetEventOnCompletion(value, event) }.is_err() {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            // SAFETY: as above.
            unsafe { WaitForSingleObject(event, 2) };
        }
        // SAFETY: as above.
        unsafe { self.fence.GetCompletedValue() >= value }
    }

    /// mac (`super::relay`): a flight that did not run to its mark, found
    /// by a look, is told as a finish tells one (`Host::lost`).
    pub(super) fn relay_lost(&self, submitted: &mut u64) {
        if super::relay::take_lost()
            && let Some(mark) = self.mark()
        {
            self.lost(submitted, mark);
        }
    }
}

/// mac: with the lander on, what a settle by `by` waits for the landing as.
fn lander_why(by: By) -> Option<super::lander::Why> {
    use super::lander::Why;
    if !super::lander::on() {
        return None;
    }
    match by {
        By::Ours => Some(Why::Sync),
        By::Signal | By::Wait => Some(Why::Signal),
        By::Present => Some(Why::Present),
        By::Mapping => Some(Why::Other),
        By::Next | By::Quiet | By::Idle => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Turns the switch on for the tests here, whatever the environment.
    pub(super) static FORCED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Our thread leaves the submission left alone while set.
    pub(super) static IDLE_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Keeps concurrent GPU tests from settling or standing an in-flight
    /// submission while an `unwaited::tests` test mutates the global
    /// switches and asserts on in-flight submission counters. Normal GPU
    /// tests take a shared read lock (no contention with each other); tests
    /// here take the exclusive write lock.
    static EXCLUSIVE: std::sync::RwLock<()> = std::sync::RwLock::new(());

    thread_local! {
        static OWNS_EXCLUSIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static HOLDS_SHARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(super) static IS_IDLER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// The shared side of [`EXCLUSIVE`], until dropped. Nothing for the test
    /// that holds it exclusively, for our thread (which finishes what that
    /// test leaves), and for a thread that holds it already (a submission's
    /// dumps submit lists of their own, diagnostics): a second shared lock
    /// would wait behind a test that waits for the first to go.
    pub(in crate::host) struct Shared(Option<std::sync::RwLockReadGuard<'static, ()>>);

    pub(in crate::host) fn shared() -> Shared {
        if OWNS_EXCLUSIVE.with(std::cell::Cell::get)
            || IS_IDLER.with(std::cell::Cell::get)
            || HOLDS_SHARED.with(|h| h.replace(true))
        {
            return Shared(None);
        }
        Shared(Some(EXCLUSIVE.read().unwrap_or_else(|e| e.into_inner())))
    }

    impl Drop for Shared {
        fn drop(&mut self) {
            if self.0.is_some() {
                HOLDS_SHARED.with(|h| h.set(false));
            }
        }
    }

    /// Whether the forced switches are this thread's to see: the test that
    /// set them (they are set only under [`Exclusive`]), a thread that works
    /// under the submission lock (while they are set, only that test's
    /// work), and our thread. Another test's Signals and waits go on
    /// meanwhile as with the switches off.
    pub(super) fn ours() -> bool {
        OWNS_EXCLUSIVE.with(std::cell::Cell::get) || IS_IDLER.with(std::cell::Cell::get) || holds_submissions()
    }

    /// Exclusive access to the host submission path for tests that toggle
    /// `FORCED`, `flights::FORCED`, or `IDLE_HELD` (and, under them,
    /// `flights::FORCED_ALIAS`, `FORCED_WRITES`, `FORCED_UPLOADS(2)`). Settles
    /// any in-flight submission and resets all switches on drop, even on
    /// panic: memory a test's submission writes is declared before this, to
    /// outlive it.
    struct Exclusive(std::sync::RwLockWriteGuard<'static, ()>);

    impl Exclusive {
        fn enter(forced: bool, flights_on: bool, idle_held: bool) -> Exclusive {
            let guard = EXCLUSIVE.write().unwrap_or_else(|e| e.into_inner());
            OWNS_EXCLUSIVE.with(|f| f.set(true));
            settle(By::Signal);
            IDLE_HELD.store(idle_held, Relaxed);
            flights::FORCED.store(flights_on, Relaxed);
            FORCED.store(forced, Relaxed);
            Exclusive(guard)
        }
    }

    impl Drop for Exclusive {
        fn drop(&mut self) {
            // What the test left is finished before another test runs, and
            // the switches are off again whatever that does. A panic from
            // it (its lists' work for after runs here) goes on after
            // them, but not in a test that failed already: one that left
            // this drop while the first unwinds would abort the whole
            // test binary.
            let settled = std::panic::catch_unwind(|| settle(By::Signal));
            IDLE_HELD.store(false, Relaxed);
            // mac: a test that failed with one of these on (they are set
            // under this guard) leaves it on no longer than the guard.
            flights::FORCED_ALIAS.store(false, Relaxed);
            flights::FORCED_WRITES.store(false, Relaxed);
            flights::FORCED_UPLOADS.store(false, Relaxed);
            flights::FORCED_UPLOADS2.store(false, Relaxed);
            flights::FORCED.store(false, Relaxed);
            FORCED.store(false, Relaxed);
            // mac: after the settle, which waited for a landing.
            crate::host::lander::FORCED.store(0, Relaxed);
            crate::host::relay::FORCED_CAP.store(0, Relaxed);
            OWNS_EXCLUSIVE.with(|f| f.set(false));
            let _ = &self.0;
            if let Err(panic) = settled
                && !std::thread::panicking()
            {
                std::panic::resume_unwind(panic);
            }
        }
    }

    /// mac: both switches on (`MACBOX_ASYNC_SUBMIT`, `MACBOX_FLIGHTS`),
    /// and our thread held off, exclusively, until dropped.
    struct Flights {
        _exclusive: Exclusive,
    }

    impl Flights {
        fn on() -> Flights {
            Flights {
                _exclusive: Exclusive::enter(true, true, true),
            }
        }
    }

    /// Finishes left by flights so far (every [`flights::Why`]).
    fn finished_beside() -> u64 {
        flights::finished_beside()
    }

    /// mac: with flights, the title's next submission is prepared while
    /// the one left runs, and that one is finished before the next goes to
    /// the host GPU: its work for after, then its bottom-of-pipe write,
    /// come before the next one's, and its pending value is read from it
    /// until then.
    #[test]
    fn with_flights_the_one_left_is_finished_before_the_next_runs() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        // (Before the guard: written by what the guard's drop finishes.)
        let word = Box::new(AtomicU64::new(0));
        let flights = Flights::on();
        settle(By::Signal);
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let at = word.as_ptr() as u64;
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        for (i, list) in lists.iter().enumerate() {
            let log = order.clone();
            let word_at = word.as_ptr() as usize;
            list.defer_after(move || {
                // SAFETY: the test's word, alive until the end.
                let seen = unsafe { (*(word_at as *const AtomicU64)).load(Acquire) };
                log.lock().unwrap().push((i, seen));
            });
            list.defer_write(word.as_ptr().cast(), crate::queue::Written::Value(5 + i as u64), 8);
            list.close();
        }
        let before = finished_beside();
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        // Left (unless a diagnostics build captures): its value is known
        // before it is in memory.
        if VALUE.load(Acquire) != 0 {
            assert_eq!(pending_value(at, 8), Some(5));
            assert_eq!(pending_value(at, 4), Some(5));
            assert_eq!(pending_value(at + 8, 8), None);
        }
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        settle(By::Signal);
        drop(flights);
        assert_eq!(
            *order.lock().unwrap(),
            [(0, 0), (1, 5)],
            "the first's work for after ran first, and its write was there before the second's"
        );
        assert_eq!(word.load(Acquire), 6, "the second's write is the last");
        assert_eq!(pending_value(at, 8), None, "nothing is left");
        // (A diagnostics build that captures waits for every submission.)
        #[cfg(not(feature = "diagnostics"))]
        assert!(finished_beside() > before, "the first was finished beside the second");
        let _ = before;
        drop(back);
        drop(take_done());
    }

    /// mac: with flights, a step of ours that writes only the list's own
    /// memory (`Step::Own`) does not finish the one left; one that reads
    /// what the one left writes (here its bottom-of-pipe word) waits for it.
    #[test]
    fn with_flights_a_step_on_the_lists_own_memory_does_not_wait() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let word = Box::new(AtomicU64::new(0));
        let flights = Flights::on();
        settle(By::Signal);
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let at = word.as_ptr() as usize;
        for reads_the_word in [false, true] {
            order.lock().unwrap().clear();
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            let log = order.clone();
            lists[0].defer_after(move || log.lock().unwrap().push("the first has run"));
            lists[0].defer_write(word.as_ptr().cast(), crate::queue::Written::Value(9), 8);
            let log = order.clone();
            let (from, len) = if reads_the_word { (at, 8) } else { (0, 0) };
            lists[1].defer_own(from, len, move || {
                // SAFETY: the test's word, alive until the end.
                let seen = unsafe { (*(at as *const AtomicU64)).load(Acquire) };
                log.lock().unwrap().push(if seen == 9 { "the second's step, after" } else { "the second's step, before" });
            });
            lists.iter().for_each(|l| l.close());
            let before = flights::finished_for(flights::Why::Host);
            let mut back = host.execute_title(1, vec![lists[0].clone()]);
            back.extend(host.execute_title(1, vec![lists[1].clone()]));
            settle(By::Signal);
            let order = order.lock().unwrap().clone();
            if reads_the_word {
                // Finished first (for the step, or as its GPU work was
                // done): the word is there when the step reads it.
                assert_eq!(order, ["the first has run", "the second's step, after"]);
            } else {
                assert!(order.contains(&"the first has run") && order.len() == 2, "{order:?}");
                assert_eq!(
                    flights::finished_for(flights::Why::Host),
                    before,
                    "a step on the list's own memory does not finish the one left"
                );
            }
            word.store(0, Release);
            drop(back);
            drop(take_done());
        }
        drop(flights);
    }

    /// mac: with flights, a step of the next submission that could see
    /// what the one left owes (here a step of ours) finishes it first.
    #[test]
    fn with_flights_a_step_of_ours_waits_for_the_one_left() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let flights = Flights::on();
        settle(By::Signal);
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        let log = order.clone();
        lists[0].defer_after(move || log.lock().unwrap().push("the first has run"));
        let log = order.clone();
        lists[1].defer_host(move || log.lock().unwrap().push("the second's step"));
        lists.iter().for_each(|l| l.close());
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        settle(By::Signal);
        drop(flights);
        assert_eq!(*order.lock().unwrap(), ["the first has run", "the second's step"]);
        drop(back);
        drop(take_done());
    }

    /// mac: E5's counter: a give
    /// that finishes the one left while it still runs (held on the GPU) is
    /// counted once, by what the next had on it: nothing, when its
    /// bottom-of-pipe word goes to memory of ours; with `alias`, its landing
    /// writing aliased memory, when the word goes to an aliased page. Needs
    /// Rosetta (the aliasing) and the heap sync ahead
    /// (`MACBOX_ASYNC_HEAP_SYNC=1`, else every flight is finished at the
    /// heap sync, before the give).
    #[test]
    fn with_flights_a_give_beside_a_running_one_is_counted_by_its_class() {
        use super::flights::two::{Class, total};
        let Some(host) = host() else {
            return; // no host GPU here
        };
        // (Before the guard: written by what the guard's drop finishes.)
        let word = Box::new(AtomicU64::new(0));
        let flights = Flights::on();
        flights::FORCED_ALIAS.store(true, Relaxed);
        if !crate::watch::rosetta() || !crate::descriptor::ahead::on() {
            flights::FORCED_ALIAS.store(false, Relaxed);
            eprintln!("skipped: needs Rosetta and MACBOX_ASYNC_HEAP_SYNC=1");
            return;
        }
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let aliased = crate::watch::tests::pool(1);
        assert!(crate::alias::alias_region(aliased, page, false));
        for (at, class) in [(word.as_ptr() as usize, Class::Free), (aliased, Class::InPlace)] {
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            lists[0].defer_write((at as *mut u64).cast(), crate::queue::Written::Value(7), 8);
            lists.iter().for_each(|l| l.close());
            let counted: Vec<u64> =
                [Class::Every, Class::Uploads, Class::TwoAddress, Class::InPlace, Class::Free].map(total).to_vec();
            let gate = hold_queue(host, 300);
            let mut back = host.execute_title(1, vec![lists[0].clone()]);
            let left = VALUE.load(Acquire) != 0;
            back.extend(host.execute_title(1, vec![lists[1].clone()]));
            gate.join().unwrap();
            settle(By::Signal);
            let now: Vec<u64> =
                [Class::Every, Class::Uploads, Class::TwoAddress, Class::InPlace, Class::Free].map(total).to_vec();
            // (A diagnostics build that captures waits for every submission.)
            if cfg!(not(feature = "diagnostics")) && left {
                let added: Vec<u64> = now.iter().zip(&counted).map(|(n, c)| n - c).collect();
                let mut wanted = vec![0; 5];
                wanted[class as usize] = 1;
                assert_eq!(added, wanted, "{class:?}: the give counted once, there");
            }
            // SAFETY: the word written, as the test's memory.
            assert_eq!(unsafe { (at as *const u64).read_volatile() }, 7, "{class:?}: the word landed");
            drop(back);
            drop(take_done());
        }
        drop(flights);
    }

    /// mac: with flights and `MACBOX_FLIGHTS_WITH=alias` (E2 of
    /// `internal notes`): the next submission's texture
    /// upload from memory the one left writes (here on the GPU, through an
    /// aliased buffer, a range it declared) finishes that one first and
    /// uploads what it wrote; a texture elsewhere is uploaded beside it,
    /// also while the one left has an upload list of its own (the other
    /// list and staging are taken). Needs Rosetta (the aliasing) and the
    /// heap sync ahead (`MACBOX_ASYNC_HEAP_SYNC=1`, as the launcher sets
    /// it): without it every flight is finished at the heap sync, before
    /// the uploads.
    #[test]
    fn with_flights_an_upload_from_memory_the_one_left_writes_waits() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let flights = Flights::on();
        flights::FORCED_ALIAS.store(true, Relaxed);
        if !crate::watch::rosetta() || !crate::descriptor::ahead::on() {
            flights::FORCED_ALIAS.store(false, Relaxed);
            eprintln!("skipped: needs Rosetta and MACBOX_ASYNC_HEAP_SYNC=1");
            return;
        }
        settle(By::Signal);
        let page = crate::watch::PAGE;
        // A page of aliased memory, and one elsewhere: an RGBA8 128x128
        // linear texture over each.
        let aliased = crate::watch::tests::pool(1);
        assert!(crate::alias::alias_region(aliased, page, false));
        let shadow = crate::shadow::find_aliased(aliased as u64, (aliased + page) as u64).expect("an aliased copy");
        let elsewhere = crate::watch::tests::pool(1);
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let texture = |at: usize| {
            // SAFETY: the texture's own page.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0x11, page) };
            let words: [u32; 14] = [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
            let mut object = std::ptr::null();
            let made = crate::resource::create_at_address(std::ptr::null(), at as u64, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut object);
            assert_eq!(made, 0);
            let copy = crate::resource::host_copy(object).expect("a host texture");
            let staging = crate::texture::staging(object, &copy.texture).expect("staging");
            // Uploaded once (0x11), so that only a change uploads again.
            let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let _ = crate::bindless::uploads(&[], &[(staging, copy.clone())]);
            (object, copy)
        };
        for (at, of_the_one_left) in [(elsewhere, false), (aliased, true)] {
            let (object, copy) = texture(at);
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            // The first writes 0x22 over the aliased page on the GPU, as it
            // declares; the second samples the texture.
            let (up, data) = host.upload_buffer(page as u64).expect("an upload buffer");
            // SAFETY: the upload buffer's own mapping, `page` bytes.
            unsafe { std::ptr::write_bytes(data, 0x22, page) };
            // SAFETY: an open list; both buffers hold `page` bytes there.
            unsafe { lists[0].list.CopyBufferRegion(&shadow.buffer, shadow.offset(aliased as u64), &up, 0, page as u64) };
            lists[0].keep(&up);
            shadow.gpu_writes(&lists[0], aliased as u64, page as u64, false);
            crate::texture::upload(&lists[1], object, &copy.texture);
            lists.iter().for_each(|l| l.close());
            let (finishes, uploads) = (flights::finished_for(flights::Why::Uploads), crate::texture::uploads(object));
            let mut back = host.execute_title(1, vec![lists[0].clone()]);
            let left = VALUE.load(Acquire) != 0;
            if !of_the_one_left {
                // A change the title made itself, which the second uploads.
                // SAFETY: the texture's own page.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0x33, page) };
            }
            back.extend(host.execute_title(1, vec![lists[1].clone()]));
            settle(By::Signal);
            // SAFETY: the texture's own page.
            let byte = unsafe { (at as *const u8).read_volatile() };
            assert_eq!(byte, if of_the_one_left { 0x22 } else { 0x33 });
            assert_eq!(crate::texture::uploads(object), uploads + 1, "uploaded again, the new bytes (the one left's: {of_the_one_left})");
            // (Left unless a diagnostics build captures.)
            if left {
                assert_eq!(
                    flights::finished_for(flights::Why::Uploads),
                    finishes + u64::from(of_the_one_left),
                    "finished for the upload only where it writes the texture's memory"
                );
            }
            drop(back);
            drop(take_done());
        }
        // The one left has an upload list of its own (its texture changed):
        // the next one's uploads take the other list and staging, and do
        // not finish it for that.
        let memory = [0, 1].map(|_| crate::watch::tests::pool(1));
        let (first, firsts) = texture(memory[0]);
        let (second, seconds) = texture(memory[1]);
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        crate::texture::upload(&lists[0], first, &firsts.texture);
        crate::texture::upload(&lists[1], second, &seconds.texture);
        lists.iter().for_each(|l| l.close());
        for at in memory {
            // SAFETY: a texture's own page.
            unsafe { std::ptr::write_bytes(at as *mut u8, 0x44, page) };
        }
        let finishes = flights::finished_for(flights::Why::Uploads);
        let slot = crate::texture::upload_slot();
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        let left = VALUE.load(Acquire) != 0;
        assert_eq!(crate::texture::upload_slot(), slot ^ 1, "the first's uploads took a slot");
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        assert_eq!(crate::texture::upload_slot(), slot, "the second's took the other");
        settle(By::Signal);
        assert_eq!(crate::texture::uploads(first), 2);
        assert_eq!(crate::texture::uploads(second), 2);
        if left {
            assert_eq!(flights::finished_for(flights::Why::Uploads), finishes, "not finished for its upload list");
        }
        drop(back);
        drop(take_done());
        flights::FORCED_ALIAS.store(false, Relaxed);
        drop(flights);
    }

    /// mac: what the host queue runs from now on waits for a fence of the
    /// test's, which a thread of the test's signals `ms` from now: a
    /// submission left meanwhile stays unfinished on the GPU that long.
    /// Join it before looking at what ran.
    fn hold_queue(host: &Host, ms: u64) -> std::thread::JoinHandle<()> {
        // SAFETY: plain object creation; our queue waits for it.
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        // SAFETY: as above.
        unsafe { host.queue().Wait(&gate, 1) }.unwrap();
        struct Gate(ID3D12Fence);
        // SAFETY: D3D12 fences are free-threaded.
        unsafe impl Send for Gate {}
        let gate = Gate(gate);
        std::thread::spawn(move || {
            let gate = gate;
            std::thread::sleep(Duration::from_millis(ms));
            // SAFETY: a CPU signal of the test's fence.
            unsafe { gate.0.Signal(1) }.unwrap();
        })
    }

    /// mac: with flights, a host copy the title had not written when the
    /// next submission asked for it, beside the one left whose landing then
    /// writes its memory (as a texture read back into a buffer lands): the
    /// ask is kept and made after the finish, so the next submission reads
    /// the landed bytes, not the copy's old ones. Needs the heap sync ahead
    /// (`MACBOX_ASYNC_HEAP_SYNC=1`, else every flight is finished at the
    /// heap sync) and tracked memory (`MACBOX_FAULT_TRACKING=1`, else no
    /// copy is clean).
    ///
    /// The same with `alias,uploads2` (E2c), where the ask is set aside and
    /// made after the finish because the landing told the copy.
    #[test]
    fn with_flights_a_clean_copy_the_one_left_lands_in_is_read_after_it() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        a_clean_copy_is_read_after_the_landing(host, None);
        a_clean_copy_is_read_after_the_landing(host, Some(Rule::E2c));
    }

    fn a_clean_copy_is_read_after_the_landing(host: &Host, rule: Option<Rule>) {
        let (flights, switches) = match rule {
            None => (Some(Flights::on()), None),
            Some(rule) => match E2b::on(rule) {
                Some(switches) => (None, Some(switches)),
                None => return,
            },
        };
        if !crate::descriptor::ahead::on() || !crate::watch::fault_tracking() {
            eprintln!("skipped: needs MACBOX_ASYNC_HEAP_SYNC=1 and MACBOX_FAULT_TRACKING=1");
            return;
        }
        let counts = flights::uploads2_counts();
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let p = crate::watch::tests::pool(1);
        // SAFETY: the pool's page.
        unsafe { std::ptr::write_bytes(p as *mut u8, 0x11, page) };
        crate::shadow::register(p, p as u64, page as u64);
        let copy = crate::shadow::find(p as u64, page as u64).expect("a host copy");
        assert!(!copy.is_aliased());
        let _ = copy.update(p, page);
        assert!(copy.clean(), "current and tracked");
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        // The first lands 0x22 over the page when it is finished.
        lists[0].note_landing(p, page);
        lists[0].defer_after(move || {
            let _writing = crate::watch::writing(p, page);
            // SAFETY: the pool's page.
            unsafe { std::ptr::write_bytes(p as *mut u8, 0x22, page) };
        });
        // The second asks for the copy: its only step.
        copy.refresh(&lists[1], p as u64, page as u64);
        lists.iter().for_each(|l| l.close());
        let flushes = flights::finished_for(flights::Why::Flush);
        // The first is held on the host queue until well after the second
        // was prepared: else its GPU work could be found done (and it
        // finished) before the second asks.
        let opener = hold_queue(host, 300);
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        let left = VALUE.load(Acquire) != 0;
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        opener.join().unwrap();
        // The copy as the second went to the GPU with it.
        let read = copy.read_host(p as u64, 1)[0];
        settle(By::Signal);
        drop(flights);
        drop(switches);
        assert_eq!(read, 0x2222_2222, "the second read what the first landed ({rule:?})");
        // (Left unless a diagnostics build captures.)
        if left {
            assert_eq!(flights::finished_for(flights::Why::Flush), flushes + 1, "finished for the held refresh");
            if rule.is_some() {
                let now = flights::uploads2_counts();
                assert_eq!([now[6] - counts[6], now[7] - counts[7]], [1, 1], "set aside, and made as told");
            }
        }
        crate::shadow::unregister(p, p as u64);
        drop(back);
        drop(take_done());
    }

    /// mac: with flights and `MACBOX_FLIGHTS_WITH=alias,writes` (E3 of
    /// `internal notes`): two submissions declare that their
    /// shaders write the same unmarked range of an aliased region, and both
    /// write it on the GPU. The second's declaration does not finish the
    /// first; each one's copy-back tells the trackers over the range (twice
    /// the bytes told), and a texture there is uploaded with the second's
    /// bytes. A declaration on a host copy still finishes the one left.
    /// Needs Rosetta and the heap sync ahead (`MACBOX_ASYNC_HEAP_SYNC=1`).
    #[test]
    fn with_flights_writes_a_declaration_in_aliased_memory_does_not_wait() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let flights = Flights::on();
        flights::FORCED_ALIAS.store(true, Relaxed);
        flights::FORCED_WRITES.store(true, Relaxed);
        let off = || {
            flights::FORCED_WRITES.store(false, Relaxed);
            flights::FORCED_ALIAS.store(false, Relaxed);
        };
        if !crate::watch::rosetta() || !crate::descriptor::ahead::on() {
            off();
            eprintln!("skipped: needs Rosetta and MACBOX_ASYNC_HEAP_SYNC=1");
            return;
        }
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let aliased = crate::watch::tests::pool(1);
        assert!(crate::alias::alias_region(aliased, page, false));
        let shadow = crate::shadow::find_aliased(aliased as u64, (aliased + page) as u64).expect("an aliased copy");
        let plain = crate::watch::tests::pool(1);
        crate::shadow::register(plain, plain as u64, page as u64);
        let host_copy = crate::shadow::find(plain as u64, page as u64).expect("a host copy");
        assert!(!host_copy.is_aliased());
        // A texture over the aliased page, uploaded once (0x11).
        // SAFETY: the page.
        unsafe { std::ptr::write_bytes(aliased as *mut u8, 0x11, page) };
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let words: [u32; 14] = [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut object = std::ptr::null();
        let made = crate::resource::create_at_address(std::ptr::null(), aliased as u64, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut object);
        assert_eq!(made, 0);
        let copy = crate::resource::host_copy(object).expect("a host texture");
        {
            let staging = crate::texture::staging(object, &copy.texture).expect("staging");
            let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let _ = crate::bindless::uploads(&[], &[(staging, copy.clone())]);
        }
        // A list writing `byte` over the aliased page on the GPU, as it declares.
        let writer = |byte: u8| {
            let list = std::sync::Arc::new(host.new_list().unwrap());
            let (up, data) = host.upload_buffer(page as u64).expect("an upload buffer");
            // SAFETY: the upload buffer's own mapping, `page` bytes.
            unsafe { std::ptr::write_bytes(data, byte, page) };
            // SAFETY: an open list; both buffers hold `page` bytes there.
            unsafe { list.list.CopyBufferRegion(&shadow.buffer, shadow.offset(aliased as u64), &up, 0, page as u64) };
            list.keep(&up);
            shadow.gpu_writes(&list, aliased as u64, page as u64, false);
            list
        };
        let (first, second) = (writer(0x22), writer(0x33));
        // The second also declares a write in a host copy, after: that one
        // finishes the first.
        host_copy.gpu_writes(&second, plain as u64, page as u64, false);
        [&first, &second].iter().for_each(|l| l.close());
        let (told, writes) = (crate::alias::noted_bytes(), flights::finished_for(flights::Why::Write));
        let finished = finished_beside();
        // The first stays on the GPU until the second's host-copy
        // declaration finishes it.
        let opener = hold_queue(host, 300);
        let mut back = host.execute_title(1, vec![first.clone()]);
        let left = VALUE.load(Acquire) != 0;
        back.extend(host.execute_title(1, vec![second.clone()]));
        opener.join().unwrap();
        settle(By::Signal);
        assert_eq!(crate::alias::noted_bytes() - told, 2 * page as u64, "each submission told its own writes");
        if left {
            assert_eq!(finished_beside(), finished + 1, "finished once while the second was prepared");
            assert_eq!(
                flights::finished_for(flights::Why::Write),
                writes + 1,
                "by the declaration in the host copy, not the one in aliased memory"
            );
        }
        // The texture's next upload has the second's bytes.
        let reader = std::sync::Arc::new(host.new_list().unwrap());
        crate::texture::upload(&reader, object, &copy.texture);
        reader.close();
        let uploads = crate::texture::uploads(object);
        back.extend(host.execute_title(1, vec![reader.clone()]));
        settle(By::Signal);
        // SAFETY: the page.
        assert_eq!(unsafe { (aliased as *const u8).read_volatile() }, 0x33);
        assert_eq!(crate::texture::uploads(object), uploads + 1, "told: uploaded again");
        off();
        drop(flights);
        crate::shadow::unregister(plain, plain as u64);
        drop(back);
        drop(take_done());
    }

    /// mac: the two rules for the texture uploads beside the one left that
    /// never finish it: E2b (`uploads`) and E2c (`uploads2`).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Rule {
        E2b,
        E2c,
    }

    /// mac: a rule's switches for a test (flights, `alias`, `uploads` or
    /// `uploads2`), off again when dropped; `None` (and a line) where the
    /// test cannot run: it needs Rosetta (the aliasing) and the heap sync
    /// ahead (`MACBOX_ASYNC_HEAP_SYNC=1`, else every flight is finished at
    /// the heap sync, before the uploads).
    struct E2b(#[allow(dead_code)] Flights);

    impl E2b {
        fn on(rule: Rule) -> Option<E2b> {
            let flights = Flights::on();
            if !crate::watch::rosetta() || !crate::descriptor::ahead::on() {
                eprintln!("skipped: needs Rosetta and MACBOX_ASYNC_HEAP_SYNC=1");
                return None;
            }
            flights::FORCED_ALIAS.store(true, Relaxed);
            match rule {
                Rule::E2b => flights::FORCED_UPLOADS.store(true, Relaxed),
                Rule::E2c => flights::FORCED_UPLOADS2.store(true, Relaxed),
            }
            Some(E2b(flights))
        }
    }

    impl Drop for E2b {
        fn drop(&mut self) {
            flights::FORCED_UPLOADS2.store(false, Relaxed);
            flights::FORCED_UPLOADS.store(false, Relaxed);
            flights::FORCED_ALIAS.store(false, Relaxed);
        }
    }

    /// mac: whether texture `object` (host texture `copy`) is tracked (E2c:
    /// else it is read once, after the finish, and no tracker is told).
    fn tracked(object: crate::object::This, copy: &crate::resource::HostTexture) -> bool {
        let staging = crate::texture::staging(object, &copy.texture).expect("staging");
        staging.beside() != crate::flights::Beside::Later(crate::flights::Kept::Untracked)
    }

    /// mac: an RGBA8 128x128 linear texture over the page at `at`, its
    /// bytes 0x11, uploaded once (so that only a change uploads it again).
    fn texture_over(host: &Host, at: usize) -> (crate::object::This, std::sync::Arc<crate::resource::HostTexture>) {
        // SAFETY: the texture's own page.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x11, crate::watch::PAGE) };
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let words: [u32; 14] = [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut object = std::ptr::null();
        let made = crate::resource::create_at_address(std::ptr::null(), at as u64, words.as_ptr().cast(), 0, std::ptr::null(), &iid, &mut object);
        assert_eq!(made, 0);
        let copy = crate::resource::host_copy(object).expect("a host texture");
        let staging = crate::texture::staging(object, &copy.texture).expect("staging");
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let _ = crate::bindless::uploads(&[], &[(staging, copy.clone())]);
        (object, copy)
    }

    /// mac: `list` uploads texture `object` (host texture `copy`) and then
    /// copies its first subresource into a read-back buffer: the bytes it
    /// will hold once the list has run.
    fn upload_and_read(
        host: &Host,
        list: &HostList,
        object: crate::object::This,
        copy: &crate::resource::HostTexture,
    ) -> (ID3D12Resource, *const u8, usize) {
        crate::texture::upload(list, object, &copy.texture);
        // SAFETY: a live texture; outputs for one subresource.
        let (footprint, total) = unsafe {
            let desc = copy.texture.GetDesc();
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0u64;
            host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            (footprint, total)
        };
        let (back, data) = host.readback_buffer(total).expect("a read-back buffer");
        const COPY_SOURCE: u32 = 0x800;
        crate::list::ensure_state(list, object, COPY_SOURCE);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the copy does not release.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the texture is a copy source from here.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        list.keep(&back);
        (back, data.cast_const(), total as usize)
    }

    /// mac: with flights and `MACBOX_FLIGHTS_WITH=alias,uploads` (E2b of
    /// `internal notes`): the first submission, held on the
    /// host queue, writes a texture's title memory on the GPU through an
    /// aliased buffer (a range it declares); the second, prepared beside it,
    /// uploads the texture and copies it out. The upload does not finish the
    /// first: the texture is kept for after its finish (here just before
    /// the second goes to the GPU) and brought up then, so the second holds
    /// the first's bytes, not the old ones. A texture elsewhere, which the
    /// title changed, is uploaded beside it with the title's bytes and not
    /// kept.
    ///
    /// The same with `alias,uploads2` (E2c): the texture the first writes is
    /// unchanged at the check, so it is not read then; the first's landing
    /// tells its tracker (the declared range's copy-back), and it is brought
    /// up after the finish as told (or, not tracked, read once after it).
    /// The one elsewhere changed where nothing writes in place: read beside.
    #[test]
    fn with_flights_uploads_a_texture_the_one_left_writes_is_brought_up_after_it() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        for rule in [Rule::E2b, Rule::E2c] {
            the_one_left_writes_a_texture(host, rule);
        }
    }

    fn the_one_left_writes_a_texture(host: &Host, rule: Rule) {
        let Some(switches) = E2b::on(rule) else { return };
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let aliased = crate::watch::tests::pool(1);
        assert!(crate::alias::alias_region(aliased, page, false));
        let shadow = crate::shadow::find_aliased(aliased as u64, (aliased + page) as u64).expect("an aliased copy");
        let elsewhere = crate::watch::tests::pool(1);
        for (at, of_the_one_left) in [(elsewhere, false), (aliased, true)] {
            let (object, copy) = texture_over(host, at);
            let is_tracked = tracked(object, &copy);
            let counts = flights::uploads2_counts();
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            // The first writes 0x22 over the aliased page on the GPU, as it
            // declares.
            let (up, data) = host.upload_buffer(page as u64).expect("an upload buffer");
            // SAFETY: the upload buffer's own mapping, `page` bytes.
            unsafe { std::ptr::write_bytes(data, 0x22, page) };
            // SAFETY: an open list; both buffers hold `page` bytes there.
            unsafe { lists[0].list.CopyBufferRegion(&shadow.buffer, shadow.offset(aliased as u64), &up, 0, page as u64) };
            lists[0].keep(&up);
            shadow.gpu_writes(&lists[0], aliased as u64, page as u64, false);
            let (_back, read, bytes) = upload_and_read(host, &lists[1], object, &copy);
            lists.iter().for_each(|l| l.close());
            let finishes = flights::finished_for(flights::Why::Uploads);
            let kept = flights::kept_for(crate::flights::MET_DECLARED);
            let (landed, landed_uploads) = flights::landed();
            let uploads_before = crate::texture::uploads(object);
            // Held until well after the second was prepared.
            let opener = hold_queue(host, 300);
            let mut back = host.execute_title(1, vec![lists[0].clone()]);
            let left = VALUE.load(Acquire) != 0;
            if !of_the_one_left {
                // A change the title made itself, which the second uploads.
                // SAFETY: the texture's own page.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0x33, page) };
            }
            back.extend(host.execute_title(1, vec![lists[1].clone()]));
            opener.join().unwrap();
            settle(By::Signal);
            let want = if of_the_one_left { 0x22 } else { 0x33 };
            // SAFETY: the read-back buffer's mapping; its list has run.
            let texels = unsafe { std::slice::from_raw_parts(read, bytes) };
            assert!(
                texels.iter().all(|&b| b == want),
                "the second's texture holds {want:#x} (the one left's: {of_the_one_left}), first bytes {:x?}",
                &texels[..8]
            );
            assert_eq!(crate::texture::uploads(object), uploads_before + 1, "uploaded again");
            // (Left unless a diagnostics build captures.)
            if left {
                assert_eq!(flights::finished_for(flights::Why::Uploads), finishes, "never finished for the uploads");
                let more = u64::from(of_the_one_left);
                if rule == Rule::E2b {
                    assert_eq!(flights::kept_for(crate::flights::MET_DECLARED), kept + more, "kept only where it writes");
                    assert_eq!(flights::landed(), (landed + more, landed_uploads + more), "brought up after its finish");
                } else {
                    // [changed, kept in place, kept untracked, now, told
                    // (unchanged), told (read beside), stashed, made].
                    let now = flights::uploads2_counts();
                    let d: Vec<u64> = now.iter().zip(&counts).map(|(a, b)| a - b).collect();
                    let want = match (is_tracked, of_the_one_left) {
                        // Changed by the title elsewhere: read beside it.
                        (true, false) => [1, 0, 0, 1, 0, 0],
                        // Unchanged, told by the first's landing.
                        (true, true) => [0, 0, 0, 0, 1, 0],
                        // Not tracked: read once, after its finish.
                        (false, _) => [1, 0, 1, 0, 0, 0],
                    };
                    assert_eq!(d[..6], want, "E2c's path for the texture (tracked {is_tracked}, the first's {of_the_one_left})");
                }
            }
            drop(back);
            drop(take_done());
        }
        drop(switches);
    }

    /// mac: as above, with the texture over another address of the pages
    /// the one left lands in: it writes a host copy of one view of two
    /// (the runtime's links between them), declares that, and its landing
    /// copies the bytes back there; the texture is over the other view. It
    /// is kept for after the finish as at another address of such a page,
    /// and the second holds the landed bytes.
    ///
    /// With `uploads2` (E2c): unchanged at the check, not read then; the
    /// landing's copy-back marks the trackers at both addresses, and it is
    /// brought up after the finish as told.
    #[test]
    fn with_flights_uploads_a_texture_shown_where_the_one_left_lands_is_brought_up_after_it() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        for rule in [Rule::E2b, Rule::E2c] {
            the_one_left_lands_at_another_address(host, rule);
        }
    }

    fn the_one_left_lands_at_another_address(host: &Host, rule: Rule) {
        let Some(switches) = E2b::on(rule) else { return };
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let (a, b) = crate::watch::tests::twin_views(1);
        let (object, copy) = texture_over(host, b);
        let (is_tracked, counts) = (tracked(object, &copy), flights::uploads2_counts());
        crate::shadow::register(a, a as u64, page as u64);
        let host_copy = crate::shadow::find(a as u64, page as u64).expect("a host copy");
        assert!(!host_copy.is_aliased());
        let _ = host_copy.update(a, page);
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        // The first writes 0x55 over its host copy of view `a` on the GPU,
        // as it declares: its landing copies that back into title memory.
        let (up, data) = host.upload_buffer(page as u64).expect("an upload buffer");
        // SAFETY: the upload buffer's own mapping, `page` bytes.
        unsafe { std::ptr::write_bytes(data, 0x55, page) };
        host_copy.gpu_writes(&lists[0], a as u64, page as u64, false);
        // SAFETY: an open list; both buffers hold `page` bytes there.
        unsafe { lists[0].list.CopyBufferRegion(&host_copy.buffer, host_copy.offset(a as u64), &up, 0, page as u64) };
        lists[0].keep(&up);
        let (_back, read, bytes) = upload_and_read(host, &lists[1], object, &copy);
        lists.iter().for_each(|l| l.close());
        let (finishes, kept) = (flights::finished_for(flights::Why::Uploads), flights::kept_for(crate::flights::MET_OTHER));
        let opener = hold_queue(host, 300);
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        let left = VALUE.load(Acquire) != 0;
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        opener.join().unwrap();
        settle(By::Signal);
        // SAFETY: the other view of the page.
        assert_eq!(unsafe { (b as *const u8).read_volatile() }, 0x55, "landed, and shown at the texture's address");
        // SAFETY: the read-back buffer's mapping; its list has run.
        let texels = unsafe { std::slice::from_raw_parts(read, bytes) };
        assert!(texels.iter().all(|&x| x == 0x55), "the landed bytes, first bytes {:x?}", &texels[..8]);
        if left {
            assert_eq!(flights::finished_for(flights::Why::Uploads), finishes, "never finished for the uploads");
            if rule == Rule::E2b {
                assert_eq!(flights::kept_for(crate::flights::MET_OTHER), kept + 1, "kept as at another address");
            } else {
                let now = flights::uploads2_counts();
                let d: Vec<u64> = now.iter().zip(&counts).map(|(a, b)| a - b).collect();
                // [changed, kept in place, kept untracked, now, told
                // (unchanged), told (read beside)].
                let want = if is_tracked { [0, 0, 0, 0, 1, 0] } else { [1, 0, 1, 0, 0, 0] };
                assert_eq!(d[..6], want, "E2c's path (tracked {is_tracked})");
            }
        }
        crate::shadow::unregister(a, a as u64);
        drop(back);
        drop(take_done());
        drop(switches);
    }

    /// mac: E2c (`MACBOX_FLIGHTS_WITH=alias,uploads2`): the first
    /// submission's landing writes the memory of a texture the second
    /// uploads, with nothing declared (work for after, written as a texture
    /// copy-back or read-back lands, `crate::watch::writing`). The texture is
    /// unchanged when the second's uploads are sorted beside the first, so
    /// it is not read then; the landing's marks bring it up after the
    /// finish, in the same upload list, from the state it was in, so the
    /// second holds the landed bytes. A texture beside it that nothing
    /// wrote is not uploaded at all. Needs tracked memory
    /// (`MACBOX_FAULT_TRACKING=1`), Rosetta and the heap sync ahead.
    #[test]
    fn with_flights_uploads2_a_texture_the_landing_writes_unchanged_is_brought_up_through_its_marks() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !crate::watch::fault_tracking() {
            eprintln!("skipped: needs MACBOX_FAULT_TRACKING=1");
            return;
        }
        let Some(switches) = E2b::on(Rule::E2c) else { return };
        settle(By::Signal);
        let page = crate::watch::PAGE;
        let (written, untouched) = (crate::watch::tests::pool(1), crate::watch::tests::pool(1));
        let (object, copy) = texture_over(host, written);
        let (other, other_copy) = texture_over(host, untouched);
        assert!(tracked(object, &copy) && tracked(other, &other_copy), "tracked textures");
        let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
        // The first lands 0x44 over the texture's page when it is finished,
        // declaring nothing.
        lists[0].defer_after(move || {
            let _writing = crate::watch::writing(written, page);
            // SAFETY: the pool's page.
            unsafe { std::ptr::write_bytes(written as *mut u8, 0x44, page) };
        });
        let (_back, read, bytes) = upload_and_read(host, &lists[1], object, &copy);
        // The other is read by the second too (its bytes on the GPU are not
        // asked: `texture_over`'s first upload list is never run).
        crate::texture::upload(&lists[1], other, &other_copy.texture);
        lists.iter().for_each(|l| l.close());
        let (finishes, counts) = (flights::finished_for(flights::Why::Uploads), flights::uploads2_counts());
        let uploads = [object, other].map(crate::texture::uploads);
        let opener = hold_queue(host, 300);
        let mut back = host.execute_title(1, vec![lists[0].clone()]);
        let left = VALUE.load(Acquire) != 0;
        back.extend(host.execute_title(1, vec![lists[1].clone()]));
        opener.join().unwrap();
        settle(By::Signal);
        // SAFETY: the read-back buffer's mapping; its list has run.
        let texels = unsafe { std::slice::from_raw_parts(read, bytes) };
        assert!(texels.iter().all(|&x| x == 0x44), "the landed bytes, first bytes {:x?}", &texels[..8]);
        assert_eq!(
            [object, other].map(crate::texture::uploads),
            [uploads[0] + 1, uploads[1]],
            "the landed one uploaded once, the other not"
        );
        if left {
            assert_eq!(flights::finished_for(flights::Why::Uploads), finishes, "never finished for the uploads");
            let now = flights::uploads2_counts();
            let d: Vec<u64> = now.iter().zip(&counts).map(|(a, b)| a - b).collect();
            // Both unchanged at the check; the landed one told.
            assert_eq!(d[..6], [0, 0, 0, 0, 1, 0], "brought up through the landing's marks");
        }
        drop(back);
        drop(take_done());
        drop(switches);
    }

    /// A title submission left to the host GPU owes its bottom-of-pipe
    /// write until something waits for it; then the write is there, the
    /// mark shows it ran, and its list comes back.
    #[test]
    fn a_submission_left_is_finished_by_what_waits_for_it() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let word = Box::new(AtomicU64::new(0));
        let _exclusive = Exclusive::enter(true, false, false);
        let list = std::sync::Arc::new(host.new_list().unwrap());
        list.defer_write(word.as_ptr().cast(), crate::queue::Written::Value(7), 8);
        list.close();
        let back = host.execute_title(1, vec![list.clone()]);
        // Left (or waited for, in a diagnostics build that captures): a
        // Signal finishes it, if our thread has not already.
        settle(By::Signal);
        FORCED.store(false, Relaxed);
        assert_eq!(word.load(Acquire), 7, "the bottom-of-pipe write was made");
        // Its list is held by nobody else once the finished ones are given
        // up (our thread may be giving it up just now).
        drop(back);
        drop(take_done());
        let asked = Instant::now();
        while std::sync::Arc::strong_count(&list) > 1 && asked.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(std::sync::Arc::strong_count(&list), 1, "the list came back");
        // Under the lock nothing is left, and the last submission ran.
        let submitted = host.submissions(By::Ours, &[]);
        assert_eq!(VALUE.load(Acquire), 0);
        if let Some(mark) = host.mark() {
            assert!(
                mark.saw(*submitted),
                "the mark shows submission {}",
                *submitted
            );
        }
    }

    /// `MACBOX_COPY_ORDER=split` with submissions not waited for: a piece
    /// split at a list that starts after a copy (`copy_order_parts`) runs
    /// as two submissions, and the second's steps (the copy is its first)
    /// are done only when the first has run and been finished (its work
    /// for after is done). As one submission, every list's steps are done
    /// before any of it has run.
    #[test]
    fn a_split_piece_prepares_its_second_part_when_the_first_has_run() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(false, false, false);
        let _split = crate::mac_switches::tests::ForcedCopyOrder::on();
        for (forced, split) in [(true, true), (false, true), (true, false)] {
            FORCED.store(forced, Relaxed);
            let order = std::sync::Arc::new(Mutex::new(Vec::new()));
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            let log = order.clone();
            lists[0].defer_after(move || log.lock().unwrap().push("the first has run"));
            if split {
                lists[1].starts_after_copy();
            }
            let log = order.clone();
            lists[1].defer_host(move || log.lock().unwrap().push("the second's steps"));
            lists.iter().for_each(|l| l.close());
            let parts = copy_order_parts(lists.to_vec());
            assert_eq!(parts.len(), if split { 2 } else { 1 });
            let mut back = Vec::new();
            for part in parts {
                back.extend(host.execute_title(1, part));
            }
            settle(By::Signal);
            FORCED.store(false, Relaxed);
            let want = if split {
                ["the first has run", "the second's steps"]
            } else {
                ["the second's steps", "the first has run"]
            };
            assert_eq!(*order.lock().unwrap(), want, "not waited for: {forced}, split: {split}");
            drop(back);
            drop(take_done());
        }
    }

    /// mac (`MACBOX_LANDER`): a title list whose work for after (a
    /// stand-in for a copy-back: it runs in the landing, before the
    /// bottom-of-pipe writes and the Signals) writes `bytes` at `at`, after
    /// a pause; and, with `word`, a bottom-of-pipe write of 7 there.
    fn landing_list(host: &Host, at: usize, bytes: Vec<u8>, word: Option<&AtomicU64>, ms: u64) -> std::sync::Arc<HostList> {
        let list = std::sync::Arc::new(host.new_list().unwrap());
        let n = bytes.len();
        list.defer_after(move || {
            std::thread::sleep(Duration::from_millis(ms));
            // SAFETY: the test's own memory, alive until the test settles.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, n) };
        });
        list.note_landing(at, n);
        if let Some(word) = word {
            list.defer_write(word.as_ptr().cast(), crate::queue::Written::Value(7), 8);
        }
        list
    }

    /// mac (`MACBOX_LANDER=1`): the title learns that a submission ran
    /// (its bottom-of-pipe word, a Signal's settle) only once what the
    /// submission owes title memory is there.
    #[test]
    fn lander_tells_the_title_after_its_results_are_in_title_memory() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let title = vec![0u8; 8192];
        let (word, word2) = (Box::new(AtomicU64::new(0)), Box::new(AtomicU64::new(0)));
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(2, Relaxed);
        let at = title.as_ptr() as usize;
        let list = landing_list(host, at, vec![42; 8192], Some(&word), 60);
        list.close();
        let back = host.execute_title(1, vec![list]);
        // Landed by our threads (idle, then lander) with nothing waiting.
        let started = Instant::now();
        while word.load(Acquire) != 7 && started.elapsed() < Duration::from_secs(5) {
            std::hint::spin_loop();
        }
        // SAFETY: plain reads of the test's memory.
        let landed = (0..title.len()).all(|i| unsafe { std::ptr::read_volatile(title.as_ptr().add(i)) } == 42);
        assert_eq!(word.load(Acquire), 7, "the bottom-of-pipe write was made");
        assert!(landed, "what the submission owed was in title memory when its word was");
        // A Signal's settle returns after the landing.
        let list = landing_list(host, at, vec![43; 8192], Some(&word2), 60);
        list.close();
        let back2 = host.execute_title(1, vec![list]);
        settle(By::Signal);
        // SAFETY: as above.
        let landed = (0..title.len()).all(|i| unsafe { std::ptr::read_volatile(title.as_ptr().add(i)) } == 43);
        assert!(landed && word2.load(Acquire) == 7, "a Signal's settle came back before the landing");
        drop((back, back2));
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER=1`): the next submission's title copy into
    /// memory the landing of the one before writes waits for that landing
    /// (counted), so the copy's bytes are the ones that stay.
    #[test]
    fn lander_a_title_copy_into_what_a_landing_writes_waits_for_it() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let mut x = vec![0u8; 4096];
        let y = vec![9u8; 1024];
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(2, Relaxed);
        let before = crate::host::lander::waits(crate::host::lander::Why::Copy);
        let first = landing_list(host, x.as_ptr() as usize, vec![42; 4096], None, 150);
        first.close();
        let back = host.execute_title(1, vec![first]);
        let second = std::sync::Arc::new(host.new_list().unwrap());
        second.defer_copy(x.as_mut_ptr(), y.as_ptr(), 1024);
        second.close();
        let back2 = host.execute_title(1, vec![second]);
        settle(By::Signal);
        assert!(x[..1024].iter().all(|&b| b == 9), "the copy was made after the landing");
        assert!(x[1024..].iter().all(|&b| b == 42), "the landing was made");
        assert!(crate::host::lander::waits(crate::host::lander::Why::Copy) > before, "the copy waited, counted");
        drop((back, back2));
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER`): a sequence of submissions whose landings
    /// write title memory that the next one's title copy reads leaves the
    /// same bytes with the lander off, on, and on with verify (which finds
    /// no page differing).
    #[test]
    fn lander_leaves_the_same_title_memory_as_the_plain_finish() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let run = |mode: u8| {
            let a = vec![0u8; 4096];
            let mut b = vec![0u8; 4096 * 5];
            let _exclusive = Exclusive::enter(true, false, false);
            crate::host::lander::FORCED.store(mode, Relaxed);
            let mut backs = Vec::new();
            for k in 0..5u8 {
                let list = landing_list(host, a.as_ptr() as usize, vec![k + 1; 4096], None, 20);
                list.defer_copy(b[usize::from(k) * 4096..].as_mut_ptr(), a.as_ptr(), 4096);
                list.close();
                backs.push(host.execute_title(1, vec![list]));
            }
            settle(By::Signal);
            drop(backs);
            drop(take_done());
            (a, b)
        };
        let plain = run(1);
        assert!(plain.1.chunks(4096).enumerate().all(|(k, c)| c.iter().all(|&v| usize::from(v) == k)));
        assert_eq!(plain, run(2), "with the lander");
        assert_eq!(plain, run(3), "with the lander and verify");
        assert_eq!(crate::host::lander::differing(), 0, "verify found no page differing");
    }

    /// mac (`MACBOX_LANDER=2`): a list whose landing (its work for after,
    /// after `ms`) writes `bytes` at `at` and notes `n` in `order`; with
    /// `word`, a bottom-of-pipe write of 7 there.
    fn relay_list(
        host: &Host,
        at: usize,
        bytes: Vec<u8>,
        word: Option<&AtomicU64>,
        ms: u64,
        order: &std::sync::Arc<Mutex<Vec<u8>>>,
        n: u8,
    ) -> std::sync::Arc<HostList> {
        let list = landing_list(host, at, bytes, word, ms);
        let order = order.clone();
        list.defer_after(move || order.lock().unwrap_or_else(|e| e.into_inner()).push(n));
        list
    }

    /// mac (`MACBOX_LANDER=2`): three submissions given one after the
    /// other without waiting are in the air together and land in send
    /// order, though the first's landing is the slowest; the bottom-of-pipe
    /// word behind the second is not set before the first's results are in
    /// title memory.
    #[test]
    fn relay_three_in_the_air_land_in_send_order_and_tell_after_the_ones_before() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let (a, b, c) = (vec![0u8; 4096], vec![0u8; 4096], vec![0u8; 4096]);
        let (word2, word3) = (Box::new(AtomicU64::new(0)), Box::new(AtomicU64::new(0)));
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        let ahead = crate::host::relay::ahead();
        let mut backs = Vec::new();
        for (n, (mem, word, ms)) in [(&a, None, 120u64), (&b, Some(&*word2), 40), (&c, Some(&*word3), 0)].into_iter().enumerate() {
            let list = relay_list(host, mem.as_ptr() as usize, vec![n as u8 + 1; 4096], word, ms, &order, n as u8 + 1);
            list.close();
            backs.push(host.execute_title(1, vec![list]));
        }
        assert!(crate::host::relay::ahead() >= ahead + 2, "the second and third were given with others in the air");
        // The second's word, once set, finds the first's bytes landed.
        let started = Instant::now();
        while word2.load(Acquire) != 7 && started.elapsed() < Duration::from_secs(5) {
            std::hint::spin_loop();
        }
        // SAFETY: plain reads of the test's memory.
        let first = (0..a.len()).all(|i| unsafe { std::ptr::read_volatile(a.as_ptr().add(i)) } == 1);
        assert_eq!(word2.load(Acquire), 7, "the second's bottom-of-pipe write was made");
        assert!(first, "the first's results were in title memory when the second's word was set");
        settle(By::Signal);
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3], "landed in send order");
        assert!(b.iter().all(|&v| v == 2) && c.iter().all(|&v| v == 3) && word3.load(Acquire) == 7);
        assert!(!crate::host::relay::in_air(), "a settle lands everything");
        drop(backs);
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER=2`): each settle point of a title copy waits for
    /// the flight concerned (counted), so the bytes are those of the plain
    /// order: a copy INTO what a flight writes, a copy that only READS it,
    /// and, with the cap at one list, the next hand-over.
    #[test]
    fn relay_title_copies_and_the_cap_wait_for_the_flights_concerned() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        use crate::host::lander::{Why, waits};
        let mut x = vec![0u8; 4096];
        let mut y = vec![0u8; 1024];
        let z = vec![9u8; 1024];
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        let before = (waits(Why::Copy), waits(Why::ReadOnly), waits(Why::Cap));
        // Into: the copy's bytes stay over the landing's.
        let first = relay_list(host, x.as_ptr() as usize, vec![42; 4096], None, 150, &order, 1);
        first.close();
        let back = host.execute_title(1, vec![first]);
        let second = std::sync::Arc::new(host.new_list().unwrap());
        second.defer_copy(x.as_mut_ptr(), z.as_ptr(), 1024);
        second.close();
        let back2 = host.execute_title(1, vec![second]);
        settle(By::Signal);
        assert!(x[..1024].iter().all(|&v| v == 9) && x[1024..].iter().all(|&v| v == 42));
        assert!(waits(Why::Copy) > before.0, "the copy into it waited, counted");
        // Only reads: it reads what the landing wrote.
        let third = relay_list(host, x.as_ptr() as usize, vec![43; 4096], None, 150, &order, 3);
        third.close();
        let back3 = host.execute_title(1, vec![third]);
        let fourth = std::sync::Arc::new(host.new_list().unwrap());
        fourth.defer_copy(y.as_mut_ptr(), x.as_ptr(), 1024);
        fourth.close();
        let back4 = host.execute_title(1, vec![fourth]);
        settle(By::Signal);
        assert!(y.iter().all(|&v| v == 43), "the copy read the landed bytes");
        assert!(waits(Why::ReadOnly) > before.1, "the copy that only reads waited, counted");
        // The cap: one list in the air, so the next hand-over waits.
        crate::host::relay::FORCED_CAP.store(1, Relaxed);
        let fifth = relay_list(host, x.as_ptr() as usize, vec![44; 4096], None, 100, &order, 5);
        fifth.close();
        let back5 = host.execute_title(1, vec![fifth]);
        let sixth = relay_list(host, y.as_ptr() as usize, vec![45; 1024], None, 0, &order, 6);
        sixth.close();
        let back6 = host.execute_title(1, vec![sixth]);
        assert!(waits(Why::Cap) > before.2, "the hand-over over the cap waited, counted");
        settle(By::Signal);
        drop((back, back2, back3, back4, back5, back6));
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER=2`, `MACBOX_RELAY_READ_AHEAD=1`; after
    /// staged-copy `fill_ahead`): a fill and a title copy that only read what
    /// a flight may write do not wait for it. Where its landing leaves those
    /// bytes as they were, the result is the plain order's and nothing is
    /// counted; where it changes them (the case forced wrong), the check at
    /// its landing counts it, and the next such read waits again.
    #[test]
    fn relay_read_ahead_does_not_settle_and_counts_bytes_a_landing_changed() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        use crate::host::lander::{Why, waits};
        use crate::host::relay::{AHEAD_FORCED, ahead_counts, ahead_reset};
        let x = vec![42u8; 4096];
        let (mut y, mut z) = (vec![0u8; 1024], vec![0u8; 1024]);
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        AHEAD_FORCED.store(1, Relaxed);
        ahead_reset();
        let (waited, (changed, _)) = (waits(Why::ReadOnly), ahead_counts());
        // Right: the landing writes x's bytes again; the fill reads ahead.
        let first = relay_list(host, x.as_ptr() as usize, vec![42; 4096], None, 150, &order, 1);
        first.close();
        let back = host.execute_title(1, vec![first]);
        let second = std::sync::Arc::new(host.new_list().unwrap());
        second.defer_fill(y.as_mut_ptr(), x.as_ptr(), 1024);
        second.close();
        let ahead = ahead_counts().1;
        let back2 = host.execute_title(1, vec![second]);
        assert!(ahead_counts().1 > ahead, "the fill read ahead");
        settle(By::Signal);
        assert!(y.iter().all(|&v| v == 42), "the plain order's bytes");
        assert_eq!(waits(Why::ReadOnly), waited, "no settle for it");
        assert_eq!(ahead_counts().0, changed, "nothing counted where the landing left the bytes");
        // Forced wrong: the landing changes x; the copy read ahead took the
        // old bytes, and the check counts it.
        let third = relay_list(host, x.as_ptr() as usize, vec![43; 4096], None, 150, &order, 3);
        third.close();
        let back3 = host.execute_title(1, vec![third]);
        let fourth = std::sync::Arc::new(host.new_list().unwrap());
        fourth.defer_copy(z.as_mut_ptr(), x.as_ptr(), 1024);
        fourth.close();
        let back4 = host.execute_title(1, vec![fourth]);
        settle(By::Signal);
        assert!(z.iter().all(|&v| v == 42), "read ahead of the landing");
        assert_eq!(ahead_counts().0, changed + 1, "the check counted the bytes the landing changed");
        assert_eq!(waits(Why::ReadOnly), waited, "no settle for it either");
        // From then on such reads wait (counted) and read the landed bytes.
        let fifth = relay_list(host, x.as_ptr() as usize, vec![44; 4096], None, 150, &order, 5);
        fifth.close();
        let back5 = host.execute_title(1, vec![fifth]);
        let sixth = std::sync::Arc::new(host.new_list().unwrap());
        sixth.defer_copy(z.as_mut_ptr(), x.as_ptr(), 1024);
        sixth.close();
        let back6 = host.execute_title(1, vec![sixth]);
        settle(By::Signal);
        assert!(z.iter().all(|&v| v == 44), "waited for the landing");
        assert!(waits(Why::ReadOnly) > waited, "the read waited, counted");
        AHEAD_FORCED.store(0, Relaxed);
        ahead_reset();
        drop((back, back2, back3, back4, back5, back6));
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER`): a sequence of landings and title copies that
    /// read them leaves the same title memory with the lander off, on (one
    /// in the air) and with the relay (several).
    #[test]
    fn relay_leaves_the_same_title_memory_as_the_lander_and_the_plain_finish() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let run = |mode: u8| {
            let a = vec![0u8; 4096];
            let mut b = vec![0u8; 4096 * 6];
            let c = vec![0u8; 4096];
            let _exclusive = Exclusive::enter(true, false, false);
            // verify2's counts are the process's: read under the lock, so
            // that no other test's findings fall between the two readings.
            let found = crate::host::relay::verify_found();
            crate::host::lander::FORCED.store(mode, Relaxed);
            let mut backs = Vec::new();
            for k in 0..6u8 {
                // Odd ones land in memory nothing reads: they fly ahead.
                let at = if k % 2 == 0 { a.as_ptr() } else { c.as_ptr() } as usize;
                let list = landing_list(host, at, vec![k + 1; 4096], None, 15);
                list.defer_copy(b[usize::from(k) * 4096..].as_mut_ptr(), a.as_ptr(), 4096);
                list.close();
                backs.push(host.execute_title(1, vec![list]));
            }
            settle(By::Signal);
            drop(backs);
            drop(take_done());
            ((a, b, c), crate::host::relay::verify_found() == found)
        };
        let plain = run(1).0;
        assert_eq!(plain, run(2).0, "with the lander");
        assert_eq!(plain, run(4).0, "with the relay");
        // The plain finish with the relay's bookkeeping: the same bytes,
        // nothing written outside a plan (the landings' memory is planned).
        let (bytes, nothing) = run(5);
        assert_eq!(plain, bytes, "with verify2");
        assert!(nothing, "verify2 found nothing");
    }

    /// mac (`MACBOX_LANDER=2` and `=1`; `internal notes`, "Verify
    /// differences"): a refresh asked for while a flight (R2) or a landing
    /// (R1) writes the copy, then a title write to that page, then the
    /// flush: the decision is made at the flush, so the refresh waits for
    /// the flight or landing (counted) and the copy ends with both the
    /// title's byte and the one the GPU wrote. With the decision at the ask
    /// the page is left alone and the title's byte is missing.
    #[test]
    fn relay_decides_a_refresh_at_the_flush_after_a_title_write_since_the_ask() {
        // The relay (4), then the lander (2).
        for forced in [4, 2] {
            refresh_decided_at_the_flush(forced);
        }
    }

    fn refresh_decided_at_the_flush(forced: u8) {
        use crate::host::lander::{Why, waits};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        crate::shadow::register(p, p as u64, len as u64);
        let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(forced, Relaxed);
        let mut batch = Batch::default();
        batch.add(&copy, p, len);
        batch.flush();
        // A flight (R2) or a landing (R1) that writes page 1 of the copy
        // (made by hand: the GPU never reaches the flight's value), and what
        // its shaders wrote there; its landing puts that in title memory.
        let lands_at = move || {
            std::thread::sleep(Duration::from_millis(150));
            // SAFETY: our pool, guarded since the copy took it.
            unsafe { ((p + PAGE + 16) as *mut u8).write_volatile(5) };
        };
        copy.write_host((p + PAGE + 16) as u64, &[5]);
        let lands = if forced == 4 {
            let plan = crate::host::relay::Plan {
                copies: vec![(copy.clone(), vec![(p + PAGE, p + 2 * PAGE)])],
                ..Default::default()
            };
            let seq = crate::host::relay::fly(u64::MAX, plan);
            Some(std::thread::spawn(move || {
                lands_at();
                crate::host::relay::land_by_hand(seq);
            }))
        } else {
            let mut set = crate::host::lander::WriteSet::default();
            set.copy(&copy, p + PAGE, PAGE, true);
            crate::host::lander::hand(set, Box::new(lands_at));
            None
        };
        let before = waits(Why::Refresh);
        // Asked for (the copy is not clean: the title wrote page 3), then
        // the title writes page 1, then the flush.
        // SAFETY: our pool, guarded since the copy took it.
        unsafe { ((p + 3 * PAGE + 4) as *mut u8).write_volatile(3) };
        let mut batch = Batch::default();
        batch.add(&copy, p, len);
        // SAFETY: our pool, guarded since the copy took it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(7) };
        batch.flush();
        if let Some(lands) = lands {
            lands.join().unwrap();
        }
        let mode = if forced == 4 { "=2" } else { "=1" };
        assert!(waits(Why::Refresh) > before, "{mode}: the refresh waited for the flight or landing, counted");
        assert_eq!(copy.read_host((p + PAGE + 8) as u64, 1)[0], 7, "{mode}: the title's write is in the copy");
        assert_eq!(copy.read_host((p + PAGE + 16) as u64, 1)[0], 5, "{mode}: and what the GPU wrote");
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (`MACBOX_LANDER=2`): the settle points a flight made by hand can
    /// show (the GPU never reaches its value; a thread lands it by hand
    /// after 120 ms). Each gate, with only a flight it does not concern in
    /// the air, does not wait; with one it concerns, it waits for that one
    /// (counted under its reason) and not for the other, which stays in the
    /// air. Settles of everything (a synchronous submission, a value wait
    /// no flight's write meets) wait for all; a value wait a flight's
    /// bottom-of-pipe write meets does not settle. A title copy into what a
    /// flight reads waits here for its landing: off the submission lock
    /// (as here) there is no look to wait for.
    #[test]
    fn relay_settle_points_wait_for_the_flight_they_concern() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::{self, Plan};
        if host().is_none() {
            return; // no host GPU here
        }
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        let mem = vec![0u8; 3 * 4096];
        let at = mem.as_ptr() as usize;
        let word = Box::new(AtomicU64::new(0));
        let w = word.as_ptr() as usize;
        let lands = |seq: u64| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(120));
                relay::land_by_hand(seq);
            })
        };
        type Gate = Box<dyn Fn()>;
        let concerned: Vec<(Why, Plan, Gate)> = vec![
            (
                Why::CopyRead,
                Plan { reads: vec![(at, at + 4096)], ..Default::default() },
                Box::new(move || relay::title_copy(at + 64, at + 8192, 64, false)) as Gate,
            ),
            (
                Why::Texture,
                Plan { lands: vec![(at, at + 4096)], ..Default::default() },
                Box::new(move || crate::host::lander::textures([(at + 100, 64)].into_iter())) as Gate,
            ),
            (Why::List, Plan { lists: vec![0x5150], ..Default::default() }, Box::new(|| relay::before_prepare(&[0x5150])) as Gate),
            (Why::Uploads, Plan { uploads: true, ..Default::default() }, Box::new(relay::uploads) as Gate),
            (Why::Memory, Plan { memory: true, ..Default::default() }, Box::new(relay::memory_tables) as Gate),
        ];
        for (why, plan, gate) in concerned {
            let other = relay::fly(u64::MAX, Plan::default());
            let before = waits(why);
            let started = Instant::now();
            gate();
            let (quick, unchanged) = (started.elapsed() < Duration::from_millis(60), waits(why) == before);
            let seq = relay::fly(u64::MAX, plan);
            let landing = lands(seq);
            let started = Instant::now();
            gate();
            let waited = started.elapsed();
            landing.join().unwrap();
            let stays = relay::in_air();
            relay::land_by_hand(other);
            assert!(quick && unchanged, "{why:?}: no wait for a flight it does not concern");
            assert!(waited >= Duration::from_millis(100), "{why:?}: waited for the flight it concerns");
            assert!(waits(why) > before, "{why:?}: counted");
            assert!(stays, "{why:?}: not for the later flight it does not concern");
        }
        // Settles of everything.
        let wait = |address: usize| crate::hold::ValueWait {
            address: address as u64,
            bytes: 8,
            comparison: 3,
            reference: 1,
            mask: u64::MAX,
        };
        // (A value wait only where a flight may write it: here its landing.)
        let settles: Vec<(Why, Plan, Gate)> = vec![
            (
                Why::Sync,
                Plan::default(),
                Box::new(|| {
                    let _ = settle(By::Ours);
                }) as Gate,
            ),
            (
                Why::Value,
                Plan { lands: vec![(at, at + 4096)], ..Default::default() },
                Box::new(move || {
                    let _ = settle_waits(&[wait(at)], &[], &mut 0);
                }) as Gate,
            ),
        ];
        for (why, plan, gate) in settles {
            let before = waits(why);
            let first = relay::fly(u64::MAX, Plan::default());
            let seq = relay::fly(u64::MAX, plan);
            let landing = (lands(first), lands(seq));
            let started = Instant::now();
            gate();
            let waited = started.elapsed();
            landing.0.join().unwrap();
            landing.1.join().unwrap();
            assert!(waited >= Duration::from_millis(100), "{why:?}: waited");
            assert!(waits(why) > before, "{why:?}: counted");
            assert!(!relay::in_air(), "{why:?}: everything landed");
        }
        // A value wait a flight's bottom-of-pipe write meets: held, no settle.
        let before = waits(Why::Value);
        let seq = relay::fly(u64::MAX, Plan { values: vec![(w, Some(1), 8)], ..Default::default() });
        let started = Instant::now();
        let _ = settle_waits(&[wait(w)], &[], &mut 0);
        let (quick, stays) = (started.elapsed() < Duration::from_millis(60), relay::in_air());
        relay::land_by_hand(seq);
        assert!(quick && stays && waits(Why::Value) == before, "a wait a flight's write meets does not settle");
        // A value wait nothing in the air writes (as the title's own word, or
        // a Signal not made yet): held as without flights, no settle
        // (staged-copy's `late_met`; the first runs' 14 a frame).
        let seq = relay::fly(u64::MAX, Plan { lands: vec![(at, at + 4096)], ..Default::default() });
        let started = Instant::now();
        let _ = settle_waits(&[wait(at + 8192)], &[], &mut 0);
        let (quick, stays) = (started.elapsed() < Duration::from_millis(60), relay::in_air());
        relay::land_by_hand(seq);
        assert!(quick && stays && waits(Why::Value) == before, "a wait nothing in the air writes does not settle");
        drop((mem, word));
    }

    /// mac (`MACBOX_LANDER=2`, from staged-copy's `late_met`): a queue's head
    /// waiting for the value a flight's bottom-of-pipe write will leave goes
    /// to the GPU behind that flight while it is in the air (counted); the
    /// title's own read of the word sees the value only after the landing,
    /// which finds it there (none found otherwise). A pending write of a value
    /// that does not meet the wait holds the head as before, without a
    /// settle. With `verify2` (the plain finish) the same wait is counted as
    /// one the relay meets ahead, and the finish leaves that value.
    #[test]
    fn relay_a_value_wait_met_by_a_pending_write_goes_behind_its_flight() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        use crate::host::lander::{Why, waits};
        use crate::host::relay;
        let (a, b) = (vec![0u8; 4096], vec![0u8; 4096]);
        let words = [0; 3].map(|_| Box::new(AtomicU64::new(0)));
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let wait = |word: &AtomicU64, reference: u64| crate::hold::ValueWait {
            address: word.as_ptr() as u64,
            bytes: 8,
            comparison: 3, // equal
            reference,
            mask: u64::MAX,
        };
        let q = crate::queue::test_queue();
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        let (ahead, (met, otherwise), settles) = (relay::ahead(), relay::met_ahead_counts(), waits(Why::Value));
        // The flight: its landing (after 150 ms) writes `a`, then 7 at the word.
        let first = relay_list(host, a.as_ptr() as usize, vec![1; 4096], Some(&words[0]), 150, &order, 1);
        first.close();
        let back = host.execute_title(1, vec![first]);
        let second = relay_list(host, b.as_ptr() as usize, vec![2; 4096], None, 0, &order, 2);
        second.close();
        let started = Instant::now();
        let held = crate::queue::hold_and_pump(q, second, vec![wait(&words[0], 7)]);
        let (quick, in_air, seen) = (started.elapsed() < Duration::from_millis(60), relay::in_air(), words[0].load(Acquire));
        assert!(!held, "the head met ahead went");
        assert!(quick && in_air, "while the flight it waits for was in the air");
        assert!(relay::ahead() > ahead, "given with another in the air");
        assert_eq!(seen, 0, "the title's read of the word sees the value only after the landing");
        assert!(relay::met_ahead_counts().0 > met, "met ahead, counted");
        settle(By::Signal);
        assert_eq!(words[0].load(Acquire), 7, "the landing wrote it");
        assert_eq!(*order.lock().unwrap(), vec![1, 2], "landed behind the flight it waited for");
        assert_eq!(relay::met_ahead_counts().1, otherwise, "the landing found the value it was met by");
        assert_eq!(waits(Why::Value), settles, "no settle");
        // A pending write of a value that does not meet the wait: held, no
        // settle, and still held once it has landed.
        let third = relay_list(host, a.as_ptr() as usize, vec![3; 4096], Some(&words[1]), 150, &order, 3);
        third.close();
        let back3 = host.execute_title(1, vec![third]);
        let fourth = relay_list(host, b.as_ptr() as usize, vec![4; 4096], None, 0, &order, 4);
        fourth.close();
        let started = Instant::now();
        let held = crate::queue::hold_and_pump(q, fourth, vec![wait(&words[1], 8)]);
        let (quick, in_air) = (started.elapsed() < Duration::from_millis(60), relay::in_air());
        assert!(held && quick && in_air, "held without a settle");
        settle(By::Signal);
        assert!(crate::queue::holds(q), "7 does not meet it: held after the landing");
        words[1].store(8, Release);
        crate::queue::pump_held(crate::queue::Why::Timer);
        assert!(!crate::queue::holds(q), "it went once memory met it");
        settle(By::Signal);
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(waits(Why::Value), settles, "no settle");
        // verify2: the plain finish; the wait counted as one met ahead.
        crate::host::lander::FORCED.store(5, Relaxed);
        let _ = relay::verify_ahead_count();
        let fifth = relay_list(host, a.as_ptr() as usize, vec![5; 4096], Some(&words[2]), 100, &order, 5);
        fifth.close();
        let back5 = host.execute_title(1, vec![fifth]);
        let sixth = relay_list(host, b.as_ptr() as usize, vec![6; 4096], None, 0, &order, 6);
        sixth.close();
        let held = crate::queue::hold_and_pump(q, sixth, vec![wait(&words[2], 7)]);
        settle(By::Signal);
        assert!(!held, "verify2: it went after the finish");
        assert_eq!(relay::verify_ahead_count(), 1, "verify2: counted as met ahead");
        assert_eq!(relay::met_ahead_counts().1, otherwise, "verify2: the finish left that value");
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3, 4, 5, 6]);
        drop((back, back3, back5));
        drop(take_done());
    }

    /// mac (`MACBOX_LANDER=2`), with real submissions: a write declared on
    /// a copy a flight in the air writes waits for that flight's landing
    /// (counted); a submission that may mark, given while an earlier one
    /// that may mark has not been looked at (the GPU held), waits for that
    /// one's GPU run and look (counted), not for its landing.
    #[test]
    fn relay_a_declaration_waits_for_the_landing_and_marks_for_the_look() {
        use crate::host::lander::{Why, waits};
        use crate::watch::PAGE;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let (p, q) = (crate::watch::tests::pool(2), crate::watch::tests::pool(2));
        crate::shadow::register(p, p as u64, (2 * PAGE) as u64);
        crate::shadow::register(q, q as u64, (2 * PAGE) as u64);
        let copies = (crate::shadow::find(p as u64, (2 * PAGE) as u64), crate::shadow::find(q as u64, (2 * PAGE) as u64));
        let (Some(cp), Some(cq)) = copies else {
            crate::shadow::unregister(p, p as u64);
            crate::shadow::unregister(q, q as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(4, Relaxed);
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let slow = |list: &HostList, n: u8, ms: u64| {
            let order = order.clone();
            list.defer_after(move || {
                std::thread::sleep(Duration::from_millis(ms));
                order.lock().unwrap_or_else(|e| e.into_inner()).push(n);
            });
        };
        let before = (waits(Why::Declare), waits(Why::Marks));
        let declared = relay::declare_counts();
        assert!(!cp.is_aliased(), "a copy that is not aliased (a snapshot per copy)");
        // Declared on the same copy.
        let first = std::sync::Arc::new(host.new_list().unwrap());
        first.defer_gpu_write(&cp, p, PAGE, false);
        slow(&first, 1, 150);
        first.close();
        let back = host.execute_title(1, vec![first]);
        let second = std::sync::Arc::new(host.new_list().unwrap());
        second.defer_gpu_write(&cp, p + PAGE, PAGE, false);
        second.close();
        let back2 = host.execute_title(1, vec![second]);
        let landed_first = order.lock().unwrap().contains(&1);
        settle(By::Signal);
        assert!(waits(Why::Declare) > before.0, "the declaration waited, counted");
        assert!(landed_first, "for the first's landing");
        let now = relay::declare_counts();
        assert!(now.1 > declared.1 && now.0 == declared.0, "counted as still waiting (not aliased), none gone ahead");
        // Marked writes on two copies, the GPU held 200 ms.
        let held = hold_queue(host, 200);
        let third = std::sync::Arc::new(host.new_list().unwrap());
        third.defer_gpu_write(&cp, p, PAGE, true);
        slow(&third, 3, 600);
        third.close();
        let back3 = host.execute_title(1, vec![third]);
        let fourth = std::sync::Arc::new(host.new_list().unwrap());
        fourth.defer_gpu_write(&cq, q, PAGE, true);
        fourth.close();
        let back4 = host.execute_title(1, vec![fourth]);
        let landed_third = order.lock().unwrap().contains(&3);
        held.join().unwrap();
        settle(By::Signal);
        assert!(waits(Why::Marks) > before.1, "the second that may mark waited for the first's look, counted");
        assert!(!landed_third, "not for its landing");
        assert_eq!(*order.lock().unwrap(), vec![1, 3]);
        drop((back, back2, back3, back4));
        drop(take_done());
        crate::shadow::unregister(p, p as u64);
        crate::shadow::unregister(q, q as u64);
        drop((cp, cq));
        crate::watch::tests::free(p);
        crate::watch::tests::free(q);
    }

    /// mac (`MACBOX_LANDER=2`, `relay::marks`): a flight that
    /// plans no marks, looked at after a later flight that may mark has run
    /// on the GPU and marked a page (its own copy into the shared bitmap),
    /// leaves the marks to that flight's look. The take before (checked
    /// first) gave the page to the first flight's look, and none to the
    /// later one's, counted as found at the look of a flight that planned
    /// none. Then with marks slots (`MACBOX_RELAY_MARKS`, four): the later
    /// flight's tail moves the page into its slot, its look takes it there.
    #[test]
    fn relay_a_look_leaves_the_shared_marks_to_a_later_flight_that_may_mark() {
        use crate::host::relay::marks;
        use crate::watch::PAGE;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(2);
        crate::shadow::register(p, p as u64, (2 * PAGE) as u64);
        let found = crate::shadow::find(p as u64, (2 * PAGE) as u64);
        let bit = found.as_ref().and_then(|cp| cp.mark_entry(p as u64)).map(|(bit, _)| bit);
        let (Some(cp), Some(bit), Some(bitmap), Some((word, data))) =
            (found, bit, crate::shadow::view_writes_buffer(false), host.shared_buffer(4))
        else {
            crate::shadow::unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU or no marks here
        };
        // SAFETY: the mapped buffer of 4 bytes.
        unsafe { data.cast::<u32>().write(1 << (bit % 32)) };
        crate::host::lander::FORCED.store(4, Relaxed);
        for (old, slots) in [(true, 0), (false, 0), (false, 4)] {
            marks::OLD.store(old, Relaxed);
            marks::FORCED.store(slots + 1, Relaxed);
            marks::LOOKS.lock().unwrap().clear();
            let (left, stray) = marks::counts();
            let tails = marks::slot_counts().4;
            let held = hold_queue(host, 150);
            // Plans no marks.
            let first = std::sync::Arc::new(host.new_list().unwrap());
            first.close();
            let back = host.execute_title(1, vec![first]);
            // May mark, and marks the copy's first page on the GPU.
            let second = std::sync::Arc::new(host.new_list().unwrap());
            second.defer_gpu_write(&cp, p, PAGE, true);
            // SAFETY: an open list and live buffers.
            unsafe { second.list.CopyBufferRegion(&bitmap, u64::from(bit / 32) * 4, &word, 0, 4) };
            second.close();
            let back2 = host.execute_title(1, vec![second]);
            // No look until both have run on the GPU.
            {
                let submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
                held.join().unwrap();
                let started = Instant::now();
                // SAFETY: a plain query of our fence.
                while unsafe { host.fence.GetCompletedValue() } < *submitted && started.elapsed() < Duration::from_secs(5) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            settle(By::Signal);
            let looks: Vec<usize> = marks::LOOKS.lock().unwrap().iter().map(Vec::len).collect();
            let now = marks::counts();
            let tails = marks::slot_counts().4 - tails;
            assert_eq!(tails, u64::from(slots > 0), "slots {slots}: the second flight's tail given");
            if old {
                assert_eq!(looks, vec![1, 0], "before: the first flight's look took the second's page");
                assert!(now.1 > stray, "counted as found at the look of a flight that planned none");
            } else {
                assert_eq!(looks, vec![0, 1], "the second flight's look took its page");
                assert!(now.0 > left && now.1 == stray, "the first's look left it, counted; none found there");
            }
            drop((back, back2));
            drop(take_done());
        }
        marks::OLD.store(false, Relaxed);
        marks::FORCED.store(0, Relaxed);
        crate::shadow::unregister(p, p as u64);
        drop(cp);
        crate::watch::tests::free(p);
    }

    /// mac (`MACBOX_LANDER=2`, `MACBOX_RELAY_MARKS`): two
    /// submissions that may mark (A, then B; with `between` a submission
    /// that plans no marks between them), given while the GPU is held. On
    /// the GPU each writes the first 256 bytes of its own copy and sets that
    /// page's bit in the shared bitmap (a `CopyBufferRegion` of the whole
    /// bitmap word: where both bits share a word, B's would wipe A's were it
    /// still there); A lands slowly. With four slots neither waits for a
    /// look, both tails run and each look takes exactly its own page; with
    /// one slot B waits for A's look (counted), not its landing; with the
    /// slots off B waits for A's look as before ("a look for the shared
    /// marks"). The title memory after both landings is the plain order's.
    #[test]
    fn relay_marks_per_flight_two_flights_that_may_mark_in_the_air_each_look_their_own_pages() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::marks;
        use crate::watch::PAGE;
        let Some(host) = host() else {
            eprintln!("marks per flight: no host GPU, not run");
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let pools = [0, 1].map(|_| crate::watch::tests::pool(1));
        for &m in &pools {
            crate::shadow::register(m, m as u64, PAGE as u64);
        }
        let found = pools.map(|m| crate::shadow::find(m as u64, PAGE as u64));
        let bits = [0, 1].map(|i| found[i].as_ref().and_then(|c| c.mark_entry(pools[i] as u64)).map(|(bit, _)| bit));
        let sources = [0, 1].map(|_| host.shared_buffer(4 + 256));
        let unregister = || {
            for &m in &pools {
                crate::shadow::unregister(m, m as u64);
            }
        };
        let ([Some(ca), Some(cb)], [Some(ba), Some(bb)], Some(bitmap), [Some(sa), Some(sb)]) =
            (found, bits, crate::shadow::view_writes_buffer(false), sources)
        else {
            unregister();
            for m in pools {
                crate::watch::tests::free(m);
            }
            eprintln!("marks per flight: no host GPU or no marks, not run");
            return; // no host GPU or no marks here
        };
        // Per flight: its copy, its page's bit, its source (the bitmap word
        // with that bit, then the 256 bytes it writes).
        let flights = [(&ca, ba, &sa), (&cb, bb, &sb)];
        // Fresh trackers see every page as changed. Take the title's bytes
        // before the first marked write, as a draw refreshes a view before use.
        for (i, &(copy, ..)) in flights.iter().enumerate() {
            let pool = pools[i];
            copy.update(pool, PAGE);
            assert!(copy.tracker().is_some_and(|t| t.unchanged(pool, pool + PAGE)));
        }
        crate::host::lander::FORCED.store(4, Relaxed);
        let mut fill = 0u8;
        let mut run = |slots: u64, between: bool| {
            marks::FORCED.store(slots + 1, Relaxed);
            fill += 2;
            let bytes = [0x10 + fill, 0x11 + fill];
            for (&(_, bit, (_, data)), byte) in flights.iter().zip(bytes) {
                let data = *data;
                // SAFETY: a mapped buffer of 260 bytes, idle (the last run
                // has landed).
                unsafe {
                    data.cast::<u32>().write(1 << (bit % 32));
                    std::ptr::write_bytes(data.add(4), byte, 256);
                }
            }
            marks::LOOKS.lock().unwrap().clear();
            let before = (waits(Why::Marks), marks::slot_counts(), marks::counts().0);
            let landed = std::sync::Arc::new(AtomicU64::new(0));
            let held = hold_queue(host, 300);
            let started = Instant::now();
            let (mut backs, mut a_landed) = (Vec::new(), true);
            for (i, &(copy, bit, (source, _))) in flights.iter().enumerate() {
                if i == 1 && between {
                    // Plans no marks.
                    let none = std::sync::Arc::new(host.new_list().unwrap());
                    none.close();
                    backs.push(host.execute_title(1, vec![none]));
                }
                let list = std::sync::Arc::new(host.new_list().unwrap());
                list.defer_gpu_write(copy, pools[i], PAGE, true);
                // SAFETY: an open list and live buffers.
                unsafe {
                    list.list.CopyBufferRegion(&bitmap, u64::from(bit / 32) * 4, source, 0, 4);
                    list.list.CopyBufferRegion(&copy.buffer, copy.base(), source, 4, 256);
                }
                if i == 0 {
                    let landed = landed.clone();
                    list.defer_after(move || {
                        std::thread::sleep(Duration::from_millis(600));
                        landed.store(1, Release);
                    });
                }
                list.close();
                backs.push(host.execute_title(1, vec![list]));
                if i == 1 {
                    a_landed = landed.load(Acquire) == 1;
                }
            }
            let given = started.elapsed();
            held.join().unwrap();
            settle(By::Signal);
            let looks = marks::LOOKS.lock().unwrap().clone();
            // SAFETY: the pools' pages, landed.
            let title = pools.map(|m| unsafe { std::slice::from_raw_parts(m as *const u8, 256) }.to_vec());
            let after = (waits(Why::Marks), marks::slot_counts(), marks::counts().0);
            drop(backs);
            drop(take_done());
            let (s, t) = (before.1, after.1);
            let counts = (t.0 - s.0, t.1 - s.1, t.2 - s.2, t.3 - s.3, t.4 - s.4);
            let plain = title == bytes.map(|b| vec![b; 256]);
            if !plain {
                let mismatch = [0, 1].map(|i| {
                    let offset = title[i].iter().position(|&value| value != bytes[i])?;
                    let host = flights[i].0.host_bytes(pools[i], pools[i] + 256);
                    Some((offset, bytes[i], host[offset], title[i][offset]))
                });
                eprintln!("marks payload mismatch at {slots} slots, between {between}: \
                    per flight (offset, expected, GPU copy, title) {mismatch:?}");
            }
            (looks, plain, after.0 - before.0, counts, after.2 - before.2, a_landed, given)
        };
        let own = |between: bool| {
            let mut own = vec![vec![pools[0]], vec![pools[1]]];
            if between {
                own.insert(1, Vec::new());
            }
            own
        };
        // Off: as before.
        let (looks, plain, waited, counts, _, a_landed, _) = run(0, false);
        assert_eq!(looks, own(false), "off: each look its own page");
        // The plain order's outcome: whether the GPU's bytes went back.
        let plain_off = plain;
        assert!(plain_off, "off: the GPU payload must land in title memory");
        assert_eq!(waited, 1, "off: B waited for A's look, counted");
        assert_eq!((counts.0, counts.4), (0, 0), "off: no slot taken, no tail");
        assert!(!a_landed, "off: for A's look, not its landing");
        // Four slots, then with a submission that plans no marks between.
        let mut quick = Vec::new();
        for between in [false, true] {
            let (looks, plain, waited, counts, left, _, given) = run(4, between);
            assert_eq!(looks, own(between), "four slots, between {between}: each look exactly its own page");
            assert_eq!(plain, plain_off, "four slots, between {between}: the plain order's bytes");
            assert_eq!(waited, 0, "four slots, between {between}: no look waited for");
            assert_eq!(counts, (2, 1, 0, 0, 2), "four slots, between {between}: two slots taken, B given ahead of A's look, none waited, none early, two tails");
            assert!(given < Duration::from_millis(250), "four slots, between {between}: both given while the GPU was held ({given:?})");
            assert!(!between || left >= 1, "the look between left the shared marks to B's tail");
            quick.push(given);
        }
        // One slot: B waits for A's look.
        let (looks, plain, waited, counts, _, a_landed, given) = run(1, false);
        assert_eq!(looks, own(false), "one slot: each look its own page");
        assert_eq!(plain, plain_off, "one slot: the plain order's bytes");
        assert_eq!(waited, 1, "one slot: B waited for the look of the slot's last flight, counted");
        assert_eq!((counts.0, counts.2, counts.3, counts.4), (2, 1, 0, 2), "one slot: two taken, one waited, none early, two tails");
        assert!(given >= Duration::from_millis(250), "one slot: B given after A's GPU run ({given:?})");
        assert!(!a_landed, "one slot: for A's look, not its landing");
        eprintln!(
            "marks per flight: ran on the host GPU (bits {ba} and {bb}, same word {}; the GPU's bytes in title memory after \
             the landings {plain_off}; four slots given in {quick:?}, one slot in {given:?})",
            ba / 32 == bb / 32
        );
        marks::FORCED.store(0, Relaxed);
        unregister();
        drop((ca, cb));
        for m in pools {
            crate::watch::tests::free(m);
        }
    }

    /// mac (`MACBOX_LANDER=2`; after staged-copy shadow.rs
    /// `Flights`): writes declared on an aliased copy by two flights in the
    /// air at once (the same range, overlapping ranges, disjoint ranges) do
    /// not wait (counted as gone ahead); a range stays pending until its last
    /// declaring flight has landed (still pending after the first, free after
    /// the second); the flights land in send order and leave title memory as
    /// the plain order does. With verify2 the second declaration is counted
    /// as one the relay lets go ahead, and no copy-back in the relay's order
    /// finds its range released.
    #[test]
    fn relay_declarations_on_an_aliased_copy_go_ahead_and_are_held_per_flight() {
        use crate::host::lander::{Why, waits};
        use crate::watch::PAGE;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let Some((buffer, data)) = host.shared_buffer((4 * PAGE) as u64) else {
            return; // no host GPU here
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        // Title memory is the buffer's own (aliased): its mapping.
        let base = data as usize;
        let copy = crate::shadow::Shadow::new_aliased(buffer, data, gpu, base as u64, (4 * PAGE) as u64);
        crate::shadow::register_aliased(copy.clone());
        let r = |from: usize, pages: usize| (base + from * PAGE, base + (from + pages) * PAGE);
        // (first's range, second's range) in pages.
        let cases = [(r(0, 2), r(0, 2)), (r(0, 2), r(1, 2)), (r(0, 1), r(2, 1))];
        let run = |mode: u8, (one, two): ((usize, usize), (usize, usize))| {
            // SAFETY: the buffer's mapping, ours.
            unsafe { std::ptr::write_bytes(data, 0, 4 * PAGE) };
            crate::host::lander::FORCED.store(mode, Relaxed);
            let order = std::sync::Arc::new(Mutex::new(Vec::new()));
            let (declare, ahead, given) = (waits(Why::Declare), relay::declare_counts(), relay::ahead());
            // Each landing writes 4 KiB of title memory, the second's over
            // part of the first's.
            let first = relay_list(host, base, vec![1; 4096], None, 100, &order, 1);
            first.defer_gpu_write(&copy, one.0, one.1 - one.0, false);
            first.close();
            let back = host.execute_title(1, vec![first]);
            // The GPU held: the second stays in the air after the first lands.
            let held = (mode == 4).then(|| hold_queue(host, 700));
            let second = relay_list(host, base + 2048, vec![2; 4096], None, 0, &order, 2);
            second.defer_gpu_write(&copy, two.0, two.1 - two.0, false);
            second.close();
            let back2 = host.execute_title(1, vec![second]);
            if mode == 4 {
                assert_eq!(waits(Why::Declare), declare, "the declaration did not wait");
                assert_eq!(relay::declare_counts().0, ahead.0 + 1, "counted as gone ahead");
                assert!(relay::ahead() > given, "the second was given with the first in the air");
                let started = Instant::now();
                while !order.lock().unwrap().contains(&1) && started.elapsed() < Duration::from_secs(3) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                assert_eq!(*order.lock().unwrap(), vec![1], "the first landed, the second is held");
                assert_eq!(copy.pending_count(two.0, two.1), 1, "the second's range is still pending");
                if one != two {
                    assert_eq!(copy.pending_count(one.0, one.1), 0, "the first's range is free");
                }
            }
            if let Some(held) = held {
                held.join().unwrap();
            }
            settle(By::Signal);
            assert_eq!(*order.lock().unwrap(), vec![1, 2], "landed in send order");
            assert_eq!(copy.pending_count(one.0, one.1) + copy.pending_count(two.0, two.1), 0, "free after the second");
            drop((back, back2));
            drop(take_done());
            // SAFETY: as above.
            unsafe { std::slice::from_raw_parts(data, 4 * PAGE) }.to_vec()
        };
        for case in cases {
            let plain = run(1, case);
            assert!(plain[..2048].iter().all(|&b| b == 1) && plain[2048..6144].iter().all(|&b| b == 2));
            assert_eq!(run(4, case), plain, "with the relay: the plain order's title memory");
            relay::verify_held_clear();
            let (early, _) = (relay::verify_freed_early(), relay::verify_declare_counts());
            assert_eq!(run(5, case), plain, "with verify2");
            assert!(relay::verify_declare_counts().0 >= 1, "verify2: counted as one the relay lets go ahead");
            assert_eq!(relay::verify_freed_early(), early, "verify2: no range found released early");
        }
        assert!(crate::shadow::unregister_aliased(base as u64));
    }

    /// mac (`MACBOX_LANDER=2` with `MACBOX_RELAY_DECLARE_ALL=1`, `relay::declare_all`): a marked write declared on a copy
    /// that is not aliased, with a flight in the air that may write the
    /// copy only through the heaps' unordered views (no declaration of its
    /// own there), goes ahead: no declare wait, counted; that flight's
    /// landing of its marked page leaves the later page's arming and saved
    /// bytes alone; title memory and the copy end as in the plain order (the
    /// flight lands, then the declaration). A flight in the air that
    /// declared on the copy is still waited for, counted. Flights made and
    /// landed by hand; the copy is a host GPU buffer.
    #[test]
    fn relay_a_marked_declaration_on_a_copy_not_aliased_goes_ahead_of_a_flight_that_declared_nothing_there() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::declare_all;
        use crate::watch::PAGE;
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(2);
        crate::shadow::register(p, p as u64, (2 * PAGE) as u64);
        let Some(cp) = crate::shadow::find(p as u64, (2 * PAGE) as u64) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        assert!(!cp.is_aliased() && cp.marked(), "a tracked, marked copy that is not aliased");
        let t = cp.tracker().expect("tracked");
        let key = std::sync::Arc::as_ptr(&cp) as usize;
        crate::host::lander::FORCED.store(4, Relaxed);
        declare_all::FORCED.store(1, Relaxed);
        let plan = || crate::host::relay::Plan {
            copies: vec![(cp.clone(), vec![(p, p + 2 * PAGE)])],
            kinds: vec![(p, p + 2 * PAGE, crate::host::relay::KIND_HEAPS)],
            marks: true,
            ..Default::default()
        };
        // The later submission: declares page 1 (marked), its shaders write
        // its first 256 bytes, the title writes byte 1000 after the arming.
        let later = |by: u64| {
            cp.writing_by(p + PAGE, PAGE, true, by);
            cp.write_host((p + PAGE) as u64, &[2; 256]);
            // SAFETY: pool memory, ours.
            unsafe { *((p + PAGE + 1000) as *mut u8) = 9 };
        };
        // `ahead`: the relay's order (declared before the earlier flight's
        // landing); else the plain one.
        let run = |ahead: bool| {
            // SAFETY: pool memory, ours.
            unsafe { std::ptr::write_bytes(p as *mut u8, 0, 2 * PAGE) };
            cp.update(p, 2 * PAGE);
            let (declare, counts) = (waits(Why::Declare), declare_all::counts());
            let first = crate::host::relay::fly(u64::MAX, plan());
            let mut by = 0;
            if ahead {
                by = relay::declare(&cp, true);
                assert_eq!(waits(Why::Declare), declare, "the declaration did not wait");
                assert_eq!(declare_all::counts().0, counts.0 + 1, "counted as gone ahead");
                assert_eq!(declare_all::armed_for(key), by, "the copy armed ahead for it");
                later(by);
                assert!(t.has_saved((p + PAGE) / PAGE), "the title's write saved the armed page");
            }
            // The earlier flight's shaders wrote page 0; its landing.
            cp.write_host(p as u64, &[1; 256]);
            declare_all::landing_by_hand(first);
            cp.copy_back_marked(&[p]);
            declare_all::landing_by_hand(0);
            relay::land_by_hand(first);
            if ahead {
                assert!(t.has_saved((p + PAGE) / PAGE), "the later page's saved bytes left for it");
            } else {
                by = relay::declare(&cp, true);
                later(by);
            }
            // The later one's landing: its marked page, then its range.
            declare_all::landing_by_hand(by);
            cp.copy_back_marked(&[p + PAGE]);
            cp.copy_back(p + PAGE, PAGE);
            declare_all::landing_by_hand(0);
            assert_eq!(cp.pending_count(p + PAGE, p + 2 * PAGE), 0, "nothing pending");
            assert_eq!(declare_all::armed_for(key), 0, "not armed ahead any more");
            assert!(!t.has_saved((p + PAGE) / PAGE), "nothing saved");
            assert_eq!(declare_all::counts().2, 0, "no earlier flight released a range of the copy armed ahead");
            // SAFETY: pool memory, ours.
            let title = unsafe { std::slice::from_raw_parts(p as *const u8, 2 * PAGE) }.to_vec();
            (title, cp.read_host(p as u64, 2 * PAGE / 4))
        };
        let plain = run(false);
        assert!(plain.0[..256].iter().all(|&b| b == 1) && plain.0[PAGE..PAGE + 256].iter().all(|&b| b == 2));
        assert_eq!(plain.0[PAGE + 1000], 9, "the title's write kept");
        assert!(run(true) == plain, "with the declaration ahead: the plain order's title memory and copy");
        // A flight in the air that declared on the copy: still waited for.
        let (declare, counts) = (waits(Why::Declare), declare_all::counts());
        let first = crate::host::relay::fly(u64::MAX, plan());
        cp.writing_by(p, PAGE, true, first);
        let held = cp.clone();
        let lands = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            declare_all::landing_by_hand(first);
            held.copy_back(p, PAGE);
            declare_all::landing_by_hand(0);
            relay::land_by_hand(first);
        });
        let started = Instant::now();
        let by = relay::declare(&cp, true);
        let waited = started.elapsed();
        lands.join().unwrap();
        assert!(waited >= Duration::from_millis(90) && waits(Why::Declare) > declare, "waited, counted");
        assert_eq!(declare_all::counts().1, counts.1 + 1, "counted as two declarers");
        assert_eq!(declare_all::armed_for(key), 0, "not armed ahead");
        cp.writing_by(p + PAGE, PAGE, true, by);
        cp.copy_back(p + PAGE, PAGE);
        declare_all::FORCED.store(0, Relaxed);
        crate::shadow::unregister(p, p as u64);
        drop(cp);
        crate::watch::tests::free(p);
    }

    /// mac (`MACBOX_LANDER=2`): a later part of a copy-order split is
    /// prepared only once the GPU has run the part before it (its look done;
    /// counted; since's settles not its landing); without the
    /// split, the second list's step of its own (on memory no flight
    /// writes: no wait) runs before the first's landing.
    #[test]
    fn relay_a_split_piece_waits_for_the_part_before_it() {
        use crate::host::lander::{Why, waits};
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        let _split = crate::mac_switches::tests::ForcedCopyOrder::on();
        crate::host::lander::FORCED.store(4, Relaxed);
        let z = [0u8; 64];
        for split in [true, false] {
            let before = waits(Why::Split);
            let order = std::sync::Arc::new(Mutex::new(Vec::new()));
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            let log = order.clone();
            lists[0].defer_after(move || {
                std::thread::sleep(Duration::from_millis(100));
                log.lock().unwrap().push("the first has landed");
            });
            if split {
                lists[1].starts_after_copy();
            }
            let log = order.clone();
            let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let all_ran = ran.clone();
            lists[1].defer_own(z.as_ptr() as usize, z.len(), move || {
                all_ran.store(crate::host::relay::next_unlooked().is_none(), Relaxed);
                log.lock().unwrap().push("the second's steps");
            });
            lists.iter().for_each(|l| l.close());
            let parts = copy_order_parts(lists.to_vec());
            assert_eq!(parts.len(), if split { 2 } else { 1 });
            let mut back = Vec::new();
            for part in parts {
                back.extend(host.execute_title(1, part));
            }
            settle(By::Signal);
            if !split {
                assert_eq!(*order.lock().unwrap(), ["the second's steps", "the first has landed"], "no split");
            }
            assert_eq!(order.lock().unwrap().len(), 2, "both ran (split: {split})");
            assert!(ran.load(Relaxed), "the GPU had run what was in the air at the second's steps (split: {split})");
            assert_eq!(waits(Why::Split) > before, split, "the later part waited, counted (split: {split})");
            drop(back);
            drop(take_done());
        }
    }

    /// mac (`MACBOX_RELAY_GPU_COPIES=1`, `internal notes` "Title copies on
    /// the GPU"): a title copy into what a flight writes on the GPU in place
    /// (aliased memory, a declared range; its landing slow) goes to the GPU
    /// behind it: no wait for that flight, no split wait for a copy-order
    /// split's later part, and title memory (the aliased copy's own bytes)
    /// after the landings is the plain order's. With `=verify` the old path,
    /// checked at the landing: nothing differs. A destination shown at a
    /// second address keeps the old path. Needs Rosetta (the aliasing).
    #[test]
    fn relay_a_title_copy_into_what_a_flight_writes_goes_to_the_gpu_in_order() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::gpu_copies;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !crate::watch::rosetta() {
            eprintln!("skipped: needs Rosetta (the aliasing)");
            return;
        }
        let _exclusive = Exclusive::enter(true, false, false);
        let _split = crate::mac_switches::tests::ForcedCopyOrder::on();
        crate::host::lander::FORCED.store(4, Relaxed);
        let page = crate::watch::PAGE;
        let p = crate::watch::tests::pool(2);
        assert!(crate::alias::alias_region(p, 2 * page, false));
        let shadow = crate::shadow::find_aliased(p as u64, (p + 2 * page) as u64).expect("an aliased copy");
        let (dst, src) = (p, p + page);
        // The first writes 0x22 over the destination page on the GPU, as it
        // declares, and lands slowly; the second (or a split's later part)
        // copies 64 bytes of the source (0x55) into it at 64.
        let run = |split: bool| {
            // SAFETY: our pool's pages.
            unsafe {
                std::ptr::write_bytes(dst as *mut u8, 0, page);
                std::ptr::write_bytes(src as *mut u8, 0x55, page);
            }
            let before = (waits(Why::Copy), waits(Why::Split), gpu_copies::counts());
            let lists = [0, 1].map(|_| std::sync::Arc::new(host.new_list().unwrap()));
            let (up, data) = host.upload_buffer(page as u64).expect("an upload buffer");
            // SAFETY: the upload buffer's own mapping, `page` bytes.
            unsafe { std::ptr::write_bytes(data, 0x22, page) };
            // SAFETY: an open list; both buffers hold `page` bytes there.
            unsafe { lists[0].list.CopyBufferRegion(&shadow.buffer, shadow.offset(dst as u64), &up, 0, page as u64) };
            lists[0].keep(&up);
            shadow.gpu_writes(&lists[0], dst as u64, page as u64, false);
            lists[0].defer_after(|| std::thread::sleep(Duration::from_millis(150)));
            if split {
                lists[1].starts_after_copy();
            }
            lists[1].defer_copy((dst + 64) as *mut u8, src as *const u8, 64);
            lists.iter().for_each(|l| l.close());
            let parts = if split { copy_order_parts(lists.to_vec()) } else { lists.iter().map(|l| vec![l.clone()]).collect() };
            assert_eq!(parts.len(), 2);
            let mut back = Vec::new();
            for part in parts {
                back.extend(host.execute_title(1, part));
            }
            settle(By::Signal);
            drop(back);
            drop(take_done());
            // SAFETY: our pool's page.
            let bytes = unsafe { std::slice::from_raw_parts(dst as *const u8, page) }.to_vec();
            let after = (waits(Why::Copy), waits(Why::Split), gpu_copies::counts());
            (bytes, after.0 - before.0, after.1 - before.1, [0, 1, 2, 3].map(|i| {
                let (a, b) = ([after.2.0, after.2.1, after.2.2, after.2.3], [before.2.0, before.2.1, before.2.2, before.2.3]);
                a[i] - b[i]
            }))
        };
        let plain: Vec<u8> = (0..page).map(|i| if (64..128).contains(&i) { 0x55 } else { 0x22 }).collect();
        for split in [false, true] {
            for mode in [1u64, 2, 3] {
                gpu_copies::FORCED.store(mode, Relaxed);
                let (bytes, copy_waits, split_waits, [done, _, checked, differed]) = run(split);
                assert!(bytes == plain, "mode {mode}, split {split}: the copy's bytes over the flight's, as in the plain order");
                if mode == 2 {
                    assert_eq!(done, 1, "split {split}: made on the GPU");
                    assert_eq!((copy_waits, split_waits), (0, 0), "split {split}: no wait for the flight, no split wait");
                } else {
                    assert_eq!(done, 0, "mode {mode}, split {split}: the old path");
                }
                if mode == 3 {
                    assert_eq!((checked, differed), (1, 0), "split {split}: checked at the landing, nothing differed");
                }
            }
        }
        // Shown at a second address: the old path, the same bytes.
        let q = crate::watch::tests::pool(1);
        crate::watch::title_memory_aliased(q, &[dst]);
        gpu_copies::FORCED.store(2, Relaxed);
        let two = gpu_copies::kept_two();
        let (bytes, _, _, [done, ..]) = run(false);
        assert!(bytes == plain, "two addresses: the plain order's bytes");
        assert_eq!((done, gpu_copies::kept_two() - two), (0, 1), "two addresses: kept the old path, counted");
        gpu_copies::FORCED.store(0, Relaxed);
    }

    /// mac (`MACBOX_LANDER=2`, `MACBOX_RELAY_UPLOADS`): three submissions
    /// that upload texture A (the title writing 0x44, 0x55, 0x77 over it
    /// before each; the second also B, 0x66) and read it back, given while
    /// the GPU is held and the first lands slowly. With four slots none
    /// waits; with two the third waits for the first's GPU run, not its
    /// landing; off, each waits for the landing of the one before ("texture
    /// uploads"). Each reads its own bytes back: staging is not taken again
    /// before its flight ran, and the GPU keeps the uploads' order.
    #[test]
    fn relay_uploads_while_a_flight_with_uploads_is_in_the_air_go_ahead_in_order() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::uploads;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        let page = crate::watch::PAGE;
        let memory = [0, 1].map(|_| crate::watch::tests::pool(1));
        let run = |slots: u64| {
            uploads::FORCED.store(slots + 1, Relaxed);
            let (a, a_copy) = texture_over(host, memory[0]);
            let (b, b_copy) = texture_over(host, memory[1]);
            let before = (waits(Why::Uploads), uploads::counts());
            let landed = std::sync::Arc::new(AtomicU64::new(0));
            let hold = hold_queue(host, 500);
            let started = Instant::now();
            let (mut backs, mut reads, mut quick) = (Vec::new(), Vec::new(), Vec::new());
            for (n, bytes) in [0x44u8, 0x55, 0x77].into_iter().enumerate() {
                // SAFETY: the textures' own pages.
                unsafe { std::ptr::write_bytes(memory[0] as *mut u8, bytes, page) };
                let list = std::sync::Arc::new(host.new_list().unwrap());
                reads.push((bytes, upload_and_read(host, &list, a, &a_copy)));
                if n == 1 {
                    // SAFETY: as above.
                    unsafe { std::ptr::write_bytes(memory[1] as *mut u8, 0x66, page) };
                    reads.push((0x66, upload_and_read(host, &list, b, &b_copy)));
                }
                if n == 0 {
                    let landed = landed.clone();
                    list.defer_after(move || {
                        std::thread::sleep(Duration::from_millis(300));
                        landed.store(1, Release);
                    });
                }
                list.close();
                let giving = Instant::now();
                backs.push(host.execute_title(1, vec![list]));
                quick.push(giving.elapsed() < Duration::from_millis(250));
            }
            let (given, first_landed) = (started.elapsed(), landed.load(Acquire) == 1);
            hold.join().unwrap();
            settle(By::Signal);
            let after = (waits(Why::Uploads), uploads::counts());
            for (bytes, (_, data, total)) in &reads {
                // SAFETY: a read-back buffer's mapping, the GPU done with it.
                let back = unsafe { std::slice::from_raw_parts(*data, (*total).min(256)) };
                assert!(back.iter().all(|v| v == bytes), "{slots} slots: read back {bytes:#x}, found {:#x}", back[0]);
            }
            drop(backs);
            drop(take_done());
            let d = (
                after.0 - before.0,
                after.1.0 - before.1.0,
                after.1.1 - before.1.1,
                after.1.2 - before.1.2,
                after.1.3 - before.1.3,
                after.1.4 - before.1.4,
            );
            (d, quick, given, first_landed)
        };
        let (d, _, _, _) = run(0);
        assert!(d.0 >= 2, "off: each waited for the one before ({} texture-upload waits)", d.0);
        assert_eq!(d.1, 0, "off: not counted as per flight");
        let ((settles, asked, ahead, _, waited, early), quick, given, _) = run(4);
        assert!(given < Duration::from_millis(450), "four slots: all given while the GPU was held ({given:?})");
        assert_eq!((settles, waited, early), (0, 0, 0), "four slots: none waited, no slot taken early");
        assert_eq!((asked, ahead), (3, 2), "four slots: the second and third went ahead of a flight with uploads");
        assert!(quick == [true, true, true], "four slots: each given at once ({quick:?})");
        let ((settles, asked, ahead, _, waited, early), quick, _, first_landed) = run(2);
        assert_eq!((settles, waited, early), (1, 1, 0), "two slots: the third waited for the first's slot");
        assert_eq!((asked, ahead), (3, 1), "two slots: the second went ahead");
        assert!(quick[1] && !quick[2], "two slots: the second at once, the third after the first's GPU run ({quick:?})");
        assert!(!first_landed, "two slots: the third waited for the first's GPU run, not its landing");
        uploads::FORCED.store(0, Relaxed);
    }

    /// mac (`MACBOX_LANDER=verify2`): a submission that writes a page
    /// outside what the relay planned for it is counted (b); a page it
    /// wrote back that the title writes before the next hand-over is
    /// counted (a); one within the plan and not written since is not.
    #[test]
    fn relay_verify2_counts_writes_outside_the_plan_and_title_writes_before_the_next_hand_over() {
        use crate::host::relay::{self, Plan};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let Some(copy) = crate::shadow::find(p as u64, (4 * PAGE) as u64) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let mut batch = Batch::default();
        batch.add(&copy, p, 4 * PAGE);
        batch.flush();
        let found = relay::verify_found();
        // Planned: page 0; written: pages 0 (back to title memory) and 1.
        relay::verify_give(u64::MAX - 2, &Plan { copies: vec![(copy.clone(), vec![(p, p + PAGE)])], ..Default::default() });
        let mut set = crate::host::lander::WriteSet::default();
        set.copy(&copy, p, PAGE, true);
        set.copy(&copy, p + PAGE, PAGE, false);
        relay::verify_landed(u64::MAX - 2, set, Duration::ZERO);
        // The title writes page 0 before the next hand-over.
        // SAFETY: our pool, guarded since the copy took it.
        unsafe { ((p + 8) as *mut u8).write_volatile(1) };
        let after = relay::verify_found();
        assert_eq!(after.1, found.1 + 1, "the submission that wrote outside its plan, counted");
        assert_eq!(after.0, found.0 + 1, "the title's write to a page that went back, counted");
        // Within the plan, nothing written since: nothing counted.
        let plan = Plan { copies: vec![(copy.clone(), vec![(p + 2 * PAGE, p + 4 * PAGE)])], ..Default::default() };
        relay::verify_give(u64::MAX - 1, &plan);
        let mut set = crate::host::lander::WriteSet::default();
        set.copy(&copy, p + 2 * PAGE, PAGE, true);
        relay::verify_landed(u64::MAX - 1, set, Duration::ZERO);
        assert_eq!(relay::verify_found(), after, "nothing outside the plan, nothing written since");
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (texture refreshes ahead): verify2 counts a texture
    /// refresh that meets a submission only through the heaps' unordered
    /// views as one that could go ahead, and a range of it that the
    /// submission's exact write set touches as one to refresh again; one met
    /// through a declared range or land (a render target's copy-back)
    /// would still wait.
    #[test]
    fn relay_verify2_counts_texture_refreshes_that_could_go_ahead() {
        use crate::host::lander::WriteSet;
        use crate::host::relay::{self, KIND_DECLARED, KIND_HEAPS, Plan, textures_ahead};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(5, Relaxed);
        let p = crate::watch::tests::pool(4);
        let plan = |kind| Plan { lands: vec![(p, p + 4 * PAGE)], kinds: vec![(p, p + 4 * PAGE, kind)], ..Default::default() };
        // What other tests left given is dropped (landed in order past it).
        relay::verify_landed(u64::MAX, WriteSet::default(), Duration::ZERO);
        let (could, redone) = textures_ahead::counts(1);
        let (t, u) = (FakeTexture::new(p + 0x100), FakeTexture::new(p + 2 * PAGE));
        relay::verify_give(u64::MAX - 18, &plan(KIND_HEAPS));
        textures_ahead::before_refresh([(&t, (p + 0x100, 64)), (&u, (p + 2 * PAGE, 64))].into_iter());
        assert_eq!(textures_ahead::counts(1), (could + 1, redone), "could go ahead");
        let mut set = WriteSet::default();
        set.lands(p + 2 * PAGE, p + 2 * PAGE + 16);
        relay::verify_landed(u64::MAX - 18, set, Duration::ZERO);
        assert_eq!(textures_ahead::counts(1), (could + 1, redone + 1), "the range the landing wrote, touched");
        // Its exact write set beside it: nothing to do.
        relay::verify_give(u64::MAX - 17, &plan(KIND_HEAPS));
        textures_ahead::before_refresh([(&t, (p + 0x100, 64))].into_iter());
        let mut set = WriteSet::default();
        set.lands(p + 3 * PAGE, p + 3 * PAGE + 16);
        relay::verify_landed(u64::MAX - 17, set, Duration::ZERO);
        assert_eq!(textures_ahead::counts(1), (could + 2, redone + 1), "exact: nothing to refresh again");
        // Through a declared range or a land: it would still wait.
        relay::verify_give(u64::MAX - 16, &plan(KIND_DECLARED));
        textures_ahead::before_refresh([(&t, (p + 0x100, 64))].into_iter());
        relay::verify_landed(u64::MAX - 16, WriteSet::default(), Duration::ZERO);
        assert_eq!(textures_ahead::counts(1), (could + 2, redone + 1), "a declared range would still wait");
        assert_eq!(t.stale.load(Relaxed) + u.stale.load(Relaxed), 0, "verify2 only counts");
        crate::watch::tests::free(p);
    }

    /// mac (texture refreshes ahead): a texture for the relay's tests,
    /// holding what its refreshes read of title memory (256 bytes); made
    /// stale by the relay's check, then read again.
    struct FakeTexture {
        at: usize,
        held: Mutex<Vec<u8>>,
        stale: std::sync::atomic::AtomicU64,
        due: std::sync::atomic::AtomicBool,
    }

    impl crate::host::relay::textures_ahead::Stale for FakeTexture {
        fn stale(&self, _: usize, _: usize) {
            self.stale.fetch_add(1, Relaxed);
            self.due.store(true, Relaxed);
        }
    }

    impl FakeTexture {
        fn new(at: usize) -> std::sync::Arc<FakeTexture> {
            std::sync::Arc::new(FakeTexture {
                at,
                held: Mutex::new(Vec::new()),
                stale: std::sync::atomic::AtomicU64::new(0),
                due: std::sync::atomic::AtomicBool::new(true),
            })
        }

        /// Its refresh: title memory read if due (the first, or made stale).
        fn refresh(&self) {
            if self.due.swap(false, Relaxed) {
                // SAFETY: the test's own buffer, alive while the texture is used.
                let now = unsafe { std::slice::from_raw_parts(self.at as *const u8, 256) }.to_vec();
                *self.held.lock().unwrap_or_else(|e| e.into_inner()) = now;
            }
        }

        fn holds(&self, v: u8) -> bool {
            let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            held.len() == 256 && held.iter().all(|&b| b == v)
        }
    }

    /// mac (`MACBOX_RELAY_TEXTURES_AHEAD=1`): with the relay,
    /// a texture refresh over memory a flight in the air has only through
    /// the heaps' unordered views goes ahead (no wait, none counted). At the
    /// flight's landing its exact write set is tested: beside the texture,
    /// the texture is left as refreshed; over it, the texture is made stale
    /// (counted) and its next refresh holds the landed bytes. One met
    /// through a declared range or a land (a render target's copy-back)
    /// still waits for the landing.
    #[test]
    fn relay_texture_refreshes_go_ahead_and_are_done_again_where_the_landing_wrote() {
        use crate::host::lander::{Why, WriteSet, waits};
        use crate::host::relay::{self, KIND_DECLARED, KIND_HEAPS, Plan, textures_ahead};
        let _exclusive = Exclusive::enter(true, false, false);
        crate::host::lander::FORCED.store(4, Relaxed);
        textures_ahead::FORCED.store(1, Relaxed);
        let mut x = vec![1u8; 4096];
        let at = x.as_mut_ptr() as usize;
        let tex = FakeTexture::new(at);
        tex.refresh();
        let plan = |kind| Plan { lands: vec![(at, at + 4096)], kinds: vec![(at, at + 4096, kind)], ..Default::default() };
        let refresh = |t: &std::sync::Arc<FakeTexture>| {
            textures_ahead::before_refresh(std::iter::once((t, (t.at, 256))));
            t.refresh();
        };
        // Its look and landing by hand (the landing writes `write` over the
        // texture's bytes), on the relay's thread.
        let land = |seq: u64, set: WriteSet, write: Option<u8>| {
            let work = Box::new(move || {
                if let Some(v) = write {
                    // SAFETY: the test's buffer, alive until the end.
                    unsafe { std::ptr::write_bytes(at as *mut u8, v, 256) };
                }
            });
            relay::looked(seq, set, work, false, Instant::now());
            let started = Instant::now();
            while relay::in_air() && started.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        let before = waits(Why::Texture);
        let (could, redone) = textures_ahead::counts(0);
        // Goes ahead: no wait, none counted.
        let seq = relay::fly(u64::MAX, plan(KIND_HEAPS));
        let started = Instant::now();
        refresh(&tex);
        assert!(started.elapsed() < Duration::from_millis(60) && waits(Why::Texture) == before, "gone ahead, no wait");
        assert_eq!(textures_ahead::counts(0), (could + 1, redone), "gone ahead, counted");
        // Its exact write set beside the texture: left as refreshed.
        let mut set = WriteSet::default();
        set.lands(at + 2048, at + 2064);
        land(seq, set, None);
        assert!(!relay::in_air(), "landed");
        assert_eq!((tex.stale.load(Relaxed), textures_ahead::counts(0).1), (0, redone), "exact: nothing to do");
        // Over the texture: made stale; its next refresh holds the landed bytes.
        let seq = relay::fly(u64::MAX, plan(KIND_HEAPS));
        refresh(&tex);
        let mut set = WriteSet::default();
        set.lands(at, at + 256);
        land(seq, set, Some(2));
        assert_eq!(textures_ahead::counts(0), (could + 2, redone + 1), "touched, counted");
        assert!(tex.holds(1) && tex.stale.load(Relaxed) == 1, "read ahead of the landing, then made stale");
        tex.refresh();
        assert!(tex.holds(2), "the next refresh holds the landed bytes");
        assert_eq!(waits(Why::Texture), before, "no texture wait so far");
        // Through a declared range or a land: it still waits.
        let seq = relay::fly(u64::MAX, plan(KIND_DECLARED));
        let landing = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            relay::land_by_hand(seq);
        });
        let started = Instant::now();
        refresh(&tex);
        let waited = started.elapsed();
        landing.join().unwrap();
        assert!(waited >= Duration::from_millis(100) && waits(Why::Texture) > before, "a declared range still waits");
        assert_eq!(textures_ahead::counts(0).0, could + 2, "it could not go ahead");
        textures_ahead::FORCED.store(0, Relaxed);
        drop(x);
    }

    /// mac (verify2 runs): shaders that take views from the heap
    /// itself write through its unordered views with no list declaring it;
    /// the relay's plan has what those views reach in each such copy, in
    /// whole pages (and its marks; the copy whole until's
    /// settles), and a marked page there is inside the plan, counted as
    /// covered only so; a marked page beside it is outside.
    #[test]
    fn relay_plans_the_copies_the_heaps_unordered_views_reach() {
        use crate::host::relay::{self, Plan};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(host), Some(copy)) = (host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::new(false));
        viewed.set_seen(0, Some(crate::bindless::Seen::Buffer(copy.clone(), (p + PAGE) as u64, 0x100, true)));
        let list = std::sync::Arc::new(host.new_list().unwrap());
        list.defer_heap(&viewed);
        list.close();
        let plan = Host::relay_plan(std::slice::from_ref(&list), false, Vec::new());
        assert!(
            plan.copies.iter().any(|(c, l)| std::sync::Arc::ptr_eq(c, &copy) && l == &[(p + PAGE, p + 2 * PAGE)]),
            "of the copy the heap views for unordered access, the page its view reaches: {:x?}",
            plan.copies.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>()
        );
        assert_eq!(plan.marks, copy.marked(), "its marks");
        assert!(plan.declared.is_empty(), "no list declares it");
        // A marked page of it: inside the plan, through the heap only.
        let found = relay::verify_found();
        relay::verify_heaps();
        relay::verify_give(u64::MAX - 4, &plan);
        let mut set = crate::host::lander::WriteSet::default();
        set.marked_page(&copy, p + PAGE);
        relay::verify_landed(u64::MAX - 4, set, Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1, "nothing outside the plan");
        assert_eq!(relay::verify_heaps(), 1, "covered through the heap's copies only");
        // The same page with a plan of the declarations only: outside.
        relay::verify_give(u64::MAX - 3, &Plan { marks: true, ..Default::default() });
        let mut set = crate::host::lander::WriteSet::default();
        set.marked_page(&copy, p + PAGE);
        relay::verify_landed(u64::MAX - 3, set, Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1 + 1, "outside a plan without the heap's copies");
        // A marked page beside what the view reaches: outside (verify2's (b)).
        relay::verify_give(u64::MAX - 2, &plan);
        let mut set = crate::host::lander::WriteSet::default();
        set.marked_page(&copy, p + 2 * PAGE);
        relay::verify_landed(u64::MAX - 2, set, Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1 + 2, "a page the view does not reach is outside the plan");
        // In the air: a texture on a page of the copy the view does not
        // reach is brought up without a wait (with the copy whole it waited).
        {
            use crate::host::lander::{Why, waits};
            let before = waits(Why::Texture);
            let seq = relay::fly(u64::MAX, plan);
            let started = Instant::now();
            relay::textures([(p + 3 * PAGE, 64)].into_iter());
            let quick = started.elapsed() < Duration::from_millis(60);
            let unchanged = waits(Why::Texture) == before;
            // One on the page it reaches waits for the landing.
            let landing = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(120));
                relay::land_by_hand(seq);
            });
            let started = Instant::now();
            relay::textures([(p + PAGE + 0x80, 64)].into_iter());
            let waited = started.elapsed();
            landing.join().unwrap();
            assert!(quick && unchanged, "no texture wait beside the view's reach");
            assert!(waited >= Duration::from_millis(100) && waits(Why::Texture) > before, "a wait on the page it reaches");
        }
        viewed.set_seen(0, None);
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (title writes under a flight's heap views): a list
    /// whose pipelines only read through a heap (`defer_heap_reads`) plans
    /// nothing of what the heap's unordered views reach, and no marks; one
    /// that may write through it (`defer_heap`) plans the view's page, as
    /// every heap does with `MACBOX_RELAY_HEAPS_ALL=1`. In the air, a title
    /// copy into that page and a declaration on its copy (not aliased) go on
    /// at once for the reading flight, uncounted as waits; for the writing
    /// one both wait for its landing. verify2 keeps the census left out and
    /// counts a page written there outside the plan (must be 0 in a game).
    #[test]
    fn relay_plans_no_heap_views_for_pipelines_that_only_read_the_heap() {
        use crate::host::lander::{Why, waits};
        use crate::host::relay::{self, Plan, heaps};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(host), Some(copy)) = (host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(4, Relaxed);
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::new(false));
        viewed.set_seen(0, Some(crate::bindless::Seen::Buffer(copy.clone(), (p + PAGE) as u64, 0x100, true)));
        let plan_of = |writes: bool| {
            let list = std::sync::Arc::new(host.new_list().unwrap());
            if writes {
                list.defer_heap(&viewed);
            } else {
                list.defer_heap_reads(&viewed);
            }
            list.close();
            Host::relay_plan(std::slice::from_ref(&list), false, Vec::new())
        };
        let reaches = |plan: &Plan| {
            plan.copies.iter().any(|(c, l)| std::sync::Arc::ptr_eq(c, &copy) && l.contains(&(p + PAGE, p + 2 * PAGE)))
        };
        heaps::FORCED.store(2, Relaxed);
        let read = plan_of(false);
        assert!(!reaches(&read) && read.copies.is_empty(), "a reading pipeline plans no heap view: {:x?}", read.copies.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>());
        assert!(!read.marks && read.heaps_left.is_empty(), "no marks; the census left out is kept only with verify2");
        let written = plan_of(true);
        assert!(reaches(&written) && written.marks == copy.marked(), "a pipeline that may write through the heap plans it");
        heaps::FORCED.store(1, Relaxed);
        assert!(reaches(&plan_of(false)), "MACBOX_RELAY_HEAPS_ALL=1: every heap's census");
        heaps::FORCED.store(2, Relaxed);
        assert!(!copy.is_aliased(), "a copy that is not aliased (its declarations wait for a flight writing it)");
        let (dst, src) = (p + PAGE + 0x40, p + 3 * PAGE);
        // The reading flight in the air: no wait, none counted.
        let before = (waits(Why::Copy), waits(Why::Declare));
        let seq = relay::fly(u64::MAX - 1, read);
        let started = Instant::now();
        relay::title_copy(dst, src, 64, false);
        relay::declare(&copy, false);
        let quick = started.elapsed() < Duration::from_millis(60);
        relay::land_by_hand(seq);
        assert!(quick && (waits(Why::Copy), waits(Why::Declare)) == before, "the copy and the declaration went on");
        // The writing flight: both wait for its landing.
        let seq = relay::fly(u64::MAX, written);
        let landing = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            relay::land_by_hand(seq);
        });
        let started = Instant::now();
        relay::title_copy(dst, src, 64, false);
        let waited = started.elapsed();
        landing.join().unwrap();
        assert!(waited >= Duration::from_millis(100) && waits(Why::Copy) > before.0, "the copy waited for the landing");
        let seq = relay::fly(u64::MAX, plan_of(true));
        let landing = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            relay::land_by_hand(seq);
        });
        let started = Instant::now();
        relay::declare(&copy, false);
        let waited = started.elapsed();
        landing.join().unwrap();
        assert!(waited >= Duration::from_millis(100) && waits(Why::Declare) > before.1, "the declaration waited");
        // verify2: the census left out is kept; a page written in it outside
        // the plan is counted apart (and as outside the plan).
        crate::host::lander::FORCED.store(5, Relaxed);
        let read = plan_of(false);
        assert!(crate::host::lander::touches(&read.heaps_left, p + PAGE, p + 2 * PAGE), "verify2 keeps the census left out");
        let found = (relay::verify_found().1, heaps::verify_inside());
        relay::verify_give(u64::MAX - 5, &read);
        let mut set = crate::host::lander::WriteSet::default();
        set.marked_page(&copy, p + PAGE);
        relay::verify_landed(u64::MAX - 5, set, Duration::ZERO);
        assert_eq!((relay::verify_found().1, heaps::verify_inside()), (found.0 + 1, found.1 + 1), "counted inside what was left out");
        relay::verify_give(u64::MAX - 4, &read);
        let mut set = crate::host::lander::WriteSet::default();
        set.marked_page(&copy, p + 3 * PAGE);
        relay::verify_landed(u64::MAX - 4, set, Duration::ZERO);
        assert_eq!(heaps::verify_inside(), found.1 + 1, "a page beside it is not");
        heaps::FORCED.store(0, Relaxed);
        viewed.set_seen(0, None);
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (the marked-write plan): until the look, a marked
    /// write is planned by its declared range in whole pages, cut to its
    /// copy (two writes in one page: that page), no longer the copy whole.
    /// In the air, a texture or a title copy in the same copy beside those
    /// pages goes on without a wait; one in them waits for the landing.
    /// verify2 counts a marked page beside them as written outside the plan.
    #[test]
    fn relay_plans_a_marked_write_by_its_pages_not_its_copy() {
        use crate::host::lander::{Why, WriteSet, waits};
        use crate::host::relay::{self, KIND_MARKED};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(host), Some(copy)) = (host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let mut lists = Vec::new();
        let mut plan_of = || {
            let list = std::sync::Arc::new(host.new_list().unwrap());
            list.defer_gpu_write(&copy, p + PAGE + 0x100, 0x200, true);
            list.defer_gpu_write(&copy, p + PAGE + 0x8000, 0x100, true);
            list.close();
            let plan = Host::relay_plan(std::slice::from_ref(&list), false, Vec::new());
            lists.push(list);
            plan
        };
        let plan = plan_of();
        assert!(
            plan.copies.iter().any(|(c, l)| std::sync::Arc::ptr_eq(c, &copy) && l == &[(p + PAGE, p + 2 * PAGE)]),
            "of the copy, the page the two marked writes reach: {:x?}",
            plan.copies.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>()
        );
        assert_eq!(plan.kinds, vec![(p + PAGE, p + 2 * PAGE, KIND_MARKED)], "planned as a marked write");
        assert!(plan.marks, "its marks");
        // verify2: a marked page there is inside the plan (declared, not
        // through the heaps); one beside it, in the same copy, is outside.
        let found = relay::verify_found();
        relay::verify_heaps();
        relay::verify_give(u64::MAX - 4, &plan);
        let mut set = WriteSet::default();
        set.marked_page(&copy, p + PAGE);
        relay::verify_landed(u64::MAX - 4, set, Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1, "a marked page the write reaches: inside the plan");
        assert_eq!(relay::verify_heaps(), 0, "covered by the marked write, not the heaps");
        relay::verify_give(u64::MAX - 3, &plan);
        let mut set = WriteSet::default();
        set.marked_page(&copy, p + 2 * PAGE);
        relay::verify_landed(u64::MAX - 3, set, Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1 + 1, "a marked page beside what it reaches: outside (verify2's (b))");
        // In the air: beside the write's page no wait (with the copy whole
        // both waited); in it, each waits for the landing.
        let src = [0u8; 64];
        let src = src.as_ptr() as usize;
        for texture in [true, false] {
            let why = if texture { Why::Texture } else { Why::Copy };
            let before = (waits(Why::Texture), waits(Why::Copy), waits(Why::ReadOnly));
            let seq = relay::fly(u64::MAX, plan_of());
            let started = Instant::now();
            relay::textures([(p + 3 * PAGE, 64)].into_iter());
            relay::title_copy(p + 2 * PAGE + 0x40, src, 64, false);
            relay::title_copy(p, src, 64, false);
            let quick = started.elapsed() < Duration::from_millis(60);
            let unchanged = (waits(Why::Texture), waits(Why::Copy), waits(Why::ReadOnly)) == before;
            let landing = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(120));
                relay::land_by_hand(seq);
            });
            let started = Instant::now();
            if texture {
                relay::textures([(p + PAGE + 0x80, 64)].into_iter());
            } else {
                relay::title_copy(p + 2 * PAGE - 0x40, src, 64, false);
            }
            let waited = started.elapsed();
            landing.join().unwrap();
            assert!(quick && unchanged, "no wait beside the marked write's page (texture {texture})");
            let counted = waits(why) > if texture { before.0 } else { before.1 };
            assert!(waited >= Duration::from_millis(100) && counted, "a wait in it, counted (texture {texture})");
        }
        drop(plan);
        drop(lists);
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (a heavy test scene's pages outside the plan): a draw declares
    /// the unordered view it read in a table slot (page 1); the title writes
    /// the slot again before the submission (a view on page 3). Shaders
    /// write through the view now and mark its page: the plan of the
    /// declarations alone missed it (verify2's (b) counted it); the plan now
    /// holds it, counted as a slot view no list declared, and verify2 finds
    /// nothing outside. An unchanged slot adds nothing.
    #[test]
    fn relay_plans_a_table_slot_the_title_wrote_after_the_draw() {
        use crate::bindless::{Seen, Viewed};
        use crate::host::lander::WriteSet;
        use crate::host::relay::{self, KIND_MARKED, Plan};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(host), Some(copy)) = (host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let marked = copy.marked();
        let viewed = std::sync::Arc::new(Viewed::new(false));
        // The draw: the view in slot 7 then, on page 1, declared.
        viewed.set_seen(7, Some(Seen::Buffer(copy.clone(), (p + PAGE + 0x100) as u64, 0x200, true)));
        let list = std::sync::Arc::new(host.new_list().unwrap());
        list.defer_gpu_write(&copy, p + PAGE + 0x100, 0x200, marked);
        list.defer_slot(&viewed, 7);
        list.close();
        let changed = relay::slots_changed();
        let page1 = if marked { (p + PAGE, p + 2 * PAGE) } else { (p + PAGE + 0x100, p + PAGE + 0x300) };
        let page3 = if marked { (p + 3 * PAGE, p + 4 * PAGE) } else { (p + 3 * PAGE + 0x40, p + 3 * PAGE + 0x140) };
        let of_copy = |plan: &Plan| -> Vec<(usize, usize)> {
            let mut l: Vec<(usize, usize)> = plan
                .copies
                .iter()
                .filter(|(c, _)| std::sync::Arc::ptr_eq(c, &copy))
                .flat_map(|(_, l)| l.iter().copied())
                .collect();
            l.sort_unstable();
            l
        };
        // The slot as the draw read it: the declaration only.
        let before = Host::relay_plan(std::slice::from_ref(&list), false, Vec::new());
        assert_eq!(of_copy(&before), vec![page1], "the declared view only");
        assert_eq!(relay::slots_changed(), changed, "an unchanged slot adds nothing");
        // The title writes the slot again: a view on page 3.
        viewed.set_seen(7, Some(Seen::Buffer(copy.clone(), (p + 3 * PAGE + 0x40) as u64, 0x100, true)));
        let plan = Host::relay_plan(std::slice::from_ref(&list), false, Vec::new());
        assert_eq!(of_copy(&plan), vec![page1, page3], "the declared view and the view now in the slot");
        assert_eq!(relay::slots_changed(), changed + 1, "counted as a view no list declared");
        if marked {
            assert!(plan.kinds.contains(&(page3.0, page3.1, KIND_MARKED)), "planned as a marked write: {:x?}", plan.kinds);
            // verify2: the look has the declared range and the page the
            // shaders marked through the view now.
            let landed = || {
                let mut set = WriteSet::default();
                set.copy(&copy, p + PAGE + 0x100, 0x200, true);
                set.marked_page(&copy, p + 3 * PAGE);
                set
            };
            let found = relay::verify_found();
            relay::verify_give(u64::MAX - 4, &before);
            relay::verify_landed(u64::MAX - 4, landed(), Duration::ZERO);
            assert_eq!(relay::verify_found().1, found.1 + 1, "the declarations' plan missed the page (verify2's (b))");
            relay::verify_give(u64::MAX - 3, &plan);
            relay::verify_landed(u64::MAX - 3, landed(), Duration::ZERO);
            assert_eq!(relay::verify_found().1, found.1 + 1, "the plan now holds it: nothing outside");
        }
        viewed.set_seen(7, None);
        drop((before, plan, list));
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// mac (title-memory programs): a list whose programs use
    /// title memory plans what its page table maps (the copies the table
    /// names, in whole pages), not every copy. In the air, a texture or a
    /// title copy on memory no copy holds goes on without a wait (title
    /// memory then as in the plain order); one on a copy the table names
    /// waits for the landing, and so does every one with the table not
    /// found (every copy, as before). verify2 counts a page written by page
    /// table outside the reach as written outside the plan.
    #[test]
    fn relay_plans_title_memory_programs_by_the_pages_their_table_maps() {
        use crate::host::lander::{Why, WriteSet, covers, touches, waits};
        use crate::host::relay;
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let (p, q) = (crate::watch::tests::pool(4), crate::watch::tests::pool(2));
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let done = |copy: Option<std::sync::Arc<crate::shadow::Shadow>>| {
            crate::shadow::unregister(p, p as u64);
            drop(copy);
            crate::watch::tests::free(p);
            crate::watch::tests::free(q);
        };
        let (Some(host), Some(copy)) = (host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            return done(None); // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let list = std::sync::Arc::new(host.new_list().unwrap());
        let Some(_map) = crate::memory::bind(&list, crate::memory::OURS) else {
            return done(Some(copy)); // no page table here
        };
        // The table as the list's submission names it (its preparation).
        crate::memory::prepare(crate::memory::OURS, |_, _, _| {});
        list.close();
        let plan_of = || Host::relay_plan(std::slice::from_ref(&list), false, Vec::new());
        let plan = plan_of();
        let reach = plan.programs.clone().expect("its table's reach");
        assert!(plan.memory && plan.marks, "programs, which mark");
        assert!(reach.iter().any(|r| covers(r, p, p + 4 * PAGE)), "the copy the table names, whole pages");
        assert!(!reach.iter().any(|r| touches(r, q, q + 2 * PAGE)), "not memory no copy holds");
        // verify2: a page by page table in the reach is inside the plan; one
        // on memory no copy holds is outside.
        let found = relay::verify_found();
        relay::verify_give(u64::MAX - 4, &plan);
        relay::verify_by_table([p + PAGE].into_iter());
        relay::verify_landed(u64::MAX - 4, WriteSet::default(), Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1, "a page by page table in the reach: inside the plan");
        relay::verify_give(u64::MAX - 3, &plan);
        relay::verify_by_table([q].into_iter());
        relay::verify_landed(u64::MAX - 3, WriteSet::default(), Duration::ZERO);
        assert_eq!(relay::verify_found().1, found.1 + 1, "a page by page table outside it: outside (verify2's (b))");
        // In the air: on memory no copy holds no wait, title memory as in the
        // plain order; on the copy, or with the table not found, a wait for
        // the landing, counted.
        let src = [0x5au8; 64];
        for texture in [true, false] {
            let why = if texture { Why::Texture } else { Why::Copy };
            for (at, known, waits_for_it) in [(q + 0x100, true, false), (p + 2 * PAGE, true, true), (q + 0x100, false, true)] {
                let mut plan = plan_of();
                if !known {
                    plan.programs = None;
                }
                let before = waits(why);
                let seq = relay::fly(u64::MAX, plan);
                let landing = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(120));
                    relay::land_by_hand(seq);
                });
                let started = Instant::now();
                if texture {
                    relay::textures([(at, 64)].into_iter());
                } else {
                    relay::title_copy(at, src.as_ptr() as usize, 64, false);
                    // SAFETY: our pools, 64 bytes inside.
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), at as *mut u8, 64) };
                }
                let waited = started.elapsed() >= Duration::from_millis(100);
                let counted = waits(why) > before;
                landing.join().unwrap();
                assert_eq!((waited, counted), (waits_for_it, waits_for_it), "texture {texture}, at {at:#x}, table found {known}");
                if !texture {
                    // SAFETY: as above.
                    let now = unsafe { std::slice::from_raw_parts(at as *const u8, 64) };
                    assert_eq!(now, &src[..], "title memory as in the plain order");
                }
            }
        }
        drop(plan);
        drop(list);
        done(Some(copy));
    }

    /// mac : past `most`, ranges are joined across their
    /// smallest gaps, and the largest holes stay.
    #[test]
    fn relay_joins_a_reach_across_its_smallest_gaps() {
        let mut r = vec![(0, 10), (12, 20), (100, 110), (111, 120), (1000, 1010)];
        crate::host::relay::join_most(&mut r, 3);
        assert_eq!(r, vec![(0, 20), (100, 120), (1000, 1010)]);
        let mut r = vec![(0, 1), (2, 3), (4, 5), (6, 7)];
        crate::host::relay::join_most(&mut r, 2);
        assert_eq!(r.len(), 2, "equal gaps: as many joined as due ({r:?})");
        assert_eq!((r[0].0, r[1].1), (0, 7));
        let mut r = vec![(0, 1), (5, 6)];
        crate::host::relay::join_most(&mut r, 4);
        assert_eq!(r, vec![(0, 1), (5, 6)], "within the count: unchanged");
    }

    /// mac (`MACBOX_LANDER=2`, the present sent ahead): with
    /// a flight in the air the present settles only for what reads the
    /// flights' results at it (here retired objects due), counted as a
    /// present; otherwise it goes on at once. Without the relay it settles
    /// as before. The present lists go to the queue without a wait, at most
    /// `MOST` in the air, the next waiting for the oldest; every one runs.
    #[test]
    fn relay_present_goes_behind_the_flights_and_settles_only_for_what_reads_results() {
        use crate::host::lander::{Why, waits};
        use crate::host::present_ahead::{self as ahead, FORCED_DUE, MOST, Ring};
        use crate::host::relay::{self, Plan};
        let _exclusive = Exclusive::enter(true, false, false);
        let Some(host) = host() else {
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(1, Relaxed);
        FORCED_DUE.store(1, Relaxed);
        assert!(!ahead::goes_ahead(1), "without the relay: as before");
        crate::host::lander::FORCED.store(4, Relaxed);
        assert!(ahead::goes_ahead(1), "with the relay, nothing reading results: sent ahead");
        for due in [false, true] {
            FORCED_DUE.store(if due { 2 } else { 1 }, Relaxed);
            assert_eq!(ahead::goes_ahead(1), !due, "retired objects due {due}");
            let before = waits(Why::Present);
            let seq = relay::fly(u64::MAX, Plan::default());
            let landing = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(120));
                relay::land_by_hand(seq);
            });
            let started = Instant::now();
            ahead::settle_for_present(1 << 40);
            let waited = started.elapsed() >= Duration::from_millis(100);
            landing.join().unwrap();
            assert_eq!((waited, waits(Why::Present) > before), (due, due), "retired objects due {due}");
        }
        FORCED_DUE.store(0, Relaxed);
        // The ring: empty lists sent without a wait, reused once run.
        let queue = host.queue();
        let mut ring = Ring::default();
        let sent = ahead::ahead_all();
        for n in 0..MOST + 3 {
            let i = ring.slot(host, n % 2 == 1).expect("a present list");
            assert!(n % 2 == 0 || ring.heap(i).is_some(), "a blend pass's heap of its own");
            let list = ring.list(i);
            list.reset();
            list.close();
            assert!(ring.send(host, &queue, i, Vec::new()), "sent");
        }
        assert!(ring.made() <= MOST, "at most {MOST} lists: {}", ring.made());
        assert_eq!(ahead::ahead_all(), sent + (MOST + 3) as u64, "counted as sent ahead");
        assert!(ring.ran(ring.sent()), "every copy sent ahead runs");
        drop(ring);
    }

    /// mac (verify2, the brief's item 2): the landing merges the GPU's
    /// changed bytes into title memory as it reads it, so a title write
    /// before a relay landing matters where it overlaps those bytes, or
    /// where nothing was kept for the landing (a marked page no list
    /// declared). verify2 counts both on the pages the title wrote.
    #[test]
    fn relay_verify2_counts_title_writes_over_the_bytes_a_landing_took_from_the_gpu() {
        use crate::host::relay::{self, Plan};
        use crate::watch::PAGE;
        let _exclusive = Exclusive::enter(true, false, false);
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let Some(copy) = crate::shadow::find(p as u64, (4 * PAGE) as u64) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        crate::host::lander::FORCED.store(5, Relaxed);
        let mut batch = Batch::default();
        batch.add(&copy, p, 4 * PAGE);
        batch.flush();
        let found = relay::verify_found();
        // Pages 0 and 1 declared, page 2 a marked page no list declared; the
        // landing took word 2 (bytes 8 to 11) of each from the GPU.
        let plan = Plan { copies: vec![(copy.clone(), vec![(p, p + 3 * PAGE)])], declared: vec![(p, p + 2 * PAGE)], ..Default::default() };
        relay::verify_give(u64::MAX - 2, &plan);
        let byte = |at: usize| copy.host_bytes(at, at + 1)[0];
        for k in 0..3 {
            let at = p + k * PAGE;
            let now = copy.host_bytes(at, at + 16).to_vec();
            let mut old = now.clone();
            old[9] ^= 0x5a;
            relay::verify_changed(at, &now, &old);
        }
        let mut set = crate::host::lander::WriteSet::default();
        set.copy(&copy, p, 2 * PAGE, true);
        set.marked_page(&copy, p + 2 * PAGE);
        relay::verify_landed(u64::MAX - 2, set, Duration::ZERO);
        // The title writes over the GPU's word on page 0, beside it on page 1
        // (byte 100), and page 2 beside it too.
        for (at, by) in [(p + 8, byte(p + 8)), (p + PAGE + 100, byte(p + PAGE + 100)), (p + 2 * PAGE + 200, byte(p + 2 * PAGE + 200))] {
            // SAFETY: our pool, guarded since the copy took it.
            unsafe { (at as *mut u8).write_volatile(!by) };
        }
        let after = relay::verify_found();
        assert_eq!(after.0, found.0 + 3, "three pages the title wrote");
        assert_eq!(after.2, found.2 + 1, "one where it wrote over the GPU's bytes");
        assert_eq!(after.3, found.3 + 1, "one with GPU bytes no declared range keeps");
        crate::shadow::unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }
}
