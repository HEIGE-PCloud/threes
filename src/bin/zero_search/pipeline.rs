//! Keep a fixed set of jobs circulating between Rayon and inference.
//! The broker alone touches the pipes. A job owns all its trees, and
//! every live tree in a request has exactly one outstanding prediction.
use super::*;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};

const GROUP: usize = 32;
// High bit requests one-batch lookahead. A flagged empty packet drains
// the last asynchronous reply before switching to single-batch operation.
const DEFER: u32 = 1 << 31;
const MIN_SPLIT: usize = 1024;
const REPLY: usize = 5 * size_of::<f32>();

struct Slot {
    game: Episode,
    remaining: u64,
}

impl Slot {
    fn new(args: &Args, id: usize) -> Self {
        Self {
            game: Episode::new(args, id),
            remaining: u64::from(args.simulations) + 1,
        }
    }

    // Include root expansion. Terminal branches complete on CPU without
    // waiting for other games or requesting a prediction.
    fn next_leaf(&mut self, args: &Args) -> Option<[f32; INPUT]> {
        loop {
            if self.remaining == 0 {
                if self.game.advance(args.explore) {
                    return None;
                }
                self.remaining = u64::from(args.simulations) + 1;
            }
            self.remaining -= 1;
            if let Some(x) = self.game.tree.descend(&mut self.game.search) {
                return Some(x);
            }
        }
    }
}

#[derive(Default)]
struct Job {
    slots: Vec<Slot>,
    requests: Vec<u8>,
    replies: Vec<u8>,
    completed: Vec<Episode>,
    retired: usize,
}

impl Job {
    fn search(mut self, args: &Args, next: &AtomicUsize) -> io::Result<Self> {
        self.requests.clear();
        self.retired = 0;
        debug_assert!(self.replies.is_empty() || self.replies.len() == self.slots.len() * REPLY);
        for (slot, bytes) in self
            .slots
            .iter_mut()
            .zip(self.replies.as_chunks::<REPLY>().0)
        {
            let g = &mut slot.game;
            g.tree.receive(
                decode(bytes, args.score)?,
                args.explore.then_some(&mut g.search),
            );
        }
        self.replies.clear();
        let mut i = 0;
        while i < self.slots.len() {
            if let Some(x) = self.slots[i].next_leaf(args) {
                for f in x {
                    self.requests.extend_from_slice(&f.to_le_bytes());
                }
                i += 1;
            } else {
                let id = next.fetch_add(1, Ordering::Relaxed);
                let finished = if id < args.games.get() {
                    std::mem::replace(&mut self.slots[i], Slot::new(args, id))
                } else {
                    self.retired += 1;
                    self.slots.swap_remove(i)
                };
                self.completed.push(finished.game);
            }
        }
        Ok(self)
    }
}

pub(super) fn run(
    args: &Args,
    input: &mut impl Read,
    output: &mut impl Write,
    replay: &mut impl Write,
) -> io::Result<()> {
    let initial = args.batch.get().min(args.games.get());
    let next = AtomicUsize::new(initial);
    let width = GROUP.min(initial.div_ceil(2));
    let jobs = initial.div_ceil(width);
    let (tx, rx) = mpsc::sync_channel(jobs);
    let mut live = initial;
    let mut inflight = Vec::with_capacity(jobs);
    let mut previous = Vec::with_capacity(jobs);
    let mut pending = 0;
    let mut packet = Vec::with_capacity(initial * INPUT * 4 + 4);
    let mut response = Vec::new();
    let mut finished = 0;
    let mut moves = 0;
    let mut hits = [0usize; 4];

    rayon::in_place_scope(|scope| -> io::Result<()> {
        let submit = |job: Job| {
            let tx = tx.clone();
            let next = &next;
            scope.spawn(move |_| {
                // Forward panics too, so the broker never waits for a lost job.
                let result = std::panic::catch_unwind(move || job.search(args, next));
                let _ = tx.send(result);
            });
        };
        for start in (0..initial).step_by(width) {
            let end = (start + width).min(initial);
            submit(Job {
                slots: (start..end).map(|i| Slot::new(args, i)).collect(),
                ..Job::default()
            });
        }
        while live > 0 {
            packet.clear();
            packet.extend_from_slice(&[0; 4]);
            let mut count = 0;
            // Never wait for jobs that need the previous GPU response.
            // Below the split threshold, drain and coalesce small batches.
            let target = if live >= MIN_SPLIT {
                live.div_ceil(2)
            } else if pending > 0 {
                0
            } else {
                live
            };
            while count < target.min(live - pending) {
                let ready = rx.recv().expect("search queue closed");
                let mut job = ready.unwrap_or_else(|p| std::panic::resume_unwind(p))?;
                live -= job.retired;
                for g in job.completed.drain(..) {
                    finished += 1;
                    moves += g.rows.len();
                    write_episode(replay, &g, &mut hits)?;
                }
                if !job.slots.is_empty() {
                    count += job.slots.len();
                    packet.extend_from_slice(&job.requests);
                    inflight.push(job);
                }
            }
            if pending > 0 || count < live {
                // Start the next MLX operation before blocking on its predecessor.
                packet[..4].copy_from_slice(&(DEFER | count as u32).to_le_bytes());
                output.write_all(&packet)?;
                output.flush()?;
                std::mem::swap(&mut previous, &mut inflight);
                response.resize(pending * REPLY, 0);
                pending = count;
                input.read_exact(&mut response)?;
            } else if count != 0 {
                exchange(input, output, &mut packet, &mut response, count)?;
            } else {
                break;
            }
            let mut replies = response.as_slice();
            for mut job in inflight.drain(..) {
                let (part, rest) = replies.split_at(job.slots.len() * REPLY);
                job.replies.extend_from_slice(part);
                replies = rest;
                submit(job);
            }
            debug_assert!(replies.is_empty());
        }
        Ok(())
    })?;
    assert_eq!(finished, args.games.get());
    eprintln!("pipeline games={finished} moves={moves} reached={hits:?}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_propagates_broken_stream_and_worker_errors() {
        let args = Args::parse_from([
            "zero_search",
            "unused",
            "--seed",
            "0",
            "--games",
            "1024",
            "--score",
            "--pipeline",
        ]);
        // Two batches are already in flight when the first response is read.
        let error = run(&args, &mut io::empty(), &mut io::sink(), &mut io::sink()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        // All-ones floats are NaNs. The worker should return its error to
        // the broker even when the other batch is still pending.
        let error = run(
            &args,
            &mut io::repeat(0xff),
            &mut io::sink(),
            &mut io::sink(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
}
