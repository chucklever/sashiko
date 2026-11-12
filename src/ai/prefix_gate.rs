// Copyright 2026 The Sashiko Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};
use tokio::time::Instant;

/// Shorter than the five minutes Anthropic keeps an unread cache entry.
const WARM_TTL: Duration = Duration::from_secs(240);

/// A stalled leader delays its followers by at most this long.
const MAX_WAIT: Duration = Duration::from_secs(60);

type Slot = Arc<AsyncMutex<Option<Instant>>>;

/// Serializes the first request that carries a given cached prefix.
///
/// A prompt cache entry is readable only after the response that wrote
/// it arrives. Requests sent together with the same prefix each pay to
/// write it. The gate sends one of them, then releases the rest to read
/// the entry.
#[derive(Default)]
pub struct PrefixGate {
    slots: Mutex<HashMap<u64, Slot>>,
}

/// Permission to send one request. Dropping an unwarmed leader hands
/// the lead to the next waiter.
pub struct Admission {
    slot: Slot,
    leader: Option<OwnedMutexGuard<Option<Instant>>>,
}

fn is_warm(warmed_at: Option<Instant>) -> bool {
    warmed_at.is_some_and(|at| at.elapsed() < WARM_TTL)
}

impl PrefixGate {
    /// Waits until the cache entry for `prefix` is readable, or until
    /// this request is the one to write it.
    pub async fn admit(&self, prefix: u64) -> Admission {
        let slot = self.slot(prefix);
        let leader = match tokio::time::timeout(MAX_WAIT, slot.clone().lock_owned()).await {
            Ok(guard) if !is_warm(*guard) => Some(guard),
            _ => None,
        };
        Admission { slot, leader }
    }

    fn slot(&self, prefix: u64) -> Slot {
        let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots.retain(|_, slot| {
            Arc::strong_count(slot) > 1
                || slot.try_lock().is_ok_and(|warmed_at| is_warm(*warmed_at))
        });
        slots.entry(prefix).or_default().clone()
    }
}

impl Admission {
    /// Records that the request succeeded, so the entry exists and its
    /// lifetime restarts now.
    pub fn warmed(mut self) {
        let now = Some(Instant::now());
        if let Some(guard) = self.leader.as_mut() {
            **guard = now;
        } else if let Ok(mut warmed_at) = self.slot.try_lock() {
            *warmed_at = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn follower_waits_for_the_leader_to_warm_the_prefix() {
        let gate = Arc::new(PrefixGate::default());
        let leader = gate.admit(1).await;
        assert!(leader.leader.is_some());

        let follower = tokio::spawn({
            let gate = gate.clone();
            async move { gate.admit(1).await.leader.is_some() }
        });
        tokio::task::yield_now().await;
        assert!(!follower.is_finished());

        leader.warmed();
        assert!(!follower.await.unwrap());
    }

    #[tokio::test]
    async fn failed_leader_hands_the_lead_to_the_next_request() {
        let gate = PrefixGate::default();
        drop(gate.admit(1).await);
        assert!(gate.admit(1).await.leader.is_some());
    }

    #[tokio::test]
    async fn distinct_prefixes_do_not_wait_on_each_other() {
        let gate = PrefixGate::default();
        let _first = gate.admit(1).await;
        assert!(gate.admit(2).await.leader.is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn expired_prefix_needs_a_new_leader() {
        let gate = PrefixGate::default();
        gate.admit(1).await.warmed();
        assert!(gate.admit(1).await.leader.is_none());

        tokio::time::advance(WARM_TTL).await;
        assert!(gate.admit(1).await.leader.is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn follower_read_restarts_the_lifetime() {
        let gate = PrefixGate::default();
        gate.admit(1).await.warmed();
        tokio::time::advance(WARM_TTL / 2).await;
        gate.admit(1).await.warmed();
        tokio::time::advance(WARM_TTL / 2).await;
        assert!(gate.admit(1).await.leader.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn follower_stops_waiting_for_a_stalled_leader() {
        let gate = PrefixGate::default();
        let _stalled = gate.admit(1).await;
        let started = Instant::now();
        assert!(gate.admit(1).await.leader.is_none());
        assert_eq!(started.elapsed(), MAX_WAIT);
    }

    #[tokio::test(start_paused = true)]
    async fn expired_idle_slots_are_dropped() {
        let gate = PrefixGate::default();
        gate.admit(1).await.warmed();
        tokio::time::advance(WARM_TTL).await;
        let _other = gate.admit(2).await;
        assert_eq!(gate.slots.lock().unwrap().len(), 1);
    }
}
