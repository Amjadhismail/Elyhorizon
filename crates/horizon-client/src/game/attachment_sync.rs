//! Attachment sync (docs/native-mods.md, "Server attachments"): the server
//! sends the synced values of the holders a level pass lent to mods, and whole
//! snapshots to the players who started seeing a holder; a client keeps them.
use super::{Game, lan::LanHost};
use crate::lan::{
    guest::Guest,
    hub::{AttachmentSnapshot, Hub},
};
use horizon_client::fast_hash::FxHashMap;
use horizon_protocol::attachment_sync::{self, Message};
use horizon_world::attachments::{Attachments, Holder};

/// Attachment state received by the client. Only block entity slots need a
/// column index, so replacing a chunk can prune them independently.
#[derive(Default)]
pub(super) struct RemoteAttachments {
    other: FxHashMap<Holder, Attachments>,
    block_entities: FxHashMap<(i32, i32), FxHashMap<[i32; 3], Attachments>>,
}

impl RemoteAttachments {
    pub(super) fn get_or_insert(&mut self, holder: Holder) -> &mut Attachments {
        if let Holder::BlockEntity(pos @ [x, _, z]) = holder {
            self.block_entities
                .entry((x >> 4, z >> 4))
                .or_default()
                .entry(pos)
                .or_default()
        } else {
            self.other.entry(holder).or_default()
        }
    }

    pub(super) fn remove(&mut self, holder: &Holder) {
        if let Holder::BlockEntity(pos @ [x, _, z]) = *holder {
            if let std::collections::hash_map::Entry::Occupied(mut entry) =
                self.block_entities.entry((x >> 4, z >> 4))
            {
                entry.get_mut().remove(&pos);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        } else {
            self.other.remove(holder);
        }
    }

    pub(super) fn remove_column(&mut self, (x, z): (i32, i32)) {
        self.other.remove(&Holder::Chunk([x, z]));
        self.block_entities.remove(&(x, z));
    }

    pub(super) fn retain_block_entities(
        &mut self,
        column: (i32, i32),
        mut keep: impl FnMut([i32; 3]) -> bool,
    ) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) =
            self.block_entities.entry(column)
        {
            entry.get_mut().retain(|&pos, _| keep(pos));
            if entry.get().is_empty() {
                entry.remove();
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.other.clear();
        self.block_entities.clear();
    }

    pub(super) fn keep_players(&mut self) {
        self.other
            .retain(|holder, _| matches!(holder, Holder::Player(_)));
        self.block_entities.clear();
    }
}

/// The guests `holder`'s changes go to: those in the level in place who see it,
/// and a player's own wherever they are.
fn recipients(hub: &Hub, holder: Holder) -> impl Iterator<Item = &Guest> {
    let owner = match holder {
        Holder::Player(uuid) => hub.guests.iter().find(|g| g.uuid == uuid),
        _ => None,
    };
    let sees = move |g: &Guest| match holder {
        Holder::Level => true,
        Holder::Chunk([x, z]) => g.sent_chunks.contains(&(x, z)),
        Holder::BlockEntity([x, _, z]) => g.sent_chunks.contains(&(x >> 4, z >> 4)),
        Holder::Entity(id) => g.tracker.is_tracking(id as i32),
        Holder::Player(_) => owner.is_some_and(|o| g.tracker.is_tracking(o.entity_id)),
        _ => false,
    };
    hub.guests.iter().filter(move |g| {
        matches!(holder, Holder::Player(uuid) if g.uuid == uuid) || (hub.here(g) && sees(g))
    })
}

impl Game<'_> {
    /// The messages that give a player `holder`'s synced attachments whole: its
    /// own, and for a chunk those of its block entities. A player holder with
    /// none still gives one, to drop what the client holds.
    fn attachment_snapshot(&mut self, holder: Holder) -> Vec<Message> {
        let changes = match holder {
            // Read in place: a chunk lent to a mod is copied and saved.
            Holder::Chunk([x, z]) => self
                .world
                .chunks
                .get(&(x, z))
                .and_then(|chunk| chunk.saved.as_ref())
                .map(|extras| extras.attachments.synced()),
            // Read in place: lending the map would give the entity one.
            Holder::Entity(id) => self
                .persist
                .uuids
                .get(&id)
                .and_then(|uuid| self.entity_attachments.get(uuid))
                .map(|map| map.synced()),
            _ => self
                .attachment_map_quiet(holder)
                .ok()
                .map(|map| map.synced()),
        }
        .unwrap_or_default();
        let mut holders = vec![(holder, changes)];
        if let Holder::Chunk([x, z]) = holder {
            holders.extend(
                self.world
                    .block_entities
                    .chunk_attachments(x, z)
                    .into_iter()
                    .map(|((x, y, z), map)| (Holder::BlockEntity([x, y, z]), map.synced())),
            );
        }
        holders
            .into_iter()
            .filter(|(holder, changes)| !changes.is_empty() || matches!(holder, Holder::Player(_)))
            .map(|(holder, changes)| Message {
                holder,
                replace: true,
                changes,
            })
            .collect()
    }

    /// The holders players started seeing are sent whole to them, in the pass
    /// of the level they are in (another's stay queued), then the synced
    /// changes of the holders lent to mods since the last pass to the players
    /// who see them.
    pub(super) fn flush_attachment_sync(&mut self, host: &mut LanHost) {
        let hub = &mut host.hub;
        for snapshot in std::mem::take(&mut hub.attachment_snapshots) {
            let AttachmentSnapshot { player, holder } = snapshot;
            let Some(guest) = hub.guests.iter().find(|g| g.uuid == player) else {
                continue;
            };
            if !guest.reads_attachment_sync() {
                continue;
            }
            if guest.dimension != hub.config.dimension {
                hub.attachment_snapshots.push(snapshot);
                continue;
            }
            // A guest is a player holder, whose entity another player tracks.
            let holder = match holder {
                Holder::Entity(id) => hub
                    .guests
                    .iter()
                    .find(|g| g.entity_id == id as i32)
                    .map_or(holder, |g| Holder::Player(g.uuid)),
                _ => holder,
            };
            for message in self.attachment_snapshot(holder) {
                guest.send_attachment_sync(&message);
            }
        }
        for holder in std::mem::take(&mut self.world.attachment_syncs) {
            let Ok(map) = self.attachment_map_quiet(holder) else {
                continue;
            };
            let changes = map.take_sync_changes();
            if changes.is_empty() {
                continue;
            }
            let message = Message {
                holder,
                replace: false,
                changes,
            };
            for guest in recipients(hub, holder) {
                guest.send_attachment_sync(&message);
            }
        }
    }
}

impl Game<'_> {
    /// A `horizon:attachment_sync` payload the server sent the window.
    pub(super) fn remote_attachment_sync(&mut self, data: &[u8]) {
        let message = match attachment_sync::decode(data) {
            Ok(message) => message,
            Err(e) => return log::debug!("Horizon: a bad attachment sync: {e}"),
        };
        let Some(remote) = self.remote.as_mut() else {
            return;
        };
        let map = remote.attachments.get_or_insert(message.holder);
        if message.replace {
            *map = Attachments::default();
        }
        for change in message.changes {
            map.apply_sync(change);
        }
    }
}
