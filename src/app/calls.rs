//! The window's side of a call: which account it is on, what the call
//! surface shows, the desktop notification, and the actions the surface
//! pushes, routed to the backend of the account the call belongs to.
//!
//! The call's state comes from the worker that owns it (`Event::Call`); the
//! window never decides what a call is doing, with one exception: a call
//! whose button was just pressed is drawn as placing at once, before the
//! worker has answered, and the worker's updates take over from there. One
//! call at a time across every account, since there is one microphone: an
//! offer to another account while a call is up is declined there.
//!
//! The tones follow the phase: the ringback while the peer's phone rings (the
//! protocol's `<preaccept>`), the ringtone while a call to us waits.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::{App, CALL_FAREWELL, notification_sound};
use crate::backend::{Backend, Command};
use crate::call_tones::Tone;
use crate::calls::{CallPhase, CallUpdate};
use crate::keep_awake::Awake;
use crate::model::{AccountId, Action, CallDirection, Chat, ChatId, Dialog};
use crate::settings::NotificationSound;

/// One person on a group call, as the call screen draws them.
#[derive(Clone, Debug, PartialEq)]
pub struct CallPerson {
    pub id: String,
    pub name: String,
    pub picture: Option<std::path::PathBuf>,
    /// Whether the call service counts them as in the call, not only asked.
    pub joined: bool,
    /// Whether their camera's picture is arriving.
    pub video: bool,
}

/// Which side panel is open inside the call window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSidePanel {
    /// Group call roster: "In this call", "Invited" with Ring, and "Add people ›" for ad-hoc calls.
    Participants,
    /// Contact picker for inviting people into the active call.
    AddPeople,
}

/// One contact that can be invited into the active call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallInviteCandidate {
    pub id: ChatId,
    pub name: String,
}

/// How long a call may stay placing with no word from its worker before the
/// screen gives up on it. Placing waits on device checks, the camera (whose
/// first use on macOS asks permission) and the peer's devices, so this is
/// generous; it is only there so a lost answer never leaves the screen stuck.
const PLACING_TIMEOUT: Duration = Duration::from_secs(60);

impl App {
    /// Whether a call is up or ringing, on any account.
    pub fn call_live(&self) -> bool {
        self.call.as_ref().is_some_and(|call| call.phase.is_live())
    }

    /// Whether the full call screen is what the reader is looking at: a call
    /// the reader has not stepped away from. A ringing call is answered, not
    /// stepped away from, and a finished one is only saying how it ended.
    pub fn call_surface_open(&self) -> bool {
        self.call
            .as_ref()
            .is_some_and(|call| call.phase.is_live() && call.phase != CallPhase::Incoming)
            && !self.call_surface_hidden
    }

    /// Whether a call (or its farewell after ending compact) is currently
    /// stepped away into the compact floating call window. Locked chats and
    /// locked app screens stay behind the discreet bottom strip instead.
    pub fn call_floating(&self) -> bool {
        self.call
            .as_ref()
            .is_some_and(|call| call.phase != CallPhase::Incoming)
            && self.call_surface_hidden
            && !self.call_is_private()
            && !self.app_lock.is_locked()
    }

    /// Whether a call window should be open on screen: any live or farewell call
    /// whose chat is not locked behind an unopened folder and whose app is not
    /// locked.
    pub fn call_window_open(&self) -> bool {
        self.call.is_some() && !self.call_is_private() && !self.app_lock.is_locked()
    }

    /// Whether an embedded call surface is currently drawn over the main chat
    /// window (headless tests and single-window demo captures). Separate native
    /// call windows leave the main chat window uncovered.
    pub fn call_covers_chats(&self, ctx: &egui::Context) -> bool {
        ctx.embed_viewports() && self.call.is_some() && !self.call_surface_hidden
    }

    /// Identifies the call currently held by the window (`account`, `generation`).
    pub(crate) fn current_call_identity(&self) -> Option<(AccountId, u64)> {
        Some((self.call_account.clone()?, self.call.as_ref()?.generation))
    }

    /// The window level the call window wants right now: always-on-top while
    /// ringing or when pinned (which compact mini mode sets automatically),
    /// normal otherwise.
    pub fn call_window_level(&self) -> egui::viewport::WindowLevel {
        let incoming = self
            .call
            .as_ref()
            .is_some_and(|call| call.phase == CallPhase::Incoming);
        if incoming || self.call_window_pinned {
            egui::viewport::WindowLevel::AlwaysOnTop
        } else {
            egui::viewport::WindowLevel::Normal
        }
    }

    /// Clears the call side panel state (closed, empty search and selection).
    pub(crate) fn reset_call_add_people(&mut self) {
        self.call_panel = None;
        self.call_add_people_search.clear();
        self.call_add_people_selected.clear();
    }

    /// How many additional *new* people (not already listed on the call's
    /// roster) can be invited into the current call. Disconnected roster
    /// entries still occupy slots toward `MAX_CALL_PARTICIPANTS`, while
    /// re-ringing them does not consume a new slot.
    pub fn call_invite_limit(&self) -> usize {
        let current = self.call.as_ref().map_or(0, |call| {
            call.group
                .as_ref()
                .map_or(1, |group| group.participants.len())
        });
        crate::calls::MAX_CALL_PARTICIPANTS.saturating_sub(1 + current)
    }

    /// Whether `id` is already present in the active group call's roster as a
    /// disconnected entry (re-ringing them does not consume a new roster slot).
    pub fn is_disconnected_roster_member(&self, id: &str) -> bool {
        self.call
            .as_ref()
            .and_then(|call| call.group.as_ref())
            .is_some_and(|group| {
                group
                    .participants
                    .iter()
                    .any(|person| person.id == id && !person.joined)
            })
    }

    /// How many currently selected invite candidates are *new* contacts (not
    /// disconnected roster entries being re-rung).
    pub fn selected_new_invite_count(&self) -> usize {
        self.call_add_people_selected
            .iter()
            .filter(|id| !self.is_disconnected_roster_member(id))
            .count()
    }

    /// Retains all selected disconnected roster members (re-rings do not take
    /// new slots) and keeps at most `self.call_invite_limit()` new contacts.
    fn cap_selected_invites(&self, ids: &mut Vec<String>) {
        let limit = self.call_invite_limit();
        let mut new_kept = 0usize;
        ids.retain(|id| {
            if self.is_disconnected_roster_member(id) {
                true
            } else if new_kept < limit {
                new_kept += 1;
                true
            } else {
                false
            }
        });
    }

    /// Contacts eligible to be invited into the active call, split into
    /// `(frequently_contacted, all_contacts)`. Already-joined peers, self, and
    /// locked chats are excluded.
    pub fn call_invite_candidates(
        &mut self,
        needle: &str,
    ) -> (Vec<CallInviteCandidate>, Vec<CallInviteCandidate>) {
        let Some(call) = self.call.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        if self.call_is_private() {
            return (Vec::new(), Vec::new());
        }
        let mut excluded: std::collections::HashSet<String> = std::collections::HashSet::new();
        if let Some(group) = &call.group {
            for person in &group.participants {
                if person.joined {
                    excluded.insert(person.id.clone());
                }
            }
        } else {
            excluded.insert(call.chat.clone());
        }
        let needle = crate::util::search_key(needle.trim());
        self.with_call_account(|app| {
            let chats_by_id: std::collections::HashMap<&str, &Chat> = app
                .chats
                .iter()
                .map(|chat| (chat.id.as_str(), chat))
                .collect();
            let mut candidates: std::collections::HashMap<
                String,
                (CallInviteCandidate, Option<i64>),
            > = std::collections::HashMap::new();
            let eligible = |id: &str| -> bool {
                crate::model::phone_of(id).is_some()
                    && app.me.as_deref() != Some(id)
                    && !excluded.contains(id)
                    && !app.blocklist.contains(id)
                    && !chats_by_id.get(id).is_some_and(|chat| chat.locked)
            };
            for (id, contact) in &app.contacts {
                if !eligible(id) {
                    continue;
                }
                let name = if let Some(chat) = chats_by_id.get(id.as_str()) {
                    app.chat_title(chat)
                } else {
                    let saved = contact
                        .full_name
                        .as_deref()
                        .filter(|name| !name.is_empty())
                        .map(str::to_owned);
                    let called = contact
                        .push_name
                        .as_deref()
                        .filter(|name| !name.is_empty())
                        .map(|name| format!("~{name}"));
                    saved
                        .or(called)
                        .or_else(|| crate::model::phone_of(id).map(crate::util::phone))
                        .unwrap_or_else(|| crate::i18n::gettext(app.locale, "Unknown").into_owned())
                };
                let matches = needle.is_empty()
                    || crate::util::search_matches(&crate::util::search_key(&name), &needle)
                    || crate::model::phone_of(id).is_some_and(|phone| phone.contains(&needle));
                if matches {
                    candidates.insert(
                        id.clone(),
                        (
                            CallInviteCandidate {
                                id: id.clone(),
                                name,
                            },
                            None,
                        ),
                    );
                }
            }
            for chat in &app.chats {
                if chat.kind != crate::model::ChatKind::Direct || !eligible(&chat.id) {
                    continue;
                }
                let name = app.chat_title(chat);
                let matches = needle.is_empty()
                    || crate::util::search_matches(&crate::util::search_key(&name), &needle)
                    || crate::model::phone_of(&chat.id)
                        .is_some_and(|phone| phone.contains(&needle));
                if !matches {
                    continue;
                }
                let timestamp = chat.last_activity;
                candidates
                    .entry(chat.id.clone())
                    .and_modify(|(_, ts)| *ts = Some(timestamp))
                    .or_insert_with(|| {
                        (
                            CallInviteCandidate {
                                id: chat.id.clone(),
                                name,
                            },
                            Some(timestamp),
                        )
                    });
            }
            let (frequent, all) = if needle.is_empty() {
                let mut recent: Vec<_> = candidates
                    .iter()
                    .filter_map(|(id, (_, ts))| ts.map(|timestamp| (id.clone(), timestamp)))
                    .collect();
                recent.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                recent.truncate(5);
                let frequent_ids: std::collections::HashSet<String> =
                    recent.iter().map(|(id, _)| id.clone()).collect();
                let frequent: Vec<CallInviteCandidate> = recent
                    .into_iter()
                    .filter_map(|(id, _)| candidates.remove(&id).map(|(c, _)| c))
                    .collect();
                let mut all: Vec<CallInviteCandidate> = candidates
                    .into_values()
                    .filter(|(c, _)| !frequent_ids.contains(c.id.as_str()))
                    .map(|(c, _)| c)
                    .collect();
                all.sort_by_key(|c| (crate::util::search_key(&c.name), c.id.clone()));
                (frequent, all)
            } else {
                let mut all: Vec<CallInviteCandidate> =
                    candidates.into_values().map(|(c, _)| c).collect();
                all.sort_by_key(|c| (crate::util::search_key(&c.name), c.id.clone()));
                (Vec::new(), all)
            };
            (frequent, all)
        })
    }

    /// Fetches a contact's avatar on the active call's account, called only for
    /// visible rows in the Add people picker so unopened rows never trigger
    /// profile picture downloads.
    pub fn call_invite_avatar(&mut self, id: &str) -> Option<std::path::PathBuf> {
        self.with_call_account(|app| app.avatar(id))
    }

    /// Resolves a contact's display name on the active call's account (used for
    /// selected invite chips when filtered out by the search query).
    pub fn call_invite_name(&mut self, id: &str) -> String {
        self.with_call_account(|app| app.display_name(id))
    }

    /// Removes any selected invite candidate that became locked or blocked on
    /// the active call's account so it never renders as a chip or loads an avatar.
    pub fn prune_call_invite_selection(&mut self) {
        if self.call_add_people_selected.is_empty() {
            return;
        }
        let mut selected = std::mem::take(&mut self.call_add_people_selected);
        self.with_call_account(|app| {
            let locked: std::collections::HashSet<&str> = app
                .chats
                .iter()
                .filter(|chat| chat.locked)
                .map(|chat| chat.id.as_str())
                .collect();
            selected.retain(|id| !locked.contains(id.as_str()) && !app.blocklist.contains(id));
        });
        self.call_add_people_selected = selected;
    }

    /// Clears a finished call snapshot immediately (e.g. when closing the call
    /// window during its farewell).
    pub(crate) fn clear_finished_call(&mut self) {
        self.call = None;
        self.call_account = None;
        self.call_surface_until = None;
        self.call_placed = None;
        self.call_rings = None;
        self.call_window_pinned = false;
        self.reset_call_add_people();
        self.drop_call_frames();
        self.follow_call_phase();
    }

    /// Whether this chat of the account on screen has the live call, which is
    /// what the chat header's call button reflects. A finished call keeps its
    /// snapshot for the farewell, but that is no call to hang up.
    pub fn call_live_here(&self, id: &str) -> bool {
        self.call_account.as_ref() == Some(&self.account().id)
            && self
                .call
                .as_ref()
                .is_some_and(|call| call.chat == id && call.phase.is_live())
    }

    /// Runs `f` with the call's account as the active one, so names and
    /// pictures come from the account the call is on.
    fn with_call_account<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let index = self
            .call_account
            .as_ref()
            .and_then(|id| self.accounts.iter().position(|account| &account.id == id))
            .unwrap_or(self.active);
        let real = std::mem::replace(&mut self.active, index);
        let result = f(self);
        self.active = real;
        result
    }

    /// Whether the active call belongs to a locked chat, regardless of whether
    /// its locked folder is currently open.
    pub(crate) fn call_chat_is_locked(&self) -> bool {
        let (Some(call), Some(account)) = (&self.call, &self.call_account) else {
            return false;
        };
        self.accounts
            .iter()
            .find(|owner| &owner.id == account)
            .is_some_and(|owner| {
                owner
                    .chats
                    .iter()
                    .any(|chat| chat.id == call.chat && chat.locked)
            })
    }

    /// Whether the call belongs to a chat the lock is hiding right now: a
    /// locked chat says nothing until its folder is open, and a folder is only
    /// ever open for the account on screen.
    pub(crate) fn call_is_private(&self) -> bool {
        let (Some(call), Some(account)) = (&self.call, &self.call_account) else {
            return false;
        };
        let Some(owner) = self.accounts.iter().find(|owner| &owner.id == account) else {
            return false;
        };
        let locked = owner
            .chats
            .iter()
            .any(|chat| chat.id == call.chat && chat.locked);
        let on_screen = !self.events_hidden && owner.id == self.account().id;
        locked && !(on_screen && self.locked_folder_open())
    }

    /// The window title for the floating call window (contact or chat name,
    /// or `"ZapFast call"` when no peer name is known).
    pub fn floating_call_title(&self) -> String {
        let Some(call) = self.call.as_ref() else {
            return crate::i18n::gettext(self.locale, "ZapFast call").into_owned();
        };
        if self.call_chat_is_locked() || self.app_lock.is_locked() {
            return crate::i18n::gettext(self.locale, "ZapFast call").into_owned();
        }
        if call.group.as_ref().is_some_and(|group| group.link) {
            return crate::i18n::gettext(self.locale, "Call link").into_owned();
        }
        let Some(owner) = self
            .call_account
            .as_ref()
            .and_then(|id| self.accounts.iter().find(|account| &account.id == id))
        else {
            return crate::i18n::gettext(self.locale, "ZapFast call").into_owned();
        };
        let contact = owner.contacts.get(&call.chat);
        let name = owner
            .chats
            .iter()
            .find(|chat| chat.id == call.chat)
            .map(|chat| chat.name.as_str())
            .filter(|name| !name.is_empty())
            .or_else(|| {
                contact
                    .and_then(|contact| contact.full_name.as_deref())
                    .filter(|name| !name.is_empty())
            })
            .or_else(|| {
                contact
                    .and_then(|contact| contact.push_name.as_deref())
                    .filter(|name| !name.is_empty())
            });
        match name {
            Some(name) => name.to_owned(),
            None => crate::i18n::gettext(self.locale, "ZapFast call").into_owned(),
        }
    }

    /// The name the call shows for the other side: the chat's own title (a
    /// group's subject for a group call), or "Locked chat" while the lock
    /// hides it.
    pub fn call_name(&mut self) -> String {
        let Some(call) = self.call.as_ref() else {
            return String::new();
        };
        // A call joined through a link belongs to no chat.
        if call.group.as_ref().is_some_and(|group| group.link) {
            return crate::i18n::gettext(self.locale, "Call link").into_owned();
        }
        let chat = call.chat.clone();
        if self.call_is_private() {
            return crate::i18n::gettext(self.locale, "Locked chat").into_owned();
        }
        self.with_call_account(|app| app.chat_title_of(&chat))
    }

    /// Who rang a group call, by name: `None` for a one-to-one call, whose
    /// chat already says who, and while the lock hides the chat.
    pub fn call_caller_name(&mut self) -> Option<String> {
        let caller = self.call.as_ref()?.group.as_ref()?.caller.clone()?;
        if self.call_is_private() {
            return None;
        }
        Some(self.with_call_account(|app| app.display_name(&caller)))
    }

    /// Ourselves on a group call, as our own tile shows us: our photo under
    /// "You". `None` on a one-to-one call.
    pub fn call_self(&mut self) -> Option<CallPerson> {
        self.call.as_ref()?.group.as_ref()?;
        let you = crate::i18n::gettext(self.locale, "You").into_owned();
        self.with_call_account(|app| {
            let id = app.me.clone().unwrap_or_default();
            Some(CallPerson {
                picture: (!id.is_empty()).then(|| app.avatar(&id)).flatten(),
                name: you,
                id,
                joined: true,
                video: false,
            })
        })
    }

    /// The people on a group call, named and pictured by the call's own
    /// account. Nobody while the lock hides the chat: a member's name says as
    /// much about the chat as its own does.
    pub fn call_people(&mut self) -> Vec<CallPerson> {
        let Some(group) = self.call.as_ref().and_then(|call| call.group.clone()) else {
            return Vec::new();
        };
        if self.call_is_private() {
            return Vec::new();
        }
        self.with_call_account(|app| {
            group
                .participants
                .into_iter()
                .map(|person| CallPerson {
                    name: app.display_name(&person.id),
                    picture: app.avatar(&person.id),
                    joined: person.joined,
                    video: person.video,
                    id: person.id,
                })
                .collect()
        })
    }

    /// The picture the call shows for the other side: none while the chat is
    /// locked, because a photo is the same disclosure the name is.
    pub fn call_avatar(&mut self) -> Option<std::path::PathBuf> {
        let call = self.call.as_ref()?;
        if call.chat.is_empty() {
            return None;
        }
        let chat = call.chat.clone();
        if self.call_is_private() {
            return None;
        }
        self.with_call_account(|app| app.avatar(&chat))
    }

    /// The backend of the account the call is on.
    fn call_backend(&self) -> Option<&Backend> {
        let account = self.call_account.as_ref()?;
        self.accounts
            .iter()
            .find(|owner| &owner.id == account)
            .map(|owner| &owner.backend)
    }

    /// The proxy in the ringing call's current confirmation.
    pub(crate) fn call_proxy_confirmation(&self) -> Option<crate::proxy::CallProxyKey> {
        let (generation, proxy) = self.call_proxy_asked?;
        let call = self.call.as_ref()?;
        (call.generation == generation && self.call_proxy_key() == Some(proxy)).then_some(proxy)
    }

    /// Whether an answer was sent and the call is not up yet.
    pub fn call_being_answered(&self) -> bool {
        self.call
            .as_ref()
            .is_some_and(|call| self.call_answering == Some(call.generation))
    }

    /// Sends a command to the call's own account, whichever is on screen.
    pub(super) fn send_call_command(&self, command: Command) {
        if let Some(backend) = self.call_backend() {
            backend.send(command);
        }
    }

    /// Takes the window in or out of full screen for the call surface. Only
    /// the window moves; the call is not touched.
    fn set_call_fullscreen(&mut self, ctx: &egui::Context, fullscreen: bool) {
        if self.call_fullscreen != fullscreen {
            self.call_fullscreen = fullscreen;
            if ctx.embed_viewports() || self.window_kind == super::WindowKind::Call {
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(fullscreen));
            }
        }
    }

    /// Puts a live call back behind the bar when its chat is locked and the
    /// folder closes: otherwise a call opened while the folder was open would
    /// keep painting the whole window after it closed.
    pub(super) fn hide_private_call(&mut self) {
        if self.call_is_private() {
            self.call_surface_hidden = true;
            // No picture lingers for the strip to lift.
            self.drop_call_frames();
        }
    }

    /// Forgets a video call's pictures, so nothing frozen is drawn as live.
    fn drop_call_frames(&mut self) {
        self.call_local_frame = None;
        self.call_remote_frame = None;
        self.call_local_texture = None;
        self.call_remote_texture = None;
        self.call_member_frames.clear();
        self.call_member_textures.clear();
    }

    /// A video call's newest pictures, from the account the call is on.
    pub(crate) fn handle_call_video(
        &mut self,
        local: Option<std::sync::Arc<egui::ColorImage>>,
        remote: Option<std::sync::Arc<egui::ColorImage>>,
        from: Option<String>,
    ) {
        if self.call_account.as_ref() != Some(&self.account().id) || !self.call_live() {
            return;
        }
        if let Some(image) = local {
            self.call_local_frame = Some(image);
        }
        match (remote, from) {
            (Some(image), Some(member)) => {
                self.call_member_frames.insert(member, image);
            }
            (Some(image), None) => self.call_remote_frame = Some(image),
            (None, _) => {}
        }
    }

    /// Applies one call state from the backend of the account being handled.
    ///
    /// A finished call keeps its surface for a moment so the outcome can be
    /// read, then goes; the backend has already released the media.
    pub(super) fn handle_call_update(&mut self, update: CallUpdate) {
        let account = self.account().id.clone();
        let other_account = self
            .call_account
            .as_ref()
            .is_some_and(|current| current != &account);
        if other_account && self.call_live() {
            // One call at a time: an offer to another account while a call is
            // up is declined there, and its later updates are not this call's.
            if update.phase == CallPhase::Incoming {
                self.backend.send(Command::DeclineCall {
                    generation: update.generation,
                });
            }
            return;
        }
        // The call the reader hung up or declined here already left the
        // screen; whatever the worker still says about it is not drawn.
        if self.call_dismissed == Some(update.generation) {
            return;
        }
        // An older call's update is stale, except that an incoming call takes
        // the place of one that is only being placed: the worker refuses the
        // placing one as busy.
        if !other_account
            && self.call.as_ref().is_some_and(|current| {
                current.generation > update.generation && current.phase != CallPhase::Placing
            })
        {
            return;
        }
        // The end of a call other than the one on screen, such as one placed
        // here and refused because a call to us came first, is not drawn over
        // the live one.
        if !other_account
            && !update.phase.is_live()
            && self.call.as_ref().is_some_and(|current| {
                current.generation != update.generation && current.phase.is_live()
            })
        {
            return;
        }
        if update.phase != CallPhase::Placing {
            self.call_placed = None;
        }
        // A call we announced that no longer rings was picked up or given up:
        // its notification goes, and only its own.
        if update.phase != CallPhase::Incoming && self.call_notified == Some(update.generation) {
            self.call_notified = None;
            self.notifications.clear_call(&account, &update.chat);
        }
        let ringing = update.phase == CallPhase::Incoming
            && self
                .call
                .as_ref()
                .is_none_or(|current| current.generation != update.generation);
        let finished = !update.phase.is_live();
        let incoming = update.direction == CallDirection::Incoming;
        let was_live = self.call_live() && !other_account;
        // A peer who stopped sending video leaves no picture: the last frame
        // is not a live one, so the surface goes back to their photo.
        if !update.remote_video || other_account {
            self.call_remote_frame = None;
        }
        if !update.camera_on || other_account {
            self.call_local_frame = None;
        }
        // Likewise a member whose video stopped, or who left: their tile goes back to their photo.
        let sending: Vec<&str> = update
            .group
            .iter()
            .flat_map(|group| &group.participants)
            .filter(|person| person.video && !other_account)
            .map(|person| person.id.as_str())
            .collect();
        self.call_member_frames
            .retain(|member, _| sending.contains(&member.as_str()));
        self.call_member_textures
            .retain(|member, _| sending.contains(&member.as_str()));
        let prev_generation = self.call.as_ref().map(|current| current.generation);
        let next_generation = update.generation;
        let next_connected = update.phase.is_connected();
        self.call = Some(update);
        self.call_account = Some(account);
        if prev_generation != Some(next_generation) || !next_connected || self.call_is_private() {
            self.reset_call_add_people();
        } else if !self.call_add_people_selected.is_empty() {
            // Drop anyone who joined while the picker was open.
            let joined: std::collections::HashSet<&str> = self
                .call
                .as_ref()
                .and_then(|call| call.group.as_ref())
                .into_iter()
                .flat_map(|group| group.participants.iter())
                .filter(|person| person.joined)
                .map(|person| person.id.as_str())
                .collect();
            self.call_add_people_selected
                .retain(|id| !joined.contains(id.as_str()));
            let mut selected = std::mem::take(&mut self.call_add_people_selected);
            self.cap_selected_invites(&mut selected);
            self.call_add_people_selected = selected;
        }
        if finished {
            if !was_live && self.call_surface_until.is_none() {
                // Nothing was drawn for this call, so there is nothing to
                // take down or say farewell to.
                self.call = None;
                self.call_account = None;
                return;
            }
            self.call_surface_until = Some(Instant::now() + CALL_FAREWELL);
            self.drop_call_frames();
            // How a call ended is the reason the surface lingers, keeping compact
            // mode if already compact so it does not pop into a full window, and
            // keeping locked chats behind the bottom strip.
            self.call_surface_hidden = self.call_is_private() || self.call_surface_hidden;
        } else {
            self.call_surface_until = None;
            // A call that has just begun takes the screen, unless its chat is
            // locked: then it waits in the bar under the folder's name.
            if !was_live {
                self.call_surface_hidden = self.call_is_private();
                self.call_window_pinned = false;
            }
        }
        if finished || incoming {
            self.call_cancel = None;
        }
        self.request_call_repaint();
        if ringing {
            self.notify_incoming_call();
        }
        self.follow_call_phase();
    }

    /// The effective WhatsApp proxy, including the environment fallback.
    fn call_proxy_key(&self) -> Option<crate::proxy::CallProxyKey> {
        #[cfg(any(test, feature = "demo"))]
        if let Some(proxy) = self.proxy_for_calls {
            return proxy;
        }
        if cfg!(test) {
            return None;
        }
        crate::proxy::for_whatsapp().map(|proxy| proxy.call_key())
    }

    /// A proxy that calls would bypass and the reader has not yet accepted.
    pub(crate) fn call_proxy_to_confirm(&self) -> Option<crate::proxy::CallProxyKey> {
        self.call_proxy_key()
            .filter(|proxy| self.settings.remembered_call_proxy.as_ref() != Some(proxy))
    }

    fn remember_call_proxy(&mut self, proxy: crate::proxy::CallProxyKey) {
        self.settings.remembered_call_proxy = Some(proxy);
        self.mark_settings_dirty();
    }

    pub(super) fn clear_stale_call_proxy(&mut self) {
        let current = self.call_proxy_key();
        if self.settings.remembered_call_proxy.is_some()
            && self.settings.remembered_call_proxy != current
        {
            self.settings.remembered_call_proxy = None;
            self.mark_settings_dirty();
        }
        if self
            .call_proxy_asked
            .is_some_and(|(_, asked)| Some(asked) != current)
        {
            self.call_proxy_asked = None;
        }
    }

    /// Places a call from the chat after any required proxy confirmation.
    fn place_call(&mut self, chat: ChatId, video: bool) {
        if self.blocklist.contains(&chat) {
            self.toast_error(crate::i18n::gettext(
                self.locale,
                "Unblock this contact to call them.",
            ));
            return;
        }
        if let Some(proxy) = self.call_proxy_to_confirm() {
            self.dialog = Some(Dialog::ConfirmCallWithoutProxy { chat, video, proxy });
            return;
        }
        self.start_call(chat, video);
    }

    fn start_call(&mut self, chat: ChatId, video: bool) {
        let generation = crate::calls::next_generation();
        let cancel = Arc::new(AtomicBool::new(false));
        let group = crate::model::ChatKind::from_id(&chat) == crate::model::ChatKind::Group;
        self.backend.send(Command::StartCall {
            chat: chat.clone(),
            video,
            generation,
            cancel: Arc::clone(&cancel),
        });
        let mut placing = CallUpdate::placing(generation, chat.to_string(), video);
        if group {
            placing.group = Some(crate::calls::GroupCall::default());
        }
        self.handle_call_update(placing);
        self.call_cancel = Some(cancel);
        self.call_placed = Some(Instant::now());
    }

    /// Joins a call link from a message: drawn as connecting in this same
    /// frame, as a placed call is, while the worker asks to be let in.
    pub(super) fn join_call_link(
        &mut self,
        token: String,
        video: bool,
        proxy: Option<crate::proxy::CallProxyKey>,
    ) {
        if self.call_live() {
            self.toast_error(crate::i18n::gettext(
                self.locale,
                "Hang up the current call first",
            ));
            return;
        }
        if let Some(proxy) = proxy {
            self.remember_call_proxy(proxy);
        }
        let generation = crate::calls::next_generation();
        let cancel = Arc::new(AtomicBool::new(false));
        self.backend.send(Command::JoinCallLink {
            token,
            video,
            generation,
            cancel: Arc::clone(&cancel),
        });
        let mut placing = CallUpdate::placing(generation, String::new(), video);
        placing.group = Some(crate::calls::GroupCall {
            link: true,
            ..crate::calls::GroupCall::default()
        });
        self.handle_call_update(placing);
        self.call_cancel = Some(cancel);
        self.call_placed = Some(Instant::now());
    }

    /// Takes down the call the reader hung up or declined here at once: they
    /// know how it ended, so there is no farewell to wait through. Its
    /// notification goes with it, and the worker's last updates about it are
    /// not drawn again.
    fn dismiss_call(&mut self) {
        if let Some(cancel) = self.call_cancel.take() {
            // A call still being placed is not offered at all.
            cancel.store(true, Ordering::Relaxed);
        }
        let Some(call) = self.call.take() else {
            return;
        };
        self.call_dismissed = Some(call.generation);
        if self.call_notified == Some(call.generation) {
            self.call_notified = None;
            if let Some(account) = self.call_account.clone() {
                self.notifications.clear_call(&account, &call.chat);
            }
        }
        self.call_account = None;
        self.call_surface_until = None;
        self.call_placed = None;
        self.call_rings = None;
        self.call_window_pinned = false;
        self.reset_call_add_people();
        self.drop_call_frames();
        self.follow_call_phase();
        self.request_call_repaint();
    }

    /// Plays the tone the call's phase calls for, and stops the one it no
    /// longer does: the ringback only while the peer's phone rings, the
    /// ringtone only while a call to us waits and its notification may sound.
    /// Keeps the computer awake for as long as the call needs it.
    fn follow_call_phase(&mut self) {
        let tone = match &self.call {
            Some(call)
                if call.phase == CallPhase::Ringing
                    && call.direction == CallDirection::Outgoing =>
            {
                Some(Tone::Ringback)
            }
            Some(call)
                if call.phase == CallPhase::Incoming
                    && self.call_rings == Some(call.generation) =>
            {
                Some(Tone::Ringtone)
            }
            _ => None,
        };
        self.call_tones.set(tone);
        let awake = self.call_awake();
        self.keep_awake.set(awake);
    }

    /// What the call keeps awake: the computer from the moment we call or
    /// answer until the call is over, and the screen too while there is video
    /// to look at. A call that rings here unanswered keeps nothing awake.
    fn call_awake(&self) -> Option<Awake> {
        let call = self.call.as_ref()?;
        if !call.phase.is_live() || call.phase == CallPhase::Incoming {
            return None;
        }
        let members_video = call
            .group
            .iter()
            .flat_map(|group| &group.participants)
            .any(|person| person.video);
        Some(if call.camera_on || call.remote_video || members_video {
            Awake::Screen
        } else {
            Awake::Computer
        })
    }

    /// The tone playing for the call now, if any.
    pub fn call_tone(&self) -> Option<Tone> {
        self.call_tones.current()
    }

    fn request_call_repaint(&self) {
        self.waker.wake();
    }

    /// Tells the desktop a call is waiting: the window may be in the tray or
    /// behind another program. The click brings the window up, where the
    /// call surface waits for Accept or Decline.
    fn notify_incoming_call(&mut self) {
        let Some(call) = self.call.clone() else {
            return;
        };
        if !self.account().settings.notifications {
            return;
        }
        let now = crate::util::now();
        // The chat's own rules: a call in a chat that is muted, archived or
        // locked stays as quiet as a message in it. A caller without a chat
        // row is a stranger, and rings with the ordinary sound.
        let chat_sound = match self.chat(&call.chat) {
            Some(chat) if !call_notification_eligible(chat, now) => return,
            Some(chat) => chat.notification_sound.clone(),
            None => None,
        };
        let (title, body, picture) = if self.app_lock.is_locked() {
            // Behind the app lock the desktop learns that a call came, and
            // nothing about who is calling.
            (
                "ZapFast".to_owned(),
                crate::i18n::gettext(self.locale, "Incoming call").into_owned(),
                None,
            )
        } else {
            // A group call names its group, and in the body who is calling.
            let caller = self.call_caller_name();
            (
                self.call_name(),
                crate::ui::call::incoming_text(self.locale, &call, caller.as_deref()),
                self.call_avatar(),
            )
        };
        // A call rings with the ringtone whenever its notification would make
        // a sound at all, whichever sound that is; with sounds off it only
        // shows. The notification itself stays quiet so the two never play
        // over each other.
        let sound = notification_sound(&self.settings, chat_sound, false, false);
        if sound != NotificationSound::None {
            self.call_rings = Some(call.generation);
        }
        let waker = self.waker.clone();
        self.call_notified = Some(call.generation);
        self.notifications.show(
            self.locale,
            title,
            body,
            picture,
            NotificationSound::None,
            crate::notify::NotificationTarget {
                account: self.account().id.clone(),
                chat: call.chat.clone(),
                message: None,
            },
            std::sync::Arc::clone(&self.notification_opens),
            move || waker.wake(),
            // A ringing call always notifies; the limit is for repeated messages.
            false,
        );
    }

    /// A group call ZapFast cannot join yet (`calls::GROUP_CALLS_ENABLED` is
    /// off), from the backend of the account being handled. It never takes
    /// the call screen and never rings here: while it rings on the phone the
    /// window says who is calling and to answer there, in a notification and
    /// in the window, and once it is over the notification is taken back.
    pub(crate) fn handle_phone_only_call(&mut self, update: CallUpdate) {
        let account = self.account().id.clone();
        if update.phase != CallPhase::Incoming {
            self.notifications.clear_call(&account, &update.chat);
            return;
        }
        let now = crate::util::now();
        let chat = self.chat(&update.chat);
        // A locked chat's call says nothing, as a ringing one does.
        if chat.is_some_and(|chat| chat.locked) {
            return;
        }
        let eligible = chat.is_none_or(|chat| call_notification_eligible(chat, now));
        let chat_sound = chat.and_then(|chat| chat.notification_sound.clone());
        let text = self.phone_only_call_text(&update);
        if !self.app_lock.is_locked() {
            self.toast(text.clone());
        }
        if !self.account().settings.notifications || !eligible {
            return;
        }
        let (title, body, picture) = if self.app_lock.is_locked() {
            (
                "ZapFast".to_owned(),
                crate::i18n::gettext(self.locale, "Incoming call").into_owned(),
                None,
            )
        } else {
            (
                self.chat_title_of(&update.chat),
                text,
                self.avatar(&update.chat),
            )
        };
        // Nothing rings here, so the notification makes the chat's own sound.
        let group = crate::model::ChatKind::from_id(&update.chat) == crate::model::ChatKind::Group;
        let sound = notification_sound(&self.settings, chat_sound, group, false);
        let waker = self.waker.clone();
        self.notifications.show(
            self.locale,
            title,
            body,
            picture,
            sound,
            crate::notify::NotificationTarget {
                account,
                chat: update.chat.clone(),
                message: None,
            },
            std::sync::Arc::clone(&self.notification_opens),
            move || waker.wake(),
            false,
        );
    }

    /// Who is calling which group, and to answer on the phone.
    fn phone_only_call_text(&self, update: &CallUpdate) -> String {
        let caller = update
            .group
            .as_ref()
            .and_then(|group| group.caller.clone())
            .unwrap_or_else(|| update.chat.clone());
        let caller = self.display_name(&caller);
        if crate::model::ChatKind::from_id(&update.chat) == crate::model::ChatKind::Group {
            crate::i18n::fill(
                &crate::i18n::gettext(
                    self.locale,
                    "{caller} is calling {group}. ZapFast can't join group calls yet: answer on your phone.",
                ),
                &[
                    ("caller", &caller),
                    ("group", &self.chat_title_of(&update.chat)),
                ],
            )
        } else {
            // A call among several people with no group behind it.
            crate::i18n::gettext(
                self.locale,
                "{caller} is calling you and others. ZapFast can't join group calls yet: answer on your phone.",
            )
            .replace("{caller}", &caller)
        }
    }

    /// Per-frame upkeep: the farewell's end, a placing call that never heard
    /// back, full screen following the surface, the running timer, and the
    /// call's tone.
    pub(super) fn tick_call(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        if self.call_surface_until.is_some_and(|until| now >= until) {
            self.call_surface_until = None;
            self.call = None;
            self.call_account = None;
            self.call_window_pinned = false;
            self.drop_call_frames();
        }
        if self.call_is_private() {
            self.hide_private_call();
        }
        if let Some(placed) = self.call_placed
            && now.duration_since(placed) >= PLACING_TIMEOUT
            && let Some(call) = self
                .call
                .clone()
                .filter(|call| call.phase == CallPhase::Placing)
        {
            log::warn!("[CALL] the call was not placed in time");
            if let Some(cancel) = self.call_cancel.take() {
                cancel.store(true, Ordering::Relaxed);
            }
            self.handle_call_update(call.not_placed());
        }
        // Full screen belongs to the call surface while the reader is looking
        // at it: however the surface was put aside, the window comes back.
        if self.call_fullscreen && !self.call_surface_open() {
            self.set_call_fullscreen(ctx, false);
        }
        self.follow_call_phase();
        if let Some(until) = self.call_surface_until {
            // The farewell goes on time even with nothing else to draw.
            ctx.request_repaint_after(until.saturating_duration_since(now));
        }
        if self.call.as_ref().is_some_and(|call| call.phase.is_live()) {
            // The duration changes every second.
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    /// Applies the actions the call surface and the chat header push.
    /// Returns the action back when it is not a call action.
    pub(super) fn apply_call_action(
        &mut self,
        action: Action,
        ctx: &egui::Context,
    ) -> Option<Action> {
        match action {
            Action::StartCall(chat) | Action::StartVideoCall(chat) if self.call_live() => {
                let _ = chat;
                self.toast_error(crate::i18n::gettext(
                    self.locale,
                    "Hang up the current call first",
                ));
            }
            Action::StartCall(chat) => self.place_call(chat, false),
            Action::StartVideoCall(chat) => self.place_call(chat, true),
            Action::CallWithoutProxy { chat, video, proxy } => {
                let asked = Dialog::ConfirmCallWithoutProxy {
                    chat: chat.clone(),
                    video,
                    proxy,
                };
                if self.dialog.as_ref() != Some(&asked) {
                    return None;
                }
                self.dialog = None;
                if self.call_live() {
                    self.toast_error(crate::i18n::gettext(
                        self.locale,
                        "Hang up the current call first",
                    ));
                } else if self.blocklist.contains(&chat) {
                    // Blocked while the question was open: the same answer
                    // as before it was asked.
                    self.toast_error(crate::i18n::gettext(
                        self.locale,
                        "Unblock this contact to call them.",
                    ));
                } else if self.call_proxy_to_confirm() == Some(proxy) {
                    self.remember_call_proxy(proxy);
                    self.start_call(chat, video);
                } else {
                    self.place_call(chat, video);
                }
            }
            Action::SetCallCamera(on) => self.send_call_command(Command::SetCallCamera(on)),
            Action::SetCallCameraDevice(device) => {
                self.send_call_command(Command::SetCallCameraDevice(device));
            }
            action @ (Action::AnswerCall | Action::AnswerCallWithoutProxy(..)) => {
                if let Some(call) = &self.call
                    && call.phase == CallPhase::Incoming
                    && self.call_answering != Some(call.generation)
                {
                    let generation = call.generation;
                    let can_answer =
                        if let Action::AnswerCallWithoutProxy(confirmed, proxy) = action {
                            let allowed = confirmed == generation
                                && self.call_proxy_confirmation() == Some(proxy);
                            if allowed {
                                self.remember_call_proxy(proxy);
                            }
                            allowed
                        } else if let Some(proxy) = self.call_proxy_to_confirm() {
                            self.call_proxy_asked = Some((generation, proxy));
                            false
                        } else {
                            true
                        };
                    if can_answer {
                        self.call_answering = Some(generation);
                        self.send_call_command(Command::AnswerCall);
                    }
                }
            }
            Action::DeclineCall => {
                if let Some(generation) = self.call.as_ref().map(|call| call.generation) {
                    self.send_call_command(Command::DeclineCall { generation });
                }
                self.dismiss_call();
            }
            Action::HangupCall => {
                if let Some(generation) = self.call.as_ref().map(|call| call.generation) {
                    self.send_call_command(Command::HangupCall { generation });
                }
                self.dismiss_call();
            }
            Action::SetCallMuted(muted) => self.send_call_command(Command::SetCallMuted(muted)),
            Action::SetCallSpeakerMuted(muted) => {
                self.send_call_command(Command::SetCallSpeakerMuted(muted));
            }
            Action::SetCallMicrophone(device) => {
                self.send_call_command(Command::SetCallMicrophone(device));
            }
            Action::SetCallSpeaker(device) => {
                self.send_call_command(Command::SetCallSpeaker(device));
            }
            Action::LeaveCallSurface => {
                self.call_surface_hidden = true;
                self.call_surface_raise = false;
                self.call_device_menu_open = false;
                ctx.request_repaint();
                self.call_window_pinned = true;
                self.reset_call_add_people();
                if self.call_fullscreen {
                    self.set_call_fullscreen(ctx, false);
                }
            }
            // Returning to a locked chat's call cannot lift the lock on its
            // own: it asks for the code instead.
            Action::ReturnToCall if self.call.is_some() => {
                if !self.call_is_private() {
                    self.call_surface_raise = ctx.embed_viewports() && self.call_surface_hidden;
                    self.call_surface_hidden = false;
                    self.call_window_pinned = false;
                    if ctx.embed_viewports() {
                        self.composer_tools_open = false;
                        self.open_message_menu = None;
                        self.picker = None;
                        self.reaction_target = None;
                        self.reaction_anchor = None;
                    }
                    self.call_device_menu_open = false;
                    ctx.request_repaint();
                } else if self.call_account.as_ref() == Some(&self.account().id) {
                    self.apply(Action::OpenLockedFolder, ctx);
                }
            }
            Action::ReturnToCall => {}
            Action::ToggleCallFullscreen => {
                if self.call.is_some() {
                    let fullscreen = !self.call_fullscreen;
                    self.set_call_fullscreen(ctx, fullscreen);
                }
            }
            Action::ToggleCallPin => {
                if self.call.is_some() {
                    self.call_window_pinned = !self.call_window_pinned;
                }
            }
            Action::DismissCallFarewell => {
                if self.call.as_ref().is_some_and(|call| !call.phase.is_live()) {
                    self.clear_finished_call();
                    self.request_call_repaint();
                }
            }
            Action::ToggleCallAddPeople => {
                let allowed = crate::calls::group_calls_enabled()
                    && !self.call_is_private()
                    && self
                        .call
                        .as_ref()
                        .is_some_and(|call| call.phase.is_connected());
                if allowed && self.call_panel.is_none() {
                    self.call_panel = Some(
                        if self.call.as_ref().is_some_and(|call| call.group.is_some()) {
                            CallSidePanel::Participants
                        } else {
                            CallSidePanel::AddPeople
                        },
                    );
                } else {
                    self.reset_call_add_people();
                }
            }
            Action::OpenCallAddPeople => {
                let allowed = crate::calls::group_calls_enabled()
                    && !self.call_is_private()
                    && self
                        .call
                        .as_ref()
                        .is_some_and(|call| call.phase.is_connected());
                if allowed {
                    self.call_panel = Some(CallSidePanel::AddPeople);
                }
            }
            Action::OpenCallParticipants => {
                let allowed = crate::calls::group_calls_enabled()
                    && !self.call_is_private()
                    && self
                        .call
                        .as_ref()
                        .is_some_and(|call| call.phase.is_connected() && call.group.is_some());
                if allowed {
                    self.call_panel = Some(CallSidePanel::Participants);
                    self.call_add_people_search.clear();
                    self.call_add_people_selected.clear();
                }
            }
            Action::CloseCallAddPeople => self.reset_call_add_people(),
            Action::ToggleCallInviteCandidate(id) => {
                if let Some(pos) = self
                    .call_add_people_selected
                    .iter()
                    .position(|selected| selected == &id)
                {
                    self.call_add_people_selected.remove(pos);
                } else if self.is_disconnected_roster_member(&id)
                    || self.selected_new_invite_count() < self.call_invite_limit()
                {
                    self.call_add_people_selected.push(id);
                }
            }
            Action::InviteToCall(mut chats) => {
                if crate::calls::group_calls_enabled()
                    && !self.call_is_private()
                    && let Some(generation) = self
                        .call
                        .as_ref()
                        .filter(|call| call.phase.is_connected())
                        .map(|call| call.generation)
                {
                    self.with_call_account(|app| {
                        let locked: std::collections::HashSet<&str> = app
                            .chats
                            .iter()
                            .filter(|chat| chat.locked)
                            .map(|chat| chat.id.as_str())
                            .collect();
                        chats.retain(|id| !locked.contains(id.as_str()));
                    });
                    self.cap_selected_invites(&mut chats);
                    if !chats.is_empty() {
                        self.send_call_command(Command::InviteToCall { generation, chats });
                    }
                }
                self.reset_call_add_people();
            }
            Action::UpdateCallGeometry { compact, size, pos } => {
                if compact {
                    self.call_floating_size = size.max(crate::ui::call::FLOATING_MIN);
                } else if !self.call_fullscreen {
                    self.call_window_size = size.max(crate::ui::call::CALL_WINDOW_MIN);
                }
                if !self.call_fullscreen
                    && let Some(pos) = pos
                {
                    self.call_floating_pos = Some(pos);
                }
            }
            other => return Some(other),
        }
        None
    }

    /// Whether the account being removed or unlinked has the call: its
    /// backend ends it, and the surface goes with it.
    pub(super) fn forget_call_of(&mut self, account: &AccountId) {
        if self.call_account.as_ref() == Some(account) {
            self.call = None;
            self.call_account = None;
            self.call_surface_until = None;
            self.call_rings = None;
            self.call_cancel = None;
            self.call_placed = None;
            self.call_window_pinned = false;
            self.drop_call_frames();
            self.follow_call_phase();
        }
    }
}

/// Whether a call in this chat may raise a notification: the quiet rules a
/// message follows, without the unread one, since a call often comes to a
/// chat with nothing unread.
pub(super) fn call_notification_eligible(chat: &Chat, now: i64) -> bool {
    !chat.archived && !chat.muted(now) && !chat.locked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::Account;
    use crate::backend::LinkStatus;
    use crate::calls::CallOutcome;
    use crate::model::{CallDirection, Dialog};
    use crate::paths::AppDirs;
    use crate::settings::Settings;

    const ADA: &str = "15550001111@s.whatsapp.net";

    /// A window with one account whose commands a test can read.
    fn app(directory: &std::path::Path) -> (App, tokio::sync::mpsc::UnboundedReceiver<Command>) {
        let mut app = App::headless(AppDirs::under(directory), Settings::default()).0;
        let (backend, commands) = Backend::recording();
        app.backend = backend;
        app.chats.push(Chat::new(ADA.into(), "Ada".into()));
        (app, commands)
    }

    /// Adds a second account, not on screen, with its own command queue.
    fn second_account(app: &mut App) -> tokio::sync::mpsc::UnboundedReceiver<Command> {
        let mut second = Account::detached(
            &app.dirs,
            AccountId::parse("2").unwrap(),
            crate::settings::AccountSettings::default(),
        )
        .unwrap()
        .0;
        let (backend, commands) = Backend::recording();
        second.backend = backend;
        second.link = LinkStatus::Connected;
        second
            .chats
            .push(Chat::new(ADA.into(), "Ada at work".into()));
        app.accounts.push(second);
        commands
    }

    fn sent(commands: &mut tokio::sync::mpsc::UnboundedReceiver<Command>) -> Vec<Command> {
        std::iter::from_fn(|| commands.try_recv().ok()).collect()
    }

    fn update(generation: u64, phase: CallPhase) -> CallUpdate {
        CallUpdate {
            generation,
            chat: ADA.to_owned(),
            direction: CallDirection::Incoming,
            video: false,
            phase,
            started: (phase == CallPhase::Active).then(Instant::now),
            muted: false,
            camera_on: false,
            speaker_muted: false,
            remote_video: false,
            video_requested: false,
            outcome: None,
            peer_audio: None,
            lost_devices: Vec::new(),
            microphone: None,
            speaker: None,
            camera: None,
            group: None,
        }
    }

    fn ended(generation: u64, outcome: CallOutcome) -> CallUpdate {
        let mut update = update(generation, CallPhase::Ended);
        update.outcome = Some(outcome);
        update
    }

    #[test]
    fn a_ringing_call_takes_the_screen_and_is_announced_once() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert!(app.call_live());
        assert!(!app.call_surface_hidden, "a ringing call takes the screen");
        assert!(
            !app.call_surface_open(),
            "but it is answered, not stepped away from"
        );
        assert_eq!(app.notifications.shown.len(), 1, "the desktop is told");
        assert_eq!(app.notifications.shown[0].title, "Ada");
        // The same call again is not a second ring.
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert_eq!(app.notifications.shown.len(), 1);
        // Answered, its notification is taken back and the call stays up.
        app.handle_call_update(update(1, CallPhase::Active));
        assert_eq!(app.call_notified, None);
        assert!(app.call_surface_open(), "the running call is the screen");
    }

    #[test]
    fn a_call_that_ends_says_how_then_goes() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.apply(Action::LeaveCallSurface, &ctx);
        app.handle_call_update(ended(1, CallOutcome::Answered));
        assert!(
            app.call_surface_hidden && app.call_floating(),
            "a call that ended while compact stays in the compact window for its farewell"
        );
        assert!(app.call.is_some(), "the farewell is on screen");
        assert!(!app.call_live_here(ADA), "but the header offers a new call");
        app.call_surface_until = Some(Instant::now() - Duration::from_secs(1));
        app.tick_call(&ctx);
        assert!(app.call.is_none(), "and then it goes");
        assert!(app.call_account.is_none());
    }

    #[test]
    fn a_finished_call_nobody_saw_is_not_drawn() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.handle_call_update(ended(3, CallOutcome::Failed));
        assert!(app.call.is_none());
    }

    #[test]
    fn stepping_away_and_full_screen_leave_the_call_alone() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.apply(Action::LeaveCallSurface, &ctx);
        assert!(app.call_surface_hidden);
        assert!(!app.call_surface_open(), "the strip shows instead");
        app.apply(Action::ReturnToCall, &ctx);
        assert!(app.call_surface_open());
        app.apply(Action::ToggleCallFullscreen, &ctx);
        assert!(app.call_fullscreen);
        app.apply(Action::ToggleCallFullscreen, &ctx);
        assert!(!app.call_fullscreen);
        app.apply(Action::OpenChat(ADA.into()), &ctx);
        assert!(
            !sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::HangupCall { .. })),
            "none of that hangs up"
        );
        app.apply(Action::HangupCall, &ctx);
        assert!(
            sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::HangupCall { .. })),
            "the hang-up button does"
        );
    }

    #[test]
    fn a_call_that_ends_puts_the_window_back_out_of_full_screen() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.apply(Action::ToggleCallFullscreen, &ctx);
        app.handle_call_update(ended(1, CallOutcome::Answered));
        app.tick_call(&ctx);
        assert!(!app.call_fullscreen);
    }

    #[test]
    fn hiding_the_window_keeps_the_call_and_drops_full_screen() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_fullscreen = true;
        app.window_gone();
        assert!(app.call_live(), "a hidden window is still a call");
        assert!(!app.call_fullscreen);
        assert!(sent(&mut commands).is_empty());
    }

    #[test]
    fn a_locked_chat_says_nothing_on_a_call_until_its_folder_opens() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.chats[0].locked = true;
        app.settings.set_chat_lock_code(Some("test-code"));
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert!(
            app.call_surface_hidden,
            "the locked caller waits in the strip"
        );
        assert_eq!(app.call_name(), "Locked chat");
        assert!(app.call_avatar().is_none(), "no photo either");
        assert!(
            app.notifications.shown.is_empty(),
            "a locked chat's call is as quiet as its messages"
        );
        // Returning asks for the code instead of lifting the lock.
        app.apply(Action::ReturnToCall, &ctx);
        assert!(app.call_surface_hidden);
        assert_eq!(app.dialog, Some(Dialog::UnlockLockedChats));
        app.apply(Action::UnlockLockedFolder("test-code".into()), &ctx);
        assert_eq!(app.call_name(), "Ada");
        assert_eq!(
            app.floating_call_title(),
            "ZapFast call",
            "native window title stays generic for locked chats even while folder is open"
        );
        app.apply(Action::ReturnToCall, &ctx);
        assert!(!app.call_surface_hidden);
        // Closing the folder sends the call back behind the strip.
        app.close_locked_folder();
        assert!(app.call_surface_hidden);
    }

    /// A group member's picture stays on their tile while their video runs, and goes when it
    /// stops; it never stands in for a one-to-one peer's.
    #[test]
    fn a_members_picture_lasts_as_long_as_their_video() {
        use crate::calls::{GroupCall, Participant};
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let with = |video: bool| {
            let mut update = update(1, CallPhase::Active);
            update.video = true;
            update.group = Some(GroupCall {
                link: false,
                caller: None,
                participants: vec![Participant {
                    id: ADA.to_owned(),
                    joined: true,
                    video,
                }],
            });
            update
        };
        app.handle_call_update(with(false));
        let image = Arc::new(egui::ColorImage::filled([2, 2], egui::Color32::BLACK));
        app.handle_call_video(None, Some(image), Some(ADA.to_owned()));
        app.handle_call_update(with(true));
        assert!(app.call_member_frames.contains_key(ADA));
        assert!(app.call_remote_frame.is_none(), "not a one-to-one picture");
        assert!(app.call_people()[0].video);
        app.handle_call_update(with(false));
        assert!(
            app.call_member_frames.is_empty(),
            "a stopped camera leaves no frozen picture"
        );
    }

    /// A call link from a message is joined here rather than opened in the browser, and is
    /// drawn at once under the link's name, with no chat behind it.
    /// A group call ZapFast cannot join yet never takes the screen or rings:
    /// the desktop and the window say who is calling which group, and to
    /// answer on the phone, and the notification goes once the call is over.
    #[test]
    fn a_group_call_on_the_phone_only_is_told_not_rung() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let group = "120363000000000009@g.us";
        app.chats.push(Chat::new(group.into(), "Book club".into()));
        let mut ringing = update(4, CallPhase::Incoming);
        ringing.chat = group.to_owned();
        ringing.group = Some(crate::calls::GroupCall {
            caller: Some(ADA.to_owned()),
            ..crate::calls::GroupCall::default()
        });
        app.apply_backend_event(
            crate::backend::Event::PhoneOnlyCall(Box::new(ringing.clone())),
            true,
        );
        assert!(app.call.is_none(), "no call screen");
        assert_eq!(app.call_tone(), None, "nothing rings here");
        let sent = sent(&mut commands);
        assert!(
            !sent
                .iter()
                .any(|command| matches!(command, Command::DeclineCall { .. })),
            "nothing is declined: {sent:?}"
        );
        let said =
            "Ada is calling Book club. ZapFast can't join group calls yet: answer on your phone.";
        assert_eq!(app.notifications.shown.len(), 1);
        assert_eq!(app.notifications.shown[0].title, "Book club");
        assert_eq!(app.notifications.shown[0].body, said);
        assert!(app.toasts.iter().any(|toast| toast.message == said));

        // In German, in German.
        app.locale = crate::i18n::Locale::German;
        app.handle_phone_only_call(ringing.clone());
        assert_ne!(app.notifications.shown[1].body, said, "translated");

        // Over: nothing more is said.
        let mut over = ringing;
        over.phase = CallPhase::Ended;
        over.outcome = Some(CallOutcome::AnsweredElsewhere);
        app.handle_phone_only_call(over);
        assert_eq!(app.notifications.shown.len(), 2);
        assert!(app.call.is_none());
    }

    /// With group calls off a call link is not joined: the window says why.
    #[test]
    fn with_group_calls_off_a_call_link_is_not_joined() {
        let _off = crate::calls::override_group_calls(false);
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.apply(
            Action::OpenUrl("https://call.whatsapp.com/video/AbCdEf1234567890".to_owned()),
            &ctx,
        );
        assert!(sent(&mut commands).is_empty());
        assert!(app.call.is_none());
        assert!(
            app.toasts
                .iter()
                .any(|toast| toast.message == crate::calls::CALL_LINKS_OFF)
        );
    }

    /// Placing calls and joining call links share the remembered proxy.
    #[test]
    fn with_a_proxy_a_call_asks_before_it_starts() {
        let _on = crate::calls::override_group_calls(true);
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let proxy = [1; 32];
        app.proxy_for_calls = Some(Some(proxy));
        let ctx = egui::Context::default();

        app.apply(Action::StartVideoCall(ADA.into()), &ctx);
        assert!(self::sent(&mut commands).is_empty());
        assert!(app.call.is_none());
        assert_eq!(
            app.dialog,
            Some(Dialog::ConfirmCallWithoutProxy {
                chat: ADA.into(),
                video: true,
                proxy,
            })
        );
        // A contact blocked while the question was open is not called.
        app.blocklist.ids = Some([ADA.to_owned()].into());
        app.apply(
            Action::CallWithoutProxy {
                chat: ADA.into(),
                video: true,
                proxy,
            },
            &ctx,
        );
        assert!(self::sent(&mut commands).is_empty());
        assert!(app.call.is_none());
        assert_eq!(app.settings.remembered_call_proxy, None);
        app.blocklist.ids = None;

        app.apply(
            Action::OpenUrl("https://call.whatsapp.com/voice/AbCdEf1234567890".to_owned()),
            &ctx,
        );
        assert!(self::sent(&mut commands).is_empty());
        assert_eq!(
            app.dialog,
            Some(Dialog::ConfirmJoinCallLink {
                token: "AbCdEf1234567890".to_owned(),
                video: false,
                proxy: Some(proxy),
            })
        );
        app.apply(
            Action::JoinCallLink {
                token: "AbCdEf1234567890".to_owned(),
                video: false,
                proxy: Some(proxy),
            },
            &ctx,
        );
        assert!(app.dialog.is_none(), "one question, not two");
        assert!(matches!(
            self::sent(&mut commands).as_slice(),
            [Command::JoinCallLink { video: false, .. }]
        ));
        assert_eq!(app.settings.remembered_call_proxy, Some(proxy));
        app.apply(Action::HangupCall, &ctx);
        let _ = self::sent(&mut commands);
        app.apply(Action::StartVideoCall(ADA.into()), &ctx);
        assert!(app.dialog.is_none());
        assert!(matches!(
            self::sent(&mut commands).as_slice(),
            [Command::StartCall { chat, video: true, .. }] if chat == ADA
        ));
    }

    #[test]
    fn placing_a_call_rechecks_the_proxy_when_the_warning_is_open() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let old_proxy = [1; 32];
        let new_proxy = [2; 32];
        app.proxy_for_calls = Some(Some(old_proxy));
        app.apply(Action::StartCall(ADA.into()), &ctx);
        app.proxy_for_calls = Some(Some(new_proxy));
        let confirm = |proxy| Action::CallWithoutProxy {
            chat: ADA.into(),
            video: false,
            proxy,
        };
        app.apply(confirm(old_proxy), &ctx);
        assert!(sent(&mut commands).is_empty());
        assert_eq!(app.settings.remembered_call_proxy, None);
        assert_eq!(
            app.dialog,
            Some(Dialog::ConfirmCallWithoutProxy {
                chat: ADA.into(),
                video: false,
                proxy: new_proxy,
            })
        );
        app.apply(confirm(new_proxy), &ctx);
        assert!(matches!(
            sent(&mut commands).as_slice(),
            [Command::StartCall { chat, video: false, .. }] if chat == ADA
        ));
        assert_eq!(app.settings.remembered_call_proxy, Some(new_proxy));
    }

    #[test]
    fn a_call_link_is_joined_here() {
        let _on = crate::calls::override_group_calls(true);
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        // Clicking the link only asks: the microphone stays off until the
        // reader says to join.
        app.apply(
            Action::OpenUrl("https://call.whatsapp.com/video/AbCdEf1234567890".to_owned()),
            &ctx,
        );
        assert!(self::sent(&mut commands).is_empty());
        assert!(app.call.is_none());
        assert_eq!(
            app.dialog,
            Some(crate::model::Dialog::ConfirmJoinCallLink {
                token: "AbCdEf1234567890".to_owned(),
                video: true,
                proxy: None,
            })
        );
        app.apply(
            Action::JoinCallLink {
                token: "AbCdEf1234567890".to_owned(),
                video: true,
                proxy: None,
            },
            &ctx,
        );
        assert!(app.dialog.is_none());
        let sent = sent(&mut commands);
        assert!(
            matches!(
                sent.as_slice(),
                [Command::JoinCallLink { token, video: true, .. }] if token == "AbCdEf1234567890"
            ),
            "{sent:?}"
        );
        let call = app.call.clone().expect("on screen at once");
        assert_eq!(call.phase, CallPhase::Placing);
        assert_eq!(app.call_name(), "Call link");
        assert!(app.call_avatar().is_none());
        // A second link while that call is up is not joined.
        let second_token = "ZyXwVu0987654321";
        app.apply(
            Action::OpenUrl(format!("https://call.whatsapp.com/voice/{second_token}")),
            &ctx,
        );
        assert_eq!(
            app.dialog,
            Some(Dialog::ConfirmJoinCallLink {
                token: second_token.to_owned(),
                video: false,
                proxy: None,
            })
        );
        app.apply(
            Action::JoinCallLink {
                token: second_token.to_owned(),
                video: false,
                proxy: None,
            },
            &ctx,
        );
        assert!(self::sent(&mut commands).is_empty());
        assert!(app.dialog.is_none());
        assert_eq!(
            app.call.as_ref().map(|current| current.generation),
            Some(call.generation)
        );
    }

    #[test]
    fn a_call_in_a_muted_chat_is_not_announced() {
        let now = crate::util::now();
        let mut chat = Chat::new(ADA.into(), "Ada".into());
        assert!(call_notification_eligible(&chat, now));
        chat.muted_until = Some(now + 3600);
        assert!(!call_notification_eligible(&chat, now));
        chat.muted_until = None;
        chat.archived = true;
        assert!(!call_notification_eligible(&chat, now));
        chat.archived = false;
        chat.locked = true;
        assert!(!call_notification_eligible(&chat, now));
    }

    /// A ringing call with a proxy needs an explicit answer for its own generation.
    #[test]
    fn with_a_proxy_accept_asks_before_it_answers() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let proxy = [1; 32];
        let other_proxy = [2; 32];
        app.proxy_for_calls = Some(Some(proxy));
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Incoming));
        let _ = sent(&mut commands);
        app.apply(Action::AnswerCall, &ctx);
        app.apply(Action::AnswerCall, &ctx);
        assert_eq!(app.call_proxy_confirmation(), Some(proxy));
        assert!(!app.call_being_answered());
        assert!(
            !sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::AnswerCall))
        );
        app.apply(Action::AnswerCallWithoutProxy(1, proxy), &ctx);
        assert!(app.call_being_answered());
        assert!(
            sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::AnswerCall))
        );
        app.save_settings();
        assert!(app.files.flush(Duration::from_secs(10)));
        let saved = crate::settings::Settings::load(&app.dirs.settings_file());
        assert_eq!(saved.remembered_call_proxy, Some(proxy));

        // The next call on the same proxy answers in one step.
        app.handle_call_update(update(1, CallPhase::Ended));
        app.dismiss_call();
        app.handle_call_update(update(2, CallPhase::Incoming));
        app.apply(Action::AnswerCall, &ctx);
        assert!(app.call_being_answered());
        assert!(
            sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::AnswerCall))
        );

        app.handle_call_update(update(2, CallPhase::Ended));
        app.dismiss_call();
        app.proxy_for_calls = Some(Some(other_proxy));
        app.clear_stale_call_proxy();
        assert_eq!(app.settings.remembered_call_proxy, None);
        app.handle_call_update(update(3, CallPhase::Incoming));
        app.apply(Action::AnswerCallWithoutProxy(3, other_proxy), &ctx);
        assert!(!app.call_being_answered());
        app.apply(Action::AnswerCall, &ctx);
        assert_eq!(app.call_proxy_confirmation(), Some(other_proxy));
        app.apply(Action::AnswerCallWithoutProxy(1, other_proxy), &ctx);
        app.apply(Action::AnswerCallWithoutProxy(3, proxy), &ctx);
        assert!(!app.call_being_answered());
        assert!(
            !sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::AnswerCall))
        );
        app.apply(Action::AnswerCallWithoutProxy(3, other_proxy), &ctx);
        assert!(app.call_being_answered());
        assert_eq!(app.settings.remembered_call_proxy, Some(other_proxy));
    }

    /// Answering takes seconds while the call keeps ringing on screen: Accept is disabled and a
    /// second click sends nothing, so it cannot reach the call it just answered (#1024).
    #[test]
    fn accept_is_sent_once_per_call() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let answers = |commands: Vec<Command>| {
            commands
                .into_iter()
                .filter(|command| matches!(command, Command::AnswerCall))
                .count()
        };
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert!(!app.call_being_answered());
        app.apply(Action::AnswerCall, &ctx);
        assert!(
            app.call_being_answered(),
            "Accept is disabled while answering"
        );
        app.apply(Action::AnswerCall, &ctx);
        assert_eq!(answers(sent(&mut commands)), 1);
        // The next call is answered afresh.
        app.handle_call_update(update(1, CallPhase::Ended));
        app.dismiss_call();
        app.handle_call_update(update(2, CallPhase::Incoming));
        assert!(!app.call_being_answered());
        app.apply(Action::AnswerCall, &ctx);
        assert_eq!(answers(sent(&mut commands)), 1);
    }

    #[test]
    fn the_calls_actions_reach_the_account_it_is_on() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut first) = app(directory.path());
        let mut second = second_account(&mut app);
        let ctx = egui::Context::default();
        // The second account rings while the first is on screen.
        app.active = 1;
        app.handle_call_update(update(1, CallPhase::Incoming));
        app.active = 0;
        assert_eq!(app.call_account, AccountId::parse("2"));
        assert_eq!(app.call_name(), "Ada at work", "named by its own account");
        assert!(
            !app.call_live_here(ADA),
            "the account on screen has no call"
        );
        app.apply(Action::AnswerCall, &ctx);
        app.apply(Action::SetCallMuted(true), &ctx);
        app.apply(Action::SetCallSpeakerMuted(true), &ctx);
        let calls = |commands: Vec<Command>| -> Vec<Command> {
            commands
                .into_iter()
                .filter(|command| {
                    matches!(
                        command,
                        Command::AnswerCall
                            | Command::SetCallMuted(_)
                            | Command::SetCallSpeakerMuted(_)
                    )
                })
                .collect()
        };
        assert!(
            calls(sent(&mut first)).is_empty(),
            "not the account on screen"
        );
        assert!(matches!(
            calls(sent(&mut second)).as_slice(),
            [
                Command::AnswerCall,
                Command::SetCallMuted(true),
                Command::SetCallSpeakerMuted(true)
            ]
        ));
    }

    #[test]
    fn a_second_accounts_offer_is_declined_while_a_call_is_up() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut first) = app(directory.path());
        let mut second = second_account(&mut app);
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.active = 1;
        app.handle_call_update(update(2, CallPhase::Incoming));
        app.active = 0;
        assert!(matches!(
            sent(&mut second).as_slice(),
            [Command::DeclineCall { generation: 2 }]
        ));
        assert_eq!(app.call.as_ref().map(|call| call.generation), Some(1));
        assert_eq!(app.call_account, Some(AccountId::first()));
        // And no second call is started from the window either.
        app.apply(Action::StartCall(ADA.into()), &ctx);
        assert!(sent(&mut first).is_empty());
    }

    #[test]
    fn removing_the_calls_account_takes_its_surface_away() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let _second = second_account(&mut app);
        app.active = 1;
        app.handle_call_update(update(1, CallPhase::Active));
        app.active = 0;
        app.forget_call_of(&AccountId::parse("2").unwrap());
        assert!(app.call.is_none());
    }

    /// An update from the worker about a call placed here.
    fn outgoing(generation: u64, phase: CallPhase) -> CallUpdate {
        let mut update = update(generation, phase);
        update.direction = CallDirection::Outgoing;
        update
    }

    /// Presses the call button, and returns the generation and the cancel
    /// flag the worker was handed.
    fn press_call(
        app: &mut App,
        commands: &mut tokio::sync::mpsc::UnboundedReceiver<Command>,
        video: bool,
    ) -> (u64, Arc<AtomicBool>) {
        let ctx = egui::Context::default();
        let action = if video {
            Action::StartVideoCall(ADA.into())
        } else {
            Action::StartCall(ADA.into())
        };
        app.apply(action, &ctx);
        let sent = sent(commands);
        let [
            Command::StartCall {
                chat,
                video: offered,
                generation,
                cancel,
            },
        ] = sent.as_slice()
        else {
            panic!("one StartCall, got {sent:?}");
        };
        assert_eq!(chat.as_str(), ADA);
        assert_eq!(*offered, video);
        (*generation, Arc::clone(cancel))
    }

    /// A group's call button starts a call in the group, drawn as the group's
    /// call from the first frame; WhatsApp refusing it for the account says
    /// so in plain words, in the reader's language.
    #[test]
    fn a_groups_call_button_starts_a_group_call() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let group = "120363000000000009@g.us";
        app.apply(Action::StartVideoCall(group.into()), &ctx);
        let sent = sent(&mut commands);
        assert!(
            matches!(
                sent.as_slice(),
                [Command::StartCall { chat, video: true, .. }] if chat.as_str() == group
            ),
            "{sent:?}"
        );
        let call = app.call.clone().expect("the call is on screen at once");
        assert_eq!(call.phase, CallPhase::Placing);
        assert!(call.group.is_some_and(|group| !group.link));
        assert!(app.call_live_here(group), "the header offers to hang up");

        app.locale = crate::i18n::Locale::German;
        app.apply_backend_event(
            crate::backend::Event::Error(crate::calls::GROUP_CALLS_NOT_ENABLED.to_owned()),
            true,
        );
        let toast = app.toasts.last().expect("the refusal is told");
        assert_ne!(
            toast.message,
            crate::calls::GROUP_CALLS_NOT_ENABLED,
            "translated"
        );
    }

    #[test]
    fn a_call_shows_connecting_the_moment_its_button_is_pressed() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let (generation, _) = press_call(&mut app, &mut commands, true);
        // In the same apply, before the worker has said anything.
        let call = app.call.clone().expect("the call is on screen at once");
        assert_eq!(call.phase, CallPhase::Placing);
        assert_eq!(call.generation, generation);
        assert!(call.video);
        assert!(app.call_surface_open());
        assert!(app.call_live_here(ADA), "the header offers to hang up");
        assert_eq!(app.call_name(), "Ada");
        assert_eq!(
            crate::ui::call::status(app.locale, &call),
            "Connecting…".to_owned()
        );
        assert_eq!(app.call_tone(), None, "nothing rings yet");
        // A second press while it is placing does not place a second call.
        app.apply(Action::StartCall(ADA.into()), &ctx);
        assert!(sent(&mut commands).is_empty());

        // The protocol moves it on: offer out, the peer's phone rings, answered.
        app.handle_call_update(outgoing(generation, CallPhase::Dialing));
        assert_eq!(app.call.as_ref().unwrap().phase, CallPhase::Dialing);
        assert_eq!(app.call_tone(), None, "no device has said it rings");
        app.handle_call_update(outgoing(generation, CallPhase::Ringing));
        assert_eq!(app.call_tone(), Some(Tone::Ringback));
        app.tick_call(&ctx);
        assert_eq!(app.call_tone(), Some(Tone::Ringback), "it keeps ringing");
        app.handle_call_update(outgoing(generation, CallPhase::Connecting));
        assert_eq!(app.call_tone(), None, "the answer stops the ringback");
        app.handle_call_update(outgoing(generation, CallPhase::Active));
        assert!(app.call_surface_open());

        // The peer hangs up: "Call ended" for about a second and a half.
        let mut over = outgoing(generation, CallPhase::Ended);
        over.outcome = Some(CallOutcome::Answered);
        let before = Instant::now();
        app.handle_call_update(over);
        let until = app.call_surface_until.expect("a farewell");
        let lingers = until.duration_since(before);
        assert!(
            lingers >= CALL_FAREWELL && lingers < Duration::from_millis(1600),
            "{lingers:?}"
        );
        app.tick_call(&ctx);
        assert!(app.call.is_some(), "still saying how it ended");
        app.call_surface_until = Some(Instant::now() - Duration::from_millis(1));
        app.tick_call(&ctx);
        assert!(app.call.is_none(), "and then it goes");
    }

    /// The computer stays awake from our press or answer until the call is
    /// over, the screen only while there is video (#1677).
    #[test]
    fn a_call_keeps_the_computer_awake_and_video_the_screen() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        assert_eq!(app.keep_awake.current(), None);
        let (generation, _) = press_call(&mut app, &mut commands, false);
        assert_eq!(app.keep_awake.current(), Some(Awake::Computer));
        let mut call = outgoing(generation, CallPhase::Active);
        app.handle_call_update(call.clone());
        assert_eq!(app.keep_awake.current(), Some(Awake::Computer));
        for (ours, theirs) in [(true, false), (false, true), (true, true)] {
            call.camera_on = ours;
            call.remote_video = theirs;
            app.handle_call_update(call.clone());
            assert_eq!(app.keep_awake.current(), Some(Awake::Screen));
        }
        call.camera_on = false;
        call.remote_video = false;
        app.handle_call_update(call.clone());
        assert_eq!(app.keep_awake.current(), Some(Awake::Computer));
        call.phase = CallPhase::Ended;
        call.outcome = Some(CallOutcome::Answered);
        app.handle_call_update(call);
        assert!(app.call.is_some(), "the farewell is still on screen");
        assert_eq!(app.keep_awake.current(), None, "but nothing is held");

        // One that rings here holds nothing until it is answered, and hanging
        // up lets go at once.
        let mut ringing = outgoing(generation + 1, CallPhase::Incoming);
        ringing.direction = CallDirection::Incoming;
        app.handle_call_update(ringing.clone());
        assert_eq!(app.keep_awake.current(), None);
        ringing.phase = CallPhase::Accepted;
        app.handle_call_update(ringing);
        assert_eq!(app.keep_awake.current(), Some(Awake::Computer));
        app.apply(Action::HangupCall, &egui::Context::default());
        assert_eq!(app.keep_awake.current(), None);
    }

    #[test]
    fn the_peer_declining_stops_the_ringback_and_says_so_briefly() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let (generation, _) = press_call(&mut app, &mut commands, false);
        app.handle_call_update(outgoing(generation, CallPhase::Ringing));
        assert_eq!(app.call_tone(), Some(Tone::Ringback));
        let mut declined = outgoing(generation, CallPhase::Failed);
        declined.outcome = Some(CallOutcome::Declined);
        app.handle_call_update(declined);
        assert_eq!(app.call_tone(), None);
        assert_eq!(
            crate::ui::call::status(app.locale, app.call.as_ref().unwrap()),
            "Declined".to_owned()
        );
        assert!(app.call_surface_until.is_some(), "shown briefly, then gone");
    }

    #[test]
    fn hanging_up_while_connecting_never_rings_the_peer() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let (generation, cancel) = press_call(&mut app, &mut commands, false);
        app.apply(Action::HangupCall, &ctx);
        assert!(
            cancel.load(Ordering::Relaxed),
            "the worker is told not to offer it"
        );
        assert!(
            sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::HangupCall { generation: g } if *g == generation)),
            "and to end it if the offer already went"
        );
        assert!(app.call.is_none(), "the screen goes at once");
        assert!(!app.call_live());
        // Whatever the worker still reports about it is not drawn again.
        app.handle_call_update(outgoing(generation, CallPhase::Dialing));
        assert!(app.call.is_none());
        app.handle_call_update(outgoing(generation, CallPhase::Placing).not_placed());
        assert!(app.call.is_none());
        assert_eq!(app.call_tone(), None);
        // And a new call can be placed straight away.
        let (next, _) = press_call(&mut app, &mut commands, false);
        assert_ne!(next, generation);
        assert_eq!(app.call.as_ref().unwrap().phase, CallPhase::Placing);
    }

    #[test]
    fn hanging_up_a_ringing_call_ends_it_at_once() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let (generation, _) = press_call(&mut app, &mut commands, false);
        app.handle_call_update(outgoing(generation, CallPhase::Ringing));
        app.apply(Action::HangupCall, &ctx);
        assert!(app.call.is_none(), "no farewell for our own hang-up");
        assert_eq!(app.call_tone(), None, "the ringback stops");
        let mut ended = outgoing(generation, CallPhase::Ended);
        ended.outcome = Some(CallOutcome::NoAnswer);
        app.handle_call_update(ended);
        assert!(app.call.is_none());
    }

    #[test]
    fn a_call_that_cannot_be_placed_says_so_and_goes() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let (generation, _) = press_call(&mut app, &mut commands, false);
        app.handle_call_update(outgoing(generation, CallPhase::Placing).not_placed());
        let call = app.call.clone().unwrap();
        assert_eq!(call.phase, CallPhase::Failed);
        assert_eq!(
            crate::ui::call::status(app.locale, &call),
            "Could not connect".to_owned()
        );
        assert!(!app.call_live(), "nothing is left to hang up");
        assert!(app.call_surface_until.is_some());
        app.call_surface_until = Some(Instant::now() - Duration::from_millis(1));
        app.tick_call(&ctx);
        assert!(app.call.is_none());
    }

    #[test]
    fn a_call_the_worker_never_answers_for_does_not_stay_connecting() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        let (_, cancel) = press_call(&mut app, &mut commands, false);
        app.call_placed = Some(Instant::now() - PLACING_TIMEOUT);
        app.tick_call(&ctx);
        assert_eq!(app.call.as_ref().unwrap().phase, CallPhase::Failed);
        assert!(cancel.load(Ordering::Relaxed), "and it is not placed late");
    }

    #[test]
    fn a_call_to_us_takes_the_place_of_one_still_being_placed() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let (generation, _) = press_call(&mut app, &mut commands, false);
        // The offer reached the worker first, under an older generation (no
        // call is ever given generation 0).
        app.handle_call_update(update(0, CallPhase::Incoming));
        assert_eq!(app.call.as_ref().unwrap().phase, CallPhase::Incoming);
        // The worker refuses the placing call as busy; that is not drawn.
        app.handle_call_update(outgoing(generation, CallPhase::Placing).not_placed());
        assert_eq!(app.call.as_ref().unwrap().phase, CallPhase::Incoming);
    }

    #[test]
    fn a_call_to_us_rings_until_it_is_answered() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert_eq!(app.call_tone(), Some(Tone::Ringtone));
        assert_eq!(
            app.notifications.shown[0].sound,
            NotificationSound::None,
            "the ringtone is the sound, not the notification"
        );
        app.handle_call_update(update(1, CallPhase::Accepted));
        assert_eq!(app.call_tone(), None);
    }

    #[test]
    fn declining_a_call_silences_it_and_takes_it_down_at_once() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Incoming));
        app.apply(Action::DeclineCall, &ctx);
        assert!(
            sent(&mut commands)
                .iter()
                .any(|command| matches!(command, Command::DeclineCall { generation: 1 }))
        );
        assert!(app.call.is_none());
        assert_eq!(app.call_tone(), None);
        assert_eq!(app.call_notified, None, "its notification goes too");
        app.handle_call_update(ended(1, CallOutcome::Declined));
        assert!(app.call.is_none(), "the worker's own end is not drawn");
    }

    #[test]
    fn a_call_the_caller_gives_up_on_stops_ringing_and_says_missed() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.handle_call_update(update(1, CallPhase::Incoming));
        let mut missed = update(1, CallPhase::Failed);
        missed.outcome = Some(CallOutcome::Missed);
        app.handle_call_update(missed);
        assert_eq!(app.call_tone(), None);
        assert!(app.call_surface_until.is_some(), "missed, briefly");
    }

    #[test]
    fn with_notification_sounds_off_a_call_shows_without_ringing() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.settings.message_sound = NotificationSound::None;
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert_eq!(app.notifications.shown.len(), 1, "still announced");
        assert_eq!(app.call_tone(), None);

        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = self::app(directory.path());
        app.chats[0].muted_until = Some(crate::util::now() + 3600);
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert_eq!(app.call_tone(), None, "a muted chat does not ring");
    }

    #[test]
    fn leaving_call_surface_floats_voice_and_video_calls_only_when_unlocked() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();

        // Incoming call never floats.
        app.handle_call_update(update(1, CallPhase::Incoming));
        app.apply(Action::LeaveCallSurface, &ctx);
        assert!(!app.call_floating());

        // Active voice call floats.
        app.handle_call_update(update(1, CallPhase::Active));
        assert!(app.call_floating());

        // Active video call floats too.
        let mut video = update(1, CallPhase::Active);
        video.video = true;
        app.handle_call_update(video);
        assert!(app.call_floating());

        // Returning to the full call screen stops floating without hanging up.
        app.apply(Action::ReturnToCall, &ctx);
        assert!(!app.call_floating());
        assert!(app.call_surface_open());

        // Ending a call while compact stays compact during the farewell, and
        // dismissing the farewell stops floating.
        app.apply(Action::LeaveCallSurface, &ctx);
        app.handle_call_update(ended(1, CallOutcome::Answered));
        assert!(app.call_floating());
        app.apply(Action::DismissCallFarewell, &ctx);
        assert!(!app.call_floating());
    }

    #[test]
    fn closing_main_window_during_floating_call_moves_to_standalone_call_window() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        ctx.set_embed_viewports(false);
        app.handle_call_update(update(1, CallPhase::Active));
        app.apply(Action::LeaveCallSurface, &ctx);
        assert!(app.call_floating());
        app.settings.chat_lock_code_hash = Some("synthetic authenticated verifier".into());
        app.enter_locked_folder();
        assert!(app.chat_lock_authenticated());

        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        let mut output = ctx.run_ui(input, |_| {
            app.window_logic(&ctx);
        });
        output.textures_delta.clear();
        assert_eq!(app.window_kind, crate::app::WindowKind::Main);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Call);
        assert!(app.reopen);
        assert!(app.call_live(), "call stays active across window switch");
        assert!(!app.chat_lock_authenticated());
        assert!(!app.locked_folder);
        app.attach(&ctx);
        assert_eq!(app.window_kind, crate::app::WindowKind::Call);
    }

    #[test]
    fn standalone_call_close_shortcut_uses_call_actions_and_shows_errors() {
        for phase in [CallPhase::Active, CallPhase::Incoming] {
            let directory = tempfile::tempdir().unwrap();
            let (mut app, mut commands) = app(directory.path());
            let ctx = egui::Context::default();
            app.handle_call_update(update(1, phase));
            app.pending_window_kind = crate::app::WindowKind::Call;
            app.attach(&ctx);
            app.toast_error("Camera could not be opened");

            let modifiers = egui::Modifiers::COMMAND;
            let input = egui::RawInput {
                events: vec![
                    egui::Event::ModifiersChanged(modifiers),
                    egui::Event::Key {
                        key: egui::Key::W,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers,
                    },
                ],
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| app.frame_ui(ui));
            output.textures_delta.clear();
            assert!(ctx.data(|data| {
                data.get_temp::<egui::Rect>(crate::ui::toast_close_id(0).with("text"))
                    .is_some()
            }));
            assert!(app.call.is_none());
            assert!(sent(&mut commands).iter().any(|command| match phase {
                CallPhase::Incoming => matches!(command, Command::DeclineCall { generation: 1 }),
                _ => matches!(command, Command::HangupCall { generation: 1 }),
            }));
            assert!(
                !output.viewport_output[&egui::ViewportId::ROOT]
                    .commands
                    .contains(&egui::ViewportCommand::Close)
            );
        }
    }

    #[test]
    fn compact_call_toast_buttons_do_not_start_window_drag() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.call_surface_hidden = true;
        app.attach(&ctx);
        ctx.set_embed_viewports(false);
        let message = "Camera could not be opened";
        app.toast_error(message);

        let mut frame = |events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        crate::ui::call::FLOATING_DEFAULT,
                    )),
                    events,
                    ..Default::default()
                },
                |ui| app.frame_ui(ui),
            );
            output.textures_delta.clear();
            output
        };
        frame(vec![]);
        frame(vec![]);
        let mut click = |pos| {
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            let down = frame(vec![egui::Event::PointerMoved(pos), button(true)]);
            let up = frame(vec![button(false)]);
            (down, up)
        };
        let started_drag = |output: &egui::FullOutput| {
            output.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .contains(&egui::ViewportCommand::StartDrag)
        };
        let dismiss = crate::ui::toast_close_id(0);
        let button_center = |id| {
            ctx.data(|data| data.get_temp::<egui::Rect>(id))
                .unwrap()
                .center()
        };
        let (down, up) = click(button_center(dismiss.with("copy")));
        assert!(!started_drag(&down));
        assert!(up.platform_output.commands.iter().any(|command| {
            matches!(command, egui::OutputCommand::CopyText(text) if text == message)
        }));

        let (down, _) = click(button_center(dismiss));
        assert!(!started_drag(&down));
        let (down, _) = click(egui::pos2(30.0, 90.0));
        assert!(started_drag(&down));
        assert!(app.toasts.iter().all(|toast| toast.message != message));
    }

    #[test]
    fn closing_standalone_call_window_hangs_up_call() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_surface_hidden = true;
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;

        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        let mut output = ctx.run_ui(input, |_| {
            app.window_logic(&ctx);
        });
        output.textures_delta.clear();
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Main);
        assert!(app.reopen);
        assert!(app.call.is_none(), "closing the call window hangs up");
        assert!(
            sent(&mut commands)
                .iter()
                .any(|cmd| matches!(cmd, Command::HangupCall { generation: 1 })),
            "must send HangupCall"
        );
        app.attach(&ctx);
        assert_eq!(app.window_kind, crate::app::WindowKind::Main);
    }

    #[test]
    fn return_to_call_and_show_window_in_call_window_behavior() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_surface_hidden = true;
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;

        // ShowWindow brings back the chat window while keeping the call compact.
        app.apply(Action::ShowWindow, &ctx);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Main);
        assert!(app.call_surface_hidden);
        assert!(app.reopen);
        app.attach(&ctx);
        assert_eq!(app.window_kind, crate::app::WindowKind::Main);

        // ReturnToCall in standalone Call window expands back to the full call
        // view inside the Call window and clears the pin.
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.call_window_pinned = true;
        app.reopen = false;
        app.apply(Action::ReturnToCall, &ctx);
        assert_eq!(app.window_kind, crate::app::WindowKind::Call);
        assert!(!app.call_surface_hidden);
        assert!(!app.call_window_pinned);
        assert!(!app.reopen);
    }

    #[test]
    fn pin_button_and_compact_mode_control_always_on_top() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();

        // Incoming calls stay on top until answered.
        app.handle_call_update(update(1, CallPhase::Incoming));
        assert_eq!(
            app.call_window_level(),
            egui::viewport::WindowLevel::AlwaysOnTop
        );

        // Active full call window starts normal (unpinned), can be pinned.
        app.handle_call_update(update(1, CallPhase::Active));
        assert!(!app.call_window_pinned);
        assert_eq!(app.call_window_level(), egui::viewport::WindowLevel::Normal);

        app.apply(Action::ToggleCallPin, &ctx);
        assert!(app.call_window_pinned);
        assert_eq!(
            app.call_window_level(),
            egui::viewport::WindowLevel::AlwaysOnTop
        );

        app.apply(Action::ToggleCallPin, &ctx);
        assert!(!app.call_window_pinned);
        assert_eq!(app.call_window_level(), egui::viewport::WindowLevel::Normal);

        // Minimizing to compact floating mode pins automatically, and ToggleCallPin can unpin it.
        app.apply(Action::LeaveCallSurface, &ctx);
        assert!(app.call_floating());
        assert!(app.call_window_pinned);
        assert_eq!(
            app.call_window_level(),
            egui::viewport::WindowLevel::AlwaysOnTop
        );
        app.apply(Action::ToggleCallPin, &ctx);
        assert!(!app.call_window_pinned);
        assert_eq!(app.call_window_level(), egui::viewport::WindowLevel::Normal);
    }

    #[test]
    fn minimizing_standalone_call_window_enters_compact_mode() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.handle_call_update(update(1, CallPhase::Active));
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;

        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .minimized = Some(true);
        let mut output = ctx.run_ui(input, |_| {
            app.window_logic(&ctx);
        });
        output.textures_delta.clear();

        assert!(app.call_surface_hidden);
        assert!(app.call_window_pinned);
        assert!(app.call_floating());
        assert!(
            sent(&mut commands).is_empty(),
            "minimizing must not hang up"
        );
        assert!(
            output
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp
                    .commands
                    .contains(&egui::ViewportCommand::Decorations(false))
                    && vp
                        .commands
                        .contains(&egui::ViewportCommand::Minimized(false)))
        );
    }

    #[test]
    fn ending_call_in_standalone_call_window_hides_to_tray_or_reopens_main() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.test_tray_shown = Some(true);
        app.settings.keep_running_in_background = true;
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_surface_hidden = true;
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;

        app.handle_call_update(ended(1, CallOutcome::Answered));
        // Farewell lingers briefly while call_window_open() is true, then tick_call
        // clears the call once the farewell expires and window_logic closes the window.
        app.window_logic(&ctx);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Call);
        app.clear_finished_call();
        app.window_logic(&ctx);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Main);
        assert!(app.hide_intent);
        app.window_gone();
        assert_eq!(app.window_kind, crate::app::WindowKind::Main);

        // Without background/tray, ending the call reopens the main window
        // instead of quitting the process.
        app.test_tray_shown = Some(false);
        app.settings.keep_running_in_background = false;
        app.hide_intent = false;
        app.reopen = false;
        app.ignore_window_close = false;
        app.handle_call_update(update(2, CallPhase::Active));
        app.call_surface_hidden = true;
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.handle_call_update(ended(2, CallOutcome::Answered));
        app.clear_finished_call();
        app.window_logic(&ctx);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Main);
        assert!(app.reopen);
        assert!(!app.hide_intent);
    }

    #[test]
    fn standalone_call_window_focus_does_not_mark_chat_read() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.attach(&ctx);
        app.window_focused = false;
        app.open_chat = Some(ADA.into());
        app.chats[0].unread = 3;
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_surface_hidden = true;
        let _ = sent(&mut commands);

        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .focused = Some(true);
        let mut output = ctx.run_ui(input, |ui| {
            app.frame_ui(ui);
        });
        output.textures_delta.clear();

        assert!(!app.window_focused);
        assert_eq!(app.chats[0].unread, 3);
        let drained = sent(&mut commands);
        assert!(
            !drained
                .iter()
                .any(|cmd| matches!(cmd, Command::MarkRead { .. })),
            "focusing the standalone call window must not send MarkRead"
        );
        assert!(
            !drained
                .iter()
                .any(|cmd| matches!(cmd, Command::SetOnline(true))),
            "a standalone call window must not mark the account online for unrelated messages"
        );
    }

    #[test]
    fn locking_call_chat_mid_call_hides_call_to_bottom_strip() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.settings.set_chat_lock_code(Some("test-code"));
        app.handle_call_update(update(1, CallPhase::Active));
        assert!(app.call_window_open());
        assert!(!app.call_surface_hidden);

        app.apply(Action::SetLocked(ADA.into(), true), &ctx);
        assert!(app.call_is_private());
        assert!(app.call_surface_hidden);
        assert!(!app.call_window_open());
        assert!(!app.call_floating());
    }

    #[test]
    fn mode_switch_preserves_saved_sizes_and_saves_wayland_and_skips_maximized() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.handle_call_update(update(1, CallPhase::Active));

        let pass = |app: &mut crate::app::App,
                    inner: Option<egui::Vec2>,
                    screen: egui::Vec2,
                    maximized: bool| {
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, screen)),
                ..Default::default()
            };
            let vp = input.viewports.entry(egui::ViewportId::ROOT).or_default();
            vp.inner_rect = inner.map(|s| egui::Rect::from_min_size(egui::Pos2::ZERO, s));
            vp.maximized = Some(maximized);
            let mut output = ctx.run_ui(input, |_| {
                app.window_logic(&ctx);
            });
            output.textures_delta.clear();
            output
        };

        // Initial pass applies full mode without touching sizes yet; second pass
        // saves a user-resized full window (900x650).
        let full_resized = egui::vec2(900.0, 650.0);
        pass(&mut app, Some(full_resized), full_resized, false);
        pass(&mut app, Some(full_resized), full_resized, false);
        assert_eq!(app.call_window_size, full_resized);
        assert_eq!(app.call_floating_size, crate::ui::call::FLOATING_DEFAULT);

        // Switching to compact while the OS still reports the previous 900x650
        // rect must not overwrite call_floating_size and must ask for FLOATING_DEFAULT.
        app.apply(Action::LeaveCallSurface, &ctx);
        let out = pass(&mut app, Some(full_resized), full_resized, false);
        assert_eq!(app.call_floating_size, crate::ui::call::FLOATING_DEFAULT);
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp.commands.contains(&egui::ViewportCommand::InnerSize(
                    crate::ui::call::FLOATING_DEFAULT
                )))
        );
        // A deferred frame still reporting 900x650 stays ignored too.
        pass(&mut app, Some(full_resized), full_resized, false);
        assert_eq!(app.call_floating_size, crate::ui::call::FLOATING_DEFAULT);

        // Wayland omits inner_rect (None) and only updates content_rect/screen_rect.
        let compact_resized = egui::vec2(400.0, 260.0);
        pass(&mut app, None, compact_resized, false);
        assert_eq!(app.call_floating_size, compact_resized);

        // Expanding back preserves the resized full call window (900x650) and
        // ignores maximized frames (1920x1040).
        app.apply(Action::ReturnToCall, &ctx);
        pass(&mut app, None, compact_resized, false);
        assert_eq!(app.call_window_size, full_resized);
        pass(
            &mut app,
            Some(egui::vec2(1920.0, 1040.0)),
            egui::vec2(1920.0, 1040.0),
            true,
        );
        assert_eq!(app.call_window_size, full_resized);
    }

    #[test]
    fn minimized_main_window_opens_standalone_call_on_incoming_and_minimized_child() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        ctx.set_embed_viewports(false);
        app.handle_call_update(update(1, CallPhase::Incoming));

        // Main window minimized with no call child viewport yet.
        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .minimized = Some(true);
        let mut out = ctx.run_ui(input, |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Call);
        assert!(app.reopen);
        assert!(app.ignore_window_close);
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp.commands.contains(&egui::ViewportCommand::Close))
        );

        // Reset and test a live call whose child viewport was minimized too.
        app.pending_window_kind = crate::app::WindowKind::Main;
        app.reopen = false;
        app.ignore_window_close = false;
        app.handle_call_update(update(2, CallPhase::Active));
        assert!(!app.call_floating());
        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .minimized = Some(true);
        input
            .viewports
            .entry(crate::ui::call::floating_viewport_id())
            .or_default()
            .minimized = Some(true);
        let mut out = ctx.run_ui(input, |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert!(
            app.call_floating(),
            "minimized live child switches to mini-PiP"
        );
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Call);
        assert!(app.reopen);
        assert!(app.ignore_window_close);
    }

    #[test]
    fn tray_hide_window_during_live_call_switches_to_standalone_call() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        ctx.set_embed_viewports(false);
        app.test_tray_shown = Some(true);
        app.handle_call_update(update(1, CallPhase::Active));

        app.apply(Action::HideWindow, &ctx);
        assert!(!app.hide_intent);
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Call);
        assert!(app.reopen);
        assert!(app.ignore_window_close);
    }

    #[test]
    fn locking_app_during_standalone_call_reopens_main_lock_screen() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.test_tray_shown = Some(true);
        app.settings.keep_running_in_background = true;
        app.settings.app_lock_hash = Some(crate::app_lock::verifier("secret"));
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.handle_call_update(update(1, CallPhase::Active));
        app.app_lock.lock();

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert_eq!(app.pending_window_kind, crate::app::WindowKind::Main);
        assert!(app.reopen, "must reopen main window to show lock screen");
        assert!(!app.hide_intent);
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp.commands.contains(&egui::ViewportCommand::Close))
        );
    }

    #[test]
    fn locking_call_chat_mid_call_in_compact_mode_drops_video_frames() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        let ctx = egui::Context::default();
        app.settings.set_chat_lock_code(Some("test-code"));
        let mut active = update(1, CallPhase::Active);
        active.video = true;
        active.remote_video = true;
        app.handle_call_update(active);
        app.apply(Action::LeaveCallSurface, &ctx);
        assert!(app.call_surface_hidden && app.call_floating());
        app.call_remote_frame = Some(std::sync::Arc::new(egui::ColorImage::filled(
            [2, 2],
            egui::Color32::RED,
        )));

        // Phone-driven lock (via SetLocked) clears frames even in compact mode.
        app.apply(Action::SetLocked(ADA.into(), true), &ctx);
        assert!(app.call_remote_frame.is_none());
        assert!(app.call_is_private());

        // tick_call also clears retained frames while compact and private.
        app.call_remote_frame = Some(std::sync::Arc::new(egui::ColorImage::filled(
            [2, 2],
            egui::Color32::GREEN,
        )));
        app.tick_call(&ctx);
        assert!(app.call_remote_frame.is_none());
    }

    #[test]
    fn standalone_call_close_cancels_when_another_call_replaces_displayed_call() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let mut second_commands = second_account(&mut app);
        let ctx = egui::Context::default();
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.handle_call_update(update(1, CallPhase::Active));
        app.call_window_identity = app.current_call_identity();

        // Call 1 ends and incoming call 2 on account 2 replaces it before close is processed.
        app.clear_finished_call();
        app.active = 1;
        app.handle_call_update(update(2, CallPhase::Incoming));
        app.active = 0;
        let _ = sent(&mut commands);
        let _ = sent(&mut second_commands);
        let replacement_identity = app.current_call_identity();
        assert_ne!(app.call_window_identity, replacement_identity);

        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        let mut out = ctx.run_ui(input, |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();

        assert_eq!(app.call.as_ref().map(|c| c.generation), Some(2));
        assert_eq!(app.call_window_identity, replacement_identity);
        assert!(sent(&mut commands).is_empty());
        assert!(sent(&mut second_commands).is_empty());
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp.commands.contains(&egui::ViewportCommand::CancelClose)),
            "stale close must cancel instead of declining replacement call"
        );
    }

    #[test]
    fn standalone_call_window_updates_title_when_successor_replaces_farewell() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, _) = app(directory.path());
        app.chats
            .push(Chat::new("15550000002@s.whatsapp.net".into(), "Bob".into()));
        let ctx = egui::Context::default();
        app.window_kind = crate::app::WindowKind::Call;
        app.pending_window_kind = crate::app::WindowKind::Call;
        app.handle_call_update(update(1, CallPhase::Active));
        app.handle_call_update(ended(1, CallOutcome::Answered));

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp
                    .commands
                    .contains(&egui::ViewportCommand::Title("Ada".into()))),
            "initial title should match Ada"
        );

        let mut bob = update(2, CallPhase::Incoming);
        bob.chat = "15550000002@s.whatsapp.net".into();
        app.handle_call_update(bob);

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert!(
            out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp
                    .commands
                    .contains(&egui::ViewportCommand::Title("Bob".into()))),
            "successor call must refresh native window title"
        );

        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.window_logic(ui.ctx());
        });
        out.textures_delta.clear();
        assert!(
            !out.viewport_output
                .get(&egui::ViewportId::ROOT)
                .is_some_and(|vp| vp
                    .commands
                    .iter()
                    .any(|cmd| matches!(cmd, egui::ViewportCommand::Title(_)))),
            "unchanged title must not be resent every frame"
        );
    }

    #[test]
    fn add_people_filters_candidates_and_respects_call_limit() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(dir.path());
        let _second = second_account(&mut app);
        let ctx = egui::Context::default();
        app.accounts[0].chats.clear();
        app.accounts[0].me = Some("15550000000@s.whatsapp.net".into());
        app.accounts[0].contacts.insert(
            "15550000000@s.whatsapp.net".into(),
            crate::model::Contact {
                id: "15550000000@s.whatsapp.net".into(),
                full_name: Some("Self".into()),
                ..Default::default()
            },
        );
        for (id, name, ts, locked) in [
            ("15550000001@s.whatsapp.net", "Peer", 500, false),
            ("15550000002@s.whatsapp.net", "Alice", 400, false),
            ("15550000003@s.whatsapp.net", "Bob", 300, false),
            ("15550000004@s.whatsapp.net", "Secret", 200, true),
            ("15550000005@s.whatsapp.net", "Blocked", 150, false),
        ] {
            let mut chat = Chat::new(id.into(), name.into());
            chat.last_activity = ts;
            chat.locked = locked;
            app.accounts[0].chats.push(chat);
        }
        app.accounts[0].blocklist.ids = Some(["15550000005@s.whatsapp.net".to_owned()].into());
        // Account 2 contact must not leak into Account 1's call picker.
        app.accounts[1].contacts.insert(
            "15559999999@s.whatsapp.net".into(),
            crate::model::Contact {
                id: "15559999999@s.whatsapp.net".into(),
                full_name: Some("Other Account".into()),
                ..Default::default()
            },
        );

        let mut active = CallUpdate::placing(10, "15550000001@s.whatsapp.net".into(), false);
        active.phase = CallPhase::Active;
        app.handle_call_update(active);

        let (frequent, all) = app.call_invite_candidates("");
        let ids: Vec<&str> = frequent
            .iter()
            .chain(all.iter())
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(
            ids,
            vec!["15550000002@s.whatsapp.net", "15550000003@s.whatsapp.net"],
            "self, active peer, locked chat, and other account contacts must be excluded"
        );
        assert_eq!(app.call_invite_limit(), 30);

        let (search_freq, search_all) = app.call_invite_candidates("ali");
        assert!(search_freq.is_empty());
        assert_eq!(search_all.len(), 1);
        assert_eq!(search_all[0].name, "Alice");

        app.apply(Action::ToggleCallAddPeople, &ctx);
        assert_eq!(app.call_panel, Some(CallSidePanel::AddPeople));
        app.apply(
            Action::ToggleCallInviteCandidate("15550000002@s.whatsapp.net".into()),
            &ctx,
        );
        assert_eq!(
            app.call_add_people_selected,
            vec!["15550000002@s.whatsapp.net".to_owned()]
        );

        app.apply(
            Action::InviteToCall(app.call_add_people_selected.clone()),
            &ctx,
        );
        assert_eq!(app.call_panel, None);
        assert!(app.call_add_people_selected.is_empty());
        assert!(sent(&mut commands).iter().any(|cmd| matches!(
            cmd,
            Command::InviteToCall { generation: 10, chats }
                if chats == &vec!["15550000002@s.whatsapp.net".to_owned()]
        )));
    }

    #[test]
    fn add_people_truncates_selection_when_capacity_shrinks() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(dir.path());
        let ctx = egui::Context::default();
        let participant = |i: usize| crate::calls::Participant {
            id: format!("1555000{i:04}@s.whatsapp.net"),
            joined: true,
            video: false,
        };
        let mut call = CallUpdate::placing(11, "120363000000000001@g.us".into(), false);
        call.phase = CallPhase::Active;
        call.group = Some(crate::calls::GroupCall {
            participants: (1..=28).map(participant).collect(),
            ..crate::calls::GroupCall::default()
        });
        app.handle_call_update(call.clone());
        assert_eq!(app.call_invite_limit(), 3);

        app.apply(Action::ToggleCallAddPeople, &ctx);
        for id in [
            "15550009001@s.whatsapp.net",
            "15550009002@s.whatsapp.net",
            "15550009003@s.whatsapp.net",
        ] {
            app.apply(Action::ToggleCallInviteCandidate(id.into()), &ctx);
        }
        assert_eq!(app.call_add_people_selected.len(), 3);

        // One more person joins, shrinking remaining capacity from 3 to 2.
        call.group
            .as_mut()
            .unwrap()
            .participants
            .push(participant(29));
        app.handle_call_update(call);
        assert_eq!(app.call_invite_limit(), 2);
        assert_eq!(app.call_add_people_selected.len(), 2);

        app.apply(
            Action::InviteToCall(vec![
                "15550009001@s.whatsapp.net".into(),
                "15550009002@s.whatsapp.net".into(),
                "15550009003@s.whatsapp.net".into(),
            ]),
            &ctx,
        );
        assert!(sent(&mut commands).iter().any(|cmd| matches!(
            cmd,
            Command::InviteToCall { generation: 11, chats } if chats.len() == 2
        )));
    }

    #[test]
    fn add_people_sorts_ties_deterministically_by_id() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, _commands) = app(dir.path());
        app.accounts[0].chats.clear();
        for (id, name, ts) in [
            ("15550000012@s.whatsapp.net", "Sam", 500),
            ("15550000010@s.whatsapp.net", "Sam", 500),
            ("15550000011@s.whatsapp.net", "Sam", 500),
            ("15550000022@s.whatsapp.net", "Alex", 100),
            ("15550000020@s.whatsapp.net", "Alex", 100),
            ("15550000021@s.whatsapp.net", "Alex", 100),
            ("15550000032@s.whatsapp.net", "Jordan", 50),
            ("15550000030@s.whatsapp.net", "Jordan", 50),
        ] {
            let mut chat = Chat::new(id.into(), name.into());
            chat.last_activity = ts;
            app.accounts[0].chats.push(chat);
        }
        let mut active = CallUpdate::placing(12, "15550000001@s.whatsapp.net".into(), false);
        active.phase = CallPhase::Active;
        app.handle_call_update(active);

        let (frequent, all) = app.call_invite_candidates("");
        let frequent_ids: Vec<&str> = frequent.iter().map(|c| c.id.as_str()).collect();
        let all_ids: Vec<&str> = all.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            frequent_ids,
            vec![
                "15550000010@s.whatsapp.net",
                "15550000011@s.whatsapp.net",
                "15550000012@s.whatsapp.net",
                "15550000020@s.whatsapp.net",
                "15550000021@s.whatsapp.net",
            ]
        );
        assert_eq!(
            all_ids,
            vec![
                "15550000022@s.whatsapp.net",
                "15550000030@s.whatsapp.net",
                "15550000032@s.whatsapp.net",
            ]
        );

        let (search_freq, search_all) = app.call_invite_candidates("sam");
        assert!(search_freq.is_empty());
        let search_ids: Vec<&str> = search_all.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            search_ids,
            vec![
                "15550000010@s.whatsapp.net",
                "15550000011@s.whatsapp.net",
                "15550000012@s.whatsapp.net",
            ]
        );
    }

    #[test]
    fn add_people_filters_chats_locked_after_selection() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(dir.path());
        let ctx = egui::Context::default();
        app.accounts[0].chats.clear();
        for (id, name) in [
            ("15550000002@s.whatsapp.net", "Alice"),
            ("15550000003@s.whatsapp.net", "Bob"),
        ] {
            app.accounts[0]
                .chats
                .push(Chat::new(id.into(), name.into()));
        }
        let mut active = CallUpdate::placing(13, "15550000001@s.whatsapp.net".into(), false);
        active.phase = CallPhase::Active;
        app.handle_call_update(active);

        app.apply(Action::ToggleCallAddPeople, &ctx);
        app.apply(
            Action::ToggleCallInviteCandidate("15550000002@s.whatsapp.net".into()),
            &ctx,
        );
        app.apply(
            Action::ToggleCallInviteCandidate("15550000003@s.whatsapp.net".into()),
            &ctx,
        );
        // Lock Alice after selection, before submitting.
        app.accounts[0]
            .chats
            .iter_mut()
            .find(|c| c.id == "15550000002@s.whatsapp.net")
            .unwrap()
            .locked = true;

        app.apply(
            Action::InviteToCall(app.call_add_people_selected.clone()),
            &ctx,
        );
        assert!(sent(&mut commands).iter().any(|cmd| matches!(
            cmd,
            Command::InviteToCall { chats, .. }
                if chats == &vec!["15550000003@s.whatsapp.net".to_owned()]
        )));
    }

    #[test]
    fn disconnected_roster_entries_count_against_new_invite_limit_but_can_re_ring() {
        let dir = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(dir.path());
        let ctx = egui::Context::default();
        let mut participants: Vec<crate::calls::Participant> = (1..=30)
            .map(|i| crate::calls::Participant {
                id: format!("1555000{i:04}@s.whatsapp.net"),
                joined: i == 1,
                video: false,
            })
            .collect();
        let disconnected_id = "15550000002@s.whatsapp.net".to_owned();
        let mut call = CallUpdate::placing(14, "120363000000000001@g.us".into(), false);
        call.phase = CallPhase::Active;
        call.group = Some(crate::calls::GroupCall {
            participants: participants.clone(),
            ..crate::calls::GroupCall::default()
        });
        app.handle_call_update(call.clone());
        // 1 self + 1 joined + 29 disconnected = 31 entries -> 1 new slot left.
        assert_eq!(app.call_invite_limit(), 1);

        // One more disconnected entry fills the 32-entry roster -> 0 new slots.
        participants.push(crate::calls::Participant {
            id: "15550000031@s.whatsapp.net".into(),
            joined: false,
            video: false,
        });
        call.group.as_mut().unwrap().participants = participants;
        app.handle_call_update(call);
        assert_eq!(app.call_invite_limit(), 0);

        app.apply(Action::ToggleCallAddPeople, &ctx);
        // New contact cannot be selected when roster is full.
        app.apply(
            Action::ToggleCallInviteCandidate("15550009999@s.whatsapp.net".into()),
            &ctx,
        );
        assert!(app.call_add_people_selected.is_empty());

        // Disconnected roster entry can still be selected for re-ringing.
        app.apply(
            Action::ToggleCallInviteCandidate(disconnected_id.clone()),
            &ctx,
        );
        assert_eq!(app.call_add_people_selected, vec![disconnected_id.clone()]);
        assert_eq!(app.selected_new_invite_count(), 0);

        app.apply(
            Action::InviteToCall(vec![
                "15550009999@s.whatsapp.net".into(),
                disconnected_id.clone(),
            ]),
            &ctx,
        );
        assert!(sent(&mut commands).iter().any(|cmd| matches!(
            cmd,
            Command::InviteToCall { chats, .. } if chats == &vec![disconnected_id.clone()]
        )));
    }

    #[test]
    fn return_to_call_preserves_identity_duration_and_media_state_across_switches() {
        let directory = tempfile::tempdir().unwrap();
        let (mut app, mut commands) = app(directory.path());
        let ctx = egui::Context::default();
        ctx.set_embed_viewports(true);
        let started = Instant::now() - Duration::from_secs(42);
        let mut active = update(7, CallPhase::Active);
        active.video = true;
        active.camera_on = true;
        active.muted = true;
        active.speaker_muted = true;
        active.started = Some(started);
        app.handle_call_update(active.clone());
        assert!(!app.call_surface_hidden);

        // Repeated Leave <-> Return cycles keep exact session identity, timing,
        // microphone/speaker/camera state, and send no duplicate commands.
        for cycle in 0..3 {
            app.apply(Action::LeaveCallSurface, &ctx);
            assert!(app.call_surface_hidden, "cycle {cycle}");
            assert!(!app.call_surface_raise, "cycle {cycle}");
            assert!(!app.call_surface_open());
            app.composer_tools_open = true;

            app.apply(Action::ReturnToCall, &ctx);
            assert!(!app.call_surface_hidden, "cycle {cycle}");
            assert!(app.call_surface_raise, "cycle {cycle}");
            assert!(app.call_surface_open());
            assert!(!app.composer_tools_open);
            let current = app.call.as_ref().unwrap();
            assert_eq!(current.generation, 7);
            assert_eq!(current.started, Some(started));
            assert!(current.video && current.camera_on && current.muted && current.speaker_muted);
        }

        // Transitioning video -> voice -> video while away or returned preserves state.
        app.apply(Action::LeaveCallSurface, &ctx);
        let mut voice = active.clone();
        voice.video = false;
        voice.camera_on = false;
        app.handle_call_update(voice);
        app.apply(Action::ReturnToCall, &ctx);
        assert!(!app.call_surface_hidden);
        assert!(!app.call.as_ref().unwrap().video);
        assert_eq!(app.call.as_ref().unwrap().generation, 7);
        assert!(sent(&mut commands).is_empty());

        // The remote hang-up keeps the farewell compact until dismissed.
        app.apply(Action::LeaveCallSurface, &ctx);
        app.handle_call_update(ended(7, CallOutcome::Answered));
        assert!(!app.call_live());
        assert!(app.call_floating());
        app.apply(Action::DismissCallFarewell, &ctx);
        assert!(!app.call_window_open());
    }
}
