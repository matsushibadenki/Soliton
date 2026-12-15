use crate::{authorized, coded_error, Studio};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

const MAX_ROOMS: usize = 32;
const MAX_TURNS: usize = 256;
const MAX_MESSAGE_BYTES: usize = 32 * 1024;
const MAX_TRANSCRIPT_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Speaker {
    User,
    Chatgpt,
    Gemini,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Turn {
    speaker: Speaker,
    content: String,
}

#[derive(Clone, Deserialize, Serialize)]
struct Room {
    id: String,
    title: String,
    turns: Vec<Turn>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct Workspace {
    revision: u64,
    rooms: Vec<Room>,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "lowercase")]
pub(crate) enum Action {
    Create { title: String },
    Append { room: String, turn: Turn },
    Delete { room: String },
}

impl Workspace {
    pub(crate) fn is_empty(&self) -> bool {
        self.revision == 0
    }

    fn apply(&mut self, action: Action) -> Result<String, (&'static str, &'static str)> {
        let full = ("roundtable_full", "Discussion storage limit reached");
        let room = match action {
            Action::Create { title } => {
                if self.rooms.len() >= MAX_ROOMS {
                    return Err(full);
                }
                let title = title.trim();
                if title.is_empty() || title.chars().count() > 120 {
                    return Err((
                        "roundtable_invalid",
                        "Enter a discussion title of up to 120 characters",
                    ));
                }
                let id = Uuid::new_v4().to_string();
                self.rooms.push(Room {
                    id: id.clone(),
                    title: title.to_owned(),
                    turns: Vec::new(),
                });
                id
            }
            Action::Append { room, mut turn } => {
                turn.content = turn.content.trim().to_owned();
                if turn.content.is_empty() || turn.content.len() > MAX_MESSAGE_BYTES {
                    return Err(("roundtable_invalid", "Enter a message of up to 32 KiB"));
                }
                let total: usize = self
                    .rooms
                    .iter()
                    .flat_map(|room| &room.turns)
                    .map(|turn| turn.content.len())
                    .sum();
                let discussion = self
                    .rooms
                    .iter_mut()
                    .find(|entry| entry.id == room)
                    .ok_or(("roundtable_missing", "Discussion not found"))?;
                if discussion.turns.len() >= MAX_TURNS
                    || total + turn.content.len() > MAX_TRANSCRIPT_BYTES
                {
                    return Err(full);
                }
                discussion.turns.push(turn);
                room
            }
            Action::Delete { room } => {
                let index = self
                    .rooms
                    .iter()
                    .position(|entry| entry.id == room)
                    .ok_or(("roundtable_missing", "Discussion not found"))?;
                self.rooms.remove(index);
                room
            }
        };
        self.revision += 1;
        Ok(room)
    }
}

pub(crate) async fn snapshot(State(studio): State<Arc<Studio>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &studio) {
        return unauthorized();
    }
    Json(&studio.document.read().await.roundtable).into_response()
}

pub(crate) async fn action(
    State(studio): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(action): Json<Action>,
) -> Response {
    if !authorized(&headers, &studio) {
        return unauthorized();
    }
    // Complete the disk commit and in-memory update even if the caller disconnects.
    tokio::spawn(async move {
        let storage = studio.storage.lock().await;
        let settings = studio.settings.read().await.clone();
        let mut document = studio.document.write().await;
        let mut updated = document.roundtable.clone();
        let room = match updated.apply(action) {
            Ok(room) => room,
            Err((code, message)) => {
                return coded_error(StatusCode::UNPROCESSABLE_ENTITY, code, message)
            }
        };
        let previous = std::mem::replace(&mut document.roundtable, updated);
        if let Some(path) = storage.as_deref() {
            let result = match Studio::state_bytes(&settings, &document) {
                Ok(data) => Studio::write_state(path, data).await,
                Err(e) => Err(e),
            };
            if result.is_err() {
                document.roundtable = previous;
                return persistence_error();
            }
        }
        Json(serde_json::json!({"workspace": document.roundtable, "room": room})).into_response()
    })
    .await
    .unwrap_or_else(|_| persistence_error())
}

fn unauthorized() -> Response {
    coded_error(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "Studio token required",
    )
}

fn persistence_error() -> Response {
    coded_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "roundtable_save_failed",
        "Could not save the discussion",
    )
}
