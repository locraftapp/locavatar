# Native dialogue voice selection

The installed MOSS manifest lists the Chinese female voice displayed as
「机车」 with the exact ID Yuewen. The runtime configuration defaults to
Junhao, a different Chinese male voice. Both have distinct reference-token
assets (102 and 98 rows respectively). A native engine startup initializes
its global selection to its configured default.

The old UI remembered its displayed choice independently and did not send
that saved ID on a fresh native WebSocket. Its Preview action sent the
selected ID directly to Tauri's separate TTS API, unlike a native reply.
Changing the selector while connected to a ready engine reached the legacy
global voice API, but reopening with a saved selection did not. Typed input
and recognized speech both eventually use the same fixed-reply/LLM rendering
path; neither the built-in text rule nor lip-sync is a voice selector.

The native WebSocket start configuration now carries the exact selected
voice ID. Each reply snapshots the connection's choice before text
generation (or the existing global selection for clients omitting it) and
passes it explicitly to MOSS synthesis. The speaking event carries the ID
only when synthesis returned PCM. An unknown explicit ID produces the
existing synthesis error instead of silently playing Junhao. The global
legacy voice API and Tauri preview behaviour are unchanged. An in-call voice
selection from Settings sends a separate ordered update to this WebSocket,
not a restart of capture. It takes effect on the next turn, without waiting
for a legacy global voice request to return. Typed messages also carry the
explicit selection so a race with the configuration effect cannot override
an already submitted text turn. This does not mutate another socket or the
global legacy voice.

Verification targets:

- Desktop Edge fixture: a saved Yuewen label and a Junhao engine default
  stay distinct; both typed and simulated microphone modes send Yuewen.
- Opt-in local Rust test with the installed, read-only MOSS model and a
  private work directory: use the real WebSocket and CPU synthesis, no
  CUDA worker, microphone, provider, or application instance. Verify the
  selected MOSS ID and non-silent PCM for the built-in greeting, the
  voice-mode fallback with no ASR assets, legacy default, and unknown ID.
- The real installed desktop and microphone were not tested by this
  isolated verification. A newly built desktop is needed for the bundled
  backend and UI to both include the fix.


The old engine reproduced the bug with real CPU audio: the session
requested Yuewen but emitted the Junhao voice and 335,316 non-zero samples.
The fixed run emitted Yuewen for the first text turn, Junhao for the turn
after an explicit in-call change, Yuewen after voice-to-text fallback,
and Junhao for a legacy request with no selection. An unavailable explicit
ID emitted a clear error and no speaking packet. Counts vary between
syntheses, so the gate verifies non-silence and the actual voice identity,
not a hard-coded sample count.
