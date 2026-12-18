# Local LiveKit Voice Assistant Demo

This project demonstrates a local real-time voice assistant using LiveKit.

## Features

* LiveKit local server for real-time audio streaming
* Browser microphone input through LiveKit Agents Playground
* Python LiveKit agent
* Local Whisper STT using faster-whisper
* Local LLM response generation using LMStudio
* Optional TTS support using external TTS providers

## Pipeline

```text
User Speech
→ LiveKit Audio Stream
→ Whisper Speech-to-Text
→ LMStudio Local LLM
→ AI Text Response
```

## Experimental CCB

The project implements contextual linear Thompson sampling in
`contextual_bandit.py`. Each attempt receives a numeric reward equal to the
change in sandwich rank from the participant's previous choice. The configured
order from lowest to highest is Prawn Mayo, Cheese & Red Onion, Chicken & Bacon,
Egg & Watercress, BLT, corresponding to the requested best-to-worst order:
BLT, Egg & Watercress, Chicken & Bacon, Cheese & Red Onion, Prawn Mayo.
Positive reward means movement toward BLT.
A Gaussian linear reward model uses the initial and
current choices, joint nudge-goal action, attempt number, previous rank change,
and ordered attempt history. The agent stops nudging after any positive rank
change and continues after no change or a negative change, up to three
attempts. Thompson sampling draws model parameters from the Gaussian posterior
and selects the action with the highest sampled expected rank-change reward.
Nudges and goals may repeat across attempts, and the participant's current
choice is tracked as context.

### Action signal server

Start the WebSocket server in a separate terminal before the LiveKit agent:

```text
python action_signal_server.py
```

The server listens on `ws://10.68.0.128:8765` by default and prints one JSON object for
each selected action, for example `{"nudge": 2, "sandwich": 3}`. Numbers
are one-based and use these fixed mappings:

| Number | Nudge | Sandwich | Sandwich alias |
| --- | --- | --- | --- |
| 1 | Anchoring | Prawn Mayo | `prawn` |
| 2 | Warning | Egg & Watercress | `egg` |
| 3 | Social Influence | BLT | `blt` |
| 4 | Default | Cheese & Red Onion | `cheese` |
| 5 | Emotional | Chicken & Beechwood Smoked Bacon | `chicken` |

The bandit's existing `Chicken & Bacon` action maps to sandwich 5. The agent
sends numbers; the server also accepts the sandwich aliases above and prints
them as their corresponding numbers.

The webpage must connect to the server's WebSocket address before an action is
selected.
The server broadcasts two messages to connected clients: first
`{"type": "sandwich", "value": 4}`, then
`{"type": "nudge", "value": 3}` (with the selected numbers). The webpage
must save the sandwich selection before navigating to the nudge page and restore
its highlight after navigation. Messages are not replayed to new connections.

For a webpage on another device on the same Wi-Fi, the server defaults to
listening on `10.68.0.128:8765`. Start it normally:

```sh
python action_signal_server.py
```

Configure the webpage to connect to `ws://10.68.0.128:8765`. If the host
computer's Wi-Fi IP changes, set `ACTION_SIGNAL_HOST` to its new Wi-Fi IPv4
address when starting the server. Do not use `localhost` from the other device:
that refers to the other device itself. Allow TCP port 8765 through the host's
firewall for the private network only; do not port-forward it to the internet.
The LiveKit agent uses the same `ACTION_SIGNAL_HOST` value to connect to the
server. If you change the host IP, set `ACTION_SIGNAL_HOST` for both the server
and agent processes.

The `agents-playground` page currently has no action-signal WebSocket client,
so it will need a client added/configured to process these messages. If you also
want to open the Playground itself on the other device, serve Next.js on the
network (for example, `npm run dev -- --hostname 0.0.0.0`) and browse to
`http://<host-ip>:3000`. LiveKit must also be reachable from that device.

The server acknowledges valid messages with `{"status": "ok"}` and responds
to invalid messages with an `error` field. It logs a warning if no other client
is connected. An acknowledgement does not confirm that a webpage processed the
messages. If the server is unavailable or rejects a signal, the agent logs the
error and continues the conversation; signals are not queued or retried.

Inspect current persisted shared-bandit uncertainty with
`python uncertainty_report.py` (no arguments). The report shows its observation
count and posterior mean rank-change estimates with 95% credible intervals for
each nudge-target action under a neutral baseline context. It does not read
participant IDs, session transcripts, or decision summaries. Uncertainty is
specific to the evaluated context and action.

The sample action groups are Social Influence, Warning, Anchoring, Default, and Emotional; and
BLT, Egg & Watercress, Chicken & Bacon, Cheese & Red Onion, Prawn Mayo. The model uses a standard-normal coefficient prior
`prior_precision=1.0`) and unit reward-noise variance. It stores structured
attempt contexts, actions, and rank-change rewards from all participants in
`.ccb_shared_bandit_state.json`. Participant choice context remains separate
from the shared model. It does not store raw transcript text or include
participant-level random effects.

This is a prototype: it recognizes sandwich choices by matching those sample
names in the transcript and enters the flow after the agent asks about weekend
plans. Replace the sample actions, context features, and transition detection
when the menu and conversation design are finalized. Nudge wording is
constrained not to invent social proof, warnings, or product claims.

### Attendance-based opening prompts

Each participant's persisted context includes `session_count`, which counts
completed sessions whose summary was successfully saved. The agent derives the
current session number as `session_count + 1` and adds the matching prompt to
its initial LLM system instructions. It does not re-read transcripts or ask the
LLM to infer attendance.

Edit `session1prompt` through `session6prompt` in `livekit_agent.py` to change
the wording for each session. Sessions after the sixth use `session3prompt`.
Invalid or missing counts are treated as zero.

The participant context also retains `participant_name`, `hobby`, and
`weekend_plans`. After the conversation ends, the local LLM extracts these
details from the complete transcript, without delaying live turns or nudges.
From the second session onward, profile values are inserted into the
attendance-based opening prompt, with missing values marked unknown and past
hobby and weekend plans marked as potentially outdated.
If extraction fails, the error is logged and existing profile values remain
unchanged. Extraction has a 120-second deadline, and the worker allows extra
shutdown time for it to finish.
The LLM interprets the conversation and supplies a relevant participant quote
for each profile value. Quotes not found in a participant reply are rejected;
the relevance of a quote to its field is determined by the LLM.

Each transcript JSON is the per-session history. Participant state keeps only
`latest_context.json` as the compact context used to resume a later session;
separate timestamped context snapshots are not written.

## Technologies Used

* Python
* LiveKit Agents
* LiveKit Agents Playground
* faster-whisper
* Ollama
* Silero VAD

## How to Run

### 1. Start LiveKit Server

```powershell
cd D:\livekit
.\livekit-server.exe --dev
```

### 2. Start LMStudio

Start LMStudio and enable the OpenAI-compatible API endpoint on your local machine.

Typical LMStudio API endpoint:

```text
http://localhost:8080/api/v1
```

If LMStudio is already running, make sure the host and port are not in use by another service.

### 3. Start LiveKit Agent

```powershell
cd D:\livekit
.\livekit_env\Scripts\activate
python livekit_agent.py dev
```

### 4. Start LiveKit Playground

```powershell
cd D:\agents-playground
npm run dev
```

Open:

```text
http://localhost:3000
```

Click **Connect**, allow microphone permission, and speak.

## Demo Output

The system receives microphone audio from the browser, transcribes it using Whisper, and sends the transcript to the local LMStudio LLM for response generation.

## Note

The `.env` file is not uploaded to GitHub because it may contain private API keys.
