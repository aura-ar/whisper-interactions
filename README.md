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

The sample action groups are Social Influence, Warning, and Anchoring; and
BLT, Egg & Watercress, Chicken & Bacon, Cheese & Red Onion, Prawn Mayo. The model uses a standard-normal coefficient prior
(`prior_precision=1.0`) and unit reward-noise variance. It stores structured
attempt contexts, actions, and rank-change rewards locally in
`.ccb_rank_difference_state.json`, separate from the previous binary model
state. It does not store raw transcript text or include participant-level
random effects.

This is a prototype: it recognizes sandwich choices by matching those sample
names in the transcript and enters the flow after the agent asks about weekend
plans. Replace the sample actions, context features, and transition detection
when the menu and conversation design are finalized. Nudge wording is
constrained not to invent social proof, warnings, or product claims.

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
