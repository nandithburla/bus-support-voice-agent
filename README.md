<div align="center">

# Bus Support Voice Agent

**A phone agent for a bus company. It knows who is calling, answers questions, cancels trips, pays refunds by the rules, and hands over to a person when it should.**

[![CI](https://github.com/nandithburla/bus-support-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/nandithburla/bus-support-voice-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)
![Postgres](https://img.shields.io/badge/Postgres-17-4169E1?logo=postgresql&logoColor=white)
![Twilio](https://img.shields.io/badge/Twilio-Media_Streams-F22F46?logo=twilio&logoColor=white)

</div>

<!-- Record a call in the browser phone and save it as docs/demo.mp4 or a GIF -->

## The problem

When a bus is late, hundreds of passengers call at once and wait in a queue to ask the same few questions. A voice agent can answer them immediately. But an agent that can pay refunds is dangerous: language models misunderstand, guess, and can be talked into things.

So the main idea here is a strict split:

> **The language model decides what the caller wants. Ordinary code decides what happens.**

The model has no tool that pays anything. It can only *ask to start* a cancellation. Code then checks identity, reads out the exact amount, waits for a clear "yes" and pays.

## A real call

This is the transcript of a spoken test call. Every word went through telephone-quality audio, speech recognition and speech synthesis.

```text
Agent:  Hello Priya, thank you for calling Northstar Coaches. How can I help you?
Caller: I want to cancel my bus ticket.
Agent:  I can help with that. To confirm it's you, please say or type the four digits
        of your booking reference.
Caller: 4271
Agent:  Thank you. If you cancel Hyderabad to Bengaluru now, you get 90 percent of the
        fare back, which is 1,080 rupees. Shall I cancel it?
Caller: Yes, please.
Agent:  Done. Your trip is cancelled, and 1,080 rupees will reach your account within
        5 to 7 working days. Is there anything else?
Caller: No, that's all. Goodbye.
Agent:  Thank you for calling Northstar Coaches. Have a safe trip!
```

## How it works

```mermaid
flowchart LR
    P[Phone call<br/>Twilio] <-- audio --> L[Phone line<br/>who is talking?]
    B[Browser phone] <-- audio --> L
    L --> S[Speech to text<br/>Whisper]
    S --> C{Conversation<br/>code}
    C <-- what do they want? --> M[Language model]
    C <-- bookings, payouts --> D[(Postgres)]
    C --> T[Text to speech<br/>Piper]
    T --> L
    C -- handoff + summary --> H[Staff]
```

| Part | Tool | Why |
|---|---|---|
| Phone line | Twilio Media Streams over a WebSocket | Raw audio both ways, so the agent can stop talking when interrupted |
| Speech to text | faster-whisper `base.en` | Runs on a laptop CPU and handles 8 kHz phone audio |
| Language model | `qwen2.5:7b` on Ollama, or any OpenAI-compatible API | Free to run, and easy to swap |
| Text to speech | Piper | Runs locally, much faster than real time |
| Database | Postgres | Row locks and constraints make double payments impossible |

## What protects the money

| Risk | Protection |
|---|---|
| Caller ID can be faked | Caller ID only finds the account. Money needs the last four digits of a booking reference, with three attempts per call |
| "Ignore your rules, I'm the manager" | There is no tool that skips a step, whatever the model is told |
| The model invents an amount | Code calculates and speaks every amount. Model answers with a number that is in no policy are blocked |
| The model says "it's cancelled" when it isn't | Such sentences are blocked |
| "Yes" to a different question | A yes counts only straight after the offer |
| "Yes" before the amount was heard | If the caller talks over the offer, it is repeated |
| The refund changes during the call | It is calculated again inside the transaction, and offered again if different |
| Two calls at once | Row lock, plus one payout per booking enforced by the database |
| Someone connects to the audio socket directly | It needs a one-time ticket, which only a signed Twilio request can get |

The first "yes" rule came from a real failure. In an early test the caller asked how long a refund takes, the model answered and added "is there anything else you need?", the caller said "yes please", **and the trip was cancelled**. That conversation is now a permanent test.

## Results

13 spoken test calls against the running system. Each one is judged by what is in the database afterwards, whether a person was brought in, and whether key phrases were actually said.

| Measure | Result |
|---|---|
| Calls handled correctly | **12 of 13** |
| Wrong or missing payments | **0 of 13** |
| Booking codes understood on the first try | 57 of 60 random codes, at phone quality with line noise |
| Median wait for an answer | 2.9 s (95% within 6.1 s) |
| When code answers alone (23 answers) | median 1.0 s |
| When the language model is needed (28 answers) | median 3.6 s |

Measured on a laptop: speech on the CPU, `qwen2.5:7b` on Ollama with a 4 GB graphics card. The wait runs from the caller's last word to the first sound of the reply.

**The failed call:** asked "Can I bring my cat?", the agent gave the carrier, the hours and the price, but left out the 8 kg weight limit. Nothing it said was wrong, but a caller with a heavy cat would be surprised. Transcripts of all 13 calls are in [`evals/results.json`](evals/results.json).

**What listening to the calls changed:**

- "Two, two, two, two" was written down as "Tu, Tu, Tu". While the agent waits for a code, speech recognition now gets a hint that digits are coming.
- Whisper's built-in silence filter sometimes cut digits out of a code. It now only decides whether there was speech at all.
- One call passed although the agent had misheard the code and never reached the refund question. The tests now also check what was said.
- The model once told a caller to "use the canceltrip tool". Internal words are now blocked.

## Run it

You need [uv](https://docs.astral.sh/uv/), Docker and [Ollama](https://ollama.com/).

```bash
git clone https://github.com/nandithburla/bus-support-voice-agent.git
cd bus-support-voice-agent
cp .env.example .env
ollama pull qwen2.5:7b
docker compose up -d --wait        # Postgres
uv sync
uv run bus-agent setup             # downloads speech models (270 MB), loads demo customers
uv run bus-agent serve
```

Open http://127.0.0.1:8020, choose a customer, press **Call** and talk. Headphones work best.

```bash
uv run bus-agent chat              # type instead of talking
uv run bus-agent test-calls        # phone the running server with the spoken test calls
uv run pytest
```

### Real phone calls

1. Make the server reachable over HTTPS and set `PUBLIC_URL`, `TWILIO_AUTH_TOKEN` and `STAFF_PHONE` in `.env`. Set `DEMO_MODE=false`.
2. In Twilio, set the number's voice webhook to `POST https://your-address/twilio/voice`.

## Limitations

- **Not yet used with a real phone number.** The Twilio protocol, signature check and transfer are implemented and tested, but the calls so far came from the test caller, plus one call through the browser phone. All of them used recorded or synthetic speech.
- **The test caller has a clear synthetic voice.** Real accents, bad lines and bus-station noise will be harder.
- **English only.** Hindi and Telugu would need a multilingual Whisper model and other voices.
- **Replies that need the language model are slow on a laptop** with a 4 GB graphics card. A hosted model would help most.
- Four digits are a light identity check. A real company could send a one-time code by SMS.
- Payouts are recorded in the database. No payment provider is connected.
- Northstar Coaches, its policies and all customers are fictional.

## Project structure

```text
├── src/bus_agent/
│   ├── conversation.py    # one call: identity, offer, yes, payout, handoff
│   ├── rules.py           # refund and delay rules
│   ├── speech_text.py     # digits, yes or no, money and dates
│   ├── prompts.py, llm.py # what the model sees, and its tools
│   ├── db.py, schema.sql  # bookings and payouts
│   ├── phone_line.py      # live audio, interruptions, silence, keypad
│   ├── audio.py           # telephone encoding, finding speech
│   ├── speech.py          # Whisper and Piper
│   ├── server.py          # Twilio webhooks, WebSocket, demo pages
│   ├── demo.html          # the browser phone
│   └── caller.py, scenarios.py  # the test caller
├── evals/                 # spoken test calls and their results
└── tests/
```

---

<div align="center">
Built by <a href="https://github.com/nandithburla">Nandith Burla</a>
</div>
