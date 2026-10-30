# llmcmd for Siri

A small menu bar app that lets you talk to llmcmd through Siri on macOS:

> “Hey Siri, ask llmcmd about yoyo” → *“What do you want to ask?”* → “why does the build fail?”
> → Siri reads out your own model's answer.

Siri only handles the voice. The answer comes from the model llmcmd uses: Ollama on this Mac, or
vLLM / Ollama on another machine (`--server`, `--backend vllm`). Nothing goes to Apple's or anyone
else's model.

## What you can say

| Say | What happens |
|---|---|
| “Ask llmcmd” · “Ask llmcmd about *project*” | Siri asks for your question, llmcmd answers it in that project. Follow-up questions within 15 minutes continue the conversation. |
| “llmcmd plan status” | Where the project's plan stands: steps done, the step in progress. Instant, no model needed. |
| “Continue the plan in llmcmd” | Carries on with the unfinished plan. Long work goes on in the background, and a notification tells you when it's done. |
| “Stop llmcmd” | Stops what it is doing for Siri. The plan is saved and can be continued. |
| “New llmcmd conversation” | The next question starts fresh. |

If an answer takes longer than Siri's wait (25 seconds by default), Siri says so and you get the
answer as a notification. The menu bar window always shows the last answer in full.

The actions also appear in the **Shortcuts** app, so you can use them in your own shortcuts, from
Spotlight, or on a key.

## Safety

Nobody can approve an action by voice, and Siri can mishear. So by default a voice request may only
**read and search**: changing files and running commands is refused, and the model says what it would
have done. The menu can loosen this to “do what I approved before” (what you approved in the llmcmd
window for that project) or “do anything”.

## Install

You need **Xcode** (from the App Store) and **llmcmd itself** installed, with Python 3.10 or newer
(from python.org or Homebrew; Apple's own `python3` is older), e.g.:

```bash
cd ~/devel/llmcmd
python3 -m venv .venv && .venv/bin/pip install -e .
mkdir -p ~/.local/bin && ln -sf ~/devel/llmcmd/.venv/bin/llmcmd ~/.local/bin/llmcmd
```

Then build and install the app:

```bash
cd ~/devel/llmcmd/mac
./build.sh
```

It lands in `~/Applications/llmcmd.app` and starts. Or open `LlmcmdSiri.xcodeproj` in Xcode and
press Run.

Then click the **waveform icon** in the menu bar:

1. **Add project folders.** The name you give each is what you say to Siri. The ★ marks the default
   project, used when you don't name one.
2. Check the **llmcmd path**. It is found automatically in `~/.local/bin`, `/opt/homebrew/bin` or
   `/usr/local/bin`.
3. Optional: **extra options** for every request, e.g. `--server gpu` or `-m qwen3.8:27b-mlx`.
   Without them, llmcmd uses your last model and your hosts file's defaults.
4. Press **Test**.

Allow notifications when macOS asks. Siri must be on (System Settings › Apple Intelligence & Siri).

To start the app at login: System Settings › General › Login Items › add llmcmd.

## Troubleshooting

- **Siri doesn't know the phrases.** Open the app once after installing. If it still doesn't work,
  run `./build.sh` again, or log out and in. The phrases show in the Shortcuts app under llmcmd.
- **Siri hears something else than “llmcmd”.** The app also registers “LLM command” as a name; try “Ask L L M command”. Or make your own shortcut in the Shortcuts app with the Ask llmcmd action, named something easy to say.
- **“llmcmd couldn't answer …”**: llmcmd's own messages (starting Ollama, errors) are in
  `~/Library/Logs/llmcmd-siri.log`. Try the same in Terminal:
  `llmcmd --voice -r ~/devel/yoyo "what is this project?"`
- **Signing**: `build.sh` signs the app to run on this Mac only. To sign with your Apple ID, set
  your team in Xcode (target LlmcmdSiri › Signing & Capabilities), or run
  `SIGN="Apple Development" ./build.sh`.

## How it works

The app tells macOS about its actions with Apple's **App Intents**, and Siri matches what you say to
them. Each action runs the llmcmd command line program in voice mode:

```
llmcmd --voice --json -r <project> [options] -- "<question>"
llmcmd --plan-status --json -r <project>
llmcmd --voice --json --resume -r <project>
```

and reads back one JSON line: `answer` (full text), `spoken` (short, plain text for Siri), `plan`,
`changed_files`, `ok` / `error`. The same commands work from any other tool or script.

| File | |
|---|---|
| `LlmcmdSiri/Intents.swift` | the Siri actions, the project entity, the phrases |
| `LlmcmdSiri/Runner.swift` | runs llmcmd, reads its JSON, waits or hands over to a notification |
| `LlmcmdSiri/Prefs.swift` | settings (projects, llmcmd path, voice permissions, options) |
| `LlmcmdSiri/LlmcmdSiriApp.swift` | the menu bar window |
| `Info.plist` | other names Siri accepts for the app |
| `build.sh` | build, install, register, start |
