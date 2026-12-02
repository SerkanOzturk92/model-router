# model-router

A capability-based router that picks the right **model, tool, agent role and
workflow** for two kinds of work, using one shared engine:

| Domain A: Software engineering | Domain B: Content production |
|---|---|
| frontend, backend, architecture, debugging, refactoring, testing, security, DevOps, game development | video editing, Shorts, video understanding, video-to-script, gameplay analysis, scriptwriting, audio, thumbnails, YouTube SEO, publishing prep |

The router does not assume one LLM can do everything. It distinguishes
**reasoning models, video-understanding models, speech-to-text, audio
processing, image generation, deterministic editing engines and automation
tools**, and routes each workflow step to the kind of system that can
actually do it.

> **LLMs decide, deterministic tools edit.** An LLM produces an edit decision
> list; FFmpeg renders it. A run report never says a video was edited unless a
> tool step wrote a non-empty media file.

## Install

```bash
pip install git+https://github.com/SerkanOzturk92/model-router
# optional extras
pip install "model-router[whisper,scenes] @ git+https://github.com/SerkanOzturk92/model-router"
```

Python 3.11+. The core has no dependencies. Media commands need `ffmpeg` and
`ffprobe` on `PATH`.

## Quick start

```bash
model-router classify "cut the dead air from this OBS recording"
model-router route speech_to_text speaker_diarization --policy cost_optimized_production --local
model-router plan long_to_shorts --duration 3600 --language tr
model-router plan raw_to_edited --set has_music subtitles
model-router doctor            # which local tools are really installed
model-router validate          # consistency check of domains, workflows and registry

# deterministic editing: plan first, render second, to a NEW file
model-router silence-edl raw.mp4 -o edl.json --min-silence 4 --keep-pad 1.5
model-router render-edl edl.json -o edited.mp4
```

Every command prints JSON, so agents can call it directly.

## How routing works

1. **Classify** the request into a domain and task category (explainable
   keyword/phrase matching, English and Turkish; `ambiguous` is set when the
   top two are close, so the caller can ask or let an LLM refine it).
2. **Route** each required capability. Every registry entry carries capability
   strengths (0..1), cost and latency classes, input limits, languages, local
   or API execution and an availability status. A **policy** weights quality,
   cost, latency, local execution and automation, and can boost capabilities.
3. **Constraints** reject entries with reasons: media longer than the entry's
   limit, wrong language, cost cap, local-only, excluded after a failure.
4. If no single entry covers every capability the job is **split** per
   capability (e.g. local Whisper for speech + pyannote for diarization).
5. **Escalation**: next fallback, then re-route without the failed entry, then
   `quality_first`, then a human.

### Policies

Shared: `balanced`, `quality_first`, `cost_optimized`, `fast`.
Content: `content_quality_first`, `creator_efficiency`,
`cost_optimized_production`, `shorts_growth`, `long_form_production`,
`automated_production`.

### Registry

The bundled registry (`model_router/data/*.toml`) lists **integration
candidates**: Claude models, a Gemini video slot, frame-sampling + vision
LLM, Whisper (faster-whisper), pyannote, Deepgram, AssemblyAI, Google STT,
FFmpeg, PySceneDetect, OpenCV, MoviePy, Remotion, Shotstack, Creatomate,
Demucs, Audacity, a TTS slot, OpenAI/Google image generation and rembg.

Nothing except the built-in helpers ships as `available`. Before relying on
an entry, check its current API, pricing, limits and licence, then mark it in
your own override file:

```toml
# registry.local.toml
[[override]]
id = "ffmpeg"
status = "available"

[[override]]
id = "deepgram"
status = "available"
max_input_duration_s = 7200
```

```bash
model-router --registry registry.local.toml plan raw_to_edited
```

A missing limit means "not verified", never "unlimited". Capability strengths
are routing weights, not benchmark results: tune them to your experience.

## Workflows

| Workflow | Steps (approval checkpoints in **bold**) |
|---|---|
| `long_to_shorts` | extract audio, transcribe, scenes, (visual analysis), find and rank moments, hooks, **select clips**, 9:16 reframe, subtitles, **render**, **metadata**, QC |
| `video_to_script` | probe, transcribe, scenes, events, timeline, narrative, intro, narration, conclusion, **assembled script**, Shorts suggestions |
| `gameplay_to_episode` | gameplay analysis, commentary (if any), dead time, story moments, narrative, **edit plan**, intro/outro, title, **description + chapters**, **thumbnail concepts** |
| `raw_to_edited` | probe, transcribe, silences, moments, **EDL**, music separation (if music), apply edits, subtitles, loudness, **export**, final QC |
| `bugfix`, `feature` | software-domain templates with code-change review checkpoints |

`WorkflowRunner` executes a plan with your step handlers. It stops at each
checkpoint (`PendingApproval`) and resumes with `approve_and_resume`, so a
human approves Shorts segments, scripts, major edit decisions, thumbnails,
final export and publishing metadata. Low-risk steps can be auto-approved by
policy.

## Agents

Eleven content roles (Video Analyst, Highlight Detector, Scriptwriter,
Storyteller, Shorts Producer, Video Editor, Subtitle Agent, Audio Engineer,
Thumbnail Designer, SEO Agent, Quality Reviewer) and eight software roles.
Each defines responsibilities, capabilities, input/output JSON schemas, a
selection policy and fallback order. A role cannot run a step outside its
capabilities unless the caller passes an explicit `Delegation`.

## Safety

- Source media is never an output path; existing renders are not replaced
  without `overwrite=True`.
- Publishing, deleting source recordings and overwriting source footage are
  `ProtectedAction`s that need a named `Authorization`. This project contains
  no upload or delete code at all.
- Unverified candidates are flagged in every routing decision.

## Quality scoring

Rubrics for Shorts and long-form videos combine measurable heuristics (hook
timing, subtitle reading speed and line length, loudness and true peak, 9:16
framing, dead-air ratio, sentence-safe start/end) with reviewer scores that
must carry evidence. Criteria without a signal are reported as missing, not
guessed. Weights are configurable (`Rubric.from_toml`, `reweighted`).

**Scores rate production craft against a rubric. They do not predict views,
retention or YouTube algorithm performance.**

## Claude Code and Antigravity

```bash
model-router export claude-code --out /path/to/project   # .claude/skills + .claude/agents
model-router export antigravity --out /path/to/project   # .agents/skills + AGENTS.md
```

Both use their documented extension points (skills with `name`/`description`
frontmatter, Claude Code subagent files, Antigravity `AGENTS.md` rules). The
generated agents call the CLI for routing instead of hard-coding models.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite covers the classifier, routing, policies, escalation, workflows,
approvals and agent limits, plus the ten multimedia scenarios (60-minute
gameplay, commentary, multiple speakers, background music, long silences, no
commentary, visual events, multiple Shorts, subtitles, narration script).
Media tests generate small synthetic clips with FFmpeg and check silence
detection, cut accuracy, 9:16 output, burned subtitles, loudness, scene
detection and that the source file's hash never changes. They are skipped when
FFmpeg is not installed.

## Layout

```
model_router/
  core/        registry, classifier, policies, router, workflow, agents, approval, quality
  domains/     software.py, content.py   (capabilities, categories, agents, workflows)
  media/       ffmpeg, edl, subtitles, highlights, transcribe
  data/        bundled candidate registry (TOML)
  integrations.py, cli.py, app.py
```

## Licence

MIT
