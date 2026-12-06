# Model Prompts & 4 Universal Coding Agent Prompts

**English** | [中文](PROMPTS.md)

Section 1–3 record the actual generation prompts used for video, lookbook stills, and music. Section 4 contains the **4 universal Coding Agent workflow prompts** (synced with the full write-up) that you can copy straight into Claude Code, Antigravity, Cursor, or Codex to reverse-engineer any motion-heavy video.

---

## 1. Seedance 2.5 · Uniform 360° Turntable Spin (1 Clip per Look)

Settings: **First + Last Frame mode** with the **exact same lookbook still** in both slots (so one full 360° rotation closes seamlessly). Aspect ratio `9:16`. Gate at `480p` / `5s` first, matte and test in the rendered background for frame skips, then upgrade approved looks to `4K`.

**Quick web prompt (minimal version)**:

```text
Pure white seamless studio, fixed camera, no zoom or shake. The model keeps the exact standing pose and rotates smoothly clockwise 360 degrees in place for one complete turn, looping seamlessly back to the start frame, with stable fabric details and facial features.
```

**Production prompt used in this project (English translation of the Chinese prompt sent to Jimeng Seedance 2.5)**:

```text
Pure seamless #FFFFFF high-key commercial fashion studio 360-degree turntable showcase. Strictly locked eye-level static camera, zero zoom, zero pan, zero framing drift. The centered model maintains the exact standing pose, hand placement, relaxed expression, height proportion, and full outfit ({outfit_description}) from the start/end frame, standing on an invisible constant-speed turntable. Starting from 0° front view, she rotates smoothly clockwise in place at a steady uniform speed through one full 360° turn—showing front, left profile, clean 180° back view (coherent back garment & hair structure), right profile—and seamlessly returns to the exact 0° start frame. Keep the central vertical axis straight with zero lateral sway, zero vertical bounce, no stepping, no pose change, no flickering shoes/socks, pure bright #FFFFFF background with zero shadow shift, no text or watermarks.
```

`{outfit_description}` across the 4 looks:

| Look | Outfit |
|---|---|
| L1 | Burnt-orange knit cardigan, blush vest, mint-green turtleneck, mint-green mid-calf socks, pink Mary Jane flats |
| L2 | Light-blue denim jacket, bright red zip hoodie, printed white tee, wide-leg denim culottes, red canvas sneakers |
| L3 | Lemon-yellow cable-knit short-sleeve top, powder-blue neckerchief, light-blue shirt tied at waist, dark-brown shorts, dark-brown socks, powder-blue rain boots |
| L4 | Sky-blue nylon shell jacket, brown inner collar, dark-green shirt & tie, brown tweed pleated mini-skirt, blush fluffy heeled sandals |

Key rule: **never write speed ramps, whip-spins, or freeze-frames into the video prompt.** Use the video model strictly as a 360° capture rig; `scripts/render.py` handles all speed curves via angle-table lookup. Even if the model stalls near 0° for several frames, `scripts/calibrate.py` measures true per-frame yaw.

---

## 2. 4K Lookbook Stills · 4-Reference Decoupling (L3 Example)

First verify healthy arm/body proportions on a standalone height baseline photo, then feed 4 separate references so each controls exactly one attribute:

| Reference Image | Controls |
|---|---|
| Image 1: Isolated outfit flatlay/cutout | Garments, colors, textures, socks & footwear |
| Image 2: Blender white mannequin pose | Standing stance, head tilt, hand/foot placement |
| Image 3: Full-body height baseline | Body proportions, arm fullness, vertical framing |
| Image 4: Close-up face reference | Facial identity & hairstyle |

```text
Ultra high-key bright commercial fashion lookbook full-body studio photograph on a pure seamless #FFFFFF snow-white studio background, strong overhead softbox and bright floor bounce lighting so skin, arms, hands, thighs, and knees are luminous porcelain-bright with almost zero shadows. Strict 4-reference fusion: (1) Identity & Hair: exact same 22-year-old East Asian woman from attached image 3 and attached image 4 (exact face, layered dark-brown collarbone wolf-cut bob hair, relaxed lively subtle playful half-smirk, zero stiff smile); (2) Body Proportions: strictly follow the healthy, natural, well-proportioned realistic arms, wrists, full-sized hands, and straight legs of attached image 3 (NEVER overly skinny arms or hands); (3) Pose: strictly follow the exact standing pose, head tilt, arm angles, hand placement at hips/waist, and staggered front/back foot stance of the 3D mannequin in attached image 2 (do NOT render gray clay surface — render a real live woman); (4) Outfit & Footwear: dress her 100% faithfully in every exact garment, color, texture, socks, and rain boots from attached image 1 (lemon-yellow cable-knit short-sleeve top with tiny chest pin, powder sky-blue triangular neck scarf, light-blue chambray shirt tied around waist with long draping sleeves, dark brown mini shorts, dark brown ribbed knee socks, matte powder sky-blue rain boots with front badges). Clean centered full-body vertical framing matching attached image 3, crisp magazine quality, zero text.
```

Never feed a raw screenshot of someone else's body from the reference video—the model will paste the face awkwardly and drift toward the original actor's body shape.

---

## 3. Lyria 3.5 · Original 108 BPM Runway Beat

```text
Instrumental only, no vocals, no electronic synths, no EDM risers, no lush pads, no dreamy reverb, no soft lo-fi, no neo-soul, no sound effects.
An ultra-tight, compact, razor-sharp high-fashion Paris runway editorial instrumental at strictly 108 BPM in E-flat minor, 4/4 time (exact straight 16th-note grid, zero swing, zero laid-back feel). Dead-dry close-mic live studio mix with knife-edge transients and punchy stop-start rhythmic cuts:
- Aggressive, punchy PICKED electric bass guitar (crisp pick attack, clipped short staccato notes, tight punchy low end — NOT soft, NOT mellow).
- Razor-short choppy palm-muted clean electric guitar rhythmic stabs (dead-dry percussive staccato hits, never sustained or ringing out).
- Ultra-tight, punchy close-mic dry acoustic kick drum, razor-crisp tight dry snare/rimshot, and sharp crisp handclaps/finger snaps on beats 2 and 4. Zero cymbal wash, zero reverb tail.

[0:00 - 0:02] Cold Minimal Countdown (1 bar): Tense, ultra-tight muted dry rimshot clicks and clipped low staccato picked bass pulses only, cutting to a sharp dead-stop micro-silence right before 0:02.
[0:02 - 0:04] Bar 1 — Hard Unison Drop: Instant zero-riser SLAM right on Beat 1! Punchy picked bass, choppy staccato muted guitar stab, and tight dry kick hit together in razor-sharp unison, launching a compact, driving, stop-start runway groove with crisp clap-snaps on beats 2 and 4.
[0:04 - 0:07] Bar 2 — Sharp Cut 2: Hard unison bass + muted guitar + kick stab right on Beat 1, razor-tight choppy 16th-note staccato pocket, crisp snap accents, sharp syncopated pickup into Bar 3.
[0:07 - 0:09] Bar 3 — Sharp Cut 3: Instant punchy step-up bass + choppy guitar unison stab right on Beat 1, compact high-tension runway stride, zero looseness.
[0:09 - 0:12] Bar 4 — Sharp Cut 4: Authoritative hard unison stab on Beat 1, razor-tight staccato bass and muted guitar locking cleanly to a crisp dry cutoff on Beat 4.
[0:12 - 0:30] Escalated Tight Runway Sequence: Repeat the tight stop-start countdown into an even punchier, sharper, more percussive 4-bar staccato picked-bass and choppy muted-guitar groove with unmistakable hard unison Beat-1 hits every single bar (every 2.22 seconds), ending on a razor-clean dead stop.
```

---

## 4. The 4 Universal Coding Agent Prompts

### Prompt 1 · Split Deterministic vs. Probabilistic Work Before Writing Any Code

```text
I want to recreate this reference video [insert local video path]. Do NOT write code or call any image/video models yet. Let's align on the architecture first:
1. Split deterministic vs. probabilistic work: divide the frame into "geometry / typography / beat timing" and "real subject / motion / fabric & studio lighting." List every deterministic task that must be controlled strictly by code, every probabilistic task left to generative AI, and how we will lock down AI quality.
2. Find the visual trick: determine whether transitions, wipes, occlusions, or color changes can be driven directly by a code-rendered layer as a Track Matte / compositing mask instead of manual rotoscoping or forcing a video model to guess.
3. Call out failure modes upfront: list the 3 likeliest places this recreation will break (e.g., subject identity drift, speed-ramp distortion, garbled text, or seam artifacts) and how to verify each cheaply before spending real credits.
4. Draft a gated plan: lay out steps from "0-credit proof → low-res end-to-end test → 4K upgrade." Show me the plan first so we can evaluate feasibility together.
```

### Prompt 2 · Strip Out Code-Controlled Motion Graphics & Reverse-Engineer Frame by Frame

```text
I want to isolate the geometric, graphic, or typographic motion elements from this reference video and redraw them purely in code at our target resolution and frame rate (e.g., 4K 60fps). Do NOT eyeball an approximate animation. Follow 4 steps:
1. Separate subject from graphics: extract every frame at native fps and mask out the foreground subject (person / product / prop) to isolate the motion-graphic layers.
2. Measure trajectories frame by frame: track each element's position, rotation, scale, timing, and z-order across all frames. Export structured blueprint data noting constant-velocity segments, acceleration peaks, and fit error.
3. Verify matte linkage: check whether wipes, occlusions, or color reveals can directly reuse the code layer's alpha channel as a Track Matte rather than approximating masks by hand.
4. Side-by-side QA: after rendering, export a split-screen "original vs. code-only graphics layer" comparison video for visual sign-off.
```

### Prompt 3 · 4 Budget & Quality Gates for the AI Subject Layer

```text
Before generating any AI subject assets (person / product / motion), enforce these 4 gates. Never skip ahead or spend video credits without my sign-off on the previous gate:
1. 0-credit placeholder gate: render a simple 3D white mannequin or solid proxy along the extracted trajectory to verify scale, timing, and matte alignment with zero artifacts before generating real subject stills.
2. Decoupled reference gate: split subject inputs for image generation (identity/appearance, body or size baseline, isolated props/garments, and pose framing separately). Never feed a raw reference screenshot containing someone else's body or clutter. Lock lighting, perspective, and proportions across all looks before touching video models.
3. Low-res draft budget gate: run the lowest-res short preview (e.g., 480p) first. Matte and composite it into the code background to verify clean motion and zero frame skips, then give me an exact credit/cost quote for approval before upgrading to 1080p or 4K.
4. Capture uniform base motion, retime in code: never ask the video model to execute complex speed ramps or beat hits in the prompt. Capture steady, uniform, loopable base motion, then matte, stabilize, calibrate, and resample it in code against the timing blueprint.
```

### Prompt 4 · Turn "Something Looks Off" Into Measurable Data Before Re-Rendering

```text
Watching the full-screen render in slow motion, at [exact timestamp or area, e.g., transition seam / subject edge / prop color] it feels [specific perception: stuttery / ghosted / dirty edges / blending into the background].
Do NOT re-render the full video yet. Diagnose and fix in 4 steps:
1. Quantify the root cause: extract only the problem frames or local pixel patch. Turn my perception into measurable numbers (e.g., frames early/late, proportion ratio, RGB drift, or CIE Lab lightness delta) and state whether the bug lives in source footage, trajectory noise, sampling logic, or color grading.
2. Surgical fix: modify only the broken region or frame range, keep passing sections untouched, and log old vs. new parameters.
3. Local crop verification: before running a full high-res render, show me a side-by-side zoomed crop comparing before vs. after.
4. Export check: verify constant frame rate, proper color-space tags (e.g., BT.709), and zero unexpected color cast before final muxing.
```
