# Demo Script — NFL Big Data Bowl 2027

**Title:** The Combine Works, but Read It Right: Position and Body Size on Sunday
**Track:** Open Track (do not submit to Grand Prize)
**Target slot:** Kaggle Writeup → Project Media → YouTube URL
**Runtime:** ~93.6 seconds (1080p / 30 fps) · **226 spoken words**
**Voiceover:** Microsoft neural TTS, `en-US-AndrewNeural` at −5% rate (warm, clear, unhurried)
**Silent cut:** same picture, no audio, for a self-recorded voiceover
**Rule of the script:** every on-screen and spoken number is taken from `v3/writeup_for_kaggle_v3.md`. Draft slot, pick, and round are never used. No athletic comps. Coach-friendly language.

All scene lengths follow the spoken clip plus a short pad so the line is never rushed or clipped. Timecodes are from the start of the video, in America/New_York production time on 12/01/2026.

| Scene | Clock | Picture | VO (s) | Pad | Length |
|------:|-------|---------|-------:|----:|-------:|
| 1 Hook | 00:00.00–00:14.33 | Title card | 13.032 | 0.80s preroll + 0.50s tail | 14.332s |
| 2 WR speed (green) | 00:14.33–00:29.31 | Animated green scatter | 14.376 | 0.60s tail | 14.976s |
| 3 Weight catch (red) | 00:29.31–00:44.33 | Animated red residual scatter | 14.424 | 0.60s tail | 15.024s |
| 4 DL first step | 00:44.33–01:00.72 | First-step lead cards | 15.792 | 0.60s tail | 16.392s |
| 5 Discipline on nulls | 01:00.72–01:16.73 | OL live lead, then best-of-N / DB | 15.408 | 0.60s tail | 16.008s |
| 6 Takeaways + close | 01:16.73–01:33.64 | 3-point coach card + close | 16.104 | 0.80s tail | 16.904s |
| **Total** | **01:33.64** |  | **89.136** |  | **93.636s** |

Word counts: Scene 1 = 27 · Scene 2 = 38 · Scene 3 = 40 · Scene 4 = 37 · Scene 5 = 41 · Scene 6 = 43 · **Total = 226**.

---

## Scene 1 — Hook (~14.3s, 27 words)

**On screen**
- Dark navy field (`#0B132B`) with the green-to-red top accent bar.
- Kicker: `NFL BIG DATA BOWL 2027  ·  OPEN TRACK`
- Title, large: **The Combine Works, but Read It Right**
- Subtitle: **Position and Body Size on Sunday**
- Four position pills fade in: WR · DL · OL · DB
- Lower line: `10 Hz Combine tracking linked to regular-season game tracking`

**Voiceover**
> Scouts still argue whether the Combine matters on Sunday. We linked ten-hertz Combine tracking directly to regular-season game tracking — receivers, defensive line, offensive line, and defensive backs.

Title is on screen for 0.80s before the first word, so the hook can land.

---

## Scene 2 — WR speed carries over, GREEN (~15.0s, 38 words)

**On screen**
- Scene label: `Wide receivers  ·  Figure 1`
- Emerald badge: **+0.67 mph on Sunday per Combine mph**
- Sub-badge (writeup Table 1 / §1): `ρ +0.58   ·   n = 62   ·   holds in all 3 draft classes & out of sample`
- Live animated green scatter: Combine 40 top speed (x) → Sunday deep-route speed (y). Dots appear, then the trend line and soft band draw on. Anonymous n = 62 sample only; no names or IDs.
- Class pills: `2023  +0.49 (n 23)` · `2024  +0.76 (n 23)` · `2025  +0.60 (n 16)`
- Chip: `Held-out R² +0.190`
- Lower third: `Tracked 40 top speed  →  Sunday deep-route speed`

**Voiceover**
> For receivers, tracked forty top speed carries straight to Sunday deep-route speed: plus point six seven miles an hour for every Combine mile an hour. Sixty-two players. It holds in all three draft classes, and out of sample.

---

## Scene 3 — The weight catch, RED (~15.0s, 40 words)

**On screen**
- Scene label: `Wide receivers  ·  Figure 3`
- Red badge: **−0.20 mph per extra 10 lb**
- Sub-badge: `same 40 top speed and height   ·   same direction in all 3 classes`
- Live animated red added-variable scatter: weight residual (x) → Sunday speed residual (y). Dots, then the downward red trend.
- Punch line, large: **Same 40 time at a different weight is not the same Sunday receiver.**
- Lower third: `Holding 40 speed and height equal`

**Voiceover**
> But here's the catch. Holding forty speed and height equal, every extra ten pounds still costs two-tenths of a mile an hour on Sunday deep routes — in all three classes. Same forty time, different weight: not the same Sunday receiver.

---

## Scene 4 — DL mirrors WR on the first step (~16.4s, 37 words)

**On screen**
- Scene label: `Defensive line  ·  strongest cross-position lead`
- Green hero card: **ρ +0.40** — `10-yard split → first-second pass-rush speed` — `n = 72` — `q = 0.10, not confirmed`
- Twin pills: `Edge  +0.48` · `Interior  +0.47` (positive in both roles and in every class)
- Red card: **ρ −0.31** — `Heavier linemen still lose first-step speed at the same 10-yard split`
- Footer cue: `Our strongest cross-position lead  ·  a live lead, not a closed case`

Frame this honestly: it is the best lead from the 12/2026 follow-up (positive in every class and role; held-out R² +0.059 in every fold), and it is **not confirmed** (q = 0.10).

**Voiceover**
> Defensive linemen show the same pattern on the first step. The ten-yard split tracks first-second pass-rush speed — seventy-two linemen, both edge and interior. Heavier linemen still lose a step at the same split. Our strongest cross-position lead.

---

## Scene 5 — Discipline on the nulls: OL, DB, and best-of-N (~16.0s, 41 words)

**On screen, two beats**

*Beat A (~first 7.5s) — Figure 5, offensive line*
- Scene label: `Offensive line  ·  Figure 5  ·  live lead`
- Three class cards for 5-yard slide-drill peak acceleration vs pressures allowed:
  - `2023   ρ −0.43   n = 23`
  - `2024   ρ −0.76   n = 23`
  - `2025   ρ +0.04   n = 20` (grey; absent in this class)
- Caption: `The one OL drill that clears every check — strong in 2023 and 2024, absent in 2025. Re-test on 2026 rookies.`
- Size-adjusted overall (all 3 classes): `ρ −0.50, n = 66`

*Beat B (~remaining 8.5s) — Figure 6, defensive backs, and best-of-N*
- Big stamp: **NOT DETECTED (low power)**
- `Defensive backs: 8 tests, n ≈ 62. No drill link detected. MDE ρ 0.37.`
- `Receiver yards per route: NOT DETECTED (low power), MDE 0.34.`
- `67 tests → 9 with p < 0.05 (chance would give about 3) → only 2 survive the best-of-N check:`
  - Receiver speed → Sunday Speed
  - OL slide-drill peak acceleration
- Lower third: `We report the minimum detectable effect. We do not chase noise.`

**Voiceover**
> Where samples are smaller — the offensive line, the secondary — or drills are noisy, we don't chase the noise. We report not detected, low power, with the smallest effect the sample could reliably see. Only two links beat a best-of-N luck check.

---

## Scene 6 — How coaches and front offices use it (~16.9s, 43 words)

**On screen**
- Scene label: `How to use it`
- Three takeaway cards, staggered in:

  1. **SCOUTS** — Grade receiver deep speed from tracked 40 top speed, not the NGS score. Shade heavier receivers below their 40, and heavier linemen below their 10-yard split.

  2. **GMs** — Pay for deep speed as a vertical-threat skill, not a forecast of yards per route. Re-test the DL first-step lead and the OL slide drill on 2026 rookies.

  3. **COACHES** — Match deep-route roles and pass-rush deployment to size-adjusted speed and first-step burst. Heavier players lose a step in games relative to their Combine times.

- Close, large: **The Combine works — read it through position and body size**
- URL, large enough to type: `kaggle.com/code/kevinpolymath/read-the-combine-through-body-size`
- Footer: `NFL Big Data Bowl 2027  ·  Open Track  ·  Data: competition files (CC BY-NC 4.0)`

**Voiceover**
> Three takeaways. Grade deep speed from the tracked forty, and shade heavier players below their times. Pay for a vertical threat, not yards per route. Re-test the line leads on the next class. The Combine works — read it through position and body size.

The Kaggle URL stays on screen; it is not read aloud.

---

## Production notes

- Picture: 1920×1080, 30 fps, H.264 `yuv420p`, AAC 128 kb/s, target file under 20 MB.
- Palette: navy `#0B132B`, emerald `#22C55E` / `#4ADE80` for positive translation, red `#EF4444` / `#F87171` for the weight catch, white typography, green-to-red top bar — the same system as `v3/social_thumbnail_v3.png`.
- Render script: `v3/make_demo_video.py`.
- Outputs: `v3/bdb2027_demo_video.mp4` and `v3/bdb2027_demo_video_silent.mp4`.
- Do not commit large `.mp4` files to git; upload them to Drive. Do not push to Kaggle. Do not include raw competition data or per-player files.
