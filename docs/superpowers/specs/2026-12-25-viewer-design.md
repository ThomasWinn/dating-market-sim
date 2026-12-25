# Viewer design: watch the ranking algorithms run

Status: approved by Thomas on 2026-12-25.

## Why
See how each ranking algorithm behaves, not just its final score. It serves two people: Thomas,
learning the algorithms, and someone at a dating app company who opens it for two minutes.

It works if a viewer can answer these without reading code:
1. Where do this algorithm's likes go?
2. Who ends up with no matches?
3. Why was this person shown that person?

## What you see

    Algorithm: [Reciprocal v]  vs  [Popularity v]          Day 4 / 11   ▶ ━━━●━━━━  1x
    ┌───────────────────────────┐  ┌───────────────────────────┐
    │   blue crowd | pink crowd │  │   blue crowd | pink crowd │
    │   likes arc across        │  │   likes arc across        │
    └───────────────────────────┘  └───────────────────────────┘
    Matches so far        ....      ....
    People with no match  ....      ....
    Likes never read      ....      ....

- A 3D scene in the browser: simple figures, blue for men and pink for women, facing each other
  as two crowds. You can orbit and zoom.
- **Position means something:** the more generally appealing someone is (hidden `u`), the closer
  they stand to the middle of their crowd. Under Popularity the arcs should pile into the middle.
  Under Random they should spread out.
- A figure glows brighter as it collects matches, so people left out stay dim.
- Likes are thin arcs that fade. Matches flash. A like that dies unread falls and disappears.
- Both panels share one clock, one camera, the same people, and the same pre-drawn decisions
  (`World.DA`, `World.DB`). Any difference on screen comes from the algorithm.
- Clicking a person selects them in both panels and dims everyone else. A side card shows their
  traits, who they were shown each day and in what order, who they liked, and who liked them
  back. For each profile shown, it gives that algorithm's own reason (table below).
- One sentence under each picker says how the algorithm works.

| Algorithm | Reason shown on the card |
|---|---|
| Random | "random draw" |
| Popularity | likes that person had received by that morning |
| Elo | both people's rating percentiles that morning |
| RECON | how well each fits the other's taste, and the combined score; says so when someone hasn't liked anyone yet |
| One-sided oracle | true chance you like them |
| Reciprocal oracle | both true chances, and their product |

Exploration slots in Popularity and Elo are labelled "random exploration slot".
Gale-Shapley is left out: it shows one person a day, so its totals aren't comparable.

## Approaches considered
1. **Browser replay (picked by Thomas).** Python saves each run; the page plays it back. Can be
   shared as a link. Only saved runs can be watched.
2. **Live localhost app.** Any setting can change, but it needs a running Python server.
3. **Unreal.** Best looking, but most of the work is graphics, and viewers must download an app.

Because the saved run is plain JSON, an Unreal or live version could read the same files later.

## How it's built (my calls)
- `experiments/export_replay.py`: runs each ranker on one shared world and writes
  `viewer/data/people.json` plus one `viewer/data/<ranker>.json` per algorithm.
- `viewer/`: a static page using Three.js, no build step and no framework. Start it with
  `python -m http.server`.
- **500 people per side, 11 days, one fixed seed.** Measured: about 110,000 profile views per
  algorithm, 2 to 3 MB as JSON and under 0.3 MB compressed.
- At normal speed only a sample of like arcs is drawn, because a day has up to about 5,000
  likes. The page says so. Every match is drawn, and the counters always use every event.
- Headline numbers under each panel come from the replayed run and are labelled "one run". The
  multi-seed results stay in the README.
- Reasons are recomputed in the exporter by wrapping each ranker's `lists` call. Ranker files
  don't change.
- **A ranker that still raises `NotImplementedError` is skipped** and shown greyed out as "not
  implemented yet". It appears after its stubs are filled in and the export is rerun.
- Built on branch `viewer`. Every ranker, including Elo and RECON, is finished, so all six work
  from the start.

## Done when
- The page's final matches, no-match share and unread-like share equal `summarize()` for the
  same run, for every algorithm. This is an automated test on the exported files.
- Selecting a person shows the same daily lists as the event log for a few hand-checked people.
- With 1,000 figures per panel and two panels, it plays smoothly on the M4 Max.
- Popularity and Reciprocal look obviously different within the first few days.

## Not in this version
New attributes, real data, learned models, changing settings live, Unreal, phone layout,
hosting. New algorithms appear in the picker once they're added to `RANKERS` with a reason.

## Avoid
- Prettiness that hides the point. If an effect doesn't show where likes go, cut it.
- Implying these are real dating preferences. The page states that the people are simulated.
