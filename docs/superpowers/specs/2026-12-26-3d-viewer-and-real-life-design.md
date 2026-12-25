# 3D viewer and "real life" design

Thomas approved the list on 2026-12-26 and asked for it to be built overnight without step-by-step
approval. The calls marked (my call) are the ones to check.

## Why

The viewer should let someone who has never seen the project understand, in about a minute, how a
dating app's algorithm changes who gets matched. It's for Thomas's own learning and for showing
recruiters at dating apps.

## What gets built, in order

1. **Real life in the simulator.** New people join partway through, matches turn into a conversation
   or go quiet, and people leave.
2. **3D as the main viewer**, with the fixes agreed on after the prototype.
3. **Follow one person** across every algorithm.
4. **A one-minute guided tour.**

## Real life: the rules

All of it is off by default (`Config.life = None`), and then every run is identical to before.

| Rule | Number | Where it comes from |
|---|---|---|
| Share of people who join late | 10%, all on day 4 | guess |
| Matches where both people write | 13.5% | 21% of women and 7% of men write to a match (Tyson et al. 2016), so someone does 26.5% of the time. 51% of conversations get a reply (Zhang & Yasseri 2016) |
| Conversations that reach a phone number | 19% | Zhang & Yasseri 2016 |
| Days from match to phone number | 2 | guess |
| Swapping numbers means both leave | always | guess |
| Days in a row with no like and no match before someone gives up | 4 to 9, varies by person | guess |

- A pair is likelier to talk when each would have liked the other without being liked first. Which
  pairs talk is a guess. How many talk is set by the 13.5%.
- Every random draw is made once per pair or person, so every algorithm faces the same luck.
- When someone leaves, likes to and from them that nobody read are gone.
- One shared join day, because it's easier to watch and gives every newcomer the same number of days.

**Not in this version:** getting too busy, different schedules, standout likes, changing standards.

## The viewer

- **One page.** `viewer/` is the 3D page. The old side-by-side page moves to `viewer/classic/`
  (my call: keep it, since it's the only one that shows two algorithms at once).
- **Real life is a checkbox**, off at first (my call: the simple version is easier to learn from).
- **Who won, and why it matters:** a chart of every algorithm's result with one sentence on top. It
  opens by itself when a run ends.
- **Calmer crowd:** from far away, only hearts and towers. Partners appear as you get close. Clicking
  someone hides likes that aren't theirs.
- **Clear view:** anyone standing between the camera and the person you picked ducks down.
- **Overview:** closer camera, people drawn bigger when far away, and tags never overlap each other or
  a panel.
- **Search:** "Woman 52", "w52" or "man 7".
- **Welcome card** on the first visit: take the tour, or look around.
- **Follow one person:** their card lists their matches under every algorithm. Click one to switch.
- **Tour:** about a minute. Its people and numbers are picked from the data, never typed in by hand.

## Approaches considered

- **Two 3D worlds side by side:** hard to follow and twice the drawing. Dropped for the chart.
- **A game engine:** nicer graphics, but nobody can open it from a link. Dropped earlier.
- **Real life always on:** would change every published result. A switch keeps them valid.

## How it's checked

- Fingerprints of every ranker's run before and after must be the same with real life off.
- Everything that decides what's on screen lives in plain functions with tests. The drawing itself is
  checked by looking at it in a browser.
- An experiment runs every algorithm with real life on, over several seeds.
