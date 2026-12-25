# Two-tower model

**Why.** This is what Hinge replaced matrix factorization with (Turkel et al., UMAP 2026). They give
three reasons: it can use profiles, it can score people with no history, and it learns "they like you
back" directly. The questions here are how many matches that is worth, and whether it helps newcomers.

## Model, as in the paper

- A **rater tower** and a **profile tower**, shared by everyone. Each has its own table of user ID
  numbers, plus the 12 displayed traits and which side the person is on. The rater tower also gets a
  flag: are you browsing, or answering a like?
- Cross layers (DCN-V2) let the inputs interact, then each tower outputs one vector.
- P(a likes b) = σ(rater(a, browsing) · profile(b)); P(b likes back) = σ(rater(b, answering) · profile(a)).
- Loss = BCE(P(like), liked) + λ · BCE(P(like) · P(likes back), matched). The second term skips likes
  nobody has answered.
- In training, some user IDs are swapped for a shared "unknown" ID, so the model learns to cope with
  profiles alone. People with no history are scored with that ID.
- Score = P(like) · P(likes back). Retrained nightly.

## What changes from our old plan

The plan had two separate predictions and random unseen people as extra "passes". The paper has
neither, and calling unseen people passes would make the chances too low. We follow the paper.

## What differs from Hinge

- Every pair in the log is used in every training step, since the market is small enough.
- Training continues from last night's numbers instead of starting over.
- Each tower also outputs one plain average (pickiness, popularity), which is still a dot product.
- The cross layers are off by default: one layer lost matches at every penalty tried.
- Answered likes count extra in the second loss, to stand in for the unanswered ones. Skipping those
  alone made likes look too rare, because here many likes never get an answer.
- The penalty is on how far a person's output is from what their profile alone gives.
- Size, penalty, λ and unknown-ID share are ours: the paper doesn't give its numbers.

## Rules

It may read displayed traits, sides, IDs and swipes. Never appeal, vibes, true chances or decisions.
Settings are chosen on seeds 100 and up. Every reported number uses seeds 0 and up.

## Tests of the claims

1. **Live matches** beside MF, one-sided MF (closest to what Hinge had before), the oracles, and the same
   model with only IDs or only profiles.
2. **Newcomers.** Hide a fifth of the people from training entirely. Compare guesses about them with
   MF's, and with the best anyone could do from profiles. Repeat in a world where the whole type is on
   the profile, because ours was calibrated to have little there.
3. **Offline vs online.** Does the model with the better offline score make more matches?

## Done when

`experiments/05_two_tower.py` answers those three at 500 and 2,000 per side, the viewer has the model
with its two guesses as the reason, README and build log are updated, all tests pass, and the page is
checked in Chrome.
