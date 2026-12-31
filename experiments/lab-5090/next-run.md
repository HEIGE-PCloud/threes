# Swipe-Line V1 training plan

**Launched on the 5090** with trainer revision `cbdef05`. See the [operations and recovery notes](../../ops/SWIPE.md). Use the first ten generations as a review period, then decide how long to continue based on the learning curves and cost.

The main question is how quickly self-play improves the policy. Plot **mean score without search against elapsed GPU hours** and measure the gain from Gen 0 per hour. Report median score, games under 200 moves, the fraction reaching 1,536 and 6,144, and the fraction winning at 12,288. Count actual wins alongside rates because wins are rare.

## Run settings

| Component | Starting choice |
| --- | --- |
| Network | Three-pass Swipe-Line, 268,251 parameters, BF16 dense kernels with FP32 master weights and optimizer state |
| Input | Board, next-card hint, deck counts and bonus cycle information. Mask illegal actions at the policy output |
| Initialization | Fresh weights, 96,000 updates from Transformer V1 Gen 49–68, 2,048 positions per update |
| Self-play | 8,192 concurrent games on the 5090, fixed 256 PUCT simulations per move, exploration coefficient 0.14 |
| Exploration | Mix 10% noise into the legal root prior. For the first 24 moves, sample from visit probabilities 25% of the time. Otherwise play the most visited move |
| Generation | Collect 2,069 completions. Set aside 21 whole games and admit 2,048 games to replay. Resume unfinished games after the fit |
| Replay | Keep the latest 20 groups and sample positions uniformly. Replace the oldest group each generation |
| Online fit | 48,000 updates of 2,048 positions. Carry Adam moments and age, clip global gradient norm at 1 and keep a 0.999 exponential moving average (EMA) |
| Learning rate | Use the tested 96k initialization schedule. Switch once to 0.000128 for self-play, then decay smoothly with online update count. No generation restarts |
| Validation | Evaluate EMA weights on the same 2,048 deals without search each generation. Keep deep benchmarks manual |

The verified initialization window contains **40,960 training games with 54,180,194 positions** and **420 held-out games with 556,962 positions**. Use the same training groups to seed the replay window. The archived model from the earlier offline studies was trained on a different window. It is not the starting checkpoint for this run.

### What the model learns

* Learn the root visit distribution. If an immediate win is available, use the winning action as the target.
* Keep the Quarter score losses. Weight discounted future score gain by 0.25 and final score by 0.125. Use a 0.995 discount only for the gain target.
* Weight the average auxiliary loss by 0.25. Keep all seven tile milestones from 192 through 12,288 and the 50-move survival target.

### What the search optimizes

Use the probability of reaching 1,536, 3,072, 6,144 and 12,288 with weights 1, 2, 4 and 8, divided by 15. Credit already reached milestones exactly. Use undiscounted terminal utility and no intermediate score reward in the tree. Judge gameplay by actual score.

## Why these settings

* [Experiment 29](experiment-29.json) isolated search on one Quarter checkpoint. At 256 simulations, milestone search increased mean score by 23.1% over score search on 2,048 paired deals. It reached 6,144 on 752 deals and won 23. These are historical results, not a forecast for the new initialization. [27](experiment-27.json) and [28](experiment-28.json) did not establish a better weighting.
* [25](experiment-25.json) found six passes stronger under score search, while [35](experiment-35.json) measured about 25,000 versus 16,000 moves per second for three and six passes at 256 simulations. The speed difference favors more frequent self-play updates. We do not know which depth would be stronger at equal online time under milestone search.
* [21](experiment-21.json) favored 0.000128 over 0.000064 for Quarter on rolling recorded replay. In [30](experiment-30.json), 48k at the higher rate led on greedy mean, but the search comparison was inconclusive and the training loss differed from Quarter. Keep 48k as a starting choice. A smooth online decay of `0.000128 / sqrt(1 + online_updates / 4,800,000)` is proposed. The switch from the initialization rate of 0.000016 is intentional. Track the early loss and gradient response.
* [31](experiment-31.json) and [32](experiment-32.json) provided no reason to cut the initial budget. [39](experiment-39.json) found that concentrating extra search improved move agreement. In [40](experiment-40.json) the resulting student scored 3.7% below fixed 512 after 4k policy updates and only 0.2% above fixed 256. Estimated label plus fit time was 85.6 seconds versus 46.5 seconds for fixed 256. This is one short fit. The full-game comparison was stopped before the first arm finished.

## Launch and review

1. **Before launch**, connect the existing [Swipe-Line actor](../../scripts/jax_zero/line_actor.py) to initialization, the weighted fit, validation and generation-boundary recovery. Use a fresh run directory with a pinned configuration, commit ID, manifest digest and separate seed ranges. Verify a save and restore preserves the active games, replay order, Adam age, EMA and random streams. The existing Transformer entry point assumes a different architecture and optimizer age.
2. **Generation 0** is the initialized EMA before any self-play. Save predictions and scores for the 2,048 validation deal IDs starting at 30,000,000. The archived Transformer Gen 68 scored 80,071 mean and 69,377 median on these deals without search. Compare paired differences.
3. **Generations 1–10** use the same actor settings. Update the training dashboard with greedy mean and median, milestone rates, mean loss over the last 1,000 updates, actual step rate, elapsed GPU time, replay age, disk space and latest verified Mac backup. Break out policy, score and auxiliary losses for both the fixed Gen 49–68 holdout and recent held-out games. Show self-play completion groups separately from fixed-checkpoint validation. Short games finish first and games can span several versions.
4. **Protect the run.** Save the network, EMA, optimizer, unfinished games, pending completions, observations and replay metadata at each completed boundary. Copy the required files to the Mac with checksums and verify the archive before pruning older remote copies. Preserve the original initialization window. Pause and diagnose nonfinite weights, corrupted replay or failed recovery checks.
5. **Review at Gen 10.** Compare the greedy trajectory with Gen 0 and the archived Transformer baseline. Keep Gen 0, 5 and 10 checkpoints available for a manual, no-exploration 256-simulation comparison on one common panel. Use matched-deal intervals, game length and score tails to interpret changes. Avoid automatic plateau thresholds. After ten groups, half the initial groups remain in replay. Gen 20 is the first full turnover by group count.

At the old window's average game length, about 2.7 million positions per group at 25,000 moves per second imply roughly 108 seconds of search. A 48k fit took about 58 seconds in the offline measurements. These are component estimates. Initial lane fill, compilation, replay, validation, backups and changing game lengths affect actual cycle time. Measure sustained cost after the first few generations.
