# Threes experiment lab

**Archived.** The 5090 completed 39 offline studies. Experiment 41 stopped at 994 of 5,120 games, before the first comparison was complete. Experiments 42 and 43 were canceled before launch. The worker and its deployed queue have been removed. The files in this directory record the original studies and reproduction instructions. Only aggregate measurements belong in Git.

The [Swipe-Line V1 run](next-run.md) uses a separate [trainer and dashboard](../../ops/SWIPE.md). The archived job queue stays disabled.

## Findings

* [01, inference](experiment-01.json) and [02, search](experiment-02.json). On the Gen 40 panel the exact implementation increased inference throughput by 17.2% and full 256-simulation search throughput by 14.3%. Policy, value and root visit counts matched on the tested inputs. The fastest fused inference path changed 124 of 8,192 greedy actions.
* Adaptive search used 64 simulations everywhere and continued a quarter of the positions to 256. With the optimized network this delivered 2.30× baseline throughput and changed 233 decisions. Of the 8,192 visit distributions, 6,783 changed. The control selecting boards at random changed 319 decisions. Measure full games before inferring anything about strength.
* [03, target screen](experiment-03.json). Restore the Gen 40 optimizer, weights and EMA for each fit. Sample the same 7,967,820 training positions from Gen 41–43, with paired augmentations, and evaluate the EMA with zero search. All variants retain the same outcome targets. For normalized visits p and frozen Gen 40 probabilities q, correction renormalizes p × clip(p / max(q, 1e-6), 0.5, 2). This amplifies actions whose visit share exceeds the prior. The correction gave the best 12k result and required 7.3 extra seconds to compute frozen probabilities including compilation, plus 0.2 seconds to prepare targets. Training alone took about 29 seconds per arm.
* [04, independent games](experiment-04.json). On 16,384 disjoint game seeds, the corrected model averaged 72,264 and the control averaged 68,304. The paired difference was +3,960 with a 95% interval of +2,623 to +5,298. The gains from simply raising visits to 1.5 or 2 were inconclusive. Control and correction had nearly identical held-out loss against the original visits (3.1215 and 3.1221). A stronger greedy policy may or may not yield better self-play with search.

* [05, second training seed](experiment-05.json). On 8,192 new deals, correction raised the mean by 6.3% at 12k updates and 8.4% at 48k. The 12k corrected checkpoint also beat the 48k standard checkpoint by 3,157 points (paired 95% interval +1,290 to +5,023). Training plus target preparation took about 34 s versus 118 s, excluding common setup, evaluation and replay generation. This comparison alone cannot establish an end-to-end training speedup.

The 48k corrected policy reached 12,288 without search on game 737000067 in 2,031 moves, scoring 1,601,682. This lone win cannot establish a reliable win rate. After capping every score at 177,147, the 48k paired gain was still +4,326 points (+2,836 to +5,816). The corresponding uncapped gain was +5,702. Both the cross-budget and capped checks are exploratory.

Reproduce the [additional paired comparisons](contrasts-05.json) with `python -m scripts.jax_zero.lab_contrasts results/repeat`. The interval for the change in the correction's advantage from 12k to 48k spans zero. A larger gain at 48k in this run is insufficient to establish that the benefit grows with more updates.

Paired intervals use the mean of per-game score differences ± 1.96 sample standard errors. They measure variation over games conditional on two fixed policies. Screening several methods can select a lucky result. A separate set of deals tests that effect, while another fit tests sensitivity to training randomness. All of these trials share the same source replay.

## Queue and decision criteria

The [queue](queue.json) runs one experiment at a time. The first repeats the correction with a different sampling seed at 12k and 48k updates. The next two fit five architectures from scratch on identical minibatches per seed. They compare mean score on 4,096 paired games at 6k, 12k and 24k updates, plus the first 1k checkpoint reaching the control's 12k training time. If a model finishes all updates short of the target, include the last checkpoint when it is within 5% of the time budget. Times count synchronized training after a discarded warmup, excluding evaluation and compilation. A faster arm can do more updates. Check the actual timing gap and both seeds.

| Architecture | Parameters | Rationale |
| --- | ---: | --- |
| Standard Transformer | 268,126 | Four pre-LayerNorm blocks, width 96, four heads, relative offsets and 17 tokens |
| Swipe lines | 268,251 | Shared row and column MLPs exchange information through cells in three passes |
| [SwiGLU](https://arxiv.org/abs/2002.05202) | 265,214 | Use a learned multiplicative gate and reduce hidden width from 136 to 88 |
| [RMSNorm](https://arxiv.org/abs/1910.07467) | 267,262 | Remove centering and the learned offset from normalization |
| Both changes | 264,350 | Test interaction of gating and normalization |

The line network reads four cells in swipe order. Reversing or rotating the board just permutes the shared views. It has no simulated moves or handcrafted merge rules. The aim is to use [symmetry and weight sharing](https://proceedings.mlr.press/v48/cohenc16.html) to learn from fewer examples. The architecture comparison measures early learning. A win here still needs longer training and evaluation with search.

### Early learning across two training seeds

The [first paired comparison](swipe-lines-06.json) showed an early lead for swipe lines. Both policies started from scratch on frozen replay. These are the first two arms of a five-model screen.

| Updates | Transformer mean | Swipe lines mean | Transformer time | Swipe lines time |
| ---: | ---: | ---: | ---: | ---: |
| 6,000 | 1,043 | 4,399 | 14.6 s | 7.2 s |
| 12,000 | 1,467 | 14,936 | 29.2 s | 14.3 s |
| 24,000 | 4,394 | 27,508 | 58.6 s | 28.7 s |

The 24k swipe-line model finished just under the Transformer's 12k budget. We added the 5% tolerance after observing this speed, using the original saved per-game arrays with `python -m scripts.jax_zero.lab_contrasts results/architecture --timing`. At equal updates the 24k paired difference was +23,114 points (95% interval +22,370 to +23,858). The near-time comparison was +26,042 points (+25,307 to +26,777). These intervals only cover randomness across the 4,096 evaluation deals.

In [06](experiment-06.json) and [07](experiment-07.json), only swipe lines beat the Transformer at 24k on both seeds. The second seed averaged 25,278 versus 2,863 at 24k (+22,415 points, paired 95% interval +21,690 to +23,140). This took 28.8 s versus 58.6 s. At similar time the second seed led by 24,112 points (+23,391 to +24,832). RMSNorm also beat the 12k control twice on time, but used 13k updates both times. At equal 24k updates RMSNorm, SwiGLU and their combination all changed from negative to positive between runs. The large performance differences are specific to scratch learning from this frozen replay. These comparisons do not isolate which component of swipe lines explains the gains.

### Longer training

[Experiment 08](experiment-08.json) tested a third seed for 96k updates. The swipe-line policy averaged 32,239 after 115.1 s against the Transformer's 7,233 after 234.8 s, a paired gain of 25,006 points (95% interval +24,093 to +25,919). At similar time the Transformer averaged 4,510 at 48k after 117.1 s. The swipe-line model reached 1,536 on 934 of 4,096 deals, compared with 11 for the Transformer at 96k. Neither model reached 6,144.

The extra 48k updates for swipe lines added 900 points on the same deals (exploratory paired interval −332 to +2,132). Agreement with search fell slightly from 75.27% to 75.12% and held-out gain loss increased from 1.300 to 1.334. More updates on a small frozen replay may be yielding diminishing returns. This leaves open how well either architecture would learn online with fresh data.

### Combining the two findings

Experiment 09 tests whether correction transfers from a mature Transformer to swipe lines trained from scratch. Both arms start with the same random weights and fresh Adam state. Both use the offline learning-rate schedule, batches and symmetries. The corrected arm uses Gen 40 Transformer probabilities as a frozen reference. Its primary outcome is the difference in mean score after 96k updates on 4,096 fresh paired games with no search. The 24k and 48k checkpoints describe early learning. Compare target preparation time in addition to training time. In particular, the prior is a proxy for the policy that generated the replay and differs from the student.

Experiment 10 isolates the role of score supervision in the late slowdown. Train two matched swipe-line students with unmodified visits. The challenger scales the two score losses by 0.25 while leaving policy, survival and tile losses unchanged. Measure mean score at 96k on 4,096 new paired games. Report the original held-out loss weights for both arms. Better greedy play could come at the cost of a weaker value function, so a gain would need a separate search comparison.

In [09](experiment-09.json) the estimated gain from correction on swipe lines was +557 (95% interval −839 to +1,954). In [10](experiment-10.json) the quarter-weight model averaged 71,799 versus 31,849 in nearly identical training time (114.7 s versus 114.4 s). The paired gain was +39,950 (+37,846 to +42,054).

| Loss coefficient | Full | Quarter |
| --- | ---: | ---: |
| Search visits | 1 | 1 |
| Discounted score gain | 1 | 0.25 |
| Final score | 0.5 | 0.125 |
| Survival and tile outcomes | 0.25 | 0.25 |

Both score losses improved on held-out games even with less emphasis during training. For example, discounted gain loss rose from 1.280 to 1.335 between 24k and 96k in the control, while the quarter model went from 1.263 to 1.264. Agreement with the most visited action at 96k increased from 74.8% to 78.9%. This pattern is consistent with fitting the idiosyncrasies of individual games. These measurements cannot establish the mechanism or identify the optimal coefficient.

[11](experiment-11.json) retested the same weights on 1,024 new paired deals without exploration. With 32 simulations the quarter model averaged 116,466 versus 50,416 (+66,049, 95% interval +59,146 to +72,952). The median rose from 30,021 to 85,004. Games ending before 200 moves fell from 34 to 9 and games reaching 3,072 rose from 51 to 320. Correction beat its own control by +7,131 (+2,858 to +11,404). These are two separate training seeds, each with its own matched control.

The [paired score checks](contrasts-10-11.json) show that the differences extend beyond a few high-scoring games. On 4,096 deals without search the quarter model scored higher on 3,061 and lasted 213 moves longer on average. At 32 simulations it scored higher on 754 of 1,024 deals, tied once and lasted 255 moves longer (95% interval +230 to +280). Even after capping both scores at 177,147, the 32-simulation advantage was +45,740 (+41,202 to +50,279). Reproduce with `python -m scripts.jax_zero.lab_contrasts results --quarter` using the private per-game arrays.

### Scaling to changing replay

Experiments 12 and 13 require the saved training and holdout games from Gen 25–48. Reserve 65,536 evaluation positions from the 84 holdout games in Gen 45–48. All training windows exclude all holdout games. Each study uses a different set of 4,096 paired deals with zero search.

* 12 crosses full and quarter weights with 3 versus 20 generations from a common initialization. Compare 96k updates. The broader sample includes older games, so the change combines diversity with a change in teacher quality.
* 13 restores the same 96k quarter-weight checkpoint, Adam moments and EMA in all three arms. Keep the initial 20 generations fixed or replace one generation after every 48k updates, starting with Gen 45 before the first update. Also test a fourfold learning-rate increase on the changing data. Compare the endpoint after 192k more updates with the common start and the fixed-data control. Inspect intermediate evaluations for regressions.

These are recorded Transformer games. Improvements on this sequence show adaptation to changing data. Only self-play by the new model can test whether its own searches produce increasingly useful training targets.

[12, replay comparison](experiment-12.json) used 4,096 new paired deals. Training time for the four fits was between 115.1 and 115.6 seconds each. All numbers below refer to 96k updates without search.

| Training games | Score weight | Mean | Median | Ended before 200 moves | Reached 3,072 | Search agreement | Held-out gain loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6,144 | 1 | 30,050 | 24,004 | 247 | 26 | 74.85% | 1.2245 |
| 6,144 | ¼ | 71,536 | 67,206 | 66 | 486 | 78.72% | 1.1827 |
| 40,960 | 1 | 55,881 | 31,658 | 108 | 252 | 77.85% | 1.1717 |
| 40,960 | ¼ | 75,907 | 68,906 | 58 | 555 | 79.19% | 1.1732 |

The [paired interaction](contrasts-12.json) shows that quarter weight added 41,486 points on the small window and 20,026 on the larger one. Its advantage shrank by 21,460 points (paired 95% interval 18,182 to 24,738). Expanding replay helped both, especially the full-weight model. At 20 generations the quarter model agreed more often with the search move, while its held-out score losses were slightly higher. The effect on game scores and the effect on prediction losses can diverge. The aggregate intervals only cover variation over deals for this set of fits. Reproduce with `python -m scripts.jax_zero.lab_contrasts results/window --window`.

[13, changing replay](experiment-13.json) started each fit at a mean of 77,182. The table shows mean scores on the same 4,096 fresh deals without search after each round of extra updates. The four rounds together took 230.7–231.1 seconds of training per fit.

| Training data | Learning rate | +48k | +96k | +144k | +192k | Final median | Reached 3,072 | Reached 6,144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0.000016 | 78,869 | 81,880 | 87,404 | 85,491 | 70,356 | 705 | 20 |
| Rotating | 0.000016 | 79,184 | 82,955 | 86,664 | 85,770 | 71,354 | 722 | 12 |
| Rotating | 0.000064 | 85,833 | 90,566 | 96,388 | 103,870 | 82,060 | 1,039 | 37 |

On rotating replay the fourfold learning rate increase added 18,100 points after 192k updates (+21.1%, paired 95% interval +14,609 to +21,591). The higher rate led on 2,312 of 4,096 deals. Even after capping scores at 177,147 its advantage was +11,451 (+9,090 to +13,812). The uncapped difference between the last two higher-rate checkpoints was +7,482 (+3,817 to +11,148). The cap and last-round comparisons are exploratory. No policy reached 12,288.

At the lower rate rotating replay changed the mean by +279 (−2,919 to +3,476). This experiment did not test fixed replay at the higher rate. Only four of twenty generations changed, and all data came from an earlier Transformer. The result supports testing faster updates during the next run. It leaves long-term stability, search strength, and learning from the student's own games open.

Experiment 21 restores the 96k quarter-weight checkpoint from 15 to repeat the 4× versus 1× comparison on a different training seed and 4,096 new deals. Use the same original data and rotation schedule as 13. The primary endpoint is mean score after 192k further updates on rotating replay. Two secondary comparisons test 8× versus 4× on rotating data and fixed versus rotating data at 4×. This checks whether the earlier result depends on the original initialization and whether replay refresh helps at the higher rate.

[21, learning rate replication](experiment-21.json) confirmed a gain of 17.2% at 4× on the second seed, after 21.1% in 13. All four fits took 231 seconds to the nearest second. At 192k additional updates the rolling means were 90,538 at 1×, 106,083 at 4× and 114,167 at 8×. The 4× paired gain over 1× was +15,545 (95% interval +11,831 to +19,258). The 8× fit gained +8,084 over 4× (+3,894 to +12,275) and reached 6,144 on 84 deals versus 44. At 4×, rotating data gained 4.5% over fixed (+4,572, +745 to +8,398).

The 8× result is from one seed. Its last round added only 522 points (−3,801 to +4,846), so continued gains at that rate are uncertain. These estimates cover deal variation with fixed weights. They measure greedy play after training on recorded Transformer games. Experiment 30 crosses update counts and rates with the score-free objective.

Experiment 14 runs between 12 and 13. On the saved averaged weights from 10 and 12, compare equal samples of 65,536 training and 65,536 held-out positions from the same generations. Report the difference in discounted gain plus half the final score loss, always using the original coefficients for measurement. A larger gap as training continues is evidence of poorer generalization. Compare the two components of the shared gradient on 32 training minibatches. The score component uses the actual training weight. The other component includes policy and auxiliary terms. A high ratio indicates large relative gradients. A negative cosine indicates opposing directions. Neither statistic reflects Adam preconditioning or establishes causation.

[14, gradient diagnostics](experiment-14.json) measured the following at 96k updates. The ratio divides the RMS norm of the weighted score gradient by the RMS norm of the policy plus auxiliary gradient. The gap uses the same original score coefficients for every model.

| Replay | Ratio, full | Ratio, quarter | Score loss gap, full | Score loss gap, quarter | Mean cosine, full | Mean cosine, quarter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gen 41–43 | 4.87 | 1.18 | 0.247 | 0.105 | 0.096 | 0.106 |
| Gen 42–44 | 5.01 | 1.19 | 0.357 | 0.237 | 0.102 | 0.088 |
| Gen 25–44 | 2.64 | 0.995 | −0.003 | −0.006 | 0.034 | 0.038 |

At full weight on Gen 41–43, the gap grew from 0.132 to 0.247 between 24k and 96k updates. At quarter weight it grew from 0.091 to 0.105. The second short window showed the same pattern. Each short holdout contains only 63 games, so a different mix of games can affect the absolute gap. With 20 generations both gaps were near zero, yet the full-weight model still had much larger score gradients and weaker moves. This supports a role for gradient imbalance beyond overfitting. Mean cosines near zero give little evidence of systematic opposition. The measurements are local to EMA checkpoints before clipping and Adam. They do not directly measure how the optimizer allocated its updates.

Experiment 18 also runs before 13. Reuse the two 32-simulation controls from 11. Recombine the networks by calling one for move probabilities and the other for expected discounted score gain at each search node. Keep the same deals and random streams. Compare both crossed combinations with full weight and estimate the interaction by subtracting both single changes from the joint change within each deal. This separates the impact of each output on fixed search. It cannot identify why the networks learned different outputs. The two-model probes use extra compute.

[18, crossed predictions](experiment-18.json) isolated how the two models from 10 affect search on the same 1,024 deals. Search consumes the predicted discounted gain. The final score head contributes to training only.

| Move probabilities | Discounted gain estimate | Mean | Median | Change from full · paired 95% interval |
| --- | --- | ---: | ---: | ---: |
| Full | Full | 50,416 | 30,021 | Reference |
| Quarter | Full | 86,041 | 79,376 | +35,625 [+30,813, +40,436] |
| Full | Quarter | 64,112 | 40,934 | +13,696 [+9,198, +18,193] |
| Quarter | Quarter | 116,466 | 85,004 | +66,049 [+59,146, +72,952] |

Changing the move probabilities had the larger isolated effect. Both outputs helped. With the quarter policy the benefit of changing value grew to +30,424 points (+23,214 to +37,635). The interaction was +16,729 (+8,224 to +25,233). These results concern one matched pair trained on Gen 41–43 and tested at 32 simulations. They do not identify the optimal loss weights on a longer online run.

### Choosing score weights for search

Experiment 15 holds 20 generations of replay, initialization, sample order, augmentation and training time budget fixed across four loss scales. It uses a different training seed from 12. Compare half, eighth and sixteenth weights against quarter weight on 4,096 fresh paired deals after 96k updates. Track held-out losses at their original coefficients. Earlier checkpoints show learning speed.

[15, score weights](experiment-15.json) took 115.3–115.6 seconds of training per fit. Mean score without search was 67,702 at half, 80,739 at quarter, 85,426 at eighth and 87,950 at sixteenth weight. Relative to quarter, eighth gained 5.8% and sixteenth gained 8.9%. The sixteenth increase was +7,212 points (paired 95% interval +4,108 to +10,315). The difference between sixteenth and eighth was inconclusive at +2,524 (−718 to +5,766). These are screening intervals over deals for one fit per setting.

The sixteenth model agreed with 79.74% of search moves versus 79.42% for quarter, but its held-out discounted gain loss was slightly worse (1.1779 versus 1.1730). Stronger greedy play may trade off against the accuracy of the score estimates used in search. The two search experiments use independent deals.

Experiment 16 uses the same saved models with 0 and 32 simulations on 1,024 separate paired deals. Select the highest mean at 32 simulations among the three challengers, even if the quarter control wins. In 17 the primary comparison is that challenger versus quarter weight at 256 simulations on 1,024 further deals. Retest greedy play on those same deals. All comparisons exclude exploration. The final comparison is independent of the selection deals but conditional on these trained weights.

[16, search screen](experiment-16.json) retested all four frozen 96k policies on 1,024 separate deals. All models used the same simulation count and each training fit took about 115 seconds. Search evaluation took 25.5–28.0 seconds per model including first-use compilation.

| Score loss weight | Mean without search | Mean at 32 simulations | Difference from quarter at 32 · paired 95% interval | Reached 6,144 at 32 |
| --- | ---: | ---: | ---: | ---: |
| ¼ | 78,314 | 140,786 | Reference | 44 |
| ½ | 72,242 | 115,521 | −25,265 [−35,839, −14,691] | 20 |
| ⅛ | 81,713 | 137,578 | −3,208 [−14,612, +8,196] | 42 |
| 1/16 | 88,649 | 142,292 | +1,506 [−9,673, +12,685] | 46 |

The sixteenth model again led quarter without search (+13.2%). Its lead at 32 simulations was only 1.1%. On each deal, subtracting the no-search advantage from the 32-simulation advantage gave a mean change of −8,829 (−21,790 to +4,132). This leaves open whether search really narrows the gap. Sixteenth also had an inconclusive lead over eighth at 32 (+4,714, interval −6,320 to +15,748). Sixteenth qualified for experiment 17 by the prespecified ranking. The two evaluations share the same trained checkpoints and cannot establish robustness to training randomness.

[17, full search](experiment-17.json) retested the two models on 1,024 new deals. Without search, sixteenth gained 16.4% over quarter (+12,465 points, paired 95% interval +6,433 to +18,497). With 256 simulations, sixteenth averaged 309,107 versus 319,502 for quarter (−10,395, interval −34,115 to +13,325). The two models won 9 and 15 games respectively. Neither the mean nor the win count establishes a winner at full search.

### Can search work without predicting score?

Experiment 22 reuses the quarter control from 15. Fit two new swipe-line models with the same seed, initialization, 20 generations of replay, BF16, Adam, batch order, augmentation and schedule. Both use the original move targets plus 0.25 times a binary loss. The win-only model learns a single event, reaching 12,288. The multi-task model averages eight binary losses for reaching 192 through 12,288 and surviving another 50 moves or winning. Neither uses the two score labels. Their policy labels still come from score-guided Transformer search. These are offline tests of fixed students. Fresh self-play learning remains untested.

At 24k, 48k and 96k updates, compare each greedy policy on the same 4,096 deals. Compare the multi-task mean with quarter weight at 96k first. Report policy cross entropy and win Brier loss on 65,536 held-out positions. Positions in a game are correlated and long games contribute more observations.

[22, removing score supervision](experiment-22.json) found an improvement in the greedy policy. At 96k updates the multi-task model averaged 92,095 against quarter’s 78,160, a gain of 17.8% (+13,935, paired 95% interval +10,787 to +17,082). The win-only model averaged 92,101. Comparing multi-task against win-only gave −6 points (−3,455 to +3,442). All three fits took 115–116 seconds. The multi-task model reached 3,072 on 811 deals versus 610 for quarter. Each score-free model reached 6,144 on 25 deals versus 5 for quarter. None won a game.

At 48k the multi-task model already led the 96k control by 9.8% (+7,653, +4,696 to +10,609), an exploratory comparison at roughly half the training time. At 96k the two score-free models had slightly lower held-out policy loss but slightly higher win Brier loss than quarter. Long games have more positions in this holdout, and only 84 distinct games supplied the positions. A better greedy policy alone cannot establish better value estimates or better search.

Experiments 23 and 24 use the 96k checkpoints with no exploration. Each runs the same four variants regardless of the earlier ranking.

| Variant | Training targets in addition to moves | Search value |
| --- | --- | --- |
| Quarter | Auxiliary outcomes and quarter-weight score losses | Discounted score gain, γ = 0.995 |
| Win only | Win | Probability of reaching 12,288 |
| Multi · milestones | Eight outcomes | Probabilities of reaching 1,536 through 12,288 weighted 1, 2, 4, 8 and divided by 15 |
| Multi · win | Same checkpoint as Multi · milestones | Probability of reaching 12,288 |

For outcome search, use the expected terminal utility directly in PUCT, with no intermediate points or discount. Credit achieved milestones with certainty. The exploration constant stays at 0.14, so differences in the scale of values can also affect behavior. Use 1,024 paired deals at 32 simulations to screen, then 2,048 separate paired deals at 256. The primary test compares Multi · win against quarter on wins at 256 using exact two-sided McNemar. Other comparisons are exploratory. Report the win counts unique to each model, paired score differences and the 6,144 rate. Sparse wins may leave the comparison inconclusive.

[23, outcome search](experiment-23.json) produced only one win across the four arms, by quarter. The win objective remains unresolved. With 32 simulations the multi-task model averaged 177,569 using milestones and 107,949 using win probability alone. Switching the search objective while keeping identical weights added 69,620 points (+64.5%, paired 95% interval +59,177 to +80,062). Against quarter at 132,364, milestones added 34.2% (+32,881 to +57,527 points). The median rose from 86,718 to 181,467 and the number reaching 6,144 rose from 40 to 68. Win-only training with win search averaged 116,278. This exploratory panel measures fixed-policy performance with a small search budget.

**Training decisions use mean score.** After 23, before any arm of 24 completed, we chose the paired mean difference for milestones versus quarter at 256 simulations as the decision metric. Preserve the original win-rate test above in the aggregate report. Track the median, frequency of 6,144 and frequency of 12,288 alongside the mean. Score is an evaluation metric even when a model learns only from policy and outcome labels.

[24, full-budget outcomes](experiment-24.json) reversed the small-budget ranking. Milestones averaged 277,997 versus 301,056 for quarter (−7.7%, paired difference −23,059, 95% interval −37,506 to −8,612). The median was 208,697 versus 246,350. The panels took 385 and 382 seconds respectively, including compilation. Against the same quarter control, searching directly for wins scored 48.6% less with the multi-task model and 44.7% less with the win-only model. The original multi-task win comparison gave 1 versus 16 wins (exact paired p = 0.000275).

Of 2,048 paired deals, 523 reached 3,072 only with milestones and 268 only with quarter. At 6,144 the counts reversed to 299 and 415. Overall, milestones reached 3,072 in 80.0% versus 67.6% of games, reached 6,144 in 19.5% versus 25.1%, and won 5 games versus 16. This describes where the outcomes diverge. It does not identify where the decisions went wrong. The controls in 29 will help separate the search objective from the training objective.

The change in the milestone advantage from 32 to 256 simulations was −68,263 points (approximate 95% interval −87,251 to −49,275). This exploratory comparison subtracts the two paired mean differences and combines their independent deal variances. Both panels used the same trained models, so uncertainty over training seeds remains. Keep quarter as the reference for full-budget play pending further tests.

Experiment 26 tests whether the relative scale of values and the PUCT exploration bonus explains the results of 23. Hold the multi-task model fixed on 1,024 fresh paired deals at 32 simulations. The planned comparison is mean score using milestones with exploration constant 0.035 versus 0.14. Also test both objectives at 0.00875, 0.035, 0.14 and 0.56. Treat the parameter sweep as exploratory. The constant changes the search bonus for underexplored moves even with random root noise and random move selection disabled.

[26, search exploration](experiment-26.json) found that cutting the bonus from 0.14 to 0.035 lowered milestone mean score by 34% (181,652 to 119,988, paired change −61,663, 95% interval −71,920 to −51,407). Median fell from 185,073 to 88,972. The number reaching 6,144 dropped from 68 to 7. Searching for wins also declined (−13,690, interval −21,336 to −6,044). Both 0.00875 and 0.56 trailed 0.14 for each objective. No wins occurred. Keep 0.14 for the upcoming comparisons. This was a 32-simulation screen with one checkpoint, so the best value at 256 simulations is still unknown.

### Do the auxiliary losses help?

In 22 the multi-task and win-only models were tied without search (−6 points, paired 95% interval −3,455 to +3,442). In 24, when both searched for wins, multi-task trailed win-only by 7.0% (−11,690 points, −20,860 to −2,520). That exploratory comparison changes the weight on winning from 0.25 to 0.03125 while adding six smaller tile targets and survival. It cannot isolate the survival label.

Experiment 34 isolates the extra labels for the quarter-weight model. Compare all eight, seven tile labels without survival, and no extra labels. Survival means more than 50 moves remaining or eventual victory. Quarter uses score gain in search and never reads the survival output directly. Keep the policy, discounted gain and final score coefficients at 1, 0.25 and 0.125 respectively and each remaining auxiliary coefficient at 0.03125. Train both alternatives from the same seed and identical Gen 25–44 batches for 96k updates. Reuse the model from 15 and the archived 2,048 control games from 24 at 256 simulations. The primary comparison removes survival alone and measures paired mean score at 256. Also measure zero-search play on the same deals and compare removing all eight. Check any tentative winner on another training seed before generalizing.

[34, auxiliary losses](experiment-34.json) used 2,048 paired deals with nearly identical training times (115–116 seconds). The planned comparison of dropping survival alone was inconclusive at 256 simulations. The exploratory comparison dropping all eight improved mean score by 8.5% and median by 2.6%. The advantage over dropping survival alone was +15,034 points (95% interval −1,770 to +31,839). There was no clear greedy advantage. This cannot identify which label matters or whether the effect will persist on another training seed.

| Extra losses | Greedy mean | Search mean | Paired search gain over all eight, 95% interval | Search median | 6,144+ | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All eight | 79,374 | 301,056 | Reference | 246,350 | 515 | 16 |
| Seven tiles | 79,524 | 311,739 | +10,684 [−5,853, +27,220] | 247,685 | 530 | 22 |
| None | 79,709 | 326,774 | +25,718 [+9,100, +42,336] | 252,707 | 578 | 24 |

The model without extras beat the full model on 51.9% of deals and the median paired difference was +1,449. A few large scores influence the mean, but capping each score at 531,441 still left a +14,542 difference. On 435 deals only the model without extras reached 6,144, versus 372 for the full model. Both had six games under 200 moves. Search still used the same discounted score gain for both.

Experiment 37 checks the exploratory result with a different seed (11416) and 1,024 deals disjoint from 34. Reuse 25’s archived greedy and 256-simulation games at 96k updates for three and six passes. Train one new quarter model per depth with the same initial state, batch sequence and optimizer schedule as 19, removing all eight auxiliary losses. The primary comparison is the paired mean score change at three passes with 256 simulations. Compare within each depth. Six passes is a transfer check and greedy play helps separate policy from search gains. The seed and deals change together between experiments. Both use the same recorded Transformer games.

[37, replication](experiment-37.json) found no clear benefit from removing the extra labels. With 256 simulations, the three-pass difference was −175 (paired 95% interval −23,399 to +23,049) and the six-pass difference was −2,592 (−29,714 to +24,531). The gain in 34 did not repeat. Both tests used score search. The new adaptive search experiment needs the trained tile probabilities for its milestone objective.

### Depth and throughput

Experiment 19 uses quarter weight on the same 20 generations to compare two, three and six passes between rows and columns. Keep the input and head widths fixed. Compare 96k updates and also compare with the first whole 1k checkpoint at or above the three-pass model's 48k training time. At similar time the learning rates can differ because the schedule follows update count. Use 4,096 new deals with no search and compare the actual timing differences. The matched initialization seed does not imply identical weights at different depths.

[19, depth](experiment-19.json) found that six passes improved mean score 13.8% over three at 96k updates (+10,751 points, paired 95% interval +7,626 to +13,875). Training took 204.2 seconds versus 115.2. The median improved 4.2% and the 3,072 count rose from 613 to 776. At the planned earlier time comparison, six passes at 28k versus three at 48k gave +526 points (−2,233 to +3,285) in 59.5 versus 57.5 seconds. Two passes at 65k lost 8.1% in similar time (−5,687 points, −8,282 to −3,092).

In an exploratory later comparison, six passes at 48k versus three at 96k gave +3,068 points (+74 to +6,063) in 102.0 versus 115.2 seconds. This small lead needs a fresh panel, especially given the extra comparisons, different learning rates and single training seed. Keep three passes as the reference until we know how depth affects search quality and cost.

Experiment 20 times 256-simulation searches with exploration enabled on the same 8,192 held-out Gen 48 positions and random keys. Compare the three 96k models from 19 against the original Gen 40 Transformer. Run eight synchronized timing rounds after warmup, rotating and reversing the order to balance measurement position. Report search throughput separately from game scores. Estimate the cost per million moves without assuming equal game length across policies.

[20, search throughput](experiment-20.json) measured 11,214 searches per second for the Transformer. Two, three and six swipe-line passes achieved 30,718, 24,709 and 15,945 respectively. Three passes took 40.5 seconds per million moves versus 89.2 for the Transformer, a median 2.20× throughput advantage (2.20× to 2.22× across rounds). Relative to three passes, six took 55% longer per search and two took 20% less time. The test covers warmed search only. Full training speed also depends on game lengths, data collection and gradient updates.

[25, depth with search](experiment-25.json) compares frozen checkpoints from 19 on 1,024 new paired deals at 256 simulations. All models trained on recorded Transformer games. Intervals measure deal variation for one training seed.

| Passes and updates | Greedy mean | Search mean | Paired gain over three passes, 95% interval | Search median | 6,144+ | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three, 96k | 80,091 | 305,794 | Reference | 244,625 | 278 | 6 |
| Six, 96k | 90,944 | 366,265 | +60,471 [+35,139, +85,803] | 259,902 | 348 | 21 |
| Six, 48k | 77,806 | 337,123 | +31,329 [+6,645, +56,013] | 257,362 | 304 | 18 |
| Two, 96k | 70,961 | 269,297 | −36,497 [−57,840, −15,154] | 221,368 | 217 | 3 |

Six passes at 48k used slightly less training time than three at 96k (102 versus 115 seconds) and scored 10% higher with search despite a lower greedy mean. Six passes at 96k scored another 8.6% above six at 48k. Search time per move rose 55% from three to six passes in 20. Longer games add further cost. These rankings could change at equal total GPU time or after online learning.

### Parallel games and replay age

The Transformer trainer keeps 8,192 live games. It plays in chunks of eight moves per lane and replaces each finished game immediately. After 2,069 completions it sets 21 aside and adds 2,048 training games to replay. Excess completions carry over. Play pauses during 48,000 optimizer steps of 2,048 positions each and independent gameplay validation. Unfinished games resume with the new model. A search target comes from the model that played the move, while the return can depend on several later models.

The [Gen 60 replay audit](replay-age-60.json) covers all 53,582,084 training positions in the 40,960 games admitted during Gen 41–60. Reproduce from private backups with `python -m scripts.jax_zero.replay_age ROOT --last 60`. Read only the configuration and checksummed metadata. For each replacement game, its ID gives the completion that freed its lane. Add recorded lengths to reconstruct exact move times, check both endpoints against recorded versions and count overlaps with each collection interval. Include held-out games when reconstructing time and exclude them from training statistics.

* 98.0% of games crossed a model change. The median game spanned five models and the median game reaching 6,144 spanned seven.
* Count age in model changes since search, relative to the weights available just before fitting. At entry, the move-weighted mean age was 2.34 changes. At the Gen 60 fit it was 11.80. Of the whole buffer, 5.09% of moves arrived in the latest group and 0.63% were searched by the latest model, Gen 59. Uniform position sampling draws each position 1.83 times in expectation in this fit.
* Assuming stationary game lengths and uniform phase within each collection interval, the average delay in moves is the sum of L(L−1)/2 over games divided by the total number of moves. Divide by the expected ticks to collect 2,069 games to estimate model changes. For 8,192, 4,096 and 2,048 live games, entry ages are approximately 2.33, 1.17 and 0.58. Add 9.5 for a uniform 20-generation window with equal-sized pools. Keeping 8,192 lanes and drawing half from the latest five groups and half from the older 15 would instead give 9.33 on this exact snapshot. Reweighting risks oversampling recent outcomes. Age alone cannot establish that a policy target has become less useful.

[35, parallel games](experiment-35.json) timed 256-simulation search with exploration on the same 8,192 Gen 48 positions and random keys. Each panel ran in one, two or four batches, rotating order over 12 warmed rounds. Within each depth the chosen moves matched on every board. Ranges below show paired throughput across rounds.

| Parallel games | Three passes, moves/s | Relative rate | Six passes, moves/s | Relative rate |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 24,980 | 100% | 15,987 | 100% |
| 4,096 | 18,741 | 74.8–75.4% | 13,196 | 82.4–83.0% |
| 2,048 | 13,974 | 55.3–56.3% | 10,405 | 64.7–65.3% |

Keep 8,192 games in flight for now. Halving parallelism would raise search time per move by 33% for three passes and 21% for six, for an estimated 10% reduction in average replay age. These are search timings, excluding environment steps and optimization. Changing completions per fit separately would also change policy refresh frequency. A comparison at matched learning budget should preserve optimizer steps per new game and replay capacity in games.

Experiment 36 tests whether emphasizing recent games helps learning. Keep all 20 replay groups and draw 1,024 positions uniformly from the newest five and 1,024 from the other 15. Compare with 2,048 uniform draws over the entire window. Both arms use the same sampler shape, 96k starting model and optimizer state from 22, training keys and four rolling windows ending at Gen 45–48. Run 24k updates per window at 0.000064. The primary comparison is final greedy mean on 4,096 paired deals. Screen milestone search at 32 simulations on the first 1,024. A gain could reflect changes in game length or teacher strength across recorded Transformer games. The test cannot establish a causal effect of changing the number of live games or predict long-run self-play.

### Experiments before the online pilot

Use paired mean game score to choose configurations. Also report median, the rate of reaching 6,144 and wins. Each new panel uses consecutive deal IDs with its own starting ID in the [worker plan](queue.json). The deliberate reuse in 29 is described below. All six studies use three passes, BF16 and the 96k multi-task checkpoint from 22 or its restored optimizer state. The search budget and optimization comparisons keep the original milestone weights fixed so a preliminary winner cannot silently change later controls.

| Experiment | Comparison | Decision |
| --- | --- | --- |
| 27 | Default 1, 2, 4, 8 against equal, 1, 3, 9, 27 and 1, 2, 3, 4 for 1,536 through 12,288. Also start at 384 with 1, 2, 4, 8, 16, 32. Normalize each set to sum to one. | Select the best alternative by mean on 1,024 deals at 32 simulations, even if the default leads. |
| 28 | Default versus the selected alternative on 1,024 independent paired deals at 256 simulations | Test the effect of changing only milestone weights. The model remains fixed. |
| 29 | Apply the default milestone objective to the existing quarter model. Reuse the archived score and multi-task results from 23 and 24 with exactly their deal IDs. | Estimate the change from switching search alone, then the change from removing score supervision with the search objective held fixed. Prioritize 256 simulations. |
| 30 | Four rounds on rotating 20-generation windows ending at Gen 45, 46, 47 and 48. Cross 12k, 24k and 48k updates with 0.000064 and 0.000128. Preserve Adam and EMA from the same start in each arm. | Compare mean gains per training minute and held-out policy loss and win Brier loss. Check 4,096 paired greedy games each round. Screen final models on the first 1,024 of those deals with 32 simulations against 48k at 0.000064. |
| 31 | Fixed 64, 128, 256 or adaptive 64–256 simulations on 1,024 paired deals. Adaptive extends the quarter of the batch with the narrowest vote margins. | Compare adaptive against 256 first. Measure throughput separately using eight alternating, warmed rounds on the same 8,192 held-out positions with training exploration. Adaptive decisions depend on batch composition. |
| 32 | Recompute visits for 1,048,576 training positions from Gen 45–48 with the four budgets and a frozen swipe-line teacher. Use the actual adaptive implementation because BF16 results can change with batch size. | Compare learning from adaptive and fixed 256 visits first. Train each student for 4,000 policy-only updates from the same state at 0.000064. Play 4,096 paired deals without search. Check agreement and KL against 256 visits without noise on 32,768 held-out positions. |

[27, milestone weights](experiment-27.json) selected equal weights from four alternatives at 32 simulations. Mean score was 183,263 versus 177,580 for doubling (+3.2%, paired 95% interval −6,199 to +17,566). The median was 187,112 versus 182,715 and 69 versus 66 games reached 6,144. No arm won a game. Starting at 384 gained 2.3%, linear gained 0.5% and tripling lost 7.5%. These are screening results. Experiment 28 compares equal weights to doubling at 256 simulations on independent deals.

The paired intervals measure variability over the sampled deals for fixed models. Screening multiple alternatives can overstate the winning margin. Check point estimates alongside uncertainty and elapsed training or search time. Neither a similar mean nor a high action agreement establishes equivalence. Experiment 32 uses identical board samples, search keys and training batches. Its teacher provides moves on recorded positions. The students do not generate their own data.

[28, equal weights](experiment-28.json) compared the selected challenger on 1,024 independent deals at 256 simulations. Equal weights led by 4.9% (284,694 versus 271,438, paired difference +13,256, 95% interval −3,399 to +29,911). Median was 224,760 versus 206,873. The counts reaching 6,144 were 213 and 183. Both won once. The direction repeated but uncertainty remains, and this model had no score supervision.

[29, training and search](experiment-29.json) isolates the search objective by reusing the exact control arrays from 23 and 24. All three configurations use three passes. The same quarter checkpoint can guide search with either score or milestone predictions. The latter uses doubling weights on the four highest tiles. The decision metric remains mean game score.

| Training and search | Mean at 32 | Mean at 256 | Median at 256 | 6,144+ at 256 | Wins at 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quarter, score | 132,364 | 301,056 | 246,350 | 515 | 16 |
| Quarter, milestones | 179,059 | 370,655 | 265,098 | 752 | 23 |
| Multi-task, milestones | 177,569 | 277,997 | 208,697 | 399 | 5 |

Changing only search improved the quarter mean by 35.3% at 32 simulations (+46,694, +34,802 to +58,586) and 23.1% at 256 (+69,599, +53,929 to +85,269). With milestone search fixed, dropping score supervision changed the mean by −1,490 at 32 (−13,156 to +10,176) and −92,658 at 256 (−107,006 to −78,310). Quarter with milestones used 11% more moves per game than quarter with score at 256, so total search work also increased. All intervals measure paired deal variation on a single training seed.

Retain trained milestone heads when evaluating this configuration. The auxiliary-free models in 34 and 37 can only use score search. Changing supervision and the search objective together would obscure which change helped. Thresholds, model depth and performance after fresh self-play remain open.

[30, optimizer settings](experiment-30.json) found that 48k at 0.000128 gained 7.0% in final greedy mean over 48k at 0.000064 (+8,232, paired 95% interval +3,683 to +12,780). With 32 simulations the difference was inconclusive (+12,790, −2,791 to +28,372). At 24k and 0.000128 the final greedy difference from 48k at 0.000064 was +1,105 (−3,263 to +5,473).

[36, recent replay](experiment-36.json) found no clear benefit from allocating half of each batch to the newest five groups. After four rounds the paired difference was −1,598 (−5,655 to +2,459) without search and +12,076 (−2,121 to +26,272) at 32 simulations.

### Adaptive search for training

[31, gameplay](experiment-31.json) tried to cut the cost of 256 simulations with the multi-task teacher. The original adaptive rule sorted boards by the absolute gap in visits between the two leading actions after 64 simulations and continued the closest quarter to 256. It reused the tree and broke ties with a separate random draw. It had no information about how the lead was changing.

| Search | Average simulations | Mean on 1,024 deals | Moves per second with exploration |
| --- | ---: | ---: | ---: |
| Fixed 64 | 64 | 212,516 | 106,467 |
| Close votes | 112 | 220,766 | 46,413 |
| Fixed 128 | 128 | 242,963 | 52,146 |
| Fixed 256 | 256 | 267,976 | 25,385 |

Close votes lost 17.6% versus fixed 256 (paired difference −47,210, 95% interval −62,017 to −32,403). It also trailed fixed 128 in both score and throughput. Smaller batches can waste GPU capacity even when they save simulations. The throughput panel used 8,192 positions. Paired games used 1,024 lanes without exploration.

[32, policy training](experiment-32.json) isolated the effect on students learning from the visit distributions. After 4,000 updates, the student trained on adaptive visits scored 106,318 without search versus 109,694 for fixed 256 on 4,096 paired games. The difference of −3,375 (−7,292 to +541) was inconclusive.

**38 asks where to spend extra search above 256.** Use the three-pass Quarter model at 96k with doubling milestone weights. Fit on 8,192 positions each from Gen 45 and 46, then freeze the rules before reading 8,192 each from Gen 47 and 48. All are held-out replay games. On each position track one tree at 128, 256, 512 and 2,048 simulations. Two additional 2,048-simulation trees share the noisy root prior but use independent chance draws. They provide offline references only.

* A correction is a move that changes from disagreement at 256 to agreement with both references. A reversal loses a previous agreement. Net corrections subtract reversals. Ignore split references for this metric. Also compare the entire policy using mean total variation distance to the average of the references, including split decisions.
* Every board reaches 256. Select a quarter to continue to 512, then half of those to 2,048. This averages 512 per move. For the lower-cost version only one eighth of the second batch continues, averaging 368. Compare against fixed 256, 368 and 512. The full 2,048 row reuses the recorded trajectory as an untimed diagnostic.
* Controls choose randomly, prioritize close votes, or extrapolate the gap using only the latest half of the visits. The first learned rule predicts disagreement with both references. The second estimates signed benefit from actually continuing the current tree. Its first stage gives equal weight to the 512 and 2,048 outcomes. Its second stage estimates the incremental gain from 512 to 2,048 among promoted positions.
* Both rules use only information available at decision time. Features include changes in leader, visit gap and policy, competing action values, available moves and board occupancy. The search takes a fresh decision at 512. The GPU compacts promoted trees and preserves the existing noise and simulated draws. All replay labels use the visit count of their own tree.

The primary comparison is the disagreement predictor against fixed 512. Compare throughput on the same boards as well as simulation counts. Board samples within a game are correlated. Agreement is a diagnostic for imitation, and changes in gameplay and learning per GPU hour require separate tests. See [the actor API](../../JAX.md#staged-search-for-swipe-line-self-play) for loading a frozen rule.

[38, held-out results](experiment-38.json) found 15,662 agreements between the two independent references on 16,384 boards. Fixed 256 disagreed on 2,276 of those. The disagreement predictor promoted 72.1% of that set while promoting only 25% of all boards, and recovered 63.5%. Net corrections exceeded close votes by 21.3%. The signed-benefit rule finished slightly behind. Timings use four warmed calls per variant on a 5090, excluding compilation and environment transitions.

| Rule | Mean simulations | Recovered | Lost | Net | Agreement | Policy TV ↓ | Time vs 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 256 | 256 | 0 | 0 | 0 | 85.47% | 8.59% | 1.00× |
| Fixed 368 | 368 | 468 | 139 | 329 | 87.57% | 7.55% | 1.46× |
| Fixed 512 | 512 | 796 | 138 | 658 | 89.67% | 6.48% | 2.06× |
| Random | 512 | 361 | 31 | 330 | 87.58% | 7.46% | 4.04× |
| Close votes | 512 | 1,176 | 77 | 1,099 | 92.48% | 7.79% | 3.70× |
| Vote drift | 512 | 1,281 | 84 | 1,197 | 93.11% | 7.79% | 3.73× |
| Predict disagreement | 512 | 1,445 | 112 | 1,333 | 93.98% | 7.60% | 3.82× |
| Predict net benefit | 512 | 1,379 | 109 | 1,270 | 93.58% | 7.61% | 3.86× |
| Predict disagreement, smaller deep batch | 368 | 1,021 | 125 | 896 | 91.19% | 7.94% | 3.33× |
| Continue every tree | 2,048 | 2,124 | 169 | 1,955 | 97.95% | 1.68% | — |

The primary rule matched the consensus 4.31 percentage points more often than fixed 512 at equal simulations but took 1.86× as long. Its full policy was farther from the references. Search concentrates simulations on contested moves, leaving most other targets at 256 visits.

**39 tests elapsed cost.** Reuse the fitted selector, boards, seeds and independent references from 38. Check the same aggregate corrections, losses, consensus and move changes for fixed 256 and the three-stage rule. Add direct extensions of the highest ranked quarter from 256 to 512, 768 or 1,024 with no second ranking. For each adaptive schedule choose the closest measured time from fixed 256, 368, 512, 768, 896 and 1,024. Report the actual time ratio. This reuses the previous evaluation panel and cannot serve as independent confirmation.

[39, paired GPU times](experiment-39.json) reproduced the two controls. Times below are medians of four warmed calls per batch of 8,192 positions. The closest fixed search for the 1,024 extension still differs in cost by 16%. These are search times, excluding replay handling and optimization.

| Schedule | Mean simulations | Net | Agreement | Policy TV ↓ | ms per batch | Time vs 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 256 | 256 | 0 | 85.47% | 8.59% | 324 | 1.00× |
| Fixed 368 | 368 | 329 | 87.57% | 7.55% | 473 | 1.46× |
| Top quarter to 512 | 320 | 615 | 89.39% | 8.12% | 473 | 1.46× |
| Top quarter to 768 | 384 | 938 | 91.46% | 7.78% | 625 | 1.93× |
| Fixed 512 | 512 | 658 | 89.67% | 6.48% | 667 | 2.06× |
| Top quarter to 1,024 | 448 | 1,161 | 92.88% | 7.51% | 775 | 2.40× |
| Fixed 768 | 768 | 1,100 | 92.49% | 5.00% | 1,039 | 3.21× |
| Staged to 2,048 | 512 | 1,333 | 93.98% | 7.60% | 1,236 | 3.82× |
| Fixed 896 | 896 | 1,292 | 93.72% | 4.40% | 1,253 | 3.87× |
| Fixed 1,024 | 1,024 | 1,440 | 94.66% | 3.87% | 1,452 | 4.49× |

The two-stage rule gained just 41 agreements over fixed 896 at 1.3% lower cost. The single extension to 768 gained 280 over fixed 512 (+42.6% net corrections, +1.79 percentage points of agreement) at 6.3% lower cost. It still used 93% more GPU time than fixed 256. The full visit distributions were closer to the references with each of the comparable fixed budgets. Prioritize `direct768` for a paired student test against fixed 512 if the budget allows it. Check whether this trade improves greedy score per GPU hour before making it the training default.

Of the 4,096 promoted boards, 1,641 (40.1%) had both independent deep searches disagree with the 256 leader. Only 635 of the other 12,288 (5.2%) met that condition. This measures the concentration of disagreements. It cannot tell us whether they were costly mistakes. An improvement in choosing a move and an improvement in the full training target can have opposite signs.

**40 and 41 compare native signals with the frozen rule.** Each adaptive arm extends a quarter of the batch directly from 256 to 768. Policy uncertainty ranks the gap between the two highest legal probabilities from the current network, before adding exploration. Vote drift ranks the current lead plus the gap over the latest half of the simulations. Neither needs fitted weights. The learned challenger uses the frozen first-stage rule from 38 as saved in 39. Include fixed 512 at similar GPU cost and fixed 256 at the old cost. The primary paired contrast is learned versus fixed 512. Also compare vote drift and policy uncertainty against learned on the same deals. Treat secondary comparisons as exploratory.

* **40 measures learning.** Generate noisy labels from the same Quarter checkpoint on 1,048,576 Gen 45–48 training positions. Measure warm time to generate and fetch 8,192 labels, rotating method order. Restore the identical 96k Adam and EMA state per student and use the same sampled indices and augmentations at 0.000064. Only the policy loss contributes a gradient. Evaluate without search on 4,096 new paired deals after 1k updates and at the main endpoint of 4k. Check agreement and KL against clean 2,048-visit policies on 32,768 Gen 41–44 held-out positions. These games were excluded from fitting and screening the selector. This checks one short round of distillation on recorded Transformer boards.
* **41 measures gameplay.** Use one frozen three-pass Quarter checkpoint with doubling milestone utility on 1,024 additional paired deals per method. Disable exploration. The 1,024 active lanes form a different mix from the 8,192-board timing batches. Assignments can depend on other games in the batch. Keep the deals out of training.

[40, policy-only students](experiment-40.json) found a 3.7% lower mean after 4k updates for the learned extension versus fixed 512 (paired difference −3,587, 95% interval −7,047 to −126). The 1k difference was inconclusive (−1,608, −4,835 to +1,620). The 4k student with learned allocation led fixed 256 by just 151 (−3,176 to +3,478). The five students started at a greedy mean of 80,792. None reached 12,288 on this panel.

| Teacher labels | Greedy mean at 1k | Mean at 4k | Median at 4k | 6,144+ at 4k | KL at 4k ↓ | Estimated seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 512 | 89,254 | 97,085 | 81,144 | 25 | 0.0744 | 91.0 |
| Learned | 87,646 | 93,498 | 79,889 | 23 | 0.0775 | 85.6 |
| Vote drift | 85,511 | 94,592 | 79,932 | 25 | 0.0773 | 84.7 |
| Policy uncertainty | 86,096 | 94,908 | 79,881 | 26 | 0.0772 | 85.2 |
| Fixed 256 | 88,666 | 93,347 | 79,911 | 18 | 0.0784 | 46.5 |

The native rules were too close to distinguish from the learned rule. The paired differences were +1,094 (−2,328 to +4,515) for drift and +1,410 (−2,010 to +4,830) for policy uncertainty. The learned student beat fixed 512 on 48.9% of deals, with a median paired difference of −349.5. Capping both scores at 177,147 narrowed the mean gap to −2,210. The top move matched the clean deep targets almost equally often (73.94% learned, 73.90% fixed 512), while the full distribution matched better with fixed 512. This is consistent with a benefit from cleaner visit targets but does not prove the cause.

Estimated seconds use 128 warmed median label batches plus each fit. Compilation, evaluation, data preparation and real game transitions are excluded. Fixed 256 produced the largest initial gain per estimated second. Doubling data at that rate may have diminishing returns. The primary interval only just excludes zero and covers one training seed.

* **42** verifies the saved 4k student weights and rechecks the learned versus fixed 512 contrast on 16,384 new paired deals. Keep all five fits unchanged to isolate evaluation noise.
* **43** compares twice as many fixed 256 positions with fixed 512 at the same total simulation count. Draw two disjoint groups of 1,048,576 rows, stratified equally across Gen 45–48. The larger arm includes the identical first group with the same 256 labels. Also repeat the learned rule versus fixed 512 on that first group. Keep the initial teacher and Adam state, vary the sampling, search and optimization keys, then measure greedy mean on 8,192 fresh paired deals at 4k updates. Compare measured costs separately. This tests recorded position diversity and cannot reproduce online changes in position quality or throughput.

### Proposed ten-generation pilot

**Experiment 33 is held for review.** It is outside the executable queue and the worker has no pilot command. Wait for explicit approval before starting self-play.

* Initialize three-pass BF16 Swipe-Line for 96k updates on the verified Transformer Gen 49–68 window. Use quarter weight on the two score losses with the original policy, tile and survival targets. Keep Adam, EMA and their age across generations. Six passes gave stronger score search in 25 but lower throughput in 35. Its benefit with milestone search remains uncertain.
* Start with 8,192 live games, 2,048 training completions plus 21 held-out games per generation and uniform sampling over the last 20 groups. Use fixed 256 for now. Experiments 27–28 did not establish a better milestone weighting. Use the doubling utility on 1,536 through 12,288 and the original 0.14 PUCT coefficient. In 29 this changed only the search objective and improved Quarter mean score by 23.1%.
* Use 48k updates of 2,048 samples at an initial continuation rate of 0.000128 with smooth decay. This starting choice reflects the Quarter rate result in 21 and the greedy lead in 30. The latter used a different loss and the search result was inconclusive. The 24k schedule is a cheaper challenger. The old adaptive rule lost mean score in 31 and its student result in 32 was inconclusive. Keep the new rules opt-in until actual student and gameplay scores support the cost.
* Judge by paired mean score, then median, 6,144+ and 12,288 wins. Track the greedy policy every generation. Compare frozen checkpoints at generations 0, 5 and 10 using 256 simulations and measure improvement per GPU hour. Continuous completions can span network versions. None of these offline studies shows how learning changes after the model starts generating its own training games.

## Running the lab

The worker expects a private Linux workspace with the repository's Python modules, JAX CUDA 0.6.2 and NumPy, an isolated virtual environment, and verified snapshots under `data/gen-0040` through `data/gen-0043`. Copy [index.json](index.json) to `results/index.json`. The following commands reproduce the first four experiments in a fresh workspace.

```sh
python -m scripts.jax_zero.efficiency data/gen-0040 results/forward.json --variants global lookup fused exact fused_bf16 all_fused --rounds 12 --calls 16
python -m scripts.jax_zero.efficiency data/gen-0040 results/search.json --mode search --variants exact exact/adaptive baseline/adaptive baseline/random exact/endgame --rounds 6
python -m scripts.jax_zero.distill_trial fit data results/targets
python -m scripts.jax_zero.distill_trial confirm results/targets --models visits-12000 square-12000 mild-12000 correct-12000
```

Run `python -m scripts.jax_zero.lab_queue` once, or use [the Supervisor program](threes-lab.conf) for sessions independent of SSH. The queue takes a process lock, checks for active experiments and executes a single child at a time. It skips already completed jobs and preserves incomplete output for inspection. Review `results/worker.log` and `results/job-ID.log` for failures. Use a new output directory and ID for a retry. To add an experiment, publish the registry first, then atomically replace the plan. Start the worker if it already exited. Queue completion does not stop a rental.

## Read-only dashboard

The training archive link serves the optional self-contained `transformer-archive.html` in the Mac dashboard directory. It contains the retired run's aggregate charts and requires no connection to the retired GPU host. The service rejects symlinks and arbitrary file paths.

Each TLDR row pairs a question with a short answer. Use the registry's `tldr` field to give a direct verdict and relative change, or say when the comparison is too close to tell. For a second independent question, use `followup` with a question and answer. Keep raw scores, intervals and methodology in the linked experiment. The dashboard shows the latest five answers first.

On the Mac, `python3 ops/install_lab.py HOST --ssh-port PORT --key KEY` installs a user LaunchAgent on port 8768. Verify the host key first. The optional `--lan` argument also allows clients on one trusted private IPv4 subnet to read the unauthenticated HTTP page and metrics. Keep this off public networks. The monitor uses SSH to run a sampler every five seconds and opens no new listener on the GPU host. Reload the monitor after updating the feed code. An updated registry is read at the next sample.

The Mac keeps an hour of sampled history and a copy of each completed aggregate report under `~/Threes-Backups/lab-5090/`. Raw replay, weights and per-game arrays are separate from this dashboard cache. If the SSH feed is unavailable, the page labels the cached snapshot. The TLDR links findings to their reports. The live cards show progress and the latest completed evaluation, which may refer to a different model from the one currently training.
