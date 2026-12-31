# Threes! · Swipe-Line V4 Gen 31 at 1,024 simulations per move

**385 of 1,000 games reached 12,288** with 1,024 simulations per move. The observed win rate was **38.5%**. The 95% Wilson interval is 35.5% to 41.6%.

Mean score **979,115** (approximate 95% interval 946,485–1,011,746). Median score **796,845**. The top score was 1,656,591 on deal 791400483.

![Tile reach by move and score distribution](benchmark.png)

## Tile progression

Each row includes games reaching higher tiles. The last two columns describe only games reaching the indicated tile. The conversion column conditions on reaching the previous row.

|Threshold|Reached|Rate (95% interval)|Conversion|Median move first reached|Middle 50% of first reaches|
|:---|---:|---:|---:|---:|---:|
|1,536|994|99.4% (98.7%–99.7%)|—|601|573–631|
|3,072|962|96.2% (94.8%–97.2%)|96.8%|944|908–991|
|6,144|831|83.1% (80.7%–85.3%)|86.4%|1,452|1,385–1,514|
|12,288|385|38.5% (35.5%–41.6%)|46.3%|2,155|2,056–2,268|

Among games reaching 6,144, **385 of 831** finished the final merge. The conditional win rate was 46.3% (43.0%–49.7%). The fastest win took 1,716 moves on deal 791400598.

## Scores and survival

The 1,000 games included **1,921,088 actual moves**, averaging 1,921.1. Only one game ended before move 200. The early exit rate was 0.1% (0.0%–0.6%).

|Percentile|Score|Game length in moves|
|:---|---:|---:|
|0%|3,168|170|
|5%|206,667|1,170|
|10%|261,498|1,357|
|25%|622,216|1,787|
|50%|796,845|2,027|
|75%|1,594,716|2,183|
|90%|1,597,579|2,301|
|95%|1,601,730|2,351|
|100%|1,656,591|2,632|

## Final board by largest tile

|Largest tile|Games|Share|Mean score|Median moves|
|:---|---:|---:|---:|---:|
|192|1|0.1%|3,168|170|
|768|5|0.5%|27,702|510|
|1,536|32|3.2%|77,923|798|
|3,072|131|13.1%|252,695|1,365|
|6,144|446|44.6%|736,281|1,974|
|12,288|385|38.5%|1,597,391|2,155|

## How to interpret the result

The earlier self-play group had 515 wins from 2,048 completions (25.15%). Its games spanned checkpoints 24–30, included exploration and were grouped by completion time. This evaluation freezes Gen 31, uses new seeds, disables move sampling and root noise and increases the search budget. These changes prevent attributing the difference to search budget alone.

The intervals quantify sampling variation for a fixed policy under this simulator. They omit training variation, differences between simulators and model selection. There is no paired 256-simulation control in this evaluation.

## Data and verification

[Per-game results](games.csv) list the deal seed, moves, score, largest tile and first move reaching each milestone. A blank milestone means the game ended before reaching it. The [original CSV](results/games.csv) uses tile ranks and zeros for missing milestones. Its SHA-256 matches both the [benchmark report](results/report.json) and the independent Rust output.

The [run and verification instructions](../../ops/BENCHMARK.md) describe the [evaluator](../../scripts/jax_zero/line_benchmark.py) and [Rust verifier](../../examples/verify_swipe.rs). Replaying the audit requires the original move traces. Rerunning the evaluation requires the Gen 31 checkpoint. Both are archived separately.

## Evaluation settings

* **Model.** Swipe-Line V4 Gen 31 EMA, 1,003,963 parameters, BF16 on an NVIDIA GeForce RTX 5090. SHA-256 `5ca6663009d52e8037df44c3e648ff2fbc6b918814fd719a7ec34efdfdd25b23`.
* **Deals.** 791400000–791400999, inclusive. Standard nine-tile openings with no boost. The actor sees the pending hint and tracks the ordinary deck and bonus cycle. Each deal has a separate pseudorandom stream for search and for the game.
* **Search.** The production PUCT actor uses the original milestone values 1, 2, 4, 8 and coefficient 0.14. It performs 1,024 simulations on each move, with root noise and move sampling disabled. The objective is unchanged. The game stops after the final merge or when no swipe is legal.
* **Work.** 1,967,194,112 simulations for counted moves. 34.2 minutes in the benchmark process, including compilation, padded work and recording. All games ran to completion.
* **Verification.** The Rust engine checked 1,921,088 moves for legality and consistency with the card counter. It reproduced every game’s move count, score, highest rank and first turn reaching each threshold. When visits tied, the verifier allowed any tied maximum. At the terminal step it checked that a legal final board could yield the recorded score and rank. The audit leaves equivalence of the two random draw distributions untested.
