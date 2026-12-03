# Methods and Experimental Protocols for Multi-Agent Navigation with Communication Scheduling

## 1. Baseline policies across 15 training seeds

### Environment, observations, and communication

We studied cooperative navigation using the PettingZoo-compatible MPE2 SimpleSpread adapter. Baseline training involved three agents and three static landmarks in an initial-position square of [−1, 1]². Agent starts and landmark positions were sampled with minimum pairwise Euclidean center distances of 0.4 units, applied separately within each entity set. No additional agent-to-landmark exclusion distance was imposed. The three-agent environment used whole-configuration rejection sampling. Spacing constraints applied at reset, including curriculum resets, rather than restricting subsequent motion. Episodes continued for 100 steps regardless of collisions or early landmark coverage.

Agents observed their own position and velocity, up to three nearby agents and three nearby landmarks within a sensing radius of 0.6, and a pooled message inbox. Each visible-entity slot contained relative coordinates and a visibility indicator; unused slots were zero-padded. The observation comprised 28 values: four self-state values, nine peer-slot values, nine landmark-slot values, and six inbox values. Landmarks were covered when an agent was within 0.1 units. Success required all landmarks to be covered simultaneously at the final step. Collision steps contained at least one overlapping agent pair; in the three-agent adapter, overlap corresponded to center distance below 0.3 units. A successful episode could therefore contain collisions.

Communication used the original all-to-all position/velocity protocol. A transmitting agent attempted one directed packet to every other agent, without a distance-based communication cutoff. Each payload contained four float32 values: sender position and velocity in two dimensions. Messages became available at the next observation, with a five-step time-to-live. The receiver pooled valid cached payloads into their mean, the fraction of senders represented, and normalized mean message age. These experiments did not use the exploratory landmark-location, coverage-status, or radius-limited communication extension.

We compared three fixed transmit schedules: full communication at every step, no communication at any step, and periodic communication at steps satisfying t mod 5 = 0, with t starting at zero. For three agents, these schedules generated 600, 0, and 120 directed packet attempts per 100-step episode, respectively. Baseline training and the principal held-out evaluations used zero packet loss, so attempted and delivered packet counts were identical. Fixed schedules were imposed externally; they did not possess independently learned scheduling coefficients.

### Policy architecture and optimization

Each schedule was trained independently from scratch for seeds 42–56 using a shared decentralized recurrent actor and a centralized team-value critic. The actor encoded the 28-value observation through a 64-unit linear layer with tanh activation, followed by a 64-unit GRU cell and a categorical head over five movement actions. Actor weights were shared among agents, while recurrent hidden states were agent-specific and reset between episodes. The critic used a 36-value centralized training state and two 64-unit tanh hidden layers. It was not used for decentralized evaluation.

Optimization used a MAPPO-style clipped PPO objective, a squared normalized value loss, and entropy regularization. The discount factor was 0.99, GAE parameter 0.95, PPO clipping threshold 0.2, value-loss coefficient 0.5, and gradient-norm limit 0.5. Adam used epsilon 10⁻⁵. PopArt target normalization preserved unnormalized value predictions. Sixty-four environments supplied 100-step rollouts, corresponding to 6,400 world transitions per update; a world transition advanced all three agents. Recurrent memory was reset at episode boundaries and replayed within training sequences. One CPU thread was used per training worker.

| Training setting | Initial phase | Refinement phase |
| --- | --- | --- |
| Additional world steps | 8,320,000 | 640,000 |
| Learning rate | 0.0005 | 0.0003 |
| PPO epochs per update | 5 | 3 |
| Nominal minibatch size | 2,048 | 6,400 |
| Recurrent sequence length | 25 | 100 |
| Entropy coefficient | 0.002 | 0.001 |
| Gradient clipping | Joint actor/critic norm | Separate actor and critic norms |
| Full-coverage training bonus | 5 | 10 |
| Assignment-potential coefficient | 5 | 5 |

Every baseline policy received 8,960,000 world steps, equivalent to 89,600 full-length training episodes. Refinement retained network and optimizer states from the initial phase, while simulator and random-number states were restarted according to the saved continuation protocol. During the first million initial-phase world steps, a near-landmark reset curriculum was annealed toward the ordinary environment distribution; refinement used ordinary resets.

To distinguish evaluation scoring from optimization, let Dₜ be the sum of nearest-agent distances over landmarks, Cₜ the number of overlapping agent pairs, Kₜ the number of covered landmarks, and Sₜ the indicator of complete simultaneous coverage. All six studies retained the frozen evaluation reward

```text
r_task(t) = −0.5 D_t − C_t / N
R_task = sum_t r_task(t).
```

This is `legacy-distance-v0`: its distance term remains active at full coverage. Baseline training additionally used

```text
r_baseline(t) = r_task(t) + K_t + b S_t
                + 5 [0.99 Φ(s_(t+1)) − Φ(s_t)],
```

where b was 5 initially and 10 during refinement, and Φ was the negative minimum-distance one-to-one assignment cost between agents and landmarks. Baseline training did not impose an attempted-packet penalty. The numerical adaptive-penalty defaults present in baseline configuration files were inactive in this training branch. Reported task returns excluded all added shaping terms. The newer general reward description in `docs/task-return.md` does not replace the scoring preserved in these experiments.

### Checkpoint selection and held-out evaluation

Validation used 100 batched worlds initialized with validation RNG seed 100000, evaluated at the first update, every 50 updates, and the phase endpoint. Baseline early stopping was disabled. Checkpoint selection ranked validation success first and coverage second, considering the best checkpoint from each phase. Consequently, a final evaluated baseline checkpoint could originate in the initial phase rather than the final training iteration.

All 15 policy seeds were evaluated on the same 500 held-out scenario seeds, 400000–400499, producing 7,500 episodes per schedule and 22,500 baseline episodes. The first 200 scenarios were retained from the original evaluation; the additional 300 were evaluated using unchanged checkpoints and the frozen historical simulator. Held-out outcomes did not select checkpoints or extend training. Deterministic evaluation used categorical argmax actions with recurrent state reset per episode. [Baseline report](../baseline-15-seeds-results.md); [frozen baseline training procedure](../../results/baseline-agent-spacing04-15-seeds-20261109/source/limited_comm/study.py).

## 2. Adaptive scheduler across 15 training seeds

### Initialization and learned transmission

For each seed, the adaptive actor initialized its encoder and recurrent weights from that seed’s selected full-communication baseline. The movement head was duplicated into ten joint movement/transmission actions. Duplicated movement logits received silent/transmit bias offsets of log(0.9) and log(0.1), respectively, preserving the initializer’s movement marginal while assigning an initial stochastic transmission probability of 0.1. Deterministic inference initially favored silence. Movement and transmission then learned jointly; the navigation component was not frozen. A new centralized critic, optimizer, and value-normalization state were created.

The adaptive training reward was

```text
r_adaptive(t) = K_t + 10 S_t − 5 C_t
                − (0.05 + λ_k) A_t
                − 0.01 (1 − S_t) − 0.5 D_t (1 − S_t),
```

where Aₜ counted attempted directed packets and λₖ was a nonnegative dual multiplier held fixed during PPO update k’s rollout. Attempted packets were charged irrespective of delivery. Unlike the evaluation reward, the adaptive distance penalty vanished at complete coverage. Adaptive training used neither assignment-potential shaping nor the baseline reset curriculum.

After each PPO update, the multiplier followed projected dual ascent:

```text
λ_(k+1) = max[0, λ_k + 0.02 (ρ_k − 0.18)],
ρ_k = rollout attempted packets / (6 × 64 × 100),
λ_0 = 0.
```

The stochastic training target was therefore 18% of full traffic. The deterministic acceptance criterion was separate: final success strictly above 90% and mean attempted traffic strictly below 20% of full traffic, or 120 packets per episode. This was an episode-average criterion, not a hard per-episode packet limit.

### Optimization, stopping, and final coefficients

Adaptive PPO retained the common architecture, discounting, GAE, clipping, and PopArt settings, with learning rate 0.0001, three epochs per update, minibatches of 2,048, recurrent sequences of length 25, entropy coefficient 0.002, and separate actor/critic gradient clipping. Training used 64 parallel worlds and 100-step rollouts. Validation used 200 batched worlds with RNG seed 100000 at the first update, every 25 updates, and the endpoint. A validation pass triggered an independent 200-episode confirmation in the original environment, scenario seeds 500000–500199. Training stopped after confirmation-qualified target attainment or at the 100-million-world-step ceiling. The protocol retained a validation-selected fallback if the ceiling was reached.

The actual additional budgets across the 15 selected adaptive runs ranged from 10.72 to 17.44 million world steps, averaging 13.333 million. The full-communication initializer study required 8.96 million world steps per seed, reported separately from adaptive optimization. The adaptive-versus-original-baseline comparison was thus not compute-matched. Final evaluation used the same 500 held-out scenarios as the expanded baseline, with no checkpoint reselection; adaptive outcomes were reused in the ablation and warm-start comparisons rather than treated as independent replications.

The fixed reward coefficients were identical across adaptive seeds: covered-landmark weight 1, complete-coverage weight 10, collision-pair penalty 5, base packet penalty 0.05, unfinished-step penalty 0.01, and gated-distance penalty 0.5. The **mean final stored dual multiplier was 0.136100**, with seed sample SD 0.185552 and range 0–0.460197. Thus, the mean stored combined packet coefficient, 0.05 + λ, was **0.186100**. The saved multiplier was the value after the final dual update; the packet coefficient actually used during the final rollout averaged **0.185915**. Neither coefficient was applied as an additional inference-time decision rule: frozen transmit decisions came from the actor’s categorical head. [Adaptive protocol](../adaptive-15-seeds-protocol.md).

## 3. Communication ablation of the trained adaptive policies

The ablation was an intervention on the 15 frozen adaptive actors, with no additional training. Each selected checkpoint was evaluated normally and with every transmit gate forcibly replaced by zero on exactly the same 500 held-out scenarios. The disabled condition retained the movement component of the original deterministic ten-action joint argmax. It did not renormalize movement probabilities, replace the actor with a separately trained no-communication model, or force the original sequence of movement actions. Recurrent state evolved normally from counterfactual observations, allowing later movements to differ after messages were removed.

Each condition comprised 7,500 episodes. Normal adaptive outcomes were shared with the main adaptive evaluation, while the disabled condition supplied the paired counterfactual. The original 200 scenarios were preserved and the additional 300 used the same environment and checkpoint settings. Agent/landmark spacing, horizon, sensing, task-return scoring, and zero loss were unchanged. Scenario identifiers and reset-spacing diagnostics were paired, and every already-silent normal trajectory was required to reproduce exactly under forced silence.

We compared success, coverage, cumulative task return, collision-step and collision-episode rates, and attempted/delivered packets. Differences were calculated as disabled minus normal within each seed before aggregation. Success-to-failure and failure-to-success counts were recorded at the episode level. The intervention changed neither learned weights nor reward coefficients, so its final actor weights were exactly those of the corresponding adaptive policy. [Ablation protocol](../adaptive-communication-ablation-protocol.md).

## 4. Warm-start no-communication control

We trained an additional no-communication control for each seed to match adaptive’s initialization and completed optimization budget. Each control used the exact full-communication actor initializer used by adaptive. To reproduce the adaptive critic initialization, construction followed the same seeded ten-action model initialization before replacing only its actor with the initializer’s five-action movement actor. Encoder, recurrent, and movement-head weights therefore matched the original navigation initializer, while the fresh critic matched adaptive’s initial critic. Optimizer and PopArt states were fresh. Saved initialization checkpoints audited actor equality, movement-marginal preservation, critic equality, and an empty optimizer state.

Transmission was zero throughout training and evaluation. The navigation reward matched adaptive’s covered-landmark, full-coverage, collision, unfinished-step, and gated-distance terms. No packet cost was incurred because no packet was attempted, and the dual multiplier was inactive. No assignment-potential shaping or reset curriculum was added. Learning rate, PPO epochs, minibatch and sequence sizes, environment count, rollout length, entropy coefficient, clipping, discounting, GAE, and normalization matched adaptive. The five-action control and ten-action adaptive actor nevertheless had different action spaces; the control did not receive dummy transmission actions.

For each seed, training matched the adaptive run’s actual world-step budget and optimizer-step count, rather than its unused ceiling. Early stopping was disabled. The additional budgets totaled 200 million world steps across the controls, with a mean of 13.333 million per seed. Including the shared initializer-study work gave a mean accounted training budget of 22.293 million world steps per seed. Actual Adam counters and zero training transmissions were audited.

The primary evaluated checkpoint was the final `last.pt` at the matched budget, corresponding to adaptive’s final target update. Validation-best control checkpoints were retained diagnostically but did not select reported outcomes. The control was compared with the original from-scratch no-communication baseline and adaptive using the same 500 scenarios per seed; baseline and adaptive outcomes were reused. This provided 7,500 episodes per group, with paired seed-level differences defined as warm-start no communication minus each reference. The original no-communication baseline remained a lower-compute reference. [Warm-start control protocol](../warm-no-communication-protocol.md).

## 5. Frozen-policy comparison under communication loss

The communication-loss study evaluated the selected zero-loss-trained adaptive, full, and fixed-five-step policies at packet-loss probabilities of 0.10, 0.25, and 0.50. No weights, checkpoints, observations, or schedule periods were changed. Loss rates were configured and known to the evaluator, but actors received neither a loss-rate observation nor acknowledgments. This tested frozen-policy robustness, not training or adaptation by explicitly loss-aware policies.

Each attempted directed packet underwent an independent Bernoulli delivery trial. Channel randomness was indexed by physical scenario, step, sender, and receiver. Draws were generated even for silent senders, allowing common random numbers across policies and loss rates without schedule-dependent changes in the random-number stream. Packet attempts, deliveries, drops, payload bytes, and realized loss were recorded. Failed delivery retained older cached information only until its ordinary time-to-live expired.

This study retained **200 scenarios per seed**, 400000–400199, rather than the expanded 500-scenario cohort. Fifteen seeds, three loss-tested policies, three loss rates, and 200 scenarios yielded 27,000 simulated episodes. Agent and landmark reset spacing remained 0.4, episodes lasted 100 steps, and collisions did not terminate execution. The separately trained no-communication policy was included using its verified 200-scenario baseline outcomes. Because it sent no packets and received no loss-rate input, these outcomes were loss-invariant references reused at all rates, not additional simulated episodes.

Policy comparisons used the shared success, coverage, return, collision, and packet metrics. Loss-induced changes were paired against each policy’s original 200-scenario zero-loss outcomes, avoiding comparison with expanded 500-scenario means. Checkpoint/source hashes were verified, fixed-schedule deliveries were independently reconstructed from channel draws, and zero-loss trajectories without transmissions were checked for exact invariance under loss. Across-seed packet intervals for fixed schedules could be degenerate because channel draws were shared across model seeds; such intervals did not quantify uncertainty over fresh channel realizations. [Communication-loss protocol](../scheduler-loss-comparison-protocol.md); [no-communication reference provenance](../scheduler-loss-comparison-results.md).

## 6. Transfer to larger teams at zero communication loss

The larger-team study transferred the selected three-agent adaptive, full, fixed-five-step, and original no-communication actors to 5, 10, and 20 agents with equal numbers of landmarks. No larger-team retraining, weight averaging, padding of learned weights, or checkpoint reselection occurred. Shared actors retained their 28-value observations, three peer/landmark slots, and independent per-agent recurrent states. The three-agent centralized critic was not used during evaluation.

The initial-position square, 0.4-unit within-set spacing constraints, static landmarks, sensing radius 0.6, coverage radius 0.1, zero loss, and 100-step horizon were retained. Whole-configuration rejection becomes inefficient at high density, so all three larger-team environments used sequential placement with rejection, bounded retries, whole-layout restarts, and final label permutation. This preserved bounds and minimum distances but changed the reset distribution relative to the three-agent baseline. All 600 layouts—200 for each team size—were precomputed, hashed, and checked across policies and model seeds. No scenario was discarded, replaced, or filtered. Matching scenario labels paired physical layouts within a team size, not across sizes.

For every team size, each policy seed used **200 scenarios**, 400000–400199. Four policies, 15 seeds, three team sizes, and 200 scenarios produced 36,000 episodes. Full traffic was N(N−1) × 100 directed attempts per episode: 2,000, 9,000, and 38,000 for N = 5, 10, and 20. Fixed-five-step communication used one fifth of those totals, original no communication used zero, and adaptive used its frozen learned gate without a hard packet cap. At zero loss, attempts and deliveries were required to match.

Success required simultaneous final coverage of all N landmarks. In addition to coverage, success, task return, and traffic, evaluation recorded collision-step rate, collision-episode fraction, and overlapping-pair counts because any-collision step rates may saturate in dense teams. Task return retained the distance sum and collision-pair penalty divided by N; return per agent was saved as an additional diagnostic. Raw returns were not interpreted as equal-difficulty scores across team sizes. Because team size, density, task cardinality, and the reset distribution differ from the original setting, this protocol measures frozen-policy transfer rather than an isolated effect of agent count. [Larger-team protocol](../scheduler-team-size-zero-loss-protocol.md).

Across all studies, training seeds were the independent units for aggregate means, sample SDs, and 95% percentile bootstrap intervals, using 20,000 resamples. Paired comparisons resampled the 15 seed-level differences rather than independent policy aggregates. Episode-level success intervals used Wilson intervals. Within-seed episode variances used sample denominators 199 and 499 for 200 and 500 episodes, respectively; these were kept distinct from variance across the 15 seed-level means. Data expansion retained the original scenarios and checkpoints. Frozen source snapshots, scenario IDs, checkpoint hashes, episode records, and independent recomputation of summaries supported reproducibility. Descriptive bootstrap intervals were not treated as substitutes for independent scenario/channel replication or multiplicity-adjusted confirmatory tests.

## Appendix: Final evaluated actor weights and training coefficients

### Numerical averages of learned actor parameters

The scheduling conditions do not have a common small vector of learned feature weights. Full, fixed, and no communication use imposed gate rules, while the adaptive schedule is encoded jointly with movement in its neural actor. To report the requested averages, we extracted the **75 selected checkpoints actually used for evaluation**: 15 each for full, fixed-five-step, original no communication, adaptive, and warm-start no communication. Checkpoint hashes were checked against the evaluation manifests. Actor weights and biases were separated; critic parameters, optimizer state, and PopArt buffers were excluded.

For a policy family, the signed-weight statistic below first averages all actor matrix-weight entries within a seed and then averages equally across the 15 seeds. The accompanying SD describes the 15 seed-level scalar means. The absolute-weight statistic averages the absolute values of the original weights before averaging seeds. Bias means are reported separately. Each five-action actor contains 26,688 matrix-weight entries and 453 biases; the adaptive actor contains 27,008 matrix-weight entries and 458 biases.

| Evaluated policy | Actor parameters, including biases | Signed weight mean ± seed SD | Mean absolute weight | Mean bias |
| --- | --- | --- | --- | --- |
| Full communication | 27,141 | 0.00007728 ± 0.00289377 | 0.137805 | −0.065793 |
| Fixed five-step communication | 27,141 | −0.00044771 ± 0.00255624 | 0.136881 | −0.059548 |
| Original no communication | 27,141 | 0.00015906 ± 0.00307726 | 0.136606 | −0.064791 |
| Adaptive communication | 27,466 | 0.00002600 ± 0.00299763 | 0.142335 | −0.095212 |
| Warm-start no communication | 27,141 | −0.00001071 ± 0.00296099 | 0.140344 | −0.069919 |

These are descriptive parameter statistics, not estimates of feature importance or interchangeable policy coefficients. Independently trained recurrent networks need not align hidden-unit representations, so elementwise averaging does not establish a valid substitute for the evaluated actors. All behavioral results use the individual seed checkpoints, not an averaged network. For completeness, the full elementwise means of every named actor tensor are exported as a separate descriptive artifact; no performance is claimed for those means. Communication ablation reuses adaptive’s identical weights, and loss/team-size tests reuse the same source actors, so these evaluation variants introduce no additional learned weight sets.

### Effective optimization coefficients

The coefficients below specify training objectives rather than neural-network weights. Penalty entries are positive magnitudes subtracted from the reward. The baseline columns describe the refinement objective; all three baseline families used the same phase-dependent objective. Adaptive and warm-start coefficients were constant across their 15 runs except for adaptive’s dual packet multiplier.

| Training component | Full / fixed / original none | Adaptive | Warm-start none |
| --- | --- | --- | --- |
| Covered-landmark bonus | 1 | 1 | 1 |
| Complete-coverage bonus | 5 initially; 10 in refinement | 10 | 10 |
| Collision-pair penalty | 1/3 | 5 | 5 |
| Distance penalty | 0.5, active at full coverage | 0.5, zero at full coverage | 0.5, zero at full coverage |
| Assignment-potential coefficient | 5 | 0 | 0 |
| Unfinished-step penalty | 0 | 0.01 | 0.01 |
| Active attempted-packet penalty | 0 | 0.05 + λ | No active term; Aₜ = 0 |
| Final stored dual multiplier, mean across seeds | Inactive | 0.136100 | Inactive |
| Final stored combined packet coefficient, mean | Inactive | 0.186100 | Inactive |

Because baseline selection could retain an initial-phase checkpoint, the complete-coverage bonus recorded in the selected checkpoint configurations averaged **8.6667 for full**, **8.3333 for fixed-five-step**, and **9.3333 for original no communication**. These values reflect a mixture of phase-specific metadata—5 or 10—not intermediate coefficients optimized during training. All baseline runs still completed both training phases, and all adaptive and warm-start selected checkpoints recorded complete-coverage weight 10. The warm-start control retained the nominal base packet coefficient 0.05 in the reward implementation, but its packet term was identically zero because transmission was disabled.

Full-precision parameter statistics, coefficient metadata, and checkpoint provenance are saved in [the weight-summary JSON](../../results/policy-weight-summary-20261202/summary.json), with [per-seed statistics](../../results/policy-weight-summary-20261202/per-seed-weight-statistics.csv), [per-tensor statistics](../../results/policy-weight-summary-20261202/per-tensor-weight-statistics.csv), and [elementwise mean actor tensors](../../results/policy-weight-summary-20261202/actor-parameter-elementwise-means.pt). The extraction can be reproduced without training or evaluation by running:

```powershell
.\.venv\Scripts\python.exe scripts/summarize_final_policy_weights.py
```

This methods summary uses the six retained experimental workflows and their frozen training/evaluation artifacts. Experiments under `docs/exploratory-results`, the exploratory landmark-sharing protocol, and general historical notes describing incompatible reward or collision-termination settings are excluded.
