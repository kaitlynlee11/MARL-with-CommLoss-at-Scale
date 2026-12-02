# Results and Discussion: Communication Scheduling for Multi-Agent Navigation

## 1. Baseline policies across 15 training seeds

The baseline experiments establish the navigation–communication trade-off for independently trained full-communication, fixed-five-step, and no-communication policies. All three conditions use training seeds 42–56 and the same 500 held-out scenarios per seed, yielding 7,500 evaluation episodes per policy. The environment contains three agents and three static landmarks, with minimum pairwise radial center spacing of 0.4 units separately for initial agent positions and landmark positions. This spacing is a reset constraint; agents can subsequently approach or collide. Episodes last 100 steps, local sensing has radius 0.6, and landmark coverage has radius 0.1. Success requires simultaneous coverage of all landmarks at the final step, while coverage measures the final fraction covered. Collisions are recorded without terminating an episode. These definitions distinguish successful task completion from collision-free navigation.

Reported means weight the 15 training seeds equally. Unless otherwise stated, intervals are 95% percentile bootstrap intervals over training seeds, using 20,000 resamples; evaluation episodes are not treated as independent training replicates. Task return accumulates the shared base reward, consisting of negative nearest-agent landmark distances and an overlapping-pair penalty, excluding communication costs and training bonuses. Higher, less negative return is preferable. The first four studies below use the expanded 500-episode held-out cohort; the communication-loss and larger-team studies retain their original 200-episode cohorts. Adaptive outcomes reused in the ablation and warm-start comparisons represent the same evaluation cohort, not independent replications. This discussion draws only on the six specified reports outside `docs/exploratory-results`.

| Baseline | Success, mean [95% interval] | Final coverage | Task return | Collision step rate | Attempted packets/episode |
| --- | --- | --- | --- | --- | --- |
| Full communication | 89.29% [87.16%, 91.19%] | 95.05% | −27.687 | 4.86% | 600 |
| Fixed five-step communication | 90.43% [89.31%, 91.39%] | 95.61% | −27.774 | 4.77% | 120 |
| No communication | 85.97% [83.19%, 88.72%] | 93.16% | −30.911 | 5.83% | 0 |

Periodic communication reduces attempted traffic by 80% relative to full communication while retaining a comparable success rate. Its success point estimate is 1.14 percentage points higher, although the overlapping marginal intervals and absence of a reported paired interval for this contrast do not establish superiority. Full communication has a slightly better task-return mean, showing that final success and cumulative navigation quality need not rank policies identically. The no-communication baseline has lower success and coverage, a more negative return, and more collision steps. However, these are separately trained policies: their differences cannot isolate the causal benefit of messages from differences in the learned navigation strategies.

Between-seed success variability is also lowest for fixed communication: its sample SD is 2.14 percentage points, compared with 4.13 for full communication and 5.63 for no communication. Thus, within this training procedure and zero-loss environment, transmitting every fifth step provides a favorable empirical compromise between traffic, task completion, and reproducibility across training seeds. [Baseline results](../baseline-15-seeds-results.md).

## 2. Adaptive scheduler across 15 training seeds

The adaptive scheduler jointly learns movement and transmission after initializing its actor from the corresponding full-communication baseline. Its critic and optimizer are fresh. This procedure adds seed-specific optimization to the initializer’s training work and uses a different shaping objective; comparison with the original baselines therefore does not control training compute or initialization. Additional adaptive training averages approximately 13.33 million world steps per seed, beyond the 8.96-million-step baseline training budget associated with the initializer study.

On the 500-scenario cohort, adaptive success is **90.69% [89.83%, 91.51%]**, final coverage is 95.70%, and task return is −28.671. Mean attempted traffic is only **0.2099 packets per episode**, with a collision step rate of 5.06% [4.83%, 5.31%]. The success point estimate exceeds the full and no-communication baselines by 1.40 and 4.72 percentage points, respectively, but exceeds fixed-five-step communication by only 0.27 percentage points. Traffic falls by approximately 99.97% relative to full communication and 99.83% relative to fixed communication. These reductions describe episode averages, not hard limits on individual trajectories.

The aggregate point estimates satisfy the predefined targets of success strictly above 90% and traffic strictly below 120 packets per episode. Ten of the 15 seeds satisfy both targets individually. Nevertheless, the success interval extends below 90%, so target attainment should be stated as a point-estimate result rather than a confidence-qualified performance guarantee. Adaptive also has a slightly higher collision step rate and a more negative task return than the full and fixed baselines. Consequently, the principal observed advantage is high final completion with very low traffic, rather than uniform improvement across navigation metrics.

The source of this efficiency is important: 14 of the 15 adaptive policies transmit no packets anywhere in their 500 held-out episodes. All observed transmissions come from seed 45. The resulting behavior is predominantly communication avoidance, motivating a direct intervention to determine how much the measured performance depends on the few messages that remain. [Adaptive results](../adaptive-15-seeds-results.md).

## 3. Communication ablation of the trained adaptive policies

The ablation evaluates the same adaptive checkpoints on exactly the same scenarios while forcibly setting every transmit gate to zero. Movement retains the original deterministic joint-action selection; the intervention does not substitute another policy or renormalize movement probabilities. Recurrent state continues to evolve from the observations available after messages are removed, allowing subsequent movement to change. This is an evaluation intervention on a frozen policy, not an additional training condition.

Forced silence changes success from **90.693% to 90.600%**, a paired difference of **−0.093 percentage points [−0.280, 0.000]**. Final coverage decreases by 0.067 percentage points, collision step rate increases by 0.028 percentage points [0.000, 0.083], and task return decreases by 0.0845 [−0.2536, 0.0000]. The reported seed-bootstrap intervals include zero. These small aggregate changes indicate limited measured dependence on communication in this evaluated cohort; they do not establish equivalence or rule out meaningful effects under other conditions.

Only 204 of the 7,500 normal adaptive episodes contain any transmissions, or 2.72%. All already-silent normal trajectories reproduce exactly under the intervention. Across the paired episodes, removing communication converts 22 successes into failures and 15 failures into successes, giving seven fewer successes overall. The changes are concentrated in the single transmitting seed. Accordingly, these data offer little support for attributing the adaptive scheduler’s aggregate navigation performance to frequent information exchange. They also provide only one training-seed instance of a policy that actually communicates on this cohort, limiting conclusions about communication-dependent policies more broadly.

The ablation further illustrates why success alone is insufficient as a safety measure. Although normal adaptive success exceeds 90%, 69.92% of episodes contain at least one collision. A collision step rate near 5% indicates relatively infrequent collision steps within episodes, not predominantly collision-free trajectories. [Communication-ablation results](../adaptive-communication-ablation-results.md).

## 4. Warm-start no-communication control

The warm-start control tests whether transferred navigation behavior and additional optimization can improve performance without transmitting. For each seed, it uses the exact actor initializer employed by adaptive, a matching fresh critic initialization, a fresh optimizer, the same navigation-shaping terms, and the same completed world-step and optimizer-update budgets. Evaluation uses the final checkpoint at the matched budget. The control has five movement actions, whereas adaptive has ten joint movement/transmission actions; matching optimization budgets therefore does not make their action spaces or exploration behavior identical.

Warm-start no communication reaches **89.20% success [88.24%, 90.09%]**, compared with 85.97% for the original no-communication baseline and 90.69% for adaptive. The paired improvement over the original baseline is **3.227 percentage points [0.267, 6.293]**. Coverage increases from 93.16% to 95.14%, task return improves from −30.9112 to −28.2994, and collision step rate falls from 5.83% to 4.81%. Thus, a substantial improvement over the original no-communication policy is achievable without any messages. This control changes initialization, additional optimization, and training objective together, so it does not identify the individual contribution of each component.

Relative to adaptive, warm-start no communication has 1.493 percentage points lower success, with a paired interval of [−2.893, −0.133]. However, it also has a lower collision step rate by 0.253 percentage points [−0.487, −0.036] and a better task return by 0.3717 [0.0193, 0.7359]. These nominal paired intervals exclude zero for the reported contrasts, but they do not imply that one policy dominates all objectives. Adaptive achieves greater final completion and coverage, while warm-start no communication achieves better cumulative return and fewer collision steps.

Taken together with the ablation, this comparison changes the interpretation of the original adaptive-versus-none gap. Matching the warm start and optimization procedure closes much of that gap, while removing messages from the adaptive policy itself has little aggregate effect. The remaining success difference between adaptive and the separately trained warm-start control therefore cannot be attributed solely to the messages delivered during evaluation. Differences in action representation and learned optimization trajectories remain plausible contributors. [Warm-start control results](../warm-no-communication-results.md).

## 5. Frozen-policy comparison under communication loss

The loss experiments evaluate the existing zero-loss-trained policies at independently sampled per-packet loss rates of 10%, 25%, and 50%, without retraining or checkpoint reselection. Each condition uses 200 matched scenarios per seed. Loss rates are configured in the evaluator, but the actors receive neither a loss-rate observation nor acknowledgments. The experiment therefore tests robustness to packet loss, rather than adaptation by explicitly loss-aware schedulers. Physical scenarios and scenario-indexed channel draws are paired across policies and loss conditions.

| Packet loss | Adaptive success | Full success | Fixed-five-step success | No-communication success |
| --- | --- | --- | --- | --- |
| 10% | 90.23% | 88.57% | 87.63% | 85.13% |
| 25% | 90.30% | 88.67% | 85.80% | 85.13% |
| 50% | 90.33% | 88.33% | 77.03% | 85.13% |

Adaptive success and coverage remain nearly unchanged across the tested rates, with approximately 0.23 attempted packets per episode. Successfully delivered packets decline from about 0.21 at 10% loss to 0.12 at 50% loss. This robustness is consistent with the near-silent behavior identified by the ablation, and should not be interpreted as evidence that the scheduler recognizes the loss rate and adjusts its communication strategy. Full communication also retains relatively stable success, while sending 600 packets per episode and delivering approximately 539.06, 449.55, and 300.02 at the three loss rates. It has the lowest collision step rate among the four policies in each loss condition, ranging from 4.73% to 4.89%.

Fixed-five-step communication is more sensitive to loss. Between 10% and 50% loss, success falls by 10.60 percentage points, coverage decreases from 94.43% to 90.10%, task return deteriorates from −28.55 to −30.47, and collision step rate rises from 4.86% to 5.45%. At 50% loss, its success interval is [72.27%, 81.67%], compared with [89.37%, 91.27%] for adaptive and [86.63%, 89.93%] for full communication. The results are consistent with greater vulnerability when an already sparse periodic message stream is further thinned by loss; the experiment does not isolate the underlying mechanism.

The no-communication entries reuse the same verified 200-episode baseline measurements at each loss rate, rather than representing additional simulations. Their 85.13% success exceeds fixed communication by 8.10 percentage points at 50% loss, despite a higher collision step rate. These reference values differ from the expanded 500-episode baseline because they use the original cohort. Likewise, comparisons against zero loss must use the saved 200-episode zero-loss references, not the expanded means. Seed-bootstrap intervals quantify variation across trained policies conditional on the sampled scenarios and channels; they do not provide independent replication over channel realizations. [Communication-loss results](../scheduler-loss-comparison-results.md).

## 6. Transfer to larger teams at zero communication loss

The final study transfers the frozen three-agent policies to environments containing 5, 10, or 20 agents and the same number of landmarks. No larger-team retraining or checkpoint selection is performed. Shared decentralized actors retain their 28-value local observation, including at most three visible peers and landmarks; the original centralized critic is not used for inference. Each policy and training seed is evaluated on 200 matched scenarios per team size, totaling 36,000 episodes.

| Agents/landmarks | Policy | Success | Final coverage | Collision step rate |
| --- | --- | --- | --- | --- |
| 5/5 | Adaptive | 73.93% | 90.19% | 15.83% |
| 5/5 | Full | 70.53% | 88.82% | 16.79% |
| 5/5 | Fixed five-step | 73.03% | 89.65% | 16.38% |
| 5/5 | None | 67.80% | 87.09% | 16.90% |
| 10/10 | Adaptive | 28.13% | 76.52% | 51.26% |
| 10/10 | Full | 20.00% | 70.11% | 54.77% |
| 10/10 | Fixed five-step | 23.03% | 71.86% | 54.33% |
| 10/10 | None | 17.93% | 67.68% | 55.83% |
| 20/20 | Adaptive | 0.80% | 51.08% | 92.78% |
| 20/20 | Full | 0.30% | 42.88% | 95.10% |
| 20/20 | Fixed five-step | 0.33% | 44.18% | 94.76% |
| 20/20 | None | 0.13% | 39.99% | 95.96% |

Adaptive has the strongest success, coverage, and collision-step point estimates at all three team sizes. Its success intervals are [72.07%, 75.87%] at five agents, [25.17%, 31.27%] at ten, and [0.33%, 1.37%] at twenty. Nevertheless, absolute performance deteriorates sharply with scale: even the best policy completes fewer than 1% of twenty-agent episodes. At that size, adaptive covers approximately half the landmarks on average, whereas all policies experience at least one collision in every evaluated episode. The distinction between partial coverage and simultaneous all-landmark success becomes increasingly consequential as the number of required goals grows.

Communication costs scale differently from task performance. Full communication requires 2,000, 9,000, and 38,000 directed packets per episode at the three team sizes, consistent with the N(N−1) all-to-all link count over 100 steps. Fixed communication uses one fifth of those totals. Adaptive attempts only 0.43, 0.57, and 0.04 packets per episode, respectively. Its stronger relative performance therefore does not demonstrate successful scaling through extensive message exchange, and its small absolute traffic does not compensate for the collapse in complete-task success.

Cross-size interpretation also requires care. All larger-team environments preserve the 0.4-unit spacing constraints and the original [−1,1] square, but use sequential rejection sampling because whole-configuration rejection is impractical for dense twenty-agent layouts. This changes the reset distribution relative to the three-agent studies. Increasing team size also increases density and the number of landmarks that must be covered simultaneously, while the local observation capacity remains fixed. The study consequently measures transfer into larger, denser tasks under this sampler, not an isolated effect of agent count. Raw task returns also scale with the number of landmarks and should not be read as directly comparable scores across team sizes. [Larger-team results](../scheduler-team-size-zero-loss-results.md).

Across these experiments, the strongest supported conclusion is that high three-agent completion can coexist with nearly zero communication after warm-started optimization. The ablation and matched-budget control substantially qualify any attribution of that performance to online information exchange. Packet-loss robustness is favorable for the selected adaptive policies but is largely consistent with low communication dependence, while larger-team transfer exposes substantial limitations in both complete coverage and collision behavior. The evidence supports effective low-traffic navigation in the evaluated three-agent setting, with unresolved challenges in demonstrating a communication-specific advantage and maintaining performance as team size and density increase.
