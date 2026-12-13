# Trained policies

Five initialization checkpoints in [warm](warm/) and 45 final checkpoints sit in this directory. The paired seeds are 1381, 2731, 4621, 6481 and 8017. Every final recipe starts from the corresponding seed's unpriced fit. The deployed ensemble averages the action scores of the five fitted networks before selecting a feasible operation.

| File stem before the seed | Fits | Training design |
|---|---:|---|
| `full` | 5 | Prices sampled in three dimensions, possible redraws during an order, gradual scaling of new prices over 720 updates and a zero-fee cross-entropy penalty of weight 0.05. |
| `no_switch` | 5 | No redraw during an order. |
| `old_sampler` | 5 | Mixture of two continuous three-dimensional price boxes. The larger box sometimes downweights the inspection or transfer coordinate. |
| `no_anchor` | 5 | No zero-fee penalty in the second stage. The demonstrations used at initialization are retained. |
| `no_curriculum` | 5 | Full fee scale from the start. |
| `price_blind` | 5 | The actor and critic see four zero fee features, while the reward still deducts the fees. |
| `lg` | 5 | Unpriced independent-order PPO. |
| `a2c` | 5 | Unpriced independent-order advantage actor–critic. |
| `lag` | 5 | Whole-cell PPO-Lagrangian trained on shifts at allowances of 12 and 24 readings. |

The 40 [metadata files](metadata/) describe the eight independent-order recipes. The [training curves](training_curves/) include their CSV histories and the `collector_*.json.gz` histories for whole-cell PPO. The five initialization curves live in [data/warm](../data/warm/). Figure S4 uses these records.

For reproducible checks of checkpoint identities, starting weights, demonstrations and initial decisions, see the [reproduction notes](../REPRODUCING.md). Section C of [Online Resource 1](../supplementary/Online_Resource_1.pdf) specifies the five recoded order features, the added inputs, the two teachers and the difference between individual fits and the deployed ensemble.
