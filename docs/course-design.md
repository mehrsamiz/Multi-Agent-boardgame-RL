# Course-era Phase 2 design notes

This document describes the original agents for the Winter 2025 artificial intelligence course project. The training follow-up has its own policy implementations and results. [Trained Phase 2 experiment](../experiments/phase2/README.md)

## State abstraction

*Hand of the King* uses a 6×6 board with 35 house cards and Varys. A move changes the accessible row and column, the player’s card holdings, and potentially who controls a banner. The course project compared ways to represent these decisions without storing a separate value for each complete board arrangement.

```text
                         Hand of the King
                         /              \
          Tabular Q-learning          Evolutionary search
          /        |        \          /                \
       Exact    Compact    Hybrid    Per-move search   Offline weights
       Banners  Counts     Features                    and companion scoring
```

## Tabular Q-learning

### Exact

The intended state was a pair of sorted sets of banners controlled by the active player and opponent. The board position of the target card served as the action key.

```math
s = \left(\mathrm{sort}(B_{\mathrm{player}}),\ \mathrm{sort}(B_{\mathrm{opponent}})\right).
```

The update uses the immediate reward and the highest estimated value among the legal next actions. Here, $\alpha$ is the learning rate and $\gamma$ is the discount factor.

```math
Q(s,a) \gets Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right].
```

### Compact

Compact groups positions by the two banner counts and a binary indicator for whether the candidate move gains a banner. The result is a smaller feature space that can assign the same state to different boards.

```math
\phi(s,a) = \left(N_{\mathrm{player}},\ N_{\mathrm{opponent}},\ \mathbf{1}_{\mathrm{banner\ gain}}\right).
```

The intended reward was ten points for each banner of net change between the two players. The original implementation applies a one-step update toward the reward.

### Hybrid

Hybrid used six candidate features: change in banner ownership, whether the house is secured, opponent cards in that house, original house size, current banner margin, and whether the move clears a house. Its planned reward combined four signals.

```math
r = 15\,\Delta B_{\mathrm{player}}
    + 8\,\mathbf{1}_{\mathrm{secure}}
    + 4\,\mathbf{1}_{\mathrm{disrupt}}
    + 5\,\Delta M.
```

Here $\Delta B_{\mathrm{player}}$ counts newly acquired banners, $\Delta M$ is the positive change in banner margin, and the indicators mark crossing a house majority threshold or reducing the opponent’s holdings in the selected house.

### Exploration and persistence

All three course-era policies used epsilon-greedy selection. Exact used $\epsilon=0.15$. Compact and Hybrid used $\epsilon=0.10$ and $0.05$, respectively, with optimistic initial values of $20$ and $30$ for unseen entries. Optimistic values can favor exploring unvisited actions. Exact and Compact loaded local pickle tables and registered an exit handler to save updates.

## Evolutionary agents

The per-move genetic agent evolves seven weights for banner control, strategic houses, blocking, rarity, cards collected, board flexibility, and clearing a house to earn a companion. The course configuration uses 20 candidates, 50 generations, and a mutation probability of 0.1. Companion choices use random sampling.

The offline agent uses six weighted features, including house security and card alignment. For a companion choice, it scores a generated set of candidates. Ramsay and Jaqen enumeration is capped at 20 combinations each.

```math
a^{\star}_{\mathrm{companion}}
    = \arg\max_{a \in \mathcal{A}_{\mathrm{candidates}}} f_{\mathrm{eval}}(a,\mathbf{w}).
```

The legacy offline trainer used 20 candidates, 15 generations, and a mutation probability of 0.15. The trained follow-up in the main README evolves six weights offline with ten candidates over eight generations and uses a corrected fitness calculation based on official game outcomes. [Reference training protocol](../experiments/phase2/README.md#training-and-evaluation)

## Original agent comparison

| Agent | Representation | Course-era search or exploration | Companion choices |
| --- | --- | --- | --- |
| Exact | Owned-banner sets and board locations | Epsilon-greedy, 0.15 | Random sampling |
| Compact | Banner counts and gain flag | Epsilon-greedy, 0.10, optimistic value 20 | Sampled candidates |
| Hybrid | Six tactical features | Epsilon-greedy, 0.05, optimistic value 30 | Sampled candidates |
| Genetic heuristic | Seven heuristic weights | Genetic search before each board move | Random sampling |
| Offline evolution | Six heuristic weights | Offline genetic search | Heuristic scoring over generated candidates |

## Implementation limitations

The original Q-learning code sometimes used the length or keys of the banner dictionary, which contains all seven houses throughout the game. Those expressions missed changes in banner ownership. The original offline fitness also compared the lengths of those dictionaries, so it returned zero even for a winning game. The follow-up learns from actual banner ownership and scored outcomes. Its training curves summarize one run and its held-out results are reported separately. [Phase 2 training protocol](../experiments/phase2/README.md)
