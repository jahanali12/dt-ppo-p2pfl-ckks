# Code and Data Availability statement

This is the statement used in the manuscript's Code and Data Availability section:

> The code implementing the Digital Twin state store, simulated 6G/MEC network model, CKKS
> homomorphic encryption pipeline, PPO/DQN orchestrator and its surrogate training environment,
> and the full seven-baseline, six-way-ablation, three-scale, four-level-robustness experiment
> matrix (270 total runs at ten seeds each) described in this manuscript is available at
> `https://github.com/jahanali12/dt-ppo-p2pfl-ckks` under the MIT license, including the logged
> output (`results/all_runs.csv`) of the exact run set the manuscript's tables and figures are
> built from. The Low Carbon London smart-meter dataset used in this study is third-party data
> released by UK Power Networks under a CC-BY 4.0 license and is available from the London
> Datastore (https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households);
> it is not redistributed in the code repository. The 22 partition files used in this study, and
> the derived per-client processed dataset, are available from the corresponding author on
> reasonable request.

## Revision note

An earlier version of this repository (see git history) was a clean-room reimplementation whose
own README disclosed it had not been verified against the manuscript's published numbers. A peer
reviewer correctly identified this as a reproducibility gap. During revision, the authors
re-executed this exact codebase end to end against the real Low Carbon London data, found and
fixed four implementation defects (documented in `README.md` and in the manuscript's Results
section), and re-ran the complete 270-run experiment matrix at ten seeds per configuration. The
`results/all_runs.csv` now included in this repository is the direct, unedited output of that run
set and is what the manuscript's tables and figures are built from.

Not included in this repository, for size and licensing reasons: the raw Low Carbon London
partition files (third-party data, not redistributable here), the ~2 GB per-seed client-data
cache pickles, the trained PPO/DQN policy checkpoints (`.zip`, regenerable by re-running
`scripts/train_orchestrator.py` / the experiment scripts), and the Digital Twin SQLite store
(regenerable by re-running the experiment scripts; it is a working cache, not a source artifact).
These are all reproducible from the included code and the publicly available dataset using the
commands in `README.md`.
