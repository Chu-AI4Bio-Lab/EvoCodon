# DPO

EvoCodon provides an asynchronous actor-learner framework for Direct Preference Optimization. The core owns policy/reference loading, actor processes, a multiprocessing queue, sequence log-probabilities, standard DPO updates, checkpointing and weight synchronization.

Candidate generation and preference construction are delegated to a `PreferenceProvider`. A provider may implement its own biological objectives, filters, scorers, normalization and pair construction without changing the learner.
