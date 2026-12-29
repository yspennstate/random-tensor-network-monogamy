# Monogamy of mutual information in random tensor networks at every bond dimension

The paper is `random-tensor-network-monogamy.tex` / `random-tensor-network-monogamy.pdf`; its figures are in `fig/`.

## Programs

Python 3 with numpy, scipy and matplotlib. Run from the `code/` folder, for example `python cyclic_check.py`. Some searches take hours.

- `code/cyclic_check.py`: Five region cyclic inequality for the exact order two entropy, sites of three pieces. Pure Python, small memory.
- `code/perc_lemma.py`: Percolation, four points: which candidate lemmas survive? Uses the exact enumeration of rc_mmi.
- `code/perc_tree.py`: Percolation on a tree with four marked points: check the factorisation of the margin exactly.
- `code/percolation_search.py`: Searches for a graph breaking the four point percolation inequality, and two stronger forms of it.
- `code/rc_fig.py`: I3 / w on the two-vertex graph as a function of the cluster weight q. Run: python rc_fig.py OUTDIR
- `code/rc_mmi.py`: Is monogamy special to the Ising weight? Random cluster model with cluster weight q, exact enumeration.
- `code/rc_search.py`: For which cluster weights q does monogamy survive? Batched hill climbing over edge probabilities.
- `code/rc_tree.py`: Random cluster monogamy on the tree with two middle points: expand the margin exactly.
- `code/rc_two.py`: Random cluster monogamy with two bulk vertices: exact positivity certificate.
- `code/rc_two_vertex.py`: The two-vertex graph with a bridge: monogamy fails for every q > 2.
- `code/rtn_check.py`: (1) the single-site moments of the rotated four-copy set; (2) the two rotated identities on random networks; (3) five-region cyclic inequality on random ferromagnetic networks. Pure Python.
- `code/rtn_figs.py`: Figures for the random tensor network paper. Small exact sums and a small sample; run: python rtn_figs.py OUTDIR
- `code/rtn_figs2.py`: Further figures for the random tensor network paper. Run: python rtn_figs2.py OUTDIR [name ...]
- `code/rtn_noise_check.py`: Noisy legs: exact average purity two ways, the two partial trace inequalities, and monogamy. numpy only.
- `code/rtn_search.py`: Is the four-spin coefficient of ln Z nonpositive for every ferromagnetic Ising network?
- `code/rtn_ties.py`: Five region cyclic inequality on networks with tied couplings (integers times ln(D)/2).

Programs that need an input file or a number take it on the command line; the docstring of each says which.
