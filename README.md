# AFCF

Official MATLAB implementation of the paper:

> **A General Anchor-Based Framework for Scalable Fair Clustering**
> Shengfei Wei\*, Suyuan Liu\*, Jun Wang, Ke Liang, Miaomiao Li†, Lei Luo†
>
> \* Equal contribution. † Corresponding authors.
>
> arXiv:2511.09889 · [Abstract](https://arxiv.org/abs/2511.09889) · [PDF](https://arxiv.org/pdf/2511.09889)

AFCF (Anchor-based Fair Clustering Framework) is a general, plug-and-play framework that lets an
arbitrary fair clustering algorithm run in linear time: a small set of demographically balanced
anchors is selected (FDAS), the fair clustering algorithm is run on the anchors only, a
fairness-constrained anchor graph is solved with ADMM, and the anchor labels are propagated to the
whole dataset.

## Abstract

Fair clustering is crucial for mitigating bias in unsupervised learning, yet existing algorithms
often suffer from quadratic or super-quadratic computational complexity, rendering them impractical
for large-scale datasets. To bridge this gap, we introduce the Anchor-based Fair Clustering
Framework (AFCF), a novel, general, and plug-and-play framework that empowers arbitrary fair
clustering algorithms with linear-time scalability. Our approach first selects a small but
representative set of anchors using a novel fair sampling strategy. Then, any off-the-shelf fair
clustering algorithm can be applied to this small anchor set. The core of our framework lies in a
novel anchor graph construction module, where we formulate an optimization problem to propagate
labels while preserving fairness. This is achieved through a carefully designed group-label joint
constraint, which we prove theoretically ensures that the fairness of the final clustering on the
entire dataset matches that of the anchor clustering. We solve this optimization efficiently using
an ADMM-based algorithm. Extensive experiments on multiple large-scale benchmarks demonstrate that
AFCF drastically accelerates state-of-the-art methods, which reduces computational time by orders
of magnitude while maintaining strong clustering performance and fairness guarantees.

## Quick Start

1. Unzip `AFCF2.zip`.
2. Place dataset file `lawschool.mat` in `./dataset/`
3. Run in MATLAB:

   ```matlab
   >> main
   ```

`main.m` runs the whole pipeline on one dataset (anchor selection, anchor clustering with SpFC,
the ADMM anchor graph and label propagation) and prints the clustering and fairness metrics
together with the running time.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{wei2025afcf,
  title   = {A General Anchor-Based Framework for Scalable Fair Clustering},
  author  = {Wei, Shengfei and Liu, Suyuan and Wang, Jun and Liang, Ke and Li, Miaomiao and Luo, Lei},
  journal = {arXiv preprint arXiv:2511.09889},
  year    = {2025}
}
```

## Contact

Shengfei Wei — weishengfei@nudt.edu.cn
Lei Luo — l.luo@nudt.edu.cn
