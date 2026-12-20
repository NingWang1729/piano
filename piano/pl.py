"""
PIANO: Probabilistic Inference Autoencoder Networks for multi-Omics
Copyright (C) 2025 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

UMAP plotting.
"""

import os

import anndata as ad
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scanpy.pl import umap

__all__ = ['umap', 'plot_umaps']

def generate_distinct_colors(n):
    """
    Generate n colors as hex strings, evenly spaced around the color wheel.

    Hue h_i = i / n for i = 0, ..., n - 1 (endpoint excluded so the first and last colors differ).
    Saturation 0.65 and value 0.85 are fixed so colors are vivid but not neon.
    """
    hues = np.linspace(0, 1, n, endpoint=False)
    return [mcolors.to_hex(mcolors.hsv_to_rgb([h, 0.65, 0.85])) for h in hues]

def plot_umaps(adata, umap_labels, outdir, umap_key='X_umap', show_interactive=False,
               x_outlier_pct_threshold=None, y_outlier_pct_threshold=None):
    """Save one PNG per unique observation label as <umap_key>__<label>.png in outdir."""
    umap_labels = list(dict.fromkeys(umap_labels))
    adata_perm = ad.AnnData(obs=adata.obs[umap_labels])
    adata_perm.obsm['X_umap'] = adata.obsm[umap_key]
    adata_perm = adata_perm[np.random.permutation(np.arange(adata.shape[0]))].copy()  # Expensive, but avoids N x N sparse indexing cost

    if x_outlier_pct_threshold is not None:
        x = adata_perm.obsm['X_umap'][:, 0]
        xmin, xmax = np.percentile(x, [x_outlier_pct_threshold, 100 - x_outlier_pct_threshold])
        xpad = 0.05 * (xmax - xmin)
        xmin -= xpad
        xmax += xpad
    if y_outlier_pct_threshold is not None:
        y = adata_perm.obsm['X_umap'][:, 1]
        ymin, ymax = np.percentile(y, [y_outlier_pct_threshold, 100 - y_outlier_pct_threshold])
        ypad = 0.05 * (ymax - ymin)
        ymin -= ypad
        ymax += ypad
    if x_outlier_pct_threshold is not None and y_outlier_pct_threshold is not None:
        outliers = (x < xmin) | (x > xmax) | (y < ymin) | (y > ymax)
        print(f"{outliers.sum():,} / {len(outliers):,} cells ({outliers.mean()*100:.3f}%) outside X and Y outlier thresholds")
    elif x_outlier_pct_threshold is not None:
        outliers = (x < xmin) | (x > xmax)
        print(f"{outliers.sum():,} / {len(outliers):,} cells ({outliers.mean()*100:.3f}%) outside X outlier thresholds")
    elif y_outlier_pct_threshold is not None:
        outliers = (y < ymin) | (y > ymax)
        print(f"{outliers.sum():,} / {len(outliers):,} cells ({outliers.mean()*100:.3f}%) outside Y outlier thresholds")

    os.makedirs(outdir, exist_ok=True)
    for umap_label in umap_labels:
        # Scanpy's largest default palette has 102 colors; with more categories it plots every cell gray
        palette = None
        n_classes = 0
        if adata_perm.obs[umap_label].dtype.name == "category":
            n_classes = len(adata_perm.obs[umap_label].cat.categories)
            if n_classes >= 100:
                palette = generate_distinct_colors(n_classes)
        fig = umap(adata_perm, color=umap_label, palette=palette, return_fig=True)

        # Remove outliers from plot:
        if x_outlier_pct_threshold is not None:
            fig.axes[0].set_xlim((xmin, xmax))
        if y_outlier_pct_threshold is not None:
            fig.axes[0].set_ylim((ymin, ymax))

        # Place the legend below the plot, or drop it if it has too many entries
        legend = fig.axes[0].get_legend()
        if legend is not None:
            if n_classes >= 500:
                legend.remove()  # A legend with 500+ entries is larger than the plot itself
            else:
                legend.set_bbox_to_anchor((0.5, -0.1))
                legend.set_loc('upper center')
        fig.savefig(f'{outdir}/{umap_key}__{umap_label}.png', bbox_inches='tight')
        if show_interactive:
            plt.show()
        plt.close(fig)
