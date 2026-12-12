import json
from pathlib import Path
import argparse 

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tools import iter_events, prepare_event
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.signal import correlate 
from run_config import RunConfig 
from selection import EventSelection 

def parse_args():
    parser = argparse.ArgumentParser(
        description="Cluster glitch waveforms for an observing run."
    )
    parser.add_argument(
        "--run",
        default="O4c_LHO",
        help="Run identifier, for example O4c_LHO",
    )
    parser.add_argument(
        '--selection',
        type=Path,
        help='Subset of events, if ignored uses whole observing run'
    )
    return parser.parse_args()


args = parse_args()
run = RunConfig.from_name(args.run)

RESULTS_FILE = run.correlation_file
DATA_PATH = run.data_path
CHANNEL_NAME = "calib_highpass"
if args.selection is None:
    OUTPUT_DIR = run.output_dir / "clustering"
else:
    selection = EventSelection.load(
        args.selection,
        expected_run=run.name,
    )
    names = set(selection.event_names)
    OUTPUT_DIR = (
        run.output_dir
        / "selections"
        / args.selection.stem
        / "clustering"
    )

N_PCA_COMPONENTS = 10
PCA_COMPONENT_OPTIONS = [20]
K_OPTIONS = [7]              # 5 is the best match by stability, but 7 reflects reality more imo  
N_BOOTSTRAPS = 20
BOOTSTRAP_FRACTION = 0.8


def align_by_peak(waveform):
    """Align the strongest absolute peak to the center."""
    peak_index = int(np.argmax(np.abs(waveform)))
    return np.roll(waveform, len(waveform) // 2 - peak_index)


def match_cluster_labels(reference_labels, candidate_labels):
    """
    Match candidate cluster numbers to reference cluster numbers using
    the maximum-overlap correspondence.
    """
    n_clusters = len(np.unique(reference_labels))
    contingency = np.zeros((n_clusters, n_clusters), dtype=int)

    for reference_label, candidate_label in zip(
        reference_labels,
        candidate_labels,
    ):
        contingency[reference_label, candidate_label] += 1

    reference_indices, candidate_indices = linear_sum_assignment(
        -contingency
    )

    mapping = np.empty(n_clusters, dtype=int)

    for reference_index, candidate_index in zip(
        reference_indices,
        candidate_indices,
    ):
        mapping[candidate_index] = reference_index

    return mapping[candidate_labels]


if args.selection is None:
    with RESULTS_FILE.open(encoding="utf-8") as file:
        correlated_glitches = json.load(file)

    names = set(correlated_glitches["glitch_names"])

if not names:
    raise ValueError("No events selected for clustering")

waveforms = []
event_names = []
dt_values = []

for event in iter_events(DATA_PATH, event_names=names):
    name = event["name"]

    prepared = prepare_event(
        event,
        channel_name=CHANNEL_NAME,
        whiten=True,
    )

    whitened = np.asarray(prepared["strain"], dtype=float)
    whitened_gps = np.asarray(prepared["gps"], dtype=float)
    dt = float(prepared["dt"])
    event_gps = float(prepared["event_gps"])

    start = int(np.searchsorted(whitened_gps, event_gps))
    end = int(np.searchsorted(whitened_gps, event_gps + 2.0))
    waveform = whitened[start:end]

    if waveform.size == 0:
        continue

    # Remove baseline offset.
    waveform = waveform - np.median(waveform)

    # Normalize each waveform independently.
    amplitude = np.max(np.abs(waveform))
    if amplitude == 0:
        continue

    waveform = waveform / amplitude

    # Roll the absolute peak to the centre of the waveform.
    waveform = align_by_peak(waveform)

    waveforms.append(waveform)
    event_names.append(name)
    dt_values.append(dt)


if not waveforms:
    raise RuntimeError("No usable candidate waveforms found")

length = min(len(waveform) for waveform in waveforms)
X = np.asarray(
    [waveform[:length] for waveform in waveforms],
    dtype=float,
)

if len(X) < 8:
    raise RuntimeError(
        f"Only {len(X)} usable waveforms; clustering needs more events"
    )

dt_values = np.asarray(dt_values, dtype=float)
dt = float(np.mean(dt_values))

if not np.allclose(dt_values, dt, rtol=1e-8, atol=1e-12):
    raise ValueError(
        "Candidate events have inconsistent sample intervals"
    )

print(f"Usable events: {len(X)}")
print(f"Common waveform length: {length}")
print(f"Sample interval: {dt} s")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
bootstrap_size = max(
    2,
    int(round(len(X) * BOOTSTRAP_FRACTION)),
)

sweep_results = {}
sweep_solutions = {}

for n_pca_requested in PCA_COMPONENT_OPTIONS:
    n_components = min(
        n_pca_requested,
        X.shape[0],
        X.shape[1],
    )

    pca = PCA(
        n_components=n_components,
        random_state=0,
    )
    coordinates = pca.fit_transform(X)

    explained_variance = float(
        pca.explained_variance_ratio_.sum()
    )

    print(
        f"\nPCA components={n_components}: "
        f"explained variance={explained_variance:.4f}"
    )

    for k in K_OPTIONS:
        if k >= len(X):
            continue

        reference_model = KMeans(
            n_clusters=k,
            n_init=20,
            random_state=0,
        )
        reference_labels = reference_model.fit_predict(coordinates)

        # Silhouette requires at least two non-identical clusters.
        if len(np.unique(reference_labels)) != k:
            continue

        reference_silhouette = float(
            silhouette_score(coordinates, reference_labels)
        )

        bootstrap_silhouettes = []
        bootstrap_stabilities = []

        for bootstrap in range(N_BOOTSTRAPS):
            indices = rng.choice(
                len(X),
                size=bootstrap_size,
                replace=False,
            )

            bootstrap_pca = PCA(
                n_components=n_components,
                random_state=bootstrap,
            )
            bootstrap_coordinates = bootstrap_pca.fit_transform(
                X[indices]
            )

            bootstrap_model = KMeans(
                n_clusters=k,
                n_init=20,
                random_state=bootstrap,
            )
            bootstrap_model.fit(bootstrap_coordinates)

            # Project every waveform with this bootstrap PCA model.
            all_projected = bootstrap_pca.transform(X)
            bootstrap_labels = bootstrap_model.predict(
                all_projected
            )

            matched_labels = match_cluster_labels(
                reference_labels,
                bootstrap_labels,
            )

            bootstrap_stabilities.append(
                float(
                    adjusted_rand_score(
                        reference_labels,
                        matched_labels,
                    )
                )
            )

            bootstrap_silhouettes.append(
                float(
                    silhouette_score(
                        all_projected,
                        bootstrap_labels,
                    )
                )
            )

        key = f"PCA{n_components}_K{k}"

        sweep_results[key] = {
            "n_pca_components": n_components,
            "n_clusters": k,
            "explained_variance": explained_variance,
            "silhouette": reference_silhouette,
            "bootstrap_mean_silhouette": float(
                np.mean(bootstrap_silhouettes)
            ),
            "bootstrap_mean_ARI_stability": float(
                np.mean(bootstrap_stabilities)
            ),
            "bootstrap_min_ARI_stability": float(
                np.min(bootstrap_stabilities)
            ),
        }

        sweep_solutions[key] = {
            "pca": pca,
            "coordinates": coordinates,
            "labels": reference_labels,
        }

        print(
            f"  k={k}: "
            f"silhouette={reference_silhouette:.4f}, "
            f"bootstrap stability="
            f"{np.mean(bootstrap_stabilities):.4f}, "
            f"min stability="
            f"{np.min(bootstrap_stabilities):.4f}"
        )

if not sweep_results:
    raise RuntimeError(
        "No valid PCA/KMeans configurations found"
    )

# Highest silhouette is used here only to select a starting result.
# The stability values remain in the output for manual review.
best_key = max(
    sweep_results,
    key=lambda key: sweep_results[key]["silhouette"],
)

best_result = sweep_results[best_key]
best_solution = sweep_solutions[best_key]

n_pca = best_result["n_pca_components"]
best_k = best_result["n_clusters"]
pca = best_solution["pca"]
coordinates = best_solution["coordinates"]
labels = best_solution["labels"]

print("\nSelected configuration:", best_key)
print("PCA components:", n_pca)
print("Selected cluster count:", best_k)
print("Silhouette:", best_result["silhouette"])
print(
    "Bootstrap stability:",
    best_result["bootstrap_mean_ARI_stability"],
)

(OUTPUT_DIR / "clustering_sweep.json").write_text(
    json.dumps(
        {
            "selected": best_key,
            "configurations": sweep_results,
        },
        indent=2,
        sort_keys=True,
    )
)

cluster_results = {
    "n_clusters": best_k,
    "n_pca_components": n_pca,
    "explained_variance": float(
        pca.explained_variance_ratio_.sum()
    ),
    "silhouette": best_result["silhouette"],
    "bootstrap_mean_ARI_stability": (
        best_result["bootstrap_mean_ARI_stability"]
    ),
    "clusters": {},
}

for cluster in range(best_k):
    members = [
        name
        for name, label in zip(event_names, labels)
        if label == cluster
    ]

    cluster_results["clusters"][str(cluster)] = members
    print(f"Cluster {cluster}: {len(members)} events")

(OUTPUT_DIR / "clusters.json").write_text(
    json.dumps(cluster_results, indent=2, sort_keys=True)
)

# Time relative to the aligned peak.
time = (
    np.arange(length) - length // 2
) * dt

fig, axes = plt.subplots(
    best_k,
    1,
    figsize=(12, 3 * best_k),
    sharex=True,
)

if best_k == 1:
    axes = [axes]

for cluster, ax in enumerate(axes):
    members = X[labels == cluster]

    for waveform in members:
        ax.plot(
            time,
            waveform,
            color="tab:blue",
            linewidth=0.5,
            alpha=0.25,
        )

    if len(members):
        ax.plot(
            time,
            np.median(members, axis=0),
            color="black",
            linewidth=2,
            label="Median",
        )

    ax.set_title(
        f"Cluster {cluster}: {len(members)} events"
    )
    ax.set_xlim(time[0], time[-1])
    ax.grid(alpha=0.25)
    ax.legend()

axes[-1].set_xlabel(
    "Time relative to aligned peak (s)"
)
fig.tight_layout()

waveform_plot = OUTPUT_DIR / "cluster_waveforms.png"
fig.savefig(
    waveform_plot,
    dpi=150,
    bbox_inches="tight",
)
plt.close(fig)

print(
    f"Saved {waveform_plot.resolve()} "
    f"({waveform_plot.stat().st_size} bytes)"
)

# Plot the median FFT magnitude across individual waveforms in each cluster.
frequencies = np.fft.rfftfreq(length, d=dt)
fig, ax = plt.subplots(figsize=(10, 6))

for cluster in range(best_k):
    members = X[labels == cluster]
    if len(members) == 0:
        continue

    spectra = np.abs(np.fft.rfft(members, axis=1)) / length

    # Convert the two-sided FFT magnitude to a one-sided amplitude spectrum.
    if length % 2 == 0:
        spectra[:, 1:-1] *= 2
    else:
        spectra[:, 1:] *= 2

    median_spectrum = np.median(spectra, axis=0)
    lower, upper = np.percentile(spectra, [16, 84], axis=0)

    # Exclude DC for the logarithmic frequency axis; clip zeros for log amplitude.
    freq = frequencies[1:]
    floor = np.finfo(float).tiny
    median_spectrum = np.maximum(median_spectrum[1:], floor)
    lower = np.maximum(lower[1:], floor)
    upper = np.maximum(upper[1:], floor)

    ax.loglog(freq, median_spectrum, label=f"Cluster {cluster}")
    ax.fill_between(freq, lower, upper, alpha=0.12)

ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("FFT amplitude [normalized]")
ax.set_title("Median FFT magnitude of cluster waveforms")
ax.grid(True, which="both", alpha=0.25)
ax.legend(frameon=False)
fig.tight_layout()

fft_plot = OUTPUT_DIR / "cluster_median_member_ffts.png"
fig.savefig(fft_plot, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Saved {fft_plot.resolve()}")


# Visualise PCA clustering in the first two dimensions 
n_visual_components = min(2, coordinates.shape[1])

visual_pca = PCA(
    n_components=n_visual_components,
    random_state=0,
)
visual = visual_pca.fit_transform(coordinates)

fig, ax = plt.subplots(figsize=(8, 7))

scatter = ax.scatter(
    visual[:, 0],
    visual[:, 1],
    c=labels,
    cmap="tab10",
    s=35,
    alpha=0.8,
)

ax.set_xlabel("PCA component 1")
ax.set_ylabel("PCA component 2")
ax.grid(alpha=0.25)
fig.colorbar(
    scatter,
    ax=ax,
    label="Cluster",
)
fig.tight_layout()

pca_plot = OUTPUT_DIR / "pca_clusters.png"
fig.savefig(
    pca_plot,
    dpi=150,
    bbox_inches="tight",
)
plt.close(fig)

print(
    f"Saved {pca_plot.resolve()} "
    f"({pca_plot.stat().st_size} bytes)"
)

########################################################################################
'''
def max_normalized_correlation(waveform, template):
    denominator = np.linalg.norm(waveform) * np.linalg.norm(template)
    if denominator == 0:
        return None

    corr = correlate(waveform, template, mode="full", method="auto")
    return float(np.max(np.abs(corr)) / denominator)


correlation_scores = {}
for cluster in sorted(np.unique(labels)):
    indices = np.flatnonzero(labels == cluster)
    scores = []

    for index in indices:
        # Leave this event out so it does not contribute to its own template.
        other_members = X[indices[indices != index]]
        if len(other_members) == 0:
            continue

        template = np.median(other_members, axis=0)
        score = max_normalized_correlation(X[index], template)

        if score is not None:
            scores.append(score)

    correlation_scores[int(cluster)] = scores

fig, ax = plt.subplots(figsize=(8, 5))
clusters_with_scores = [
    cluster for cluster, scores in correlation_scores.items() if scores
]
ax.boxplot([
    correlation_scores[cluster] for cluster in clusters_with_scores
])
ax.set_xticks(
    range(1, len(clusters_with_scores) + 1),
    [str(cluster) for cluster in clusters_with_scores],
)
ax.set_xlabel("Cluster")
ax.set_ylabel("Maximum absolute normalized cross-correlation")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

correlation_plot = OUTPUT_DIR / "template_correlations.png"
fig.savefig(correlation_plot, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {correlation_plot.resolve()}")
'''
###############################################################################
'''
# FFTs of the cluster median waveforms.
# X contains aligned, individually normalized waveforms, so these show
# relative spectral shape rather than calibrated physical amplitude.
fig, ax = plt.subplots(figsize=(10, 6))

frequencies = np.fft.rfftfreq(length, d=dt)

for cluster in range(best_k):
    members = X[labels == cluster]
    if len(members) == 0:
        continue

    median_waveform = np.median(members, axis=0)
    amplitude = np.abs(np.fft.rfft(median_waveform)) / length

    # Convert the two-sided FFT amplitude to a one-sided amplitude spectrum.
    if length % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    # Omit DC on the log-frequency plot.
    ax.loglog(
        frequencies[1:],
        amplitude[1:],
        label=f"Cluster {cluster}",
    )

ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("FFT amplitude [normalized]")
ax.set_title("Cluster median waveform FFTs")
ax.set_xlim(left=frequencies[1])
ax.grid(True, which="both", alpha=0.25)
ax.legend(frameon=False)
fig.tight_layout()

fft_plot = OUTPUT_DIR / "cluster_median_ffts.png"
fig.savefig(fft_plot, dpi=150, bbox_inches="tight")
plt.close(fig)

print(
    f"Saved {fft_plot.resolve()} "
    f"({fft_plot.stat().st_size} bytes)"
)
'''