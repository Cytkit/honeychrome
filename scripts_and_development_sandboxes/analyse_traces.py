from pathlib import Path
import pickle

import numpy as np
from matplotlib import pyplot as plt
plt.style.use('dark_background')

from honeychrome.settings import baseline_decay_rate

# from honeychrome.trace_analyst import peak_measurements

trace_files = list(Path('/home/ssr/Waveforms/pico_analyse_traces').glob('trace_data*.pkl'))
areas_tally = []
heights_tally = []
baselines_tally = []

line_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
          '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
          '#393b79', '#637939', '#8c6d31', '#843c39', '#7b4173', '#5254a3', '#6b6ecf', '#9c9ede', '#31a354', '#b5cf6b',
          '#e7ba52', '#ce6dbd', '#de9ed6', '#e7969c', '#7b4173']


def fit_gaussian_peak(trace, start, stop):
    """
    Fit  y ≈ A*exp(-((t - t0)/w)**2) + B
    with t0 and w fixed. Returns (A, B).
    """
    n = trace.size
    t = np.arange(n)
    t0 = (start + stop)/2
    w = (stop - start)/2
    g = np.exp(-((t - t0) / w) ** 2)   # the Gaussian basis

    # Normal equations for X = [g, 1]  ->  (XᵀX) [A B]ᵀ = Xᵀy
    Sg  = g.sum()
    Sgg = g @ g
    Sgy = g @ trace
    Sy  = trace.sum()

    det = Sgg * n - Sg * Sg
    if det == 0.0:
        raise ValueError("A and B are not identifiable for this (t0, w).")

    area = (n * Sgy - Sg * Sy) / det
    background = (Sgg * Sy - Sg * Sgy) / det
    return area, background

left_gap = 4
gap = 4
baseline_decay_rate = 15e-6

def peak_measurements(tr, n_start, n_end, deltaT, area_indices, height_indices):
    # baselines = np.concatenate((tr[:,gap:n_start-gap], tr[:,n_end-gap:]), axis=1).mean(axis=1)
    # baselines = tr[:,gap:n_start-gap].mean(axis=1)


    baselines = np.zeros(len(tr))
    # areas = np.zeros(len(tr))
    for ch in range(len(tr)):
        baseline_start = np.isnan(tr[ch]).argmin() + left_gap
        baselines[ch] = tr[ch,baseline_start:n_start-gap].mean() # todo error here if empty slice, then areas and heights will be nan
        # areas[ch], baselines[ch] = fit_gaussian_peak(tr[ch], n_start, n_end)

    # baselines[0] = 160000

    traces_truncated_baseline_subtracted = tr[:,n_start:n_end] - baselines.reshape(-1,1)
    heights = np.max(traces_truncated_baseline_subtracted[height_indices,:], axis=1)
    areas = np.sum(traces_truncated_baseline_subtracted[area_indices,:], axis=1) * baseline_decay_rate
    width = (n_end - n_start) * deltaT * 1000 # width in nanoseconds
    centre = (n_start + n_end) * 0.5
    peak = areas, heights, width, centre

    return peak, baselines


#%%
fig, ax = plt.subplots(3)

for n, filename in enumerate(trace_files):

    with open(filename, "rb") as f:
        data = pickle.load(f)

    traces, n_start, n_end, deltaT, indices_area_channels_in_traces, indices_height_channels_in_traces = data
    # print(data)

    peak, baselines = peak_measurements(traces, n_start, n_end, deltaT, indices_area_channels_in_traces, indices_height_channels_in_traces)
    areas, heights, widths, centre = peak

    # print(peak, baselines)
    areas_tally.append(areas)
    heights_tally.append(heights)
    baselines_tally.append(baselines)

    color = line_colors[n % len(line_colors)]

    ax[0].plot(traces[14], color)
    ax[1].plot(traces[0], color)
    ax[1].plot([n_start, n_end], [baselines[0]+areas[0], baselines[0]+areas[0]], color)
    ax[1].plot([0, n_start], [baselines[0], baselines[0]], color)
    # ax[2].semilogy(areas[14], areas[0]/heights[0]*4e6,'.', color)
    ax[2].semilogy(areas[14], areas[0],'.', color)


plt.show()
##


##


##

