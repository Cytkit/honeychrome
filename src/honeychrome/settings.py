'''
These are the default settings for the honeychrome software
'''
from PySide6.QtCore import QSettings

# retrieve from QSettings
q_settings = QSettings("honeychrome", "app_configuration")
# instrument settings
instrument_settings = QSettings("honeychrome", "instrument_configuration")

### instrument settings
devices_boot_order = [
  'cytkit',
  'pico5000',
  'dummy_device'
]
transfer_target_repeat_time = 0.005 #s
n_channels_trace = 16
adc_rate = 2.5  # [MHz]
max_event_time = 120  # [us]
n_time_points_in_event = int(adc_rate * max_event_time)
deltaT = 1/adc_rate # [us]
adc_scale_uv = 183.11 # microvolts per unit adc scale (default for Cytkit)

# instrument automation settings
automatically_adjust_trigger_over_baseline = True
standby_time = 600_000 # ms to automatically put instrument to standby (switch off laser and pumps)
pressure_set_point = -20 # Pa
temperature_set_point = 30 # degC
sample_pump_steps_per_microlitre = 109 # measured value: at speed 20000*0.1Hz, took 54.5s to pump 1mL = 109 steps/uL
sample_flow_rate = 30 # microlitres per minute

sample_pump_priming_speed = 15000 # steps/10s
sample_pump_priming_time = 12 # s note approx 100 uL dead vol
sample_pump_unpriming_speed = 15000 # steps/10s
sample_pump_unpriming_time = 12 # s
sample_pump_flush_speed = 15000 # steps/10s
sample_pump_flush_time = 30. # s
sample_pump_backflush_speed = 15000 # steps/10s
sample_pump_backflush_time = 30. # s
sample_pump_settle_time = 2. # s
sample_pump_acquisition_rate = 30 # uL/min
sample_pump_steps_per_cycle = 1
sample_pump_clocks_per_cycle = 2000

### peak detection settings
peak_detection_channel = 'FSC'
peak_detection_channel_retrieved = str(instrument_settings.value("peak_detection_channel", peak_detection_channel))  # there can only be one peak detection channel
threshold = 100 # mV
baseline_time = 15e-6  # time in s, sets decay rate of exponentially moving average
window_extension_time_pre = 10e-6  # time in s, sets time before threshold crossing to start integration and stop averaging signal
window_extension_time_post = 10e-6  # time in s, sets time before threshold crossing to start integration and stop averaging signal

baseline_length = int(baseline_time * adc_rate * 1e6)
baseline_decay_rate = 1 / baseline_length
window_extension_length_pre = int(window_extension_time_pre * adc_rate * 1e6)
window_extension_length_post = int(window_extension_time_post * adc_rate * 1e6)
timeout_length = int(max_event_time * adc_rate)

gain_range = 255
dac_bias_default = 155
dac_ref_default = 1023

capture_enabled_default = True
capture_pre_trigger_default = n_time_points_in_event//2
capture_post_trigger_default = n_time_points_in_event//2
trigger_default_hysteresis = 200

### define traces cache
max_events_in_traces_cache = 100_000
bytes_per_value = 2
traces_cache_dtype = 'uint16'
trace_n_points = n_channels_trace * n_time_points_in_event
traces_cache_size = max_events_in_traces_cache * trace_n_points  # e.g. 160_000_000 for 100_000 events, 16 channels, 20 us --> 50 time points, 2 bytes per value

### folder in home directory where experiments will be stored
experiments_folder = 'Experiments'
file_extension = 'kit'
graphics_export_format = 'png' # png, pdf or svg
appearance = 'auto'  # auto (follow the system), light or dark; read at startup
graphics_export_formats = ['png', 'pdf', 'svg']
sample_name_source = 'filename'
metadata_sample_name_sources = ['tubename', 'fil']
# characters that split sample names into fields when groupings are suggested from the names
sample_name_separators = ' _'

### file in experiments folder where spectral library database will be stored
library_file = 'spectral_controls_library.db'

### define default channels for trace analyser and experiment model - these should match the channels in the instrument
max_events_in_cache = 10_000_000
max_events_in_cache_dummy_instrument = 1_000_000
adc_channels = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12', 'B13', 'B14', 'FSC', 'SSC']
area_channels = ['FSC', 'SSC', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12', 'B13', 'B14'] # make sure there is equal number to n_channels_trace in instrument config
height_channels = ['FSC']
width_channels = ['FSC']
height_channel_retrieved = str(instrument_settings.value("height_channel", height_channels[0]))  # there can be more than one height channel, but currently only allowing one
width_channel_retrieved = str(instrument_settings.value("width_channel", width_channels[0]))  # there can be more than one width channel, but currently only allowing one
height_channels = [height_channel_retrieved]
width_channels = [width_channel_retrieved]

scatter_channels = ['FSC', 'SSC']
fluorescence_channels = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12', 'B13', 'B14']
event_channels_pnn = ['Time', 'event_id'] + [c + '-A' for c in area_channels] + [c + '-H' for c in height_channels] + [c + '-W' for c in width_channels]
n_channels_per_event = len(event_channels_pnn)
use_dummy_instrument = True

### settings for controller and gui
default_gains_immuno = {channel: 155 for channel in fluorescence_channels}
default_gains_xfp = {channel: 130 for channel in fluorescence_channels}
cytometry_plot_width_target = 350 # pixels
cytometry_plot_width_export = 70 # mm
tile_size_nxn_grid = 100 # pixels
roi_handle_size = 12 # pixels
colormap_name = 'rainbow4' # Choose a Colorcet colormap (e.g., 'fire', 'bgy', 'rainbow')
colourmap_choice = ['bjy', 'kbc', 'bgy', 'bmy', 'CET_CBD2', 'rainbow', 'rainbow4', 'fire'] # use linear or rainbow colourmaps
heatmap_colourmap_name = 'bkr'  # default diverging palette for heatmaps
heatmap_colourmap_choice = ['coolwarm', 'bkr', 'CET_D1', 'CET_D8', 'bjy', 'gwv', 'bwy']
hist2dtype = '2D Histogram'
send_debug_data = True # on by default
detailed_log = False  # write DEBUG messages to honeychrome.log
hist2dtypes = ['2D Histogram', 'Dot plot coloured by gate']
report_include_raw = False
report_include_unmixed = True
report_include_process = True
wheel_speed = 0.002
heading_style = """
QLabel {
    font-size: 20px;
    font-weight: bold;
    padding-top: 16px;
    padding-bottom: 4px;
}
"""
live_data_process_repeat_time = 0.5 #s
hist_bins = 200 # for displaying histograms
label_offset_default = (0, -0.03) # for gate labels
subsample = 10_000 # for exporting FCS files
max_display_events = 500_000  # cap on events shown in cytometry display plots (None = no cap)
unmixing_cache_gb = 8  # per experiment: limit on the rebuildable files in the experiment's cache folder
density_cutoff = 1 # bin count to set to first level of colourmap in 2d histograms (below this level is transparent)

line_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
          '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
          '#393b79', '#637939', '#8c6d31', '#843c39', '#7b4173', '#5254a3', '#6b6ecf', '#9c9ede', '#31a354', '#b5cf6b',
          '#e7ba52', '#ce6dbd', '#de9ed6', '#e7969c', '#7b4173']

scatter_line_colours = ["#0000FF" , "#00FF00"]

spectral_array_colors = [
    "#00FFFF",  # 500 nm - cyan
    "#00F5C8",  # 527 nm - cyan-green
    "#00E68C",  # 554 nm - green
    "#00D64D",  # 581 nm - green
    "#4DD600",  # 608 nm - yellow-green
    "#A6E600",  # 635 nm - yellow-green
    "#E6D600",  # 662 nm - yellow
    "#F2A000",  # 689 nm - orange
    "#FF0000",  # 715 nm - pure red
    "#E60033",  # 742 nm - deep red
    "#CC0066",  # 769 nm - deeper red, purple tint
    "#B30099",  # 796 nm - purplish red
    "#9900CC",  # 823 nm - purple-red
    "#8000FF",  # 850 nm - violet/purple
]

spectral_positive_gate_percent = 5 # take the top few percent of events
spectral_negative_gate_percent = 25 # take the bottom few percent of events

spectral_cleaning_n_candidates = 1000 # cosine filter: top-N events by peak channel, ranked before AF-similarity filtering
spectral_cleaning_n_spectral = 200 # cosine filter: number of least-AF-similar events kept for the cleaned profile
spectral_cleaning_refine = False # re-measure cleaned spectra on all gated events and check the panel for residual spillover
spectral_cleaning_unmixed_refinement = True # refine cleaned spectra in unmixed space until each single-stained control's positive events read level with its scatter-matched dim events
auto_clean_controls = True # new experiments: Auto generate continues into Clean Controls (needs Show AutoSpectral Cleaning)

spectral_model_column_labels = {
    "label": "Label",
    'antigen': 'Antigen', 
    "control_type": "Control Type",
    "particle_type": "Particle Type",
    "gate_channel": "Major Channel",
    "sample_name": "Sample Name",
    "gate_label": "Positive Gate",
    'neg_gate_label': 'Negative Gate',
    "universal_negative_name": "Unstained Negative",
    "use_cleaned": "Use Cleaned",
}

# Sentinel value stored in universal_negative_name when the user explicitly
# wants the internal (same-sample) negative for a cell control.
INTERNAL_NEGATIVE_SENTINEL = "[Internal Negative]"

# ### put together channel_dict for controller + trace analyst
# channel_dict = {'adc_channels': adc_channels, 'trigger_channel': trigger_channel, 'area_channels': area_channels,
#                 'height_channels': height_channels, 'width_channels': width_channels, 'scatter_channels': scatter_channels,
#                 'fluorescence_channels': fluorescence_channels, 'event_channels_pnn': event_channels_pnn, 'n_channels_per_event':n_channels_per_event}

### settings for trace analyser
analyser_target_repeat_time = 0.25 # seconds

### define settings for experiment model
time_channel_id = event_channels_pnn.index('Time')
event_id_channel_id = event_channels_pnn.index('event_id')

pnn_stripped = event_channels_pnn.copy()
for suffix in ['-A', '-H', '-W']:
    pnn_stripped = [c.removesuffix(suffix) if c.endswith(suffix) else c for c in pnn_stripped]

scatter_channel_pnn = [c for c in event_channels_pnn if any(b in c for b in scatter_channels)]
scatter_channel_ids = [event_channels_pnn.index(c) for c in scatter_channel_pnn]
n_scatter_channels = len(scatter_channel_ids)
fluorescence_channels_pnn = [c for c in event_channels_pnn if any(b in c for b in fluorescence_channels)]
fluorescence_channel_ids = [event_channels_pnn.index(c) for c in fluorescence_channels_pnn]
n_fluorophore_channels = len(fluorescence_channel_ids)

width_ceiling = 50_000 # nanoseconds
default_ceiling = 60
default_time_gate_ignore_start_seconds = 10
# Max bins for the 'default' (Time) transform. Time can span tens of thousands
# of units; a per-unit grid makes a Time gate's 2D lookup table huge and slow to
# rebuild per sample. A few thousand bins is plenty for the histogram and gating.
default_time_max_bins = 2048
magnitude_ceiling = 2**18 # according to convention
magnitude_ceilings = ['2**18 = 262144', '2**22 = 4194304', '2**24 = 16777216'] # 2**16 = 65536, 2**18 = 262144, 2**22 = 4194304, 2**24 = 16777216
magnitude_ceilings_int = [262144, 4194304, 16777216]
# channel_pnr = [262144 if n in scatter_channel_ids else 4194304 for n, channel in enumerate(event_channels_pnn)]

linear_a = 100
logicle_w = 0.5
logicle_m = 4.5
logicle_a = 0
# Change in logicle W per axis-drag step (the old 4% step at W = 0.5).
logicle_w_drag_step = 0.02
log_m = 6

# Per-cell autofluorescence channels, appended to every unmixed channel list.
# AF-corrected unmixing fills them; plain unmixing (no AF profile assigned)
# leaves them at 0. AF Index numbers every AF spectrum in the experiment 1..N
# (profiles in stored order, spectra within a profile by spectral angle to the
# profile mean; 0 = no AF correction); its linear range is N, or
# default_af_index_range when there are no AF profiles.
af_abundance_channel = 'AF Abundance'
af_index_channel = 'AF Index'
af_channels = (af_abundance_channel, af_index_channel)
default_af_index_range = 100

raw_settings = {
    'raw_samples_subdirectory': 'Raw',
    'single_stain_controls_subdirectory': 'Raw/Single stain controls',
    'area_channels': area_channels,
    'height_channels': height_channels,
    'width_channels': width_channels,
    'scatter_channels': scatter_channels,
    'fluorescence_channels': fluorescence_channels,
    'event_channels_pnn': event_channels_pnn,
    'width_ceiling': width_ceiling,
    'magnitude_ceiling': magnitude_ceiling,
    'default_ceiling': default_ceiling,
    'time_channel_id': time_channel_id,
    'event_id_channel_id': event_id_channel_id,
    'scatter_channel_ids': scatter_channel_ids,
    'n_scatter_channels': n_scatter_channels,
    'fluorescence_channel_ids': fluorescence_channel_ids,
    'n_fluorophore_channels': n_fluorophore_channels
}

unmixed_settings = {
    'unmixed_samples_subdirectory': 'Export/Unmixed',
    'area_channels': None,
    'height_channels': None,
    'width_channels': None,
    'scatter_channels': None,
    'fluorescence_channels': None,
    'event_channels_pnn': None,
    'width_ceiling': None,
    'magnitude_ceiling': None,
    'time_channel_id': None,
    'event_id_channel_id': None,
    'scatter_channel_ids': None,
    'n_scatter_channels': None,
    'fluorescence_channel_ids': None,
    'n_fluorophore_channels': None
}

settings_default = {
    'experiment_type': 'raw',
    'raw':raw_settings,
    'unmixed':unmixed_settings,
    'unmixing_method': 'OLS',
}

samples_default = {
    'single_stain_controls': [],
    'all_samples': {},
    'all_sample_nevents': {},
    'sample_af_profiles': {},
    'unstained_samples': [],
    'bead_samples': [],
    'bead_checked_samples': [],
    'collapsed_folders': [],
}

process_default = {
    'base_gate_priority_order': ['Singlets', 'Cells', 'root'],
    'fluorescence_channel_filter': 'area_only', # or all fluorescence
    'spectral_model': [],
    'profiles': {},
    'negative_type': 'unstained', # or internal
    'condition_number': None,
    'similarity_matrix': None,
    'hotspot_matrix': None,
    'unmixing_matrix': None,
    'spillover': None,
    'af_profiles': {},
    'cleaned_meta': {},
    'af_abundance': 'noise_aware',   # experiments saved without it keep the clamped AF abundance
    'af_shape_bend': True,           # AF shape bend on high-AF cells (af_shape_bend); on when unset
    'af_contaminant_screen': True,   # screen unstained samples before AF extraction; off when unset
    'default_cell_unstained': None,  # tube name chosen by unstained_selection at auto-generate
}

cytometry_default = {
    'raw_gating': None,
    'raw_transforms': None,
    'raw_plots': None,
    'gating': None,
    'transforms': None,
    'plots': None
}


hist2dtype_retrieved = str(q_settings.value("hist2dtype", hist2dtype))
colourmap_name_retrieved = str(q_settings.value("colourmap", colormap_name))
graphics_export_format_retrieved = str(q_settings.value("graphics_export_format", graphics_export_format))
appearance_retrieved = str(q_settings.value("appearance", appearance))
sample_name_separators_retrieved = q_settings.value("sample_name_separators", sample_name_separators, type=str)
cytometry_plot_width_target_retrieved = q_settings.value("cytometry_plot_size", cytometry_plot_width_target, type=int)
tile_size_nxn_grid_retrieved = q_settings.value("nxn_tile_size", tile_size_nxn_grid, type=int)
subsample_retrieved = q_settings.value("subsample_number", subsample, type=int)
max_display_events = q_settings.value("max_display_events", max_display_events, type=int)
unmixing_cache_gb_retrieved = q_settings.value("unmixing_cache_gb", unmixing_cache_gb, type=int)
hist_bins_retrieved = q_settings.value("histogram_resolution", hist_bins, type=int)
density_cutoff_retrieved = q_settings.value("density_cutoff", density_cutoff, type=int)

spectral_positive_gate_percent_retrieved = q_settings.value("spectral_positive_gate_percent", spectral_positive_gate_percent, type=int)
spectral_negative_gate_percent_retrieved = q_settings.value("spectral_negative_gate_percent", spectral_negative_gate_percent, type=int)

spectral_cleaning_n_candidates_retrieved = q_settings.value("spectral_cleaning_n_candidates", spectral_cleaning_n_candidates, type=int)
spectral_cleaning_n_spectral_retrieved = q_settings.value("spectral_cleaning_n_spectral", spectral_cleaning_n_spectral, type=int)
spectral_cleaning_refine_retrieved = q_settings.value("spectral_cleaning_refine", spectral_cleaning_refine, type=bool)
spectral_cleaning_unmixed_refinement_retrieved = q_settings.value("spectral_cleaning_unmixed_refinement", spectral_cleaning_unmixed_refinement, type=bool)
auto_clean_controls_retrieved = q_settings.value("auto_clean_controls", auto_clean_controls, type=bool)

report_include_raw_retrieved = q_settings.value("report_include_raw", report_include_raw, type=bool)
report_include_unmixed_retrieved = q_settings.value("report_include_unmixed", report_include_unmixed, type=bool)
report_include_process_retrieved = q_settings.value("report_include_process", report_include_process, type=bool)

use_dummy_instrument_retrieved = instrument_settings.value("use_dummy_instrument", use_dummy_instrument, type=bool)
# The events cache is shared memory allocated at startup, and on Windows its full size is
# reserved against RAM plus page file whether or not it is used. The dummy instrument only
# demonstrates acquisition, so it gets a cache of 1 million events (160 MB) instead of
# 10 million (1.6 GB). The instrument setting takes effect at the next start, and every
# process reads the same value, so they all agree on the cache size.
if use_dummy_instrument_retrieved:
    max_events_in_cache = max_events_in_cache_dummy_instrument

automatically_adjust_trigger_over_baseline_retrieved = instrument_settings.value('automatically_adjust_trigger_over_baseline', automatically_adjust_trigger_over_baseline, type=bool)
pressure_set_point_retrieved = instrument_settings.value('pressure_set_point', pressure_set_point, type=int)
temperature_set_point_retrieved = instrument_settings.value('temperature_set_point', temperature_set_point, type=int)
sample_pump_steps_per_microlitre_retrieved = instrument_settings.value('sample_pump_steps_per_microlitre', sample_pump_steps_per_microlitre, type=int)
sample_flow_rate_retrieved = instrument_settings.value('sample_flow_rate', sample_flow_rate, type=int)

sample_pump_priming_speed_retrieved = instrument_settings.value('sample_pump_priming_speed', sample_pump_priming_speed, type=int)
sample_pump_priming_time_retrieved = instrument_settings.value('sample_pump_priming_time', sample_pump_priming_time, type=float)
sample_pump_unpriming_speed_retrieved = instrument_settings.value('sample_pump_unpriming_speed', sample_pump_unpriming_speed, type=int)
sample_pump_unpriming_time_retrieved = instrument_settings.value('sample_pump_unpriming_time', sample_pump_unpriming_time, type=float)
sample_pump_settle_time_retrieved = instrument_settings.value('sample_pump_settle_time', sample_pump_settle_time, type=float)
sample_pump_flush_speed_retrieved = instrument_settings.value('sample_pump_flush_speed', sample_pump_flush_speed, type=int)
sample_pump_flush_time_retrieved = instrument_settings.value('sample_pump_flush_time', sample_pump_flush_time, type=float)
sample_pump_backflush_speed_retrieved = instrument_settings.value('sample_pump_backflush_speed', sample_pump_backflush_speed, type=int)
sample_pump_backflush_time_retrieved = instrument_settings.value('sample_pump_backflush_time', sample_pump_backflush_time, type=float)
sample_pump_acquisition_rate_retrieved = instrument_settings.value('sample_pump_acquisition_speed', sample_pump_acquisition_rate, type=float)

instrument_settings.beginGroup("dac_channels")
dac_bias_retrieved = {}
dac_ref_retrieved = {}
for row, name in enumerate(adc_channels):
    instrument_settings.beginGroup(name)
    dac_bias_retrieved[name] = instrument_settings.value("bias", dac_bias_default if name not in ['FSC', 'SSC'] else 0, type=int)
    dac_ref_retrieved[name] = instrument_settings.value("ref", dac_ref_default, type=int)
    instrument_settings.endGroup()

instrument_settings.beginGroup('All Channels')
dac_bias_retrieved['All Channels'] = instrument_settings.value("bias", dac_bias_default, type=int)
instrument_settings.endGroup()

instrument_settings.endGroup()

instrument_settings.beginGroup("adc_channels")
adc_enabled_retrieved = {}
adc_inverted_retrieved = {}
adc_offset_retrieved = {}
for row, name in enumerate(adc_channels):
    instrument_settings.beginGroup(name)
    adc_enabled_retrieved[name] = instrument_settings.value("enabled", True, type=bool)
    adc_inverted_retrieved[name] = instrument_settings.value("inverted", False if name=='SSC' else True, type=bool)
    adc_offset_retrieved[name] = instrument_settings.value("offset", 0, type=int)
    instrument_settings.endGroup()
instrument_settings.endGroup()

instrument_settings.beginGroup("trigger_channels")
trigger_enabled_retrieved = {}
trigger_mask_retrieved = {}
trigger_edge_retrieved = {}
trigger_level_retrieved = {}
trigger_hyst_retrieved = {}
trigger_delay_retrieved = {}
trigger_h_off_retrieved = {}
trigger_skew_retrieved = {}
for row, name in enumerate(adc_channels):
    instrument_settings.beginGroup(name)
    trigger_enabled_retrieved[name] = instrument_settings.value("enabled", True if name=='FSC' else False, type=bool)
    trigger_mask_retrieved[name] = instrument_settings.value("mask", True if name=='FSC' else False, type=bool)
    trigger_edge_retrieved[name] = instrument_settings.value("edge", True if name=='FSC' else False, type=bool)
    trigger_level_retrieved[name] = instrument_settings.value("level", threshold * 1000 / adc_scale_uv, type=int)
    trigger_hyst_retrieved[name] = instrument_settings.value("hyst", trigger_default_hysteresis, type=int)
    trigger_delay_retrieved[name] = instrument_settings.value("delay", 0, type=int)
    trigger_h_off_retrieved[name] = instrument_settings.value("h_off", 0, type=int)
    trigger_skew_retrieved[name] = instrument_settings.value("skew", 0, type=int)
    instrument_settings.endGroup()
instrument_settings.endGroup()


instrument_settings.beginGroup("capture_channels")
capture_enabled_retrieved = {}
capture_pre_trigger_retrieved = {}
capture_post_trigger_retrieved = {}
for row, name in enumerate(adc_channels):
    instrument_settings.beginGroup(name)
    capture_enabled_retrieved[name] = instrument_settings.value("enabled", capture_enabled_default, type=bool)
    capture_pre_trigger_retrieved[name] = instrument_settings.value("pre_trigger", capture_pre_trigger_default, type=int)
    capture_post_trigger_retrieved[name] = instrument_settings.value("post_trigger", capture_post_trigger_default, type=int)
    instrument_settings.endGroup()
instrument_settings.endGroup()

threshold_retrieved = instrument_settings.value("threshold", threshold, type=int)