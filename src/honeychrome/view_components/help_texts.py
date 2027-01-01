from pathlib import Path

# Colibri Cytometry hummingbird shown beside the AutoSpectral further reading;
# Qt picks colibri@2x.png on high-DPI screens.
colibri_cell = (
    '<td width="12%" align="right" valign="middle">'
    f'<img src="{(Path(__file__).parent / "assets" / "colibri.png").as_posix()}" width="110" height="72">'
    '</td>'
)

process_help_text = '''
<h3>Spectral Process Help</h3>
<p>
Use the Spectral Model Editor to specify the spectral model, for both spectral and conventional cytometry. Single stained controls can be set automatically (see Auto Generate below).
The spectral model should consist of a set of "controls", where each may be of the following <i>control types</i>:
</p>

<ul>
<li>
<b>Single Stained Control:</b> 
this is a sample of beads or cells labelled with one fluorophore only, or autofluorescence only. 
Single stained controls can be set automatically (see Auto Generate below).
To set each single stained control manually, edit the <i>label</i> (e.g. CD4-FITC or Unstained), 
set <i>particle type</i> to cells or beads, and select the control sample's FCS file from the pull-down menu under </i>sample name</i>, 
which lists all FCS files within the Single Stain Controls subfolder. Under <i>positive gate</i>, select the gate that marks the positive events. 
</li>

<li>
<b>Single Stained Control from Library:</b> 
if the required single stained control sample is not present in the current experiment, it may be loaded from the Reference Library. 
To add a control to the Reference Library, right-click it in this table and choose <i>Save to Reference Library</i>. 
The library also ships with reference spectra for supported instruments, and can be browsed from <i>View &gt; Reference Library</i>. 
Enter the <i>label</i> (matching the fluorophore name, ignoring case) and choose a match under <i>sample name</i>. 
Only profiles recorded with the same instrument and detector configuration are listed.
</li>

<li>
<b>Channel Assignment:</b> 
in the absence of single stained spectral controls, you may assign a channel directly to a label. 
Each channel assignment is equivalent to assigning a label name to a channel name, or setting the spectral profile to a delta function 
(i.e. intensity = 1 for the <i>major channel</i>, 0 for all other channels). 
Normally, this is only applicable in conventional cytometry with a low number of fluorophores, where you can either compensate manually or ignore compensation.
</li>
</ul>

<h4>How to fill in the markers from a spreadsheet</h4>
<p>
<i>Import Markers</i>, below the table, fills in the marker of each control from a CSV or Excel (.xlsx) file that lists the fluorophores and their markers, such as a panel design. 
Set up the controls first, then import. Fluorophores are recognised by their usual names and abbreviations (BV421, Brilliant Violet 421). 
<i>Standardize marker names</i> (ticked by default) replaces each marker by its name in the marker database, so CD279 becomes PD-1; clear it to keep the names as written. 
The matches are shown for review, and can be edited, before anything is filled in. Two markers on one fluorophore are joined with an underscore.
</p>

<h4>How to use <i>Auto Generate Spectral Controls</i></h4>
<p>
This function parses the names of the FCS files in the single stain controls and builds the spectral model automatically. 
The single stain controls subfolder (default: <tt>Raw/Single stain controls</tt>) should include the full set of controls including one named "Unstained". 
</p>

<ol>
<li>
The single stained controls names should start with "Label (Cells)..." or "Label (Beads)". 
(If the name does not contain the particle type, "Cells" is assumed.)
Each is processed to find the fluorescence channel with the largest variation according to that label ("major channel"). 
A positive gate is assigned to the brightest events and a negative gate to the dimmest (percentages are set in Application Configuration; 
default 5% brightest and 25% dimmest). Positive and negative gates are added to the raw cytometry plots as appropriate. 
Select one or more controls in the spectral model to inspect their spectra in the profiles viewer below, or select all / none to inspect all spectra.
</li>

<li>
The spectral profiles use <i>Internal Negatives</i> by default, i.e. the profile is defined as the mean fluorescence of the positively gated sample, 
minus the fluorescence of the negatively gated sample, normalised to peak intensity = 1.
An alternative (better) negative is the <i>Unstained Negative</i>. I.e. the profile is defined as the mean fluorescence of the positively gated sample, 
minus the fluorescence of the negatively gated <i>unstained</i> sample. "Pos Unstained" and "Neg Unstained" gates are added to the raw gating if you didn't already create them.
</li>

<li>
If any singly stained spectral control is missing, you may load it from the Reference Library. 
Select <i>control type</i> as "Single Stained Control from Library", and enter the label name. 
Matching profiles for this instrument configuration will be listed under <i>sample name</i>.
</li>
</ol>

<h4>Profiles Viewer, Similarity Matrix, Hotspot Matrix, Unmixing Matrix</h4>
<p>
The spectral profiles are displayed in the profiles viewer; the similarity matrix, hotspot matrix and unmixing matrix are also calculated and displayed. 
Selecting one or more labels shows only the relevant profiles and rows of the similarity matrix, unmixing matrix, spillover matrix and NxN plots.
</p>

<h4>Spillover, Compensation, Fine-Tuning and NxN Plots</h4>
<p>
In addition to the non-square unmixing matrix, a square spillover matrix is defined, which can be used for fine tuning in spectral cytometry or manual compensation in conventional cytometry. 
The initial values of spillover matrix are 0 for all non-diagonal elements (1 for diagonal elements). 
</p>

<p>
The spillover matrix can be edited by double clicking on the relevant cell. Alternatively it can be adjusted by rolling the mouse wheel on the spillover matrix or the corresponding tile of the NxN plots.
</p>

<p>
2D histograms of all pairwise combinations of fluorophores (for the current sample, if selected) are displayed in the NxN plots, 
and can be used to inspect the unmixing process and look for issues.
</p>



<h4>Further Reading and Background</h4>

<p>
Honeychrome currently generates an unmixing matrix using only the ordinary least squares (OLS) method, which is the mathematically simplest spectral 
unmixing algorithm [1]. Nevertheless, good results can be obtained with careful selection of clean single stained controls, one or more representative unstained
negatives, and sanity checking of the profiles, similarity matrix, unmixing matrix and NxN plots [2]. 
Spectral unmixing is an area of active development, with much more sophisticated algorithms now available that take proper account of errors in the controls and 
sources of autofluorescence [2]. 
Highly recommended is the Colibri Cytometry blog <a href="https://www.colibri-cytometry.com/post/what-s-an-unmixing-matrix">What's an Unmixing Matrix?</a>.
The similarity and hotspot matrices are defined according to [3].
</p>
<p>
References:<br/>
[1]<a href="https://onlinelibrary.wiley.com/doi/full/10.1002/cyto.a.22272">Novo et al. 2013</a><br/>
[2]<a href="https://www.biorxiv.org/content/10.1101/2025.10.27.684855v1.full">Burton et al. 2025</a><br/>
[3]<a href="https://www.biorxiv.org/content/10.1101/2025.04.17.649396v2.full">Mage et al. 2025</a><br/>
</p>
'''

nxn_help_text = '''
<h3>Select any sample from the sample browser to view it in the NxN plots below.</h3>
<h5>Select from the sample browser on the left, not the spectral model above.</h5>
<ul>
<li>If your panel is large, select one or more rows in the editor above, so that the corresponding rows of the NxN array are plotted below. This makes the plots easier to find, quicker to plot, and quicker to fine-tune.</li>
<li>If no labels are selected above, the full array of NxN plots will be calculated. <b>Warning: this is slow if N is large!</b> If you are using a 60-colour panel, that means calculating 1800 2D histograms at once.</li>
<li>Click to select a cell and roll scroll wheel to adjust spillover (fine tuning) (row label spills into column labels)</li>
<li>Hover to inspect spillover of each cell in the array</li>
</ul>
'''

autospectral_af_help_text = '''
<h3>Autofluorescence: per-cell AF extraction</h3>
<p>Autofluorescence (AF) differs from cell to cell, in brightness and in spectrum. Subtracting one average AF spectrum leaves the rest of that variation in the fluorophore channels, where it shows as negative spread and skewed negatives. AutoSpectral AF extracts a set of AF spectra from each unstained sample and, for every cell, chooses the AF spectrum from the assigned profile(s) that fits it best. The other pages of this tab start from this result: the noise model, the spectral variants and the spectral corrections all use the per-cell AF of each sample.</p>
<ul>
<li><b>Step 1, Extract AF Profile:</b> choose an unstained cell sample and press <i>Extract AF Profile</i>. Only samples marked as unstained are listed: right-click a sample in the sample browser and choose "Mark as Unstained". The AF events are clustered on a self-organising map of <i>SOM grid size</i> × <i>SOM grid size</i> nodes (default 10, so at most 100 spectra). With <i>Remove near-duplicates</i> ticked (the default), spectra with a cosine similarity of 0.999 or more to one already kept are dropped, so there are usually fewer; untick it to keep them. Repeat for each unstained sample, for example one per tissue or cell preparation.</li>
<li><b>Stored AF Profiles:</b> select a profile to see its spectra; the profile mean (row 0) is drawn in black. Right-click a spectrum in the plot to delete it from the profile. The mean cannot be deleted, and deleting a spectrum renumbers the experiment's AF Index, so gates drawn on AF Index may select different spectra afterwards. <i>Delete Selected</i> removes a whole profile and its assignments; profiles can be saved to and loaded from CSV.</li>
<li><b>Step 2, Assign AF Profiles to Samples:</b> tick the profile(s) for each sample (row). A sample can take several profiles; each cell then gets the best-fitting spectrum from all of them. <i>Assign Selected Profile to All Samples</i> and <i>to Folder</i> assign the profile selected in Stored AF Profiles to every sample shown in the grid, or to those in one folder. <i>Auto-assign from Scatter</i> fills in the samples without a profile (bead samples excepted; existing assignments are not changed): each unstained sample's FSC/SSC distribution is modelled as a Gaussian mixture, and each sample gets the profile(s) of the unstained sample whose scatter best explains its own. With <i>One profile per sample</i> ticked (the default) that is a single unstained sample; unticked, up to three are chosen by BIC, a second or third being added only when it improves the fit and accounts for at least 30% of the events. A summary opens at the end; <i>Show Details</i> lists first the samples whose scatter lies partly outside every unstained sample assigned to them. Review the result: similar scatter does not guarantee similar AF.</li>
<li><b>Step 3, Side-by-Side Comparison:</b> the current sample (selected in the sample browser) unmixed by OLS without AF, and with per-cell AF. <i>Assigned to sample</i> uses the Step 2 assignment; choosing one profile previews it without changing the assignment. The plots open on the Singlets gate, else Cells, else the root.</li>
</ul>
<p><b>Contaminated unstained samples</b> (<i>Screen for contaminants</i>, ticked by default for new experiments): when plates are stained, a little of a neighbouring well (stained cells, or antibody from a splash or a misaimed pipette) can end up in the unstained well. Those events would put some of the dye into the AF spectra, and every cell unmixed with such a spectrum would lose that much dye signal. Before extraction the unstained sample is screened. The plate position and acquisition time in each file's keywords name the dyes in the 8 wells around the unstained well and in the well acquired just before it (tube racks are not screened this way). Each event's expected AF is taken from the median of its 25 nearest neighbours in scatter, and the amount of each dye left over is scored. The experiment's other unstained cell samples (or, with fewer than two of them, the cell single-stain controls) show how often each dye scores that high by chance; an event is removed when it scores above the level that clean events reach only 20 times in 100,000 for a dye from a neighbouring single-stain control. Dyes that resemble AF get higher levels this way, so genuine AF is kept. During refinement, a new AF spectrum is also rejected when one of those dyes accounts for more of it than it ever does in the clean samples' spectra. The removed events are left out of the profile's negative envelope, its AF prior and shape bend, and the spillover spread as well. The first extraction in an experiment takes longer while the clean samples are summarised (once, from 50,000 events each, stored in the experiment's AutoSpectral folder); later extractions reuse the summaries. The status line reports the events removed; it warns when a neighbouring well holds a fully stained sample (not screened), when a dye no neighbour explains is unusually frequent (nothing removed), and when more than 3% of events are removed, in which case another unstained sample may be the better choice.</p>
<p><b>Where per-cell AF is used:</b> every sample with an assigned profile is unmixed with per-cell AF in the main window, unmixed exports, Honeycluster, the gating plugins and Statistics, unless the noise model or spectral variants are in use (Noise and Spectral Variants pages), which start from it. Two extra channels are added: <i>AF Abundance</i> (how much AF was removed) and <i>AF Index</i> (which AF spectrum was chosen). Per-cell AF is meant for spectral unmixing, not for conventional compensation.</p>
<p><b>How a cell's AF spectrum is chosen:</b> new profiles store a <b>negative envelope</b>: the spread of each fluorophore in the unstained sample once the profile's mean AF is removed, as a function of AF brightness, to which the spillover spread of the single-stain controls is added for each cell. A cell's AF is chosen without crediting an AF spectrum for cancelling real fluorophore signal: each channel is judged once, at the profile's mean AF, by its probability of being positive against that distribution of the negative, and counts towards choosing the AF in proportion to its probability of being negative. A negative channel is fitted towards zero; the more clearly positive a channel is, the less it counts, and no channel switches on or off at a boundary. Events with a saturated detector are unmixed from the remaining detectors. The envelope follows the spectral model automatically while the spectra move by less than 2 degrees; larger changes rebuild it from 5,000 stored unstained events, and extracting a profile re-estimates the spread. Envelopes stored by an earlier version are upgraded from the same stored events. Profiles without an envelope (from older experiments or loaded from CSV) use the previous scoring.</p>
<p><b>How much AF a cell is given (AF abundance):</b> a cell's AF amount is read from the part of its spectrum that no fluorophore in the panel can explain. On a cell that is bright for a dye, that part also carries the dye's photon noise, so the reading is mostly noise. With <i>Noise-aware</i> ticked (the default for new experiments), each cell's own reading is weighed against the typical AF of cells of the same size (SSC) in the same sample, by how much of the reading is noise: a dim cell keeps its own value, a bright cell whose reading is mostly noise is pulled towards the typical AF of cells of its size, and a cell whose spectrum clearly shows unusual AF (dead cells, high-AF myeloid cells) keeps it. The AF Abundance channel then has no pile-up at 0, and fluorophores that resemble AF are tighter on bright cells. Unticked, the cell's own reading is used and clamped at 0, as before this option existed (and in experiments made before it, until it is ticked). The AF spectrum chosen for each cell is the same either way. Noise-aware needs a noise model (Noise page, <i>Model Noise</i>); without one the abundance stays clamped. It applies to per-cell AF and to the noise model's unmixing, which then takes the same AF as per-cell AF and solves only the fluorophores; spectral variants are unchanged.</p>
<p>In more detail: each sample gets a prior for its AF, fitted once on 20,000 of its events and stored in the experiment's AutoSpectral folder: a typical AF that rises or falls with log SSC, the cell-to-cell spread around it (with the measurement noise removed), and a broad second component for cells with clearly unusual AF. Each cell's reported AF is the average of what its own reading and that prior together allow (the posterior mean), always above 0. The noise of a reading comes from the noise model at the cell's fitted signal, reduced by how much choosing the best AF spectrum per cell already narrows the readings in that sample. While a sample is being acquired, or when it has fewer than 2,000 usable events, it borrows the prior of the unstained sample its AF profile was extracted from; once recorded, its own prior is fitted the next time it is unmixed.</p>
<p><b>Note on unstained samples:</b> If you intend to use <b>AutoSpectral AF</b>, do <em>not</em> add unstained samples to the Spectral Process table. Unstained samples should only be used as the negative reference (assigned via the "Unstained Negative" column), not as spectral controls in their own right. Including them as controls will produce manual AF extraction profiles and can be used as an alternative to AutoSpectral AF.</p>
<p><b>While another job runs</b> (the status bar shows <i>Running: …</i>), Extract AF Profile, Load CSV, Delete Selected, the AF abundance tick box, the assignment grid and its buttons are greyed out, and a spectrum cannot be deleted. The comparison waits and updates when the job has finished. A job that stopped without finishing can be released by right-clicking <i>Running: …</i> in the status bar.</p>
<p><b>Further reading</b></p>
<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="88%" valign="top">
<ul>
<li>Burton OT et al. AutoSpectral improves spectral flow cytometry accuracy through optimised spectral unmixing and autofluorescence-matching at the cellular level. <i>bioRxiv</i> 2025. <a href="https://doi.org/10.1101/2025.10.27.684855">doi:10.1101/2025.10.27.684855</a></li>
<li>Nguyen R, Perfetto S, Mahnke YD, Chattopadhyay P, Roederer M. Quantifying spillover spreading for comparing instrument performance and aiding in multicolor panel design. <i>Cytometry A</i> 2013; 83(3): 306–315. <a href="https://doi.org/10.1002/cyto.a.22251">doi:10.1002/cyto.a.22251</a></li>
<li>Cai X, Garcia-Garcia S, Kuhnen L, Gianniou M, Garcia Vallejo JJ. Unmixing spread estimation based on residual model in spectral flow cytometry. <i>bioRxiv</i> 2026. <a href="https://doi.org/10.64898/2026.01.27.701929">doi:10.64898/2026.01.27.701929</a></li>
<li><a href="https://www.colibri-cytometry.com/post/introducing-autospectral-an-optimized-unmixing-workflow">AutoSpectral on the Colibri Cytometry blog</a></li>
<li><a href="https://www.colibri-cytometry.com/post/autospectral-single-cell-autofluorescence">AutoSpectral AF on the Colibri Cytometry blog</a></li>
<li><a href="https://github.com/DrCytometer/AutoSpectral">AutoSpectral package on GitHub</a></li>
</ul>
</td>''' + colibri_cell + '''</tr></table>
'''

autospectral_cleaning_help_text = '''
<h3>AutoSpectral Control Cleaning — Workflow Guide</h3>
<p><b>Important:</b> AutoSpectral Control Cleaning is designed for <b>spectral flow cytometry</b> single-stained cell controls. It will have less impact on bead controls and has not been tested on conventional flow samples.</p>
<p><b>Note on unstained samples:</b> If you intend to use <b>AutoSpectral AF</b>, do <em>not</em> add unstained samples to the Spectral Process table. Unstained samples should only be used as the negative reference (assigned via the "Unstained Negative" column), not as spectral controls in their own right. Including them as controls will produce manual AF extraction profiles and can be used as an alternative to AutoSpectral AF.</p>
<h4>Workflow</h4>
<ol>
<li><b>Set up the basic scatter gates in the Raw Data tab:</b> for ease of use, set broad gates that capture all events of interest, including large and small cells but not doublets. The cleaning pipeline will automatically select the relevant events for each control based on the positive gate and particle type.</li>
<li><b>Run "Auto generate spectral controls":</b> do this in the Spectral Model Editor to set up the single stained controls, if you haven't already. This will add positive and negative gates to the raw gating for each control. With "Automatically Clean" ticked (beside "Show AutoSpectral Cleaning"), the controls are then cleaned straight away, as in the "Clean Controls" step below; use "Clean Controls" to re-run cleaning after changing gates, negatives or particle types.</li>
<li><b>Ensure that "Particle type" is set correctly for each control:</b> this determines the scatter-matching process. If particle type is incorrect, the cleaning will not work well.</li>
<li><b>For best results, use "Unstained Negative" profiles (instead of "Internal Negatives":</b> these provide a more accurate negative reference for the spectral profiles than the default internal negatives.</li>
<li><b>Assign unstained negatives:</b> Ensure each cell control has an "Unstained Negative" assigned in the table. Right-click a sample in the Sample panel and select "Mark as Unstained" to make it available as a negative reference.</li>
<li><b>Optional: Adjust the positive and negative gates:</b> By default, the positive gate is set to the brightest 5% of events and the negative gate to the dimmest 25% of events (percentages are configurable in Application Configuration). If these gates do not capture the positive and negative populations well, adjust them by moving the gate boundaries. The gates will be updated in the Spectral Model Editor and used for cleaning.</li>
<li><b>Run "Clean Controls":</b> Click the "Clean Controls" button. The pipeline will run for all eligible cell controls (those with an unstained negative assigned). Steps performed per control:
  <ul>
    <li>Saturation exclusion — removes detector-saturated events.</li>
    <li>Scatter matching — selects negative events whose scatter profile matches the positive control, reducing background due to cell size/granularity differences.</li>
  </ul>
</li>
<li><b>Narrowed scatter gates:</b> when a cell control's cleaned spectrum is below the cosine similarity threshold to its reference spectrum (your own stored profile, else the one shipped with Honeychrome; ID7000 only with your own), the cleaner looks for the FSC/SSC rectangle where the stain stands out most above each unstained cell sample, and cleans the control within it. If that raises the cosine similarity by more than 0.01, the rectangle is set as a per-sample scatter gate on that control tube (editable or revertible in Raw Data) together with the unstained that gave the best spectrum. Bright autofluorescent cells in a broad gate can otherwise outshine a dim stain.</li>
<li><b>Replaced control tubes:</b> when a control shows no clear stain above its unstained, or its cleaned spectrum is below the cosine similarity threshold to the reference library (a tube stained with the wrong dye, for example), the other single-stain controls of the same fluorophore in the experiment are cleaned and the best one that passes is used in its place: one of the same particle type if possible, else one of the other (a bead control in place of a cell control, or the reverse). A control showing no clear stain with no such tube falls back to the reference library profile; a control failing only the cosine threshold keeps its own tube, with a warning naming the tubes tried. A tube chosen by hand is never replaced.</li>
<li><b>Unstained samples taken for controls:</b> a control in which no detector has more bright cells than its unstained negative, even within parts of the FSC/SSC plot, looks like an unstained sample and is marked ⚠ in yellow. If it is unstained, mark it as unstained (right-click it in the Sample panel and choose "Mark as Unstained") and run Auto generate again.</li>
<li><b>Inspect diagnostic plots:</b> After cleaning, use the scatter-matching and spectral QC diagnostic plots (visible below when cleaning is active and relevant box ticked) to verify that the cleaning has worked as expected.</li>
<li><b>If unsatisfied:</b> adjust the options and re-run or untick the "Use Cleaned" checkbox to revert to the original profiles for that control.</li>
<li><b>Use Cleaned profiles:</b> Once cleaning is complete, each eligible control will show a "Use Cleaned" checkbox. This is ticked by default and the shown profiles will be the cleaned ones. Uncheck to revert to the standard gate-mean method for a specific control. Hit "Recalculate" to update the spectral model.</li>
<li><b>Recalculate:</b> The spectral model is automatically recalculated after cleaning. If you change any cleaning settings, click "Clean controls" again to update. Only controls with updated settings will be updated.</li>
<li><b>Review:</b> fluorophore profiles, similarity matrix and HotSpot Matrices.</li>
<li><b>Inspect the NxN plots:</b> check for any remaining unmixing issues, and fine-tune the spillover matrix if needed.</li>
<li><b>Proceed:</b> to unmixing, AutoSpectral AF extraction if desired, and downstream analysis or batch export as normal, using the cleaned profiles.</li>
</ol>
<p>Documentation: <a href="https://drcytometer.github.io/AutoSpectral/articles/09_Cleaning.html">AutoSpectral package on Github</a></p>
<br/>
'''

autospectral_noise_help_text = '''
<h3>Noise: noise-weighted unmixing</h3>
<p>Every detector reads with noise: a constant floor (σ<sub>0</sub>, electronic noise) plus photon shot noise that grows with the signal. Ordinary least squares (OLS) trusts every detector equally. Weighting each detector by the inverse of its noise variance (generalised least squares, GLS) lets the quiet detectors count for more and the noisy ones for less, and a positivity prior then pulls fluorophores that a cell is clearly negative for towards zero, so their spread no longer lands in the other channels.</p>
<ol>
<li><b>Model Noise</b> fits, for every detector <i>d</i>, Var(<i>y<sub>d</sub></i>) = σ<sub>0,d</sub><sup>2</sup> + <i>μ<sub>d</sub></i> / κ<sub>d</sub> from the single-stained controls, an unstained cell sample and unstained beads (which anchor σ<sub>0</sub>). Each control is split 70/30: the model is fitted on 70% of the events and checked on the other 30%. Each control is described by its spectrum, its own spectral variants (found on the training events) and, for cell controls, the autofluorescence (AF) of its negative, so per-cell spectral variation is not mistaken for noise. A good model predicts the held-out residual variance within 0.8–1.25 for at least 80% of the control cells. When no unstained cell sample has an AF profile, <i>Auto</i> fits the model from the bead controls and their negatives alone (unstained beads, else the controls' universal negatives, else unstained beads found inside the controls); cells are then unmixed with this bead model, the bead negatives setting their positivity prior.</li>
<li><b>Event selection:</b> the noise model picks its own events and ignores the gates. Each sample is read in full; the densest population on FSC-A × SSC-A is found and the 95% ellipse around it kept (saturated scatter events included, as bright beads saturate it on some cytometers), then the singlets on FSC-A / FSC-H. Doublets and aggregates of beads would otherwise read as extra noise at high signal. The tables give the selected and total events per sample.</li>
<li><b>Estimator options</b> (validation; off by default): <i>the negative's own AF rows</i> lets bead negatives and bead controls carry their own bead autofluorescence, which varies from bead to bead; <i>one design row per laser</i> lets each control's signal vary between laser intercepts; the <i>per-control quadratic term</i> absorbs spread specific to one control, so it does not bias κ; <i>σ<sub>0</sub> per particle class</i> fits one floor for beads and one for cells (κ shared), as beads and cells differ in pulse width; <i>σ<sub>0</sub> from the same laser</i> replaces a floor the data could not pin down by the median of the other detectors on that laser, instead of 1% of the median.</li>
<li><b>Clamped data:</b> some exports write values clamped at zero, with no negative values on any detector (seen on the Attune Xenith and Bigfoot). Their noise is cut off at zero, which the noise model does not describe. When the unstained cells and bead negatives have no detector with 1% of values at or below zero, Model Noise leaves the noise model off and unmixes with Poisson weights from the fitted κ with a floor of 10 photoelectrons, scaled to the unstained cells' residual variance, and the positivity prior; the noise model can still be ticked.</li>
<li><b>Unmixing with the noise model</b> starts from the per-cell AF result, with each cell's AF spectrum chosen in the geometry of the weighted fit (one weight per detector for the sample). It then refits every fluorophore and the AF abundance by GLS with the positivity prior: each fluorophore is shrunk in proportion to how likely the cell is to be negative for it, judged against the spread of the negative (from the AF profile's negative envelope and the spillover spread). Each channel is reported with its own prior removed, so a dim positive keeps its scale.</li>
<li><b>Spread on the controls:</b> the positivity prior and each cell's AF choice need to know how much noise a bright dye adds to every other fluorophore (the spillover spread). The spread calculated with the AF profiles is measured before per-cell AF and the noise weighting have acted, and is mostly wider than what the noise model leaves. So after the fit, Model Noise unmixes every single-stained control with the noise model, measures the spread on the result, puts it to use and measures again until it stops changing (usually four or five rounds, a few minutes). Cell controls are unmixed with the AF profiles of their unstained sample; when that sample has none yet, Model Noise first extracts them with the settings of the Autofluorescence page, where the new profile then appears, assigned to that sample. The result is stored with the model and used for every sample with an AF profile, corrected spectra included. It is fitted for the spectra, AF profiles and noise model of the moment: after any of them changes, the first spread is used until Model Noise is run again.</li>
<li><b>Positivity prior (λ)</b> sets how strongly likely-negative fluorophores are shrunk. Higher values narrow the negatives further, at the cost of over-estimating dim cells positive for two near-identical dyes: across four large panels, λ = 0.5 gave negatives about 20% narrower than the AutoSpectral optimisation with about +9% bias on such double positives, and λ = 1 (the default) about 28% narrower with about +14%.</li>
<li><b>Use the noise model for the experiment's unmixing</b> (ticked after Model Noise): every sample is unmixed with the noise model in the main window, unmixed exports, Honeycluster, the gating plugins and Statistics. The main window shows per-cell AF at once and swaps the noise-model result in when it is ready; results are cached, so a sample shown again appears at once. Changing lambda unmixes the displayed sample again. Spectral variants are not used while this is ticked.</li>
<li><b>Comparison:</b> the current sample unmixed with per-cell AF, and with per-cell AF plus the noise model. A sample without an AF profile is shown as OLS against the noise model without AF.</li>
</ol>
<p><b>While another job runs</b> (the status bar shows <i>Running: …</i>), Model Noise, the <i>Use</i> tick boxes and λ are greyed out. The main window keeps showing per-cell AF and swaps in the noise-model result when the job has finished; the comparison waits likewise. A job that stopped without finishing can be released by right-clicking <i>Running: …</i> in the status bar.</p>
<p><b>Credit:</b> Paul Heisig (UMC Amsterdam) and David Novo, whose work and discussions shaped the noise model and noise-weighted unmixing.</p>
<p><b>Further reading</b></p>
<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="88%" valign="top">
<ul>
<li>Novo D, Grégori G, Rajwa B. Generalized unmixing model for multispectral flow cytometry utilizing nonsquare compensation matrices. <i>Cytometry A</i> 2013; 83(5): 508–520. <a href="https://doi.org/10.1002/cyto.a.22272">doi:10.1002/cyto.a.22272</a></li>
<li>Novo D. A comparison of spectral unmixing to conventional compensation for the calculation of fluorochrome abundances from flow cytometric data. <i>Cytometry A</i> 2022. <a href="https://doi.org/10.1002/cyto.a.24669">doi:10.1002/cyto.a.24669</a></li>
<li>Kmet R, Novo D. Reducing spreading: removing the impact of irrelevant dyes improves unmixed flow cytometry data. <i>Cytometry A</i> 2025. <a href="https://doi.org/10.1002/cyto.a.24957">doi:10.1002/cyto.a.24957</a></li>
<li>Rajwa B, Roederer M. Lost in translation: harmonizing terminology and defining mathematical tools for panel optimization. <i>Cytometry A</i> 2025. <a href="https://doi.org/10.1002/cyto.a.24972">doi:10.1002/cyto.a.24972</a></li>
<li>Cai X, Garcia-Garcia S, Kuhnen L, Gianniou M, Garcia Vallejo JJ. Unmixing spread estimation based on residual model in spectral flow cytometry. <i>bioRxiv</i> 2026. <a href="https://doi.org/10.64898/2026.01.27.701929">doi:10.64898/2026.01.27.701929</a></li>
</ul>
</td>''' + colibri_cell + '''</tr></table>
'''

autospectral_variants_help_text = '''
<h3>Spectral Variants: how each dye's spectrum varies from cell to cell</h3>
<p>A fluorophore's emission spectrum is not quite the same in every cell: tandem dyes break down to different degrees, and the local environment of a dye shifts its spectrum a little. In cells that are bright for a dye, those small differences are reported as signal in other fluorophores, so the negatives of those fluorophores get wider beside the dye (spillover spread beyond what detector noise causes). This page learns how each dye's spectrum varies and lets the noise model (Noise page) take it into account: in a bright cell, it gives less weight to whatever part of the cell's signal such a difference could explain, instead of reporting it in other fluorophores. Nothing changes for cells that are not bright for a dye with a term, and no value is pulled towards zero: a real signal in another fluorophore is still reported in full.</p>
<ol>
<li><b>Learn Variant Terms:</b> for each fluorophore, from the single-stained control assigned to it in the spectral model (cells or beads), learns how the spread of the positive events grows with their brightness beyond what detector noise explains. The control's events are split in two halves; a pattern of variation counts only when it is found in one half and has the same size in the other, so chance patterns are dropped. A fluorophore keeps its term only when, at the brightness of its control's brightest 1% of positives, the term would add at least 5 times the negatives' variance to the fluorophore it affects most (<i>rho_q99</i> &ge; 5). Hover over the status line for each fluorophore's result. Needs a noise model, and for samples with an AF profile the noise-aware AF abundance (<i>Noise-aware</i> on the <b>Autofluorescence</b> page). Learn again after modelling the noise again or changing the controls.</li>
<li><b>Use spectral variants for the experiment's unmixing:</b> the noise model uses the terms in the main window, exports, Honeycluster, the gating plugins and Statistics. Available while the noise model is the experiment's unmixing.</li>
<li><b>Plot Variant Terms:</b> two panels. Above, the fluorophore's reference spectrum. Below, per detector, the SD of the detector noise the noise model predicts (wide yellow bar) and the SD of the learnt term (narrow red bar in front), both at the 99th percentile of the positives in the fluorophore's control and as a fraction of the spectrum's peak. Where the red bar is taller than the yellow one, the dye's spectrum varies more than detector noise at that brightness; that is what the term acts on.</li>
<li><b>Comparison:</b> the current sample unmixed by the noise model without (left) and with (right) the terms, subsampled for speed (<i>comparison.max_events</i> in Advanced Settings). The top row shows the dye (y) and fluorophore (x) whose spread the terms reduce most; the bottom row the pair they widen most, when one is more than 5% wider. Spread is the robust SD of the fluorophore among the cells where the dye's term acts (at least 200 of them). A pair is only picked when two random halves of those cells agree, and it is ranked by the less favourable half, so a ratio from a handful of cells is not shown; the caption gives the ratio and both halves. The four plots share the gate.</li>
</ol>
<p><i>Maths:</i> each dye's term is a few spectral shapes E<sub>f</sub> with variances T<sub>f</sub> per unit abundance squared, learnt from how the covariance of the control's positives grows with their abundance. A first noise-model pass gives each event's abundance a<sub>f</sub>; the second uses the detector covariance V(&mu;) + &Sigma;<sub>f</sub> r<sub>f</sub><sup>2</sup> a<sub>f</sub><sup>2</sup> E<sub>f</sub>&prime; T<sub>f</sub> E<sub>f</sub> (with the AF shape bend's term), where the ramp r<sub>f</sub> rises from 0 to 1 between the abundances at which the term adds 0.1 and 1 times the negatives' variance. Penalised GLS under that covariance is unbiased for the fluorophores; it only down-weights the detector pattern the variation could produce.</p>
<p><b>While another job runs</b> (the status bar shows <i>Running: &hellip;</i>), Learn Variant Terms and <i>Use spectral variants</i> are greyed out, and the comparison waits until the job has finished. A job that stopped without finishing can be released by right-clicking <i>Running: &hellip;</i> in the status bar.</p>
<p><b>Further reading</b></p>
<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="88%" valign="top">
<ul>
<li>Burton OT et al. AutoSpectral improves spectral flow cytometry accuracy through optimised spectral unmixing and autofluorescence-matching at the cellular level. <i>bioRxiv</i> 2025. <a href="https://doi.org/10.1101/2025.10.27.684855">doi:10.1101/2025.10.27.684855</a></li>
<li><a href="https://www.colibri-cytometry.com/post/introducing-autospectral-an-optimized-unmixing-workflow">AutoSpectral on the Colibri Cytometry blog</a></li>
<li><a href="https://github.com/DrCytometer/AutoSpectral">AutoSpectral package on GitHub</a></li>
</ul>
</td>''' + colibri_cell + '''</tr></table>
'''
autospectral_correction_help_text = '''
<h3>Spectral Correction: Fix My Unmix</h3>
<p>This will attempt to automatically identify and fix minor unmixing issues in the samples. It has been tested on many data sets, but still likely requires further tuning.</p>
<ol>
<p>Single-stained controls give each fluorophore's spectrum, but a reference spectrum can still be slightly wrong for the fully stained cells: a tandem dye that has degraded differently, a control stained on beads, a different buffer. Part of such an error lies inside the span of the other spectra, and no residual check can see it; it shows as residual spillover, cells negative for a marker reading above or below zero in proportion to another marker. Fix My Unmix (from the AutoSpectral package's <tt>fix.my.unmix()</tt>) measures that spillover on fully stained samples, where a marker-negative population must read zero, and corrects the spectra.</p>
<ol>
<li><b>Setup</b> lists what the other pages provide: the AF profiles (every sample is unmixed with its own, by per-cell AF), the spillover spread (it widens the positivity boundaries), the spectral variants (a prior on how large each correction can plausibly be) and the experiment's unmixing method, which the corrected spectra feed.</li>
<li><b>Samples:</b> by default every sample that is not a bead sample, an unstained sample or a single-stain control, run together; the <i>Include</i> tick boxes offer those types too. <i>Concatenate per group</i> runs each raw subfolder on its own, and each sample is then unmixed with its own group's corrected spectra. Each group needs an unstained sample for its positivity thresholds: <i>Auto</i> takes the unstained cell sample whose scatter fits the group best. The events are drawn equally from the group's samples, in the gate.</li>
<li><b>Fluorophores kept fixed:</b> ticked fluorophores keep their spectra; Fix Unmix gathers no evidence with them as the source and does not re-measure them.</li>
<li><b>Fix Unmix</b> runs in two phases. Phase one fits, for every pair of fluorophores, the residual spillover from the clearly positive cells of one into the cells negative for the other, with a trust weight for each coefficient; phase two re-measures the spectrum of every fluorophore phase one changed from the cells it dominates, fitting it jointly with the dyes present on those cells, and adopts it only if it passes every check (fit, offset, angle, collinearity, conditioning, leakage); when the re-measured spectrum fails a leakage, conditioning or no-fit check and phase one's evidence for the fluorophore is strong, phase one's own back-solved spectrum is tried through the same checks instead; a tandem whose parent is in the panel (PE-Cy7 and PE, say) has a last candidate, its starting spectrum with only the parent fraction changed by the tandem-to-parent coefficient phase one measured, which is what tandem breakdown, or a reference with more breakdown than the sample, looks like. The leakage check counts only the channels the fluorophore's own cells are negative for, so a marker expressed on the same cells does not block a correction. Every run starts from the base spectra. With <i>Smooth updates</i> (Advanced Settings, on by default) Fix My Unmix runs ten rounds, each on a fresh half of the events unmixed with the current spectra, and moves the spectra only part of the way toward each round's result, so the noise of one subsample is averaged rather than adopted; it takes longer than a single pass. <i>Smooth updates: rounds</i> sets how many: ten is enough when the base spectra come from single-stained controls of the experiment, and 20 is worth trying when they come from a spectral library. <i>Smooth updates: keep</i> set to <i>Only corrections the rounds agree on</i> runs every round from the base spectra instead and adopts a fluorophore only when most rounds corrected it and their results agree (their mean angle to the average within half the change), which keeps the corrections that reproduce between halves of the events and drops the rest. Every change is held to a plausible size (Advanced Settings, <i>Plausible change</i>): a detector may change by at most its starting value (it can at most double) or by 0.003 of the peak, whichever is greater, so a dye cannot pick up signal where it had none, as it does when another dye is expressed on the same cells; a fluorophore whose change lies mostly outside these bounds keeps its spectrum. Two further checks are off by default: shrinking coefficients that several unrelated dyes share toward the same dye (a marker expressed on the cells of several others), and damping steps that look more like autofluorescence than the dye itself does.</li>
<li><b>Results:</b> the change of every corrected spectrum (heatmap and before/after traces), and a table of the fluorophores phase one changed or phase two corrected, with the angle adopted, the angle phase one implied and phase two's verdict. Untick <i>Active</i> to keep a fluorophore's base spectrum. What depends on the spectra follows the corrected ones: the AF envelopes are rebuilt, the spillover spread is recomputed from the controls, and spectral variants and positivity thresholds move with each correction (the noise model describes the detectors and is kept).</li>
<li><b>Use spectral corrections for the experiment's unmixing</b> (ticked after Fix Unmix): every fully stained sample (not an unstained, single-stain or bead sample) is unmixed with the corrected spectra by the experiment's method (per-cell AF, the noise model or spectral variants), in the main window, exports, Honeycluster, the gating plugins and Statistics. After a run per group, each sample takes its own raw subfolder's corrections; a subfolder Fix Unmix did not run on keeps the base spectra. Untick a raw subfolder under <i>Apply the corrections to the samples of</i> to keep its samples on the base spectra. The corrections are cleared when the base spectra change.</li>
<li><b>Comparison:</b> the current sample, whichever it is, with the base spectra and with the corrected spectra it takes, both by the experiment's method, on the channel pair that changes most. For a sample the experiment's unmixing does not correct (a control, an unticked subfolder, or with <i>Use spectral corrections</i> unticked) it is marked as a preview.</li>
</ol>
<p><b>While another job runs</b> (the status bar shows <i>Running: …</i>), Match Unstained, Fix Unmix, <i>Use spectral corrections</i> and the <i>Active</i> ticks are greyed out, and the comparison waits until the job has finished. Match Unstained followed by Fix Unmix runs as one job. A job that stopped without finishing can be released by right-clicking <i>Running: …</i> in the status bar.</p>
<p><b>Further reading</b></p>
<table width="100%" cellspacing="0" cellpadding="0"><tr><td width="88%" valign="top">
<ul>
<li>Burton OT et al. AutoSpectral improves spectral flow cytometry accuracy through optimised spectral unmixing and autofluorescence-matching at the cellular level. <i>bioRxiv</i> 2025. <a href="https://doi.org/10.1101/2025.10.27.684855">doi:10.1101/2025.10.27.684855</a></li>
<li><a href="https://github.com/DrCytometer/AutoSpectral">AutoSpectral package on GitHub</a> (<tt>fix.my.unmix()</tt>)</li>
</ul>
</td>''' + colibri_cell + '''</tr></table>
'''

simple_stats_help_text = '''
<h3>The Simple Stats tab allows you to compare samples or groups of samples.</h3>
<p>To make a statistical comparison, first select a set of samples. You can compare samples in a flat list or a set of folders.</p>
<p>Then select a chart type. Select from the following available plot types:</p> 
<ul>
<li>bar chart</li>
<li>box-and-whisker chart</li>
<li>1D histogram overlay</li>
<li>heatmap</li>
</ul>
<p>Then select a gate to compare between samples. Finally select a statistic to plot, which can either be numbers or proportions of cells, or a mean intensity of a marker.</p> 
<p>(Note: if you are looking for high-dimensional statistical analysis, enable the Honeycluster plugin in Edit > App Configuration!)</p>
<br/>
'''

plots_and_gates_help_text = '''
<h4>Plots</h4>
<ul>
<li>Press <b>+</b> in the toolbar to add a plot. Click a plot to select it; the toolbar then has buttons to move or delete it and to draw gates.</li>
<li>Click an <b>axis title</b> to choose its channel and the <b>plot title</b> to choose the source gate, the population the plot shows. Choose <i>Count</i> on the y axis for a 1D histogram, and <i>All Fluorescence</i> on the x axis for a ribbon plot of every channel.</li>
<li>Right-click an <b>axis</b> for a linear, log or logicle scale. Drag the top of an axis to change its range. On a logicle axis, drag near the bottom to change the width of the linear region around zero, for example when a negative population is squashed or split in two.</li>
<li>In Unmixed Data, double-click a logicle <b>axis</b>, or right-click its title and choose <i>Auto</i>, to set the width of the linear region from the negative cells. The width comes from the viable single cells of up to six fully stained samples together, never from unstained samples, single-stain controls or beads. Draw the viability gate first: without one the Singlets or Cells gate is used, or all events, and dead cells and debris can make the scale too wide. The message afterwards names the population used. Right-click a plot and choose <i>Auto-transform All Channels</i> to do this for every logicle channel. The scales are shared by the whole experiment, and gates keep their place on the plot while the cells move, so check the gates on those channels afterwards. <i>Undo Auto-transform</i> puts the previous scales back, and <i>Reset Axes</i> the default ones.</li>
<li>Double-click a plot to open it in a large window of its own.</li>
<li>Right-click a plot to fit or reset its axes, copy, paste or delete its gates, export it or copy it as an image.</li>
</ul>
<h4>Gates</h4>
<ul>
<li>Select a 2D plot to draw a rectangle, polygon, ellipse or quadrant gate, or a 1D histogram to draw a range gate.</li>
<li>Drag a gate to move it, or its corners to change its shape. On a polygon, click a highlighted line to add a corner and right-click a highlighted corner to remove it.</li>
<li>Drag the label to move it and double-click it to rename the gate.</li>
<li>Right-click a gate to plot its population, copy it, delete it, or customise it for this sample.</li>
<li><b>NOT and AND gates</b> combine gates that are already drawn. Right-click a gate, on a plot or in the gating hierarchy, and choose <i>New NOT Gate</i> for the events outside it, or <i>New AND Gate</i> for the events that are in it and in another gate. In the window that opens, tick <i>Inside</i> or <i>Outside</i> for each gate to combine: for example inside CD4+ and CD25+, and outside FoxP3+. <i>Parent</i> is the population that the events are taken from. These gates have no outline on the plots. They are in italics in the hierarchy, where you can edit or delete them, and you can choose one as the source gate in a plot title. They follow every change to the gates they refer to, and a gate that one of them refers to cannot be deleted.</li>
<li><b>Copy and paste gates:</b> right-click a gate, on a plot or in the gating hierarchy, and choose <i>Copy</i>, alone or with all gates below it. Then right-click a plot, or a population in the hierarchy, and choose <i>Paste</i>. The copies go below the population that the plot shows, or the one you clicked. Ctrl/Cmd + C copies the gates of the selected plot, or the selected gate in the hierarchy, each with the gates below, and Ctrl/Cmd + V pastes. Pasted gates keep their channels, so a gate that does not fit the axes of the plot gets a plot of its own. A copy whose name is in use is named after its new population, and editing it does not change the original.</li>
<li>All samples share the same gates, so a change applies to every sample unless you customise the gate for one of them.</li>
</ul>
<h4>Gating hierarchy</h4>
<p>The table beside the plots lists the gates with their statistics for the selected sample. Show or hide it with the button in the toolbar. Right-click it to copy the statistics, or to copy and paste gates.</p>
'''

raw_data_help_text = '''
<h3>Raw Data shows the signal of each detector, before unmixing.</h3>
<p>Select a sample in the sample panel to see it here. Use this tab to check the data and to set the gates of the single stained controls: scatter gates for cells and singlets, and the positive and negative gates that the spectral model uses. Analyse your samples in the Unmixed Data tab.</p>
''' + plots_and_gates_help_text

unmixed_data_help_text = '''
<h3>Unmixed Data shows the amount of each fluorophore, after unmixing.</h3>
<p>Select a sample in the sample panel to see it here. This is where to gate and analyse your samples. It needs a spectral model: set one up in the Spectral Process tab first.</p>
''' + plots_and_gates_help_text

sample_panel_help_text = '''
<h3>The sample panel lists the samples of the experiment.</h3>
<ul>
<li>Click a sample to show it in every tab.</li>
<li>Samples are kept in folders. Folders can be used as groups in statistical comparisons. To make or move folders, open the sample directory with the button above the list, then press Refresh.</li>
<li>The droplet beside a sample shows what it is: green for beads, blue for unstained cells, split for unstained beads and empty for a sample without events yet.</li>
<li>Right-click a sample to rename, move or delete it, to make a report, or to mark it as unstained or as beads. Mark your unstained samples: the spectral model and the autofluorescence tools list only those that are marked.</li>
<li>The buttons above the list add samples, make a report of the selected sample and export the unmixed samples as FCS files.</li>
</ul>
'''

acquisition_help_text = '''
<h3>The acquisition panel runs the cytometer.</h3>
<ol>
<li><b>Initialise</b> switches on the laser and the sheath flow. Pressing it again puts the instrument on standby, which also happens by itself after 10 minutes without use.</li>
<li>Select or add the sample to record in the sample panel, and set the sample flow rate.</li>
<li><b>Start Acquisition</b> primes the sample line, brings the sample up to speed, lets the flow settle and then records.</li>
<li><b>Stop Acquisition</b> ends the recording and runs the pump backwards for a moment to clear the line. <b>Restart Acquisition</b> discards the events recorded so far and begins again.</li>
<li><b>Flush</b> washes the sample line and <b>Backflush</b> clears it by pumping backwards. Use them between samples or when the line is blocked.</li>
</ol>
<p>Speeds and times for priming, flushing and settling are in the Cytkit Hardware tab.</p>
'''

gains_help_text = '''
<h3>The gains panel sets how sensitive each fluorescence detector is.</h3>
<p>A higher gain (detector bias) makes every signal brighter, including the background. Set the gains so that dim stains stand clear of zero and the brightest events stay on scale. Keep the same gains for the controls and the samples: the spectral model is only right for the gains it was measured with.</p>
<p>Start from <b>Default AB</b> for antibody staining or <b>Default xFP</b> for fluorescent proteins, then adjust all channels together or open <b>Individual Channels</b>. The gains do not affect forward and side scatter.</p>
'''

oscilloscope_help_text = '''
<h3>The oscilloscope shows the raw signals as particles cross the laser.</h3>
<p>Each trace is one channel: the signal in microvolts against time in microseconds. Use it to check that the laser and flow are aligned, that particles are being detected, and that the threshold is right.</p>
<ul>
<li>A good particle signal is one smooth, single peak that appears in all channels at the same time.</li>
<li>Traces with no peak mean that the threshold is so low that it is set off by noise. Raise it in Instrument Configuration.</li>
<li>Two peaks in one trace mean that two particles passed close together. Lower the sample flow rate or dilute the sample.</li>
<li><b>Subtract Baselines</b> takes the resting level of each channel away, so that all traces start at zero.</li>
</ul>
'''

app_configuration_help_text = '''
<h3>These settings apply to Honeychrome as a whole, for every experiment.</h3>
<p>They cover how plots look and how they are exported, how controls are gated and cleaned automatically, what goes in the sample report, which plugins are switched on, and what is sent to the developers. Right-click a setting to read what it does. Settings of one experiment are in Experiment Settings.</p>
'''

instrument_configuration_help_text = '''
<h3>These settings tell Honeychrome how to detect particles on your cytometer.</h3>
<p>The instrument watches the peak detection channel and records a particle each time its signal rises above the threshold. If too much debris or noise is recorded, raise the threshold; if small particles are missed, lower it. The volume calibration turns pump steps into microlitres. More settings are in the Cytkit Hardware tab.</p>
'''

experiment_settings_help_text = '''
<h3>These settings belong to the open experiment.</h3>
<p>Set the folders where its FCS files are. Click a folder box to choose a folder. A folder outside the experiment is not copied: Honeychrome makes a link to it, so keep the original folder where it is.</p>
'''
