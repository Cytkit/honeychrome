from PySide6.QtCore import QObject, Signal


class EventBus(QObject):
    ### experiment file actions
    newExpRequested = Signal() #new exp dialog
    newExpRequestedFromTemplate = Signal() #new exp dialog
    newExpRequestedFromThisTemplate = Signal() #new exp dialog from specified template
    openExpRequested = Signal() #open exp dialog
    saveAsTemplateRequested = Signal() #save as exp dialog
    # loadExpRequested can handle all experiment file create and load actions
    # new experiment --> (file_path, new=True, template=None)
    # new experiment from template --> (file_path, new=True, template=template_file_path)
    # load experiment from template --> (file_path, new=False, template=None)
    # another signal to handle autosaving of current experiment and save as template
    reloadExpRequested = Signal()
    loadExpRequested = Signal(str)
    saveExpRequested = Signal(str)
    autoSaveRequested = Signal()

    ### sample actions
    loadSampleRequested = Signal(str)
    showNewSampleWidget = Signal()
    batchAddSamples = Signal()
    newSampleRequested = Signal(str, str)
    sampleTreeUpdated = Signal()
    beadSampleToggled = Signal(str)
    selectSample = Signal(str)
    showExportModal = Signal()
    batchExportRequested = Signal(str, bool)
    generateSampleReport = Signal()
    openImportFCSWidget = Signal(bool)
    sampleBrowserVisibilityRequested = Signal(bool)  # a plugin hides/shows the left sample panel for its own tab
    focusModeChanged = Signal(bool)  # focus mode turned on or off for the tab on screen

    ### view
    aboutHoneychrome = Signal()
    popupMessage = Signal(str)
    warningMessage = Signal(str)
    setMainWindowTitle = Signal(str)
    progress = Signal(int, int)
    statusMessage = Signal(str)
    # update oscilloscope

    ### instrument control
    findConnectInstrument = Signal()
    initialiseInstrument = Signal()
    setSamplePumpFlowRate = Signal(int)
    setSamplePumpStepsPerMicrolitre = Signal(int)
    configPeakDetection = Signal(dict)
    startAcquisition = Signal()
    stopAcquisition = Signal()
    restartAcquisition = Signal()
    flushSip = Signal()
    backFlushSip = Signal()
    gainChanged = Signal(str, int) # change gains

    # update instrument configuration
    # update experiment preferences
    resetAxisReloadSample = Signal()

    ### cytometry plots
    modeChangeRequested = Signal(str)
    newPlotRequested = Signal(str, str) # creates new plot definition in experiment
    showNewPlot = Signal(str) # creates plot widget on grid widget
    plotChangeRequested = Signal(str, int) # updates relevant plot
    # change gating hierarchy - everything below and including gate name
    # emitters: gate inserted, deleted, renamed
    # connections: refresh gating widget, refresh title menus, update lookup tables, make list of relevant plots and recalculate
    updateSourceChildGates = Signal(str, str)
    updateChildGateLabelOffset = Signal(str, tuple)
    changedGatingHierarchy = Signal(str, str)
    axisTransformed = Signal(str)
    axesReset = Signal(list)
    autoAxesRequested = Signal(list)   # set the logicle width of these unmixed channels from the events ([]: all)
    autoAxesUndoRequested = Signal()
    histsStatsRecalculated = Signal(str, list)
    updateRois = Signal(str, int)
    copyGatesRequested = Signal(str, list, bool)   # (mode, gate names, whether to copy the gates below them too)
    pasteGatesRequested = Signal(str, str, int)    # (mode, population to paste into, plot pasted on or -1)
    refreshCustomRois = Signal(str)

    booleanGateRequested = Signal(str, str, str)   # (mode, gate_name, 'not' or 'and') - ask for a NOT or AND gate that starts from gate_name

    ### per-sample custom gates (one shared template, per-sample gate overrides)
    # UI -> controller: customise / revert / adopt / apply to the sample's group a gate for the current sample (scope, gate_name)
    customiseGateRequested = Signal(str, str)
    revertGateRequested = Signal(str, str)
    adoptGateRequested = Signal(str, str)
    applyGateToGroupRequested = Signal(str, str)
    # controller -> UI: the current sample's customised gate names for a scope (scope, [gate_names])
    customGatesChanged = Signal(str, list) # the list of custom gates changes for a scope

    ### spectral process
    showSelectedProfiles = Signal(list)
    spectralControlAdded = Signal()
    spectralModelUpdated = Signal()
    referenceLibraryChanged = Signal()  # a profile was added to the Reference Library
    cleaningActivated = Signal(bool)   # True = cleaning UI active, False = hidden
    cleaningResultsReady = Signal()    # emitted after Clean Controls recalc finishes
    spectralProcessRefreshed = Signal()
    channelLabelsChanged = Signal()    # antigen display labels changed; channel names and data unchanged
    unmixingMethodChanged = Signal()   # the experiment's unmixing method (AutoSpectral tab ticks) changed
    showAutoSpectralPage = Signal(str)  # open the AutoSpectral tab at a page: autofluorescence, noise, variants, correction
    requestUpdateProcessHists = Signal()
    spilloverSelectedCellChanged = Signal(str, str)
    rawGateRenamed = Signal(str, str)   # (old_name, new_name) — propagate raw gate rename to spectral model
    userReportRequested = Signal(str)   # open the report form: user_report.PROBLEM or CHANGE_REQUEST
    gateRenamed = Signal(str, str, str)   # (mode, old_name, new_name) — any gate rename, from a plot label or the hierarchy tree
