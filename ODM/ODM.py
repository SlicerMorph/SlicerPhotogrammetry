#
# ODM.py
#
# ODM (OpenDroneMap/NodeODM) module for 3D Slicer
# Extracted from PhotoMasking module for better modularity
#

import os
import sys
import qt
import ctk
import slicer
import subprocess
import json
from slicer.ScriptedLoadableModule import *
from ODMLib import estimatejob, memory, pipeline, scale, scalecheck


class ODM(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Reconstruct 3D Models with ODM"
        self.parent.categories = ["SlicerMorph.Photogrammetry"]
        self.parent.dependencies = []
        self.parent.contributors = ["Oshane Thomas (SCRI), Murat Maga (SCRI)"]
        self.parent.helpText = """ODM is a 3D Slicer module for managing NodeODM/WebODM 
        photogrammetry reconstruction tasks. This module provides tools to launch NodeODM, 
        configure reconstruction parameters, monitor task progress, and import the final 3D 
        models into Slicer. It accepts masked images from ImageMasking, PhotoMasking or VideoMasking.
        The ArUco markers of one chosen set can scale the model (Scale section)."""
        
        self.parent.acknowledgementText = """This module was developed with support from the National Science 
        Foundation under grants DBI/2301405 and OAC/2118240 awarded to AMM at Seattle Children's Research Institute."""


class ODMWidget(ScriptedLoadableModuleWidget):
    """
    UI and logic for the ODM module.
    Manages:
     - NodeODM installation and launching (Docker-based)
     - Input folder selection (for masked images from PhotoMasking or VideoMasking)
     - WebODM task configuration and execution
     - Task monitoring and result downloading
     - 3D model import into Slicer
     - Task save/restore functionality
    """

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        
        # Input folder
        self.inputFolderSelector = None
        
        # NodeODM connection
        self.nodeIPLineEdit = None
        self.nodePortSpinBox = None
        
        # WebODM task UI
        self.launchWebODMTaskButton = None
        self.webodmLogTextEdit = None
        self.stopMonitoringButton = None
        self.cancelTaskButton = None
        self.reconnectTaskButton = None
        self.nodeDashboardLabel = None
        
        # NodeODM management
        self.launchWebODMButton = None
        self.stopWebODMButton = None
        
        # Model import
        self.importModelButton = None
        
        # Save/Restore
        self.saveTaskButton = None
        self.restoreTaskButton = None
        
        # WebODM baseline parameters
        self.baselineParams = {
            "orthophoto-resolution": 0.3,
            "skip-orthophoto": True,
            "texturing-single-material": True,
            "use-3dmesh": True,
        }
        self.baselineParams.update(pipeline.TASK_OPTIONS)
        
        # WebODM parameter levels
        self.factorLevels = {
            "matcher-neighbors": [16, 0, 8, 10, 12, 24],
            "mesh-octree-depth": [12, 13, 14],
            "mesh-size": [300000, 500000, 750000, 1000000, 3000000],
            "min-num-features": [2500, 10000, 20000, 50000],
            "pc-filter": [1, 2, 3, 4, 5],
            "matcher-type": ["flann", "bow", "bruteforce"],
            "feature-type": ["dspsift", "akaze", "hahog", "orb", "sift"],
            "feature-quality": ["ultra", "medium", "high"],
            "pc-quality": ["high", "medium", "ultra"],
            "optimize-disk-space": [True, False],
            "no-gpu": [False, True],
        }
        # Preselected values, where that is not the first of the list. Together with the
        # first entries above these are the settings the pipeline of a launched node
        # (ODMLib/pipeline.py) was measured with, on 15 mountain beaver skulls and a
        # primate skull (720 photos, two cameras, two specimen poses, in one task):
        # pc-filter 1 deleted real bone where few photos saw it; 2500 features place the
        # cameras as well as 10000 because photo sets that share too few get more on
        # their own.
        self.factorDefaults = {
            "mesh-size": 3000000,
            "pc-filter": 5,
            "feature-type": "hahog",
            "pc-quality": "ultra",
        }
        self.factorComboBoxes = {}
        
        # Dataset name and concurrency
        self.datasetNameLineEdit = None
        self.maxConcurrencySpinBox = None
        self.expectedMemoryLabel = None
        self.expectedDiskLabel = None
        self.memoryEstimateTimer = None
        # Limits for large datasets (off unless ticked); a limit follows the node until the user sets it.
        self.efficientCheckBox = None
        self.limitsWidget = None
        self.memoryLimitSpinBox = None
        self.diskLimitSpinBox = None
        self.fitRowLabel = None
        self.fitLabel = None
        self._limitsEdited = {"memory": False, "disk": False}
        # Set once the user types their own dataset name; stops it tracking the folder.
        self._datasetNameEdited = False
        
        # Scale (ArUco markers of one set -> ground control points)
        self.markerLayoutSelector = None
        self.markerLayoutLabel = None
        self.scaleSetCombo = None
        # Set once the user picks a set (or None) themselves; until then the set whose
        # markers can do most is preselected.
        self._scaleSetChosen = False
        self._imagesFolderChosen = False
        self.markerDictCombo = None
        self.markerDictLabel = None

        # Manager for WebODM operations
        self.webODMManager = None

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        
        # Check and install pyodm if needed
        self._ensurePyODMInstalled()
        
        #
        # Input Folder Selection
        #
        inputCollapsible = ctk.ctkCollapsibleButton()
        inputCollapsible.text = "Masked Images Folder"
        self.layout.addWidget(inputCollapsible)
        inputFormLayout = qt.QFormLayout(inputCollapsible)
        
        self.inputFolderSelector = ctk.ctkDirectoryButton()
        self.inputFolderSelector.setToolTip("Select the folder containing masked images from PhotoMasking or VideoMasking")
        # A new button stands on the current directory, often the home folder. That is not a
        # choice (see imagesFolder), so it is not shown as one.
        self.inputFolderSelector.text = "Choose the folder with the masked images..."
        inputFormLayout.addRow("Masked Images Folder:", self.inputFolderSelector)
        
        #
        # Manage WebODM (Install/Launch) Collapsible
        #
        manageWODMCollapsible = ctk.ctkCollapsibleButton()
        manageWODMCollapsible.text = "Manage NodeODM (Install/Launch)"
        self.layout.addWidget(manageWODMCollapsible)
        manageWODMFormLayout = qt.QFormLayout(manageWODMCollapsible)
        
        buttonRow = qt.QHBoxLayout()
        self.launchWebODMButton = qt.QPushButton("Launch NodeODM")
        self.stopWebODMButton = qt.QPushButton("Stop Node")
        buttonRow.addWidget(self.launchWebODMButton)
        buttonRow.addWidget(self.stopWebODMButton)
        manageWODMFormLayout.addRow(buttonRow)
        
        #
        # Scale: the markers of one set (one acquisition) scale the model
        #
        scaleCollapsible = ctk.ctkCollapsibleButton()
        scaleCollapsible.text = "Scale"
        self.layout.addWidget(scaleCollapsible)
        scaleFormLayout = qt.QFormLayout(scaleCollapsible)

        self.scaleSetCombo = qt.QComboBox()
        self.scaleSetCombo.setToolTip(
            "The set whose ArUco markers scale the model. Use one acquisition in which the markers "
            "stay fixed relative to the specimen; the markers of all other sets are ignored.")
        scaleFormLayout.addRow("Scale from:", self.scaleSetCombo)

        self.markerLayoutSelector = ctk.ctkPathLineEdit()
        self.markerLayoutSelector.filters = ctk.ctkPathLineEdit().Files
        self.markerLayoutSelector.nameFilters = ["Marker layout (*.txt *.csv)", "All files (*)"]
        self.markerLayoutSelector.setToolTip(
            "Text file with one 'id x y z' line per marker: its ID and position in mm.")
        savedLayout = slicer.app.settings().value("ODM/markerLayoutPath", "")
        if savedLayout and os.path.isfile(savedLayout):
            self.markerLayoutSelector.setCurrentPath(savedLayout)
        # Only needed when the set's markers do not bring their own layout (a known target
        # such as the turntable ring does); shown only then.
        self.markerLayoutLabel = qt.QLabel("Marker layout:")
        scaleFormLayout.addRow(self.markerLayoutLabel, self.markerLayoutSelector)

        # Only needed for folders that were not masked with ImageMasking (which saves the
        # markers it found, with their dictionary); shown only then.
        self.markerDictCombo = qt.QComboBox()
        self.markerDictCombo.addItems(["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
                                       "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_6X6_50",
                                       "DICT_6X6_250", "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11"])
        self.markerDictLabel = qt.QLabel("Marker dictionary:")
        scaleFormLayout.addRow(self.markerDictLabel, self.markerDictCombo)

        self.scaleSetCombo.connect('currentIndexChanged(int)', self.updateScaleControls)
        self.scaleSetCombo.connect('activated(int)', self.onScaleSetChosen)
        self.markerLayoutSelector.connect('currentPathChanged(QString)', self.onMarkerLayoutChanged)

        #
        # Launch WebODM Task Collapsible
        #
        webodmTaskCollapsible = ctk.ctkCollapsibleButton()
        webodmTaskCollapsible.text = "Launch WebODM Task"
        self.layout.addWidget(webodmTaskCollapsible)
        webodmTaskFormLayout = qt.QFormLayout(webodmTaskCollapsible)
        
        self.nodeIPLineEdit = qt.QLineEdit("127.0.0.1")
        self.nodeIPLineEdit.setToolTip("Enter the IP address of the NodeODM instance (e.g. 127.0.0.1).")
        webodmTaskFormLayout.addRow("Node IP:", self.nodeIPLineEdit)
        
        self.nodePortSpinBox = qt.QSpinBox()
        self.nodePortSpinBox.setMinimum(1)
        self.nodePortSpinBox.setMaximum(65535)
        self.nodePortSpinBox.setValue(3002)
        self.nodePortSpinBox.setToolTip("Port number on which NodeODM is listening. Commonly 3001 or 3002.")
        webodmTaskFormLayout.addRow("Node Port:", self.nodePortSpinBox)

        self.nodeDashboardLabel = qt.QLabel()
        self.nodeDashboardLabel.setOpenExternalLinks(True)
        self.nodeDashboardLabel.setToolTip(
            "Opens the NodeODM dashboard in your browser.\n"
            "Shows every task on this node (running, queued and finished) and lets you cancel them."
        )
        webodmTaskFormLayout.addRow("Node Dashboard:", self.nodeDashboardLabel)
        self.nodeIPLineEdit.connect('textChanged(QString)', self.onNodeAddressChanged)
        self.nodePortSpinBox.connect('valueChanged(int)', self.onNodeAddressChanged)
        self.updateNodeDashboardLink()

        # WebODM parameter tooltips
        parameterTooltips = {
            "matcher-neighbors": (
                "Perform image matching with the nearest images based on GPS exif data.\n"
                "Set to 0 to match by triangulation.\nODM default: 0"
            ),
            "mesh-octree-depth": (
                "Octree depth used in mesh reconstruction. Increase for more vertices.\n"
                "Typical range 8-12.\nODM default: 11"
            ),
            "mesh-size": (
                "Max vertex count for the output mesh.\nODM default: 200000"
            ),
            "min-num-features": (
                "Minimum number of features to extract per image.\n"
                "Higher values can help with low-overlap areas but increase processing.\n"
                "A node started with 'Launch NodeODM' raises the number by itself (up to 4x)\n"
                "when photo sets share too few features to be joined.\nODM default: 10000"
            ),
            "pc-filter": (
                "Filters the point cloud by removing outliers.\n"
                "Value = # of standard deviations from local mean; lower removes more.\n"
                "Low values (1-2) also delete real surface where few photos see it,\n"
                "such as the inside of a braincase.\nODM default: 5"
            ),
            "matcher-type": (
                "Matcher algorithm: bruteforce, bow, or flann.\n"
                "FLANN is slower but stable, BOW is faster but might miss matches,\n"
                "BRUTEFORCE is slow but robust.\nODM default: flann"
            ),
            "feature-type": (
                "Keypoint/descriptor algorithm: akaze, dspsift, hahog, orb, sift.\n"
                "The preselected hahog is the one this module's reconstructions were\n"
                "measured with.\nODM default: dspsift"
            ),
            "feature-quality": (
                "Feature extraction quality: ultra, high, medium, low, lowest.\n"
                "Higher quality = better features, but slower.\nODM default: high"
            ),
            "pc-quality": (
                "Point cloud quality: ultra, high, medium, low, lowest.\n"
                "Higher = denser cloud, more resources.\nODM default: medium"
            ),
            "optimize-disk-space": (
                "Delete large intermediate files to reduce disk usage.\n"
                "Prevents partial pipeline restarts.\nODM default: False"
            ),
            "no-gpu": (
                "Disable GPU usage even if available.\nODM default: False"
            ),
        }
        
        # Create combo boxes for each WebODM parameter
        for factorName, levels in self.factorLevels.items():
            combo = qt.QComboBox()
            for val in levels:
                combo.addItem(str(val))
            if factorName in self.factorDefaults:
                combo.setCurrentIndex(combo.findText(str(self.factorDefaults[factorName])))
            
            # Assign tooltip
            if factorName in parameterTooltips:
                combo.setToolTip(parameterTooltips[factorName])
            else:
                combo.setToolTip(f"Parameter '{factorName}' is not documented in the tooltips dictionary.")
            
            self.factorComboBoxes[factorName] = combo
            webodmTaskFormLayout.addRow(f"{factorName}:", combo)
        
        # Max concurrency: one thread per processor core of this computer. A node on another
        # computer is asked for its own count when the task is sent, and the value is lowered to it.
        default_concurrency = memory.physical_cores()

        self.maxConcurrencySpinBox = qt.QSpinBox()
        self.maxConcurrencySpinBox.setRange(1, max(default_concurrency, os.cpu_count() or 1))
        self.maxConcurrencySpinBox.setValue(default_concurrency)
        self.maxConcurrencySpinBox.setToolTip(
            f"Threads and worker processes the task may use.\n"
            f"Default: {default_concurrency}, the processor cores of this computer.\n"
            "Never more than the node has: the value is lowered to the node's count when the task is sent.\n"
            "Fewer threads need less memory and take longer."
        )
        webodmTaskFormLayout.addRow("max-concurrency:", self.maxConcurrencySpinBox)
        
        # TODO: Add WebODM parameter controls here (will be added in next step)
        
        self.datasetNameLineEdit = qt.QLineEdit("SlicerReconstruction")
        self.datasetNameLineEdit.setToolTip(
            "Labels this dataset on the node, and names the WebODM_<name> results folder.\n\n"
            "Defaults to the images folder's own name (e.g. UWBM_82409), so a task on the node\n"
            "says which photos it came from rather than only when it ran.\n"
            "Type your own and it stops following the folder."
        )
        webodmTaskFormLayout.addRow("name:", self.datasetNameLineEdit)

        # Limits for large datasets. Off by default: a task then uses what it needs. Ticked, the task is
        # given a memory and a disk limit and gives up texture detail first, then as little geometry as
        # needed (ODMLib/odmpatches/fitbudget.py). The limits are offered from the node and can be changed.
        self.efficientCheckBox = qt.QCheckBox(memory.SWITCH)
        self.efficientCheckBox.setToolTip(
            "The task is kept inside the two limits below.\n"
            "Photos that fit as they are lose nothing. Otherwise the texture is made from fewer of the\n"
            "photos first, and then the depth maps are made a little smaller, by no more than needed."
        )
        webodmTaskFormLayout.addRow(self.efficientCheckBox)
        self.limitsWidget = qt.QWidget()
        limitsLayout = qt.QHBoxLayout(self.limitsWidget)
        limitsLayout.setContentsMargins(0, 0, 0, 0)
        self.memoryLimitSpinBox = qt.QSpinBox()
        self.diskLimitSpinBox = qt.QSpinBox()
        for label, spinBox, most, toolTip in (
                ("Memory limit:", self.memoryLimitSpinBox, 4096,
                 "Fewer threads, then fewer photos for the texture.\n"
                 "Fewer threads take longer, though not in proportion: a quarter of the threads took about "
                 "twice as long, not four times.\n"
                 "Default: 90% of the node's memory."),
                ("Disk limit:", self.diskLimitSpinBox, 100000,
                 "Smaller depth maps, so fewer polygons in the mesh.\n"
                 "Default: 90% of the node's free disk space.")):
            spinBox.setRange(0, most)
            spinBox.setSuffix(" GB")
            spinBox.setSpecialValueText("no limit")
            spinBox.setToolTip(toolTip)
            limitsLayout.addWidget(qt.QLabel(label))
            limitsLayout.addWidget(spinBox)
        limitsLayout.addStretch(1)
        webodmTaskFormLayout.addRow(self.limitsWidget)
        self.fitRowLabel = qt.QLabel("Changed to fit:")
        self.fitLabel = qt.QLabel("")
        self.fitLabel.setWordWrap(True)
        webodmTaskFormLayout.addRow(self.fitRowLabel, self.fitLabel)
        for limitWidget in (self.limitsWidget, self.fitRowLabel, self.fitLabel):
            limitWidget.setVisible(False)

        # Memory the task is expected to need, against what the node has; follows the folder,
        # the node and the parameters above.
        self.expectedMemoryLabel = qt.QLabel("")
        self.expectedMemoryLabel.setWordWrap(True)
        webodmTaskFormLayout.addRow("Expected memory:", self.expectedMemoryLabel)
        self.expectedDiskLabel = qt.QLabel("")
        self.expectedDiskLabel.setWordWrap(True)
        webodmTaskFormLayout.addRow("Expected disk space:", self.expectedDiskLabel)
        self._photoSurvey = (None, None)
        self.memoryEstimateTimer = qt.QTimer(self.expectedMemoryLabel)  # goes away with the panel
        self.memoryEstimateTimer.setSingleShot(True)
        self.memoryEstimateTimer.setInterval(400)
        self.memoryEstimateTimer.connect('timeout()', self.updateMemoryEstimate)

        self.launchWebODMTaskButton = qt.QPushButton("Run NodeODM Task With Selected Parameters")
        self.launchWebODMTaskButton.setToolTip(
            "Uploads the images and queues one reconstruction task on the node.\n"
            "Uploading can take several minutes for large image sets."
        )
        webodmTaskFormLayout.addWidget(self.launchWebODMTaskButton)
        self.launchWebODMTaskButton.setEnabled(True)
        
        self.webodmLogTextEdit = qt.QTextEdit()
        self.webodmLogTextEdit.setReadOnly(True)
        webodmTaskFormLayout.addRow("Console Log:", self.webodmLogTextEdit)
        
        taskControlRow = qt.QHBoxLayout()
        self.stopMonitoringButton = qt.QPushButton("Stop Monitoring")
        self.stopMonitoringButton.setEnabled(False)
        self.stopMonitoringButton.setToolTip(
            "Stop updating this log. The task keeps running on the node.\n"
            "Use 'Cancel Task' to actually stop it."
        )
        taskControlRow.addWidget(self.stopMonitoringButton)

        self.cancelTaskButton = qt.QPushButton("Cancel Task")
        self.cancelTaskButton.setEnabled(False)
        self.cancelTaskButton.setToolTip("Cancel the monitored task on the node itself.")
        taskControlRow.addWidget(self.cancelTaskButton)
        webodmTaskFormLayout.addRow(taskControlRow)

        self.reconnectTaskButton = qt.QPushButton("Reconnect to Task on Node...")
        self.reconnectTaskButton.setToolTip(
            "Pick up a task that is already on the node - one left behind by 'Stop Monitoring',\n"
            "or started in an earlier Slicer session - and resume watching it, downloading the\n"
            "results when it finishes.\n\n"
            "NodeODM deletes finished tasks after 48 hours by default, so this only reaches\n"
            "tasks the node still remembers."
        )
        webodmTaskFormLayout.addRow(self.reconnectTaskButton)
        
        self.importModelButton = qt.QPushButton("Import Reconstructed Model")
        self.layout.addWidget(self.importModelButton)
        
        # #
        # # Save/Restore Task (TODO: Future feature)
        # #
        # saveRestoreCollapsible = ctk.ctkCollapsibleButton()
        # saveRestoreCollapsible.text = "Save/Restore Task"
        # self.layout.addWidget(saveRestoreCollapsible)
        # saveRestoreLayout = qt.QFormLayout(saveRestoreCollapsible)
        # 
        # self.saveTaskButton = qt.QPushButton("Save Task")
        # self.restoreTaskButton = qt.QPushButton("Restore Task")
        # buttonsRow = qt.QHBoxLayout()
        # buttonsRow.addWidget(self.saveTaskButton)
        # self.saveTaskButton.enabled = False
        # self.restoreTaskButton.enabled = False
        # buttonsRow.addWidget(self.restoreTaskButton)
        # saveRestoreLayout.addRow(buttonsRow)
        
        # Add stretch
        self.layout.addStretch(1)
        
        # Connect signals
        self.launchWebODMButton.connect('clicked(bool)', self.onLaunchWebODMClicked)
        self.stopWebODMButton.connect('clicked(bool)', self.onStopNodeClicked)
        self.launchWebODMTaskButton.connect('clicked(bool)', self.onRunWebODMTask)
        self.stopMonitoringButton.connect('clicked(bool)', self.onStopMonitoring)
        self.cancelTaskButton.connect('clicked(bool)', self.onCancelTaskClicked)
        self.reconnectTaskButton.connect('clicked(bool)', self.onReconnectTaskClicked)
        self.importModelButton.connect('clicked(bool)', self.onImportModelClicked)

        # Keep the dataset name following the images folder until the user overrides it.
        # textEdited fires only for real typing, not for setText, so the flag below is
        # never tripped by our own updates.
        self.inputFolderSelector.connect('directoryChanged(QString)', self.onInputFolderChanged)
        self.datasetNameLineEdit.connect('textEdited(QString)', self.onDatasetNameEdited)
        self.maxConcurrencySpinBox.connect('valueChanged(int)', self.scheduleMemoryEstimate)
        self.efficientCheckBox.connect('toggled(bool)', self.onEfficientToggled)
        self.memoryLimitSpinBox.connect('valueChanged(int)', lambda unusedValue: self.onLimitEdited("memory"))
        self.diskLimitSpinBox.connect('valueChanged(int)', lambda unusedValue: self.onLimitEdited("disk"))
        for factorName in ("pc-quality", "mesh-size"):
            self.factorComboBoxes[factorName].connect('currentIndexChanged(int)', self.scheduleMemoryEstimate)
        # self.saveTaskButton.connect('clicked(bool)', self.onSaveTaskClicked)
        # self.restoreTaskButton.connect('clicked(bool)', self.onRestoreTaskClicked)
        
        # Setup WebODM local folder
        modulePath = os.path.dirname(slicer.modules.odm.path)
        self.webODMLocalFolder = os.path.join(modulePath, 'Resources', 'WebODM')
        self.ensure_webodm_folder_permissions()
        
        # Initialize WebODM manager
        self.webODMManager = ODMManager(widget=self)

    def pipelineFolder(self):
        """Where the copies of ODM's files that a launched node uses are kept (per user)."""
        settingsFolder = os.path.dirname(slicer.app.slicerUserSettingsFilePath)
        return os.path.join(settingsFolder, "ODM", "pipeline")

    def ensure_webodm_folder_permissions(self):
        """Ensure the WebODM folder exists with proper permissions."""
        import stat
        import logging
        
        try:
            if not os.path.exists(self.webODMLocalFolder):
                os.makedirs(self.webODMLocalFolder, exist_ok=True)
            
            # Set permissions: 0777 (rwxrwxrwx) so Docker container can write
            # This is necessary because NodeODM runs as a different user inside the container
            os.chmod(self.webODMLocalFolder, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
            logging.info(f"WebODM folder created and permissions set: {self.webODMLocalFolder}")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to create or set permissions for WebODM folder:\n{str(e)}")
    
    def _ensurePyODMInstalled(self):
        """Install this module's Python packages (pyodm) if they are missing.

        The list is declared in Resources/requirements_ODM.txt so that it can be
        read - and pre-installed - without running the module.
        """
        requirementsPath = self.resourcePath("requirements_ODM.txt")
        try:
            from slicer.packaging import load_requirements, pip_ensure
        except ImportError:
            slicer.util.warningDisplay(
                "The ODM module requires 3D Slicer 5.12 or later.\n\n"
                "On earlier releases, install the packages listed in\n"
                f"{requirementsPath}\n"
                "manually, or use the stable-5.10 branch of this extension."
            )
            return

        try:
            pip_ensure(load_requirements(requirementsPath), requester="ODM")
        except Exception as e:
            logging.warning(f"ODM: Python package installation did not complete: {e}")
            slicer.util.warningDisplay(
                "The ODM module cannot function until the Python packages listed in\n"
                f"{requirementsPath}\n"
                "are installed. You can install them manually with:\n"
                f"PythonSlicer -m pip install -r {requirementsPath}"
            )

    def onLaunchWebODMClicked(self):
        """Launch NodeODM container with GPU support on port 3002"""
        self.webODMManager.onLaunchWebODMClicked()
    
    def onStopNodeClicked(self):
        """Stop the running NodeODM container"""
        self.webODMManager.onStopNodeClicked()
    
    def onRunWebODMTask(self):
        """Create and run a WebODM reconstruction task"""
        self.webODMManager.onRunWebODMTask()
    
    def onStopMonitoring(self):
        """Stop monitoring the current task"""
        self.webODMManager.onStopMonitoring()

    def onCancelTaskClicked(self):
        """Cancel the monitored task on the node"""
        self.webODMManager.onCancelTaskClicked()

    def onReconnectTaskClicked(self):
        """Resume monitoring a task that is already on the node"""
        self.webODMManager.onReconnectTaskClicked()

    def sanitizeDatasetName(self, text):
        """
        Reduce a dataset name to characters that are safe in a folder name.

        This names WebODM_<name> and WebODM_<name>.json on disk, so it has to hold for
        anything the user types, not just names derived from a folder.
        """
        import re
        cleaned = re.sub(r'[^A-Za-z0-9._-]+', '_', text or "").strip('_.')
        return cleaned or "SlicerReconstruction"

    def datasetNameFromFolder(self, folder):
        """
        Name a dataset after the folder its photos came from.

        The name is all the node knows about a task: it has no idea which folder was
        uploaded. Left at the default, every task was called 'SlicerReconstruction' and
        two different specimens were indistinguishable on the dashboard.
        """
        return self.sanitizeDatasetName(os.path.basename(os.path.normpath(folder or "")))

    def imagesFolder(self):
        """The folder the user chose, or "" while none is chosen: the button's initial directory
        must never be searched (it can be a home folder with network drives in it)."""
        return self.inputFolderSelector.directory if self._imagesFolderChosen else ""

    def onInputFolderChanged(self, folder):
        """Track the images folder, unless the user has named the dataset themselves."""
        self._imagesFolderChosen = True
        # Show the folder itself. (An empty text would not do it: the button then shows nothing.)
        self.inputFolderSelector.text = folder
        self._scaleSetChosen = False  # another folder: its own best set is preselected
        self.refreshScaleSets()
        self.scheduleMemoryEstimate()
        if self._datasetNameEdited:
            return
        self.datasetNameLineEdit.setText(self.datasetNameFromFolder(folder))

    def onDatasetNameEdited(self, unusedText=None):
        self._datasetNameEdited = True

    def nodeDashboardUrl(self):
        """URL of the NodeODM dashboard for the currently configured node."""
        return f"http://{self.nodeIPLineEdit.text.strip()}:{self.nodePortSpinBox.value}"

    def onNodeAddressChanged(self, unusedValue=None):
        """Keep the dashboard link in sync with the IP/port fields."""
        self.updateNodeDashboardLink()
        self.scheduleMemoryEstimate()

    # ------------------------------------------------------------------ memory
    def scheduleMemoryEstimate(self, unusedValue=None):
        """Refresh the expected-memory line shortly; changes arriving together are answered once."""
        if getattr(self, "memoryEstimateTimer", None):
            self.memoryEstimateTimer.start()

    def onEfficientToggled(self, on):
        for limitWidget in (self.limitsWidget, self.fitRowLabel, self.fitLabel):
            limitWidget.setVisible(on)
        self.scheduleMemoryEstimate()

    def onLimitEdited(self, which):
        """The user set a limit: it no longer follows the node (our own updates block this signal)."""
        self._limitsEdited[which] = True
        self.scheduleMemoryEstimate()

    def limitsRequest(self):
        """None while the switch is off; otherwise the two limits in GB, None for one the user has not set
        (it is then taken from the node, see resolveLimits)."""
        if not self.efficientCheckBox.checked:
            return None
        return {"memory": self.memoryLimitSpinBox.value if self._limitsEdited["memory"] else None,
                "disk": self.diskLimitSpinBox.value if self._limitsEdited["disk"] else None}

    @staticmethod
    def resolveLimits(request, installedGb, diskFreeGb):
        """(disk GB, memory GB) for limitsRequest(): the user's value, else what the node offers; 0 = no limit."""
        offeredMemory, offeredDisk = memory.limits_for_node(installedGb, diskFreeGb)
        return (request["disk"] if request["disk"] is not None else offeredDisk,
                request["memory"] if request["memory"] is not None else offeredMemory)

    def photoSurvey(self, folder):
        """Photo count, size and object share of the folder (memory.survey), kept until the files change."""
        if not folder or not os.path.isdir(folder):
            return None
        photos, masks = scale.upload_files(folder, limit_seconds=3)
        key = (folder, len(photos), len(masks))
        if self._photoSurvey[0] != key:
            self._photoSurvey = (key, memory.survey(photos, masks) if photos else None)
        return self._photoSurvey[1]

    def nodeAddress(self):
        return self.nodeIPLineEdit.text.strip(), self.nodePortSpinBox.value

    def nodeResources(self, timeout=2, address=None):
        """(memory installed GB, memory free GB, processors) of the node, or None when it does not answer."""
        try:
            from pyodm import Node
            ip, port = address or self.nodeAddress()
            info = Node(ip, port, timeout=timeout).info()
            return info.total_memory / 2.0 ** 30, info.available_memory / 2.0 ** 30, info.cpu_cores
        except Exception:
            return None

    def memoryEstimate(self, found, resources, threads=None, quality=None, meshSize=None, limits=None):
        """memory.estimate for the parameters on the panel; threads are limited to the node's processors.
        limits: (disk GB, memory GB) the task is given, or None."""
        threads = threads or self.maxConcurrencySpinBox.value
        if resources and resources[2]:
            threads = min(threads, resources[2])
        return memory.estimate(found, threads, quality or self.factorComboBoxes["pc-quality"].currentText,
                               int(meshSize or self.factorComboBoxes["mesh-size"].currentText),
                               resources[0] if resources else None, limits)

    def nodeDiskFree(self, address=None):
        """(GB free, folder) where a node on this computer keeps its tasks, or (None, None): another
        computer's disk cannot be asked."""
        try:
            ip, port = address or self.nodeAddress()
            if ip not in ("127.0.0.1", "localhost"):
                return None, None
            containerId = pipeline.local_container_on_port(port)
            folder = pipeline.container_data_folder(containerId) if containerId else None
            if not folder:
                return None, None
            import shutil
            return shutil.disk_usage(folder).free / 2.0 ** 30, folder
        except Exception:
            return None, None

    def _showEstimate(self, result):
        """Show an answer of ODMLib/estimatejob.py, and keep its survey of the photos for the next question."""
        texts, limits = result["texts"], result["limits"]
        if result.get("key") and result.get("found"):
            self._photoSurvey = (tuple(result["key"]), result["found"])
        self.expectedMemoryLabel.setText(texts[0])
        self.expectedMemoryLabel.setStyleSheet(texts[1])
        self.expectedDiskLabel.setText(texts[2])
        self.expectedDiskLabel.setStyleSheet(texts[3])
        self.fitLabel.setText(texts[4])
        self.fitLabel.setStyleSheet(texts[5])
        for label, tip in zip((self.expectedMemoryLabel, self.expectedDiskLabel, self.fitLabel),
                              result.get("tips") or ("", "", "")):
            label.setToolTip(tip)
        if limits is not None:
            # a limit the user has not set shows what the node offers
            for which, spinBox, value in (("disk", self.diskLimitSpinBox, limits[0]),
                                          ("memory", self.memoryLimitSpinBox, limits[1])):
                if not self._limitsEdited[which] and spinBox.value != int(value):
                    blocked = spinBox.blockSignals(True)
                    spinBox.setValue(int(value))
                    spinBox.blockSignals(blocked)

    def _estimateFailed(self, why):
        return {"texts": [f"could not be estimated ({why})", "", "", "", "", ""], "limits": None}

    def updateMemoryEstimate(self, wait=False):
        """Work the estimate lines out again. The work (reading photos, asking the node, asking Docker) is done
        by ODMLib/estimatejob.py in a process of its own, and shown when it answers: a thread of Slicer's
        Python would stand still while the application is idle. wait=True does it here and now, for tests."""
        ip, port = self.nodeAddress()
        known = None
        if self._photoSurvey[0]:
            known = {"key": list(self._photoSurvey[0]), "found": self._photoSurvey[1]}
        request = {"folder": self.imagesFolder(), "ip": ip, "port": port,
                   "threads": self.maxConcurrencySpinBox.value,
                   "quality": self.factorComboBoxes["pc-quality"].currentText,
                   "mesh_size": self.factorComboBoxes["mesh-size"].currentText,
                   "limits": self.limitsRequest(), "known": known}
        if wait:
            self._showEstimate(estimatejob.run(request))
            return
        self._stopEstimateProcess()
        process = qt.QProcess(self.expectedMemoryLabel)   # goes away with the panel
        self._estimateProcess = process
        process.connect('finished(int,QProcess::ExitStatus)',
                        lambda unusedCode, unusedStatus, process=process: self._estimateFinished(process))
        process.connect('errorOccurred(QProcess::ProcessError)',
                        lambda unusedError, process=process: self._estimateFinished(process, started=False))
        process.start(sys.executable, [estimatejob.__file__, json.dumps(request)])
        if getattr(self, "estimateLimitTimer", None) is None:
            self.estimateLimitTimer = qt.QTimer(self.expectedMemoryLabel)
            self.estimateLimitTimer.setSingleShot(True)
            self.estimateLimitTimer.setInterval(30000)
            self.estimateLimitTimer.connect('timeout()', self._estimateOverdue)
        self.estimateLimitTimer.start()

    def _stopEstimateProcess(self):
        """Drop a question that is still being answered: only the latest one counts."""
        process = getattr(self, "_estimateProcess", None)
        self._estimateProcess = None
        if process is not None:
            process.kill()
            process.deleteLater()

    def _estimateFinished(self, process, started=True):
        if process is not getattr(self, "_estimateProcess", None):
            return                                        # an older question
        self._estimateProcess = None
        self.estimateLimitTimer.stop()
        try:
            if not started:
                raise RuntimeError("the estimate could not be started")
            result = json.loads(bytes(process.readAllStandardOutput().data()).decode())
        except Exception as e:
            result = self._estimateFailed(e)
        process.deleteLater()
        self._showEstimate(result)

    def _estimateOverdue(self):
        if getattr(self, "_estimateProcess", None) is not None:
            self._stopEstimateProcess()
            self._showEstimate(self._estimateFailed("no answer in 30 seconds"))

    def updateNodeDashboardLink(self):
        url = self.nodeDashboardUrl()
        self.nodeDashboardLabel.setText(f'<a href="{url}">{url}</a>')

    def onImportModelClicked(self):
        """Import the reconstructed 3D model into Slicer"""
        self.webODMManager.onImportModelClicked()
    
    # def onSaveTaskClicked(self):
    #     """Save the current task configuration to JSON"""
    #     # TODO: Implement save functionality
    #     slicer.util.infoDisplay("Save task functionality coming soon")
    # 
    # def onRestoreTaskClicked(self):
    #     """Restore a previously saved task"""
    #     # TODO: Implement restore functionality
    #     slicer.util.infoDisplay("Restore task functionality coming soon")
    
    # ------------------------------------------------------------------ scale
    def enter(self):
        # Sets may have been masked (and markers found) since the folder was chosen.
        self.refreshScaleSets()
        self.scheduleMemoryEstimate()

    def onMarkerLayoutChanged(self, path):
        slicer.app.settings().setValue("ODM/markerLayoutPath", path)

    def onScaleSetChosen(self, unusedIndex=None):
        self._scaleSetChosen = True

    def refreshScaleSets(self):
        """List the sets of the images folder, with what their markers can do."""
        if self.scaleSetCombo is None:
            return
        previous = self.scaleSetCombo.currentData
        self.scaleSetCombo.blockSignals(True)
        self.scaleSetCombo.clear()
        self.scaleSetCombo.addItem("None (model is not scaled)", "")
        found_sets = scale.find_sets(self.imagesFolder())
        # Of the sets that show a known target only one is offered: the specimen is turned over
        # between sets, so any second one would contradict it.
        targets = {name: scale.saved_target(folder) for name, folder in found_sets.items()}
        best = scale.scale_set(targets)
        for name, folder in found_sets.items():
            if best and targets[name] is not None and name != best:
                continue
            nPhotos = len(scale.photos_in(folder))
            try:
                found = scale.saved_detections(folder)
                target = scale.saved_target(folder)
            except Exception:
                found = target = None
            if target is not None:
                text = f"{name}  \u2014  {scale.target_text(target)}"
            elif found is None:
                text = f"{name}  \u2014  {nPhotos} photos, markers not detected yet"
            else:
                text = f"{name}  \u2014  markers in {len(found)} of {nPhotos} photos"
            self.scaleSetCombo.addItem(text, name)
        index = self.scaleSetCombo.findData(previous) if previous else (0 if self._scaleSetChosen else -1)
        if index < 0:  # nothing chosen yet, or the chosen set is no longer offered
            index = max(0, self.scaleSetCombo.findData(best)) if best else 0
        self.scaleSetCombo.setCurrentIndex(index)
        self.scaleSetCombo.blockSignals(False)
        self.updateScaleControls()

    def updateScaleControls(self, unusedIndex=None):
        name = self.scaleSetCombo.currentData
        folder = scale.find_sets(self.imagesFolder()).get(name) if name else None
        needsDictionary = bool(folder) and not os.path.isfile(os.path.join(folder, scale.MARKERS_FILE))
        self.markerDictLabel.setVisible(needsDictionary)
        self.markerDictCombo.setVisible(needsDictionary)
        # A set whose markers were read as a known target brings its own layout.
        ownLayout = bool(folder) and scale.saved_target(folder) is not None
        self.markerLayoutLabel.setVisible(not ownLayout)
        self.markerLayoutSelector.setVisible(not ownLayout)
        self.markerLayoutSelector.setEnabled(bool(name))

    def prepareScaleGCP(self, inputFolder):
        """
        Write the GCP file from the markers of the chosen set.

        Returns (path, note) -- path None when no set is chosen -- or None when the task
        must not start (the user has been told why).
        """
        name = self.scaleSetCombo.currentData
        self.scaleLayoutUsed = None
        if not name:
            return None, "Scale: none (model is not scaled)"
        folder = scale.find_sets(inputFolder).get(name)
        if not folder:
            slicer.util.errorDisplay(f"The set '{name}' is no longer in the images folder.")
            return None

        # A known target (the turntable ring) brings its layout, in design coordinates. It was
        # read while masking, or is looked for now in a folder masked by another module.
        layout, extra = None, ""
        target = scale.saved_target(folder)
        detections = scale.saved_detections(folder)
        source = "found while masking"
        if target is None and detections is None:
            found = self.findTarget(folder, name)
            if found is None:
                return None  # cancelled
            if found:
                target, detections = found["target"], scale.saved_detections(folder) or {
                    fn: {int(i): c for i, c in ids.items()} for fn, ids in found["images"].items()}
                source = "ring found now"
                self.refreshScaleSets()
        if target is not None:
            layout = scale.target_layout(target)
            if not layout:
                slicer.util.errorDisplay(
                    f"The set '{name}' shows no scale markers"
                    + (f":\n{target['reason']}" if target.get("reason") else ".")
                    + "\n\nChoose another set, or None.")
                return None
            nSticks = scale.target_sticks(target)
            source += f", ring with {nSticks} stick{'s' if nSticks != 1 else ''}"
            if target.get("status") != "ready":
                extra = "; too few sticks: height and handedness of the model will not be checked"
        else:
            layoutPath = self.markerLayoutSelector.currentPath
            if not layoutPath or not os.path.isfile(layoutPath):
                slicer.util.errorDisplay(
                    f"To scale from '{name}', choose the marker layout file: one 'id x y z' line per "
                    "marker, with its position in mm.")
                return None
            try:
                layout = scale.read_layout(layoutPath)
            except Exception as e:
                slicer.util.errorDisplay(f"Cannot read the marker layout:\n{e}")
                return None

        if detections is None:
            source = f"detected now ({self.markerDictCombo.currentText})"
            progressDialog = slicer.util.createProgressDialog(
                windowTitle="Scale", labelText=f"Finding markers in {name}...", maximum=100)
            progressDialog.show()

            def onProgress(done, total):
                progressDialog.setValue(int(100 * done / max(1, total)))
                slicer.app.processEvents()
                return not progressDialog.wasCanceled

            try:
                detections = scale.detect(folder, self.markerDictCombo.currentText, onProgress)
            except ImportError:
                progressDialog.close()
                slicer.util.errorDisplay(
                    "Finding markers needs OpenCV with ArUco support (opencv-contrib-python). Mask the "
                    "images with ImageMasking, which records the markers, or install that package.")
                return None
            finally:
                progressDialog.close()
            if detections is None:
                return None  # cancelled

        rows = scale.gcp_observations(detections, layout)
        usable, nPhotos, counts = scale.summary(rows)
        if len(usable) < 3:
            seen = ", ".join(f"{m} ({c} photos)" for m, c in counts.items()) or "none"
            slicer.util.errorDisplay(
                f"Too few markers to scale from '{name}': a marker of the layout has to be seen in at "
                f"least 3 photos, and at least 3 markers are needed.\n\nMarkers seen: {seen}\n\n"
                "Choose another set, or None.")
            return None
        rows = [r for r in rows if r[6] in usable]
        path = scale.write_gcp(os.path.join(inputFolder, scale.GCP_FILE), rows)
        # What the finished cameras are checked against after the run (scalecheck.py).
        sticks = {s["id"]: s.get("stick", s["id"]) for s in (target or {}).get("sticks", [])}
        self.scaleLayoutUsed = {
            "layout": {str(m): list(layout[m]) for m in usable},
            "sticks": {str(m): s for m, s in sticks.items() if m in usable},
        }
        missing = sorted(set(layout) - set(usable))
        note = (f"Scale: {len(usable)} markers from '{name}' ({source}), {len(rows)} observations in "
                f"{nPhotos} photos" + (f"; not used: {', '.join(map(str, missing))}" if missing else "") + extra)
        return path, note

    def findTarget(self, folder, name):
        """
        Look for a known marker target in a set that was not masked with ImageMasking.

        Returns the set's markers when one is found, False when not, None when cancelled.
        The photos are read in background threads so that the dialog stays alive.
        """
        import threading
        state = {"done": 0, "total": 1, "result": False, "error": None, "cancel": False}
        progressDialog = slicer.util.createProgressDialog(
            windowTitle="Scale", labelText=f"Looking for the marker ring in {name}...", maximum=100)
        progressDialog.show()

        def onProgress(done, total):
            state["done"], state["total"] = done, total

        def work():
            try:
                state["result"] = scale.find_target(folder, onProgress, lambda: state["cancel"])
            except Exception as e:
                state["error"] = e

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        while thread.is_alive():
            progressDialog.setValue(int(100 * state["done"] / max(1, state["total"])))
            slicer.app.processEvents()
            state["cancel"] = bool(progressDialog.wasCanceled)
            thread.join(0.1)
        progressDialog.close()
        if state["error"] is not None:
            logging.warning(f"ODM: looking for a marker target failed: {state['error']}")
            return False
        return state["result"]


class ODMManager:
    """
    Manager class dedicated to WebODM/NodeODM functionality:
     - Checking Docker / WebODM status
     - Installing / Re-installing WebODM
     - Launching a container with GPU support on port 3002
     - Stopping a running node
     - Creating / monitoring a pyodm Task
     - Downloading results on completion
     - Stopping task monitoring
     - Importing the completed model into Slicer
    """

    # NodeODM's result archive when the cameras are wanted too. Giving a list replaces
    # NodeODM's own, so what this module uses of that is repeated here.
    CAMERAS_FILE = os.path.join("opensfm", "reconstruction.json")
    RESULT_PATHS_WITH_CAMERAS = ["odm_texturing", "odm_georeferencing", "odm_report", "cameras.json",
                                 "images.json", "task_output.txt", "log.json", "opensfm/reconstruction.json"]

    def __init__(self, widget):
        self.widget = widget
        self.webodmTask = None
        self.webodmOutDir = None
        self.webodmTimer = None
        self.lastWebODMOutputLineIndex = 0
        # What the pipeline's checks on camera placement have said during the monitored task.
        self.placementChecks = []

    @staticmethod
    def gpuDeviceGroupArgs(devicePath="/dev/nvidiactl"):
        """
        Return the docker arguments that let the container's non-root user open the GPU.

        Some systems (e.g. those set up with "vglserver_config -f") restrict the NVIDIA
        device files to a group. NodeODM runs as a non-root user outside that group, and
        ODM then falls back to the CPU without an error, so add the group to the container.
        """
        try:
            info = os.stat(devicePath)
        except OSError:
            return []
        openToAll = (info.st_mode & 0o006) == 0o006
        openToGroup = (info.st_mode & 0o060) == 0o060
        if openToAll or not openToGroup or info.st_gid == 0:
            return []
        return ["--group-add", str(info.st_gid)]

    def onLaunchWebODMClicked(self):
        """
        Launch NodeODM container with GPU support on port 3002
        """
        proceed = slicer.util.confirmYesNoDisplay(
            "This action will ensure nodeodm:gpu is installed (pull if needed), "
            "stop any running container on port 3002, and launch a new one.\n\n"
            "Proceed?"
        )
        if not proceed:
            slicer.util.infoDisplay("Launch NodeODM canceled by user.")
            return
        
        # Check Docker is available
        try:
            subprocess.run(["docker", "--version"], check=True, capture_output=True)
        except Exception as e:
            slicer.util.warningDisplay(f"Docker not found or not in PATH.\nError: {str(e)}")
            return
        
        # Check if image exists, pull if needed
        try:
            check_process = subprocess.run(
                ["docker", "images", "-q", pipeline.IMAGE],
                capture_output=True,
                text=True,
                check=True
            )
            image_id = check_process.stdout.strip()
            if not image_id:
                slicer.util.infoDisplay("The NodeODM image is not on this computer yet; downloading it (about 9 GB, this may take a while).")
                pull_process = subprocess.run(
                    ["docker", "pull", pipeline.IMAGE],
                    text=True
                )
                if pull_process.returncode != 0:
                    slicer.util.errorDisplay("Failed to pull nodeodm:gpu image. Check logs.")
                    return
                else:
                    slicer.util.infoDisplay("Successfully pulled nodeodm:gpu.")
        except subprocess.CalledProcessError as e:
            slicer.util.errorDisplay(f"Error checking nodeodm:gpu status: {str(e)}")
            return
        
        # Stop any existing containers on port 3002
        try:
            result = subprocess.run(
                ["docker", "ps", "--filter", "publish=3002", "--format", "{{.ID}}"],
                capture_output=True, text=True, check=True
            )
            container_ids = result.stdout.strip().split()
            for cid in container_ids:
                if cid:
                    slicer.util.infoDisplay(f"Stopping container {cid} on port 3002...")
                    subprocess.run(["docker", "stop", cid], check=True)
        except Exception as e:
            slicer.util.warningDisplay(f"Error stopping old container(s): {str(e)}")
        
        # Ensure local folder exists
        local_folder = self.widget.webODMLocalFolder
        if not os.path.isdir(local_folder):
            slicer.util.infoDisplay("Creating local WebODM folder...")
            os.makedirs(local_folder, exist_ok=True)
        
        # The container runs ODM with corrected copies of some of ODM's own files, made
        # from the image at every launch (see ODMLib/pipeline.py).
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            pipelineFolder, pipelineProblem = pipeline.build(self.widget.pipelineFolder())
        finally:
            qt.QApplication.restoreOverrideCursor()
        if pipelineFolder is None:
            proceed = slicer.util.confirmYesNoDisplay(
                "This module's corrections to ODM could not be prepared for the installed "
                f"nodeodm:gpu image:\n{pipelineProblem}\n\n"
                "The node can be launched with ODM as it is. Reconstructions then take several "
                "times longer and use more memory, and photo sets taken from different camera "
                "positions or specimen poses can be joined wrongly (the specimen appears twice) "
                "without any error.\n\nLaunch the node with ODM as it is?"
            )
            if not proceed:
                return

        # Launch container with volume mount
        slicer.util.infoDisplay("Launching nodeodm:gpu container on port 3002...")
        cmd = [
            "docker", "run", "--rm", "-d",
            # NodeODM runs without an access token, so publish it on this machine only.
            "-p", "127.0.0.1:3002:3000",
            "--gpus", "all",
            *self.gpuDeviceGroupArgs(),
            # Named device files keep the cards when the host's services are reloaded (any
            # package upgrade does that); with --gpus alone a running node then loses them.
            *pipeline.gpu_device_arguments(),
            "--name", "slicer-webodm-3002",
            "-v", f"{local_folder}:/var/www/data",
        ]
        if pipelineFolder:
            cmd += pipeline.docker_arguments(pipelineFolder)
        cmd.append(pipeline.IMAGE)
        try:
            subprocess.run(cmd, check=True)
            slicer.util.infoDisplay("WebODM launched successfully on port 3002.")
            self.widget.nodeIPLineEdit.setText("127.0.0.1")
            self.widget.nodePortSpinBox.setValue(3002)
            slicer.app.settings().setValue("ODM/WebODMIP", "127.0.0.1")
            slicer.app.settings().setValue("ODM/WebODMPort", "3002")
            self.widget.scheduleMemoryEstimate()
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to launch WebODM container:\n{str(e)}")

    def onStopNodeClicked(self):
        """
        Stop the running NodeODM container on port 3002
        """
        jobInProgress = (self.webodmTask is not None)

        if jobInProgress:
            proceed = slicer.util.confirmYesNoDisplay(
                "A WebODM task appears to be in progress. Stopping the node now will cancel that task.\n\n"
                "Do you want to continue?"
            )
            if not proceed:
                slicer.util.infoDisplay("Stop Node canceled by user.")
                return

        try:
            result = subprocess.run(
                ["docker", "ps", "--filter", "publish=3002", "--format", "{{.ID}}"],
                capture_output=True, text=True, check=True
            )
            container_ids = result.stdout.strip().split()
            if not container_ids or not any(container_ids):
                slicer.util.infoDisplay("No container currently running on port 3002.")
                return

            for cid in container_ids:
                if cid:
                    slicer.util.infoDisplay(f"Stopping container {cid} on port 3002...")
                    subprocess.run(["docker", "stop", cid], check=True)
            slicer.util.infoDisplay("NodeODM container stopped.")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to stop container:\n{str(e)}")

    def _updateTaskButtons(self):
        """
        Single source of truth for the task buttons: Run is available only when no task
        is tracked, and the task controls only when one is. Re-enabling Run while a task
        is still tracked is what let a second click orphan the first task.
        """
        hasTask = self.webodmTask is not None
        self.widget.launchWebODMTaskButton.setEnabled(not hasTask)
        self.widget.reconnectTaskButton.setEnabled(not hasTask)
        self.widget.stopMonitoringButton.setEnabled(hasTask)
        self.widget.cancelTaskButton.setEnabled(hasTask)

    def onRunWebODMTask(self):
        """
        Create and execute a WebODM reconstruction task.

        Run is disabled for the whole call (the upload runs on the UI thread, so clicks
        would otherwise queue up behind it) and stays disabled afterwards for as long as
        the created task is still being tracked.
        """
        self.widget.launchWebODMTaskButton.setEnabled(False)
        try:
            self._runWebODMTask()
        finally:
            self._updateTaskButtons()

    def _runWebODMTask(self):
        # Slicer tracks exactly one task. Starting another would overwrite webodmTask and
        # webodmTimer, leaving the previous one running on the node with no way to monitor
        # or cancel it from here.
        if self.webodmTask is not None:
            slicer.util.warningDisplay(
                "A task is already being monitored.\n\n"
                "Use 'Cancel Task' to stop it, or 'Stop Monitoring' to leave it running on "
                "the node, before starting another one."
            )
            return

        try:
            from pyodm import Node
        except ImportError:
            slicer.util.errorDisplay("pyodm module not found. Please install it via pip.")
            return

        node_ip = self.widget.nodeIPLineEdit.text.strip()
        node_port = self.widget.nodePortSpinBox.value
        try:
            node = Node(node_ip, node_port)
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to connect to Node at {node_ip}:{node_port}\n{str(e)}")
            return

        inputFolder = self.widget.imagesFolder()
        if not inputFolder or not os.path.isdir(inputFolder):
            slicer.util.errorDisplay("Input folder is invalid. Please select a folder containing masked images.")
            return

        # Masked photos and their masks. Folders starting with '_' or '.' (e.g. ImageMasking's
        # seeds) and downloaded results (WebODM_*) are not part of the dataset.
        all_masked_color_images, all_mask_images = scale.upload_files(inputFolder)
        all_images = all_masked_color_images + all_mask_images
        if len(all_masked_color_images) == 0:
            slicer.util.warningDisplay("No masked images (JPG/JPEG or PNG) found in input folder.")
            return

        # A node on this computer that was started without the pipeline (by an older
        # version of this module, or by hand) runs ODM as it is.
        if node_ip in ("127.0.0.1", "localhost"):
            containerId = pipeline.local_container_on_port(node_port)
            if containerId and pipeline.container_runs_pipeline(containerId) is False:
                proceed = slicer.util.confirmYesNoDisplay(
                    "This NodeODM node was not started by this version of the module, so it runs "
                    "ODM as it is.\n\n"
                    "The task will take several times longer and use more memory, and photo sets "
                    "taken from different camera positions or specimen poses can be joined wrongly "
                    "(the specimen appears twice) without any error.\n\n"
                    "'Launch NodeODM' restarts the node with this module's corrections.\n\n"
                    "Run the task on this node as it is?"
                )
                if not proceed:
                    return
            # A node that has lost its graphics card still accepts tasks and finishes them,
            # on the processor, without any error.
            gpuWanted = self.widget.factorComboBoxes["no-gpu"].currentText.lower() != "true"
            if containerId and gpuWanted and pipeline.container_gpu_usable(containerId) is False:
                proceed = slicer.util.confirmYesNoDisplay(
                    "This NodeODM node can no longer use the graphics card.\n\n"
                    "This happens to a running node when the computer's services are reloaded, "
                    "for example by a software update. The task would still finish, but its depth "
                    "maps would be made on the processor, several times slower.\n\n"
                    "'Stop Node' followed by 'Launch NodeODM' gives the node its card back.\n\n"
                    "Run the task on this node as it is?"
                )
                if not proceed:
                    return

        # Ground control points from the markers of the one set chosen under Scale
        scaleResult = self.widget.prepareScaleGCP(inputFolder)
        if scaleResult is None:
            return
        gcpPath, scaleNote = scaleResult
        files_to_upload = all_images[:]
        if gcpPath:
            files_to_upload.append(gcpPath)

        # Node.__init__ does not talk to the network, so this is the first call that
        # actually proves the node is up -- and it tells us what is already queued.
        dashboardUrl = self.widget.nodeDashboardUrl()
        try:
            nodeInfo = node.info()
        except Exception as e:
            slicer.util.errorDisplay(
                f"Could not reach NodeODM at {dashboardUrl}\n\n{str(e)}\n\n"
                "Is the node running? Use 'Launch NodeODM' above to start it."
            )
            return

        queuedCount = nodeInfo.task_queue_count or 0
        if queuedCount > 0:
            proceed = slicer.util.confirmYesNoDisplay(
                f"This node already has {queuedCount} task(s) running or queued.\n\n"
                "A new task waits in line behind them, and will just report "
                "'Queued, Progress: 0%' until they finish.\n\n"
                f"Review or cancel existing tasks at:\n{dashboardUrl}\n\n"
                "Queue another task anyway?"
            )
            if not proceed:
                return

        # Build parameters from baseline + UI selections
        params = dict(self.widget.baselineParams)

        for factorName, combo in self.widget.factorComboBoxes.items():
            chosen_str = combo.currentText
            if factorName == "optimize-disk-space":
                params["optimize-disk-space"] = (chosen_str.lower() == "true")
            elif factorName == "no-gpu":
                params["no-gpu"] = (chosen_str.lower() == "true")
            else:
                try:
                    val_int = int(chosen_str)
                    params[factorName] = val_int
                except ValueError:
                    params[factorName] = chosen_str

        # Never more threads than the node has processors.
        threadNote = None
        params["max-concurrency"] = self.widget.maxConcurrencySpinBox.value
        if nodeInfo.cpu_cores and params["max-concurrency"] > nodeInfo.cpu_cores:
            threadNote = (f"max-concurrency lowered from {params['max-concurrency']} to {nodeInfo.cpu_cores}, "
                          "the number of processors the node has")
            params["max-concurrency"] = nodeInfo.cpu_cores

        # Limits for large datasets, when the switch is on. Only a node with this module's pipeline
        # knows the two options; any other would refuse or ignore them.
        limits = None
        limitsRequest = self.widget.limitsRequest()
        if limitsRequest is not None:
            limits = self.widget.resolveLimits(limitsRequest, nodeInfo.total_memory / 2.0 ** 30,
                                               self.widget.nodeDiskFree()[0])
            try:
                known = {option.name for option in node.options()}
            except Exception:
                known = set()
            if not {"fit-disk-gb", "fit-memory-gb"} <= known:
                if not slicer.util.confirmYesNoDisplay(
                        "This node cannot keep to limits; only one started with 'Launch NodeODM' here can.\n\n"
                        "Send the task without limits?"):
                    return
                limits = None
            else:
                if limits[0]:
                    params["fit-disk-gb"] = float(limits[0])
                if limits[1]:
                    params["fit-memory-gb"] = float(limits[1])

        # Memory the task is expected to need, against what the node has installed and free.
        memoryNote = None
        fitNote = None
        est = None
        try:
            found = self.widget.photoSurvey(inputFolder)
            resources = (nodeInfo.total_memory / 2.0 ** 30, nodeInfo.available_memory / 2.0 ** 30, nodeInfo.cpu_cores)
            est = self.widget.memoryEstimate(found, resources, params["max-concurrency"], limits=limits)
            memoryNote = "expected memory: " + memory.summary(est, resources[0], resources[1], limits[1] if limits else None)
            question = memory.warning(found, est, params["pc-quality"], params["mesh-size"], resources[0], resources[1], limits)
        except Exception as e:
            question = None
            memoryNote = f"expected memory could not be estimated ({e})"
        if question and not slicer.util.confirmYesNoDisplay(question):
            return

        # Disk space the task is expected to need, against what is free where the node keeps its tasks.
        diskNote = None
        try:
            plan = est["plan"]
            need = memory.disk(found, params["pc-quality"], est["in_groups"], plan["scale"] if plan else 1.0)
            free, where = self.widget.nodeDiskFree()
            diskNote = "expected disk space: " + memory.disk_summary(need, free, where, limits[0] if limits else None)
            question = memory.disk_warning(found, need, params["pc-quality"], free, where, limited=bool(plan))
        except Exception as e:
            question = None
            diskNote = f"expected disk space could not be estimated ({e})"
        if question and not slicer.util.confirmYesNoDisplay(question):
            return

        # What the limits cost with these photos; asked about only when they cannot be met.
        if limits is not None and est and est["plan"]:
            fitText = memory.fit_summary(
                est, self.widget.memoryEstimate(found, resources, params["max-concurrency"]))
            fitNote = "changed to fit the limits: " + fitText.replace("\n", "; ")
            if est["plan"]["cannot"] and not slicer.util.confirmYesNoDisplay(
                    fitText + "\n\n"
                    "The task is reduced as far as it goes and may still fail partway.\n\n"
                    "Send the task anyway?"):
                return
        
        # Generate task name based on parameters (creates a short hash-based name)
        # Sanitize here too: the field is free text, and folder-tracking stops the moment
        # the user types their own name, so this is the only guard on what they typed.
        prefix = self.widget.sanitizeDatasetName(self.widget.datasetNameLineEdit.text.strip())
        shortTaskName = self.generateShortTaskName(prefix, params, inputFolder)

        # create_task uploads every file on the UI thread, which for a few hundred images
        # means minutes of frozen application. Drive a progress dialog from pyodm's
        # callback so the upload is visibly alive.
        fileCount = len(files_to_upload)
        progressDialog = slicer.util.createProgressDialog(
            windowTitle="Creating NodeODM Task",
            labelText=f"Uploading {fileCount} file(s) to NodeODM...",
            maximum=100
        )
        progressDialog.setCancelButton(None)
        progressDialog.show()
        slicer.app.processEvents()

        def onUploadProgress(percent):
            progressDialog.labelText = f"Uploading {fileCount} file(s) to NodeODM... {percent:.0f}%"
            progressDialog.setValue(int(percent))
            slicer.app.processEvents()

        # Report the error only after the progress dialog is down: errorDisplay is modal,
        # so raising it from the except block would strand the upload dialog behind it.
        createError = None
        try:
            self.webodmTask = node.create_task(
                files=files_to_upload,
                options=params,
                name=shortTaskName,
                progress_callback=onUploadProgress,
                # NodeODM's own step after ODM only builds a web point-cloud viewer.
                skip_post_processing=True,
                # With a scale set, the final cameras are returned as well: the scale check
                # compares them with the markers (they are not in NodeODM's own list).
                outputs=self.RESULT_PATHS_WITH_CAMERAS if gcpPath else []
            )
        except Exception as e:
            createError = e
        finally:
            progressDialog.close()
            slicer.app.processEvents()

        if createError is not None:
            slicer.util.errorDisplay(f"Task creation failed:\n{str(createError)}")
            return

        slicer.util.infoDisplay(
            f"Task '{shortTaskName}' created successfully. Monitoring progress...",
            autoCloseMsec=3000
        )

        # Path only -- the folder is created at download time. Creating it here left an
        # empty WebODM_<name> folder behind whenever a task was never downloaded (Stop
        # Monitoring, a failure, a Slicer restart), which then looked like output and
        # sent 'Import Reconstructed Model' hunting for an odm_texturing that never came.
        self.webodmOutDir = os.path.join(inputFolder, f"WebODM_{shortTaskName}")

        self.widget.webodmLogTextEdit.clear()
        self.widget.webodmLogTextEdit.append(f"Task '{shortTaskName}' queued on {dashboardUrl}")
        self.widget.webodmLogTextEdit.append(f"  node task UUID: {self.webodmTask.uuid}")
        self.widget.webodmLogTextEdit.append(f"  results will download to: {self.webodmOutDir}")
        self.widget.webodmLogTextEdit.append(f"  {scaleNote}")
        for note in (threadNote, memoryNote, diskNote, fitNote):
            if note:
                self.widget.webodmLogTextEdit.append(f"  {note}")

        recordPath = self.writeTaskRecord(
            inputFolder, shortTaskName, dashboardUrl, params, len(all_images),
            scaleFrom=self.widget.scaleSetCombo.currentData or None,
            scaleLayout=getattr(self.widget, "scaleLayoutUsed", None))
        if recordPath:
            self.widget.webodmLogTextEdit.append(f"  task record: {recordPath}")

        self.lastWebODMOutputLineIndex = 0
        # What the pipeline's checks on camera placement have said during the monitored task.
        self.placementChecks = []

        if self.webodmTimer:
            self.webodmTimer.stop()
            self.webodmTimer.deleteLater()

        self.webodmTimer = qt.QTimer()
        self.webodmTimer.setInterval(5000)
        self.webodmTimer.timeout.connect(self.checkWebODMTaskStatus)
        self.webodmTimer.start()
        
        # Enable save button if it exists (currently commented out in UI)
        if hasattr(self.widget, 'saveTaskButton') and self.widget.saveTaskButton:
            self.widget.saveTaskButton.enabled = True
    
    def uniqueTaskName(self, inputFolder, name):
        """
        Make sure the name is not already spoken for on disk.

        The stamp has one-second resolution, so two jobs submitted inside the same second
        get the same name -- and a colliding name means the second job's record and
        results land on top of the first's. Rare with real uploads, silent when it does
        happen, so check rather than assume.
        """
        candidate, n = name, 1
        while (os.path.exists(self.taskRecordPath(inputFolder, candidate)) or
               os.path.exists(os.path.join(inputFolder, f"WebODM_{candidate}"))):
            n += 1
            candidate = f"{name}-{n}"
        return candidate

    def generateShortTaskName(self, basePrefix, paramsDict, inputFolder=None):
        """
        Name a task uniquely: prefix, a hash of the parameters, and the start time.

        The hash alone is a pure function of the parameters, so re-running the same
        settings produced the same name every time -- two tasks on the node sharing one
        name, both pointing at one WebODM_<name> folder, the second download landing on
        top of the first. The timestamp is what makes a run identifiable; the hash is
        kept so the settings are still readable at a glance.
        """
        import hashlib
        import json
        import datetime

        # Convert params to a stable JSON string
        paramsStr = json.dumps(paramsDict, sort_keys=True)
        hashObj = hashlib.sha256(paramsStr.encode('utf-8'))
        shortHash = hashObj.hexdigest()[:8]
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{basePrefix}_{shortHash}_{stamp}"
        return self.uniqueTaskName(inputFolder, name) if inputFolder else name

    def onStopMonitoring(self):
        """
        Stop monitoring the current task (task continues on server)
        """
        self._stopMonitoringTimer()
        self.webodmTask = None
        self._updateTaskButtons()
        self.widget.webodmLogTextEdit.append(
            "Stopped monitoring. The task is still running on the node -- see "
            f"{self.widget.nodeDashboardUrl()} to follow or cancel it."
        )

    def _stopMonitoringTimer(self):
        if self.webodmTimer:
            self.webodmTimer.stop()
            self.webodmTimer.deleteLater()
            self.webodmTimer = None

    def onCancelTaskClicked(self):
        """
        Cancel the monitored task on the node itself (unlike Stop Monitoring,
        which only stops Slicer from watching it).
        """
        if not self.webodmTask:
            slicer.util.infoDisplay("No task is currently being monitored.")
            return

        if not slicer.util.confirmYesNoDisplay(
            "Cancel the monitored task on the node?\n\nThis cannot be undone."
        ):
            return

        try:
            self.webodmTask.cancel()
        except Exception as e:
            slicer.util.warningDisplay(
                f"Failed to cancel the task:\n{str(e)}\n\n"
                f"You can also cancel it at {self.widget.nodeDashboardUrl()}"
            )
            return

        self.widget.webodmLogTextEdit.append("Task canceled on the node.")
        self._stopMonitoringTimer()
        self.webodmTask = None
        self._updateTaskButtons()

    def taskRecordPath(self, inputFolder, taskName):
        """The record sits beside the results: WebODM_<name>.json next to WebODM_<name>/."""
        return os.path.join(inputFolder, f"WebODM_{taskName}.json")

    def writeTaskRecord(self, inputFolder, taskName, dashboardUrl, params, imageCount, scaleFrom=None,
                        scaleLayout=None):
        """
        Write down the tie between this folder and the node's task.

        The node's UUID is the only identifier that is unique by construction, but it
        lives only on the node -- which forgets finished tasks after 48h by default. The
        record is what survives that, plus Stop Monitoring and Slicer restarts, and it
        makes an images folder self-describing: one .json per job submitted from it,
        sitting next to the results folder it will produce.
        """
        import datetime
        record = {
            "uuid": self.webodmTask.uuid,
            "name": taskName,
            "node": dashboardUrl,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "images_folder": inputFolder,
            "image_count": imageCount,
            "output_folder": f"WebODM_{taskName}",
            "options": params,
            "scale_from": scaleFrom,
            # marker positions (mm) the GCP file was written from, and which of them are sticks
            "scale_layout": (scaleLayout or {}).get("layout"),
            "scale_sticks": (scaleLayout or {}).get("sticks"),
        }
        path = self.taskRecordPath(inputFolder, taskName)
        try:
            with open(path, "w") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except Exception as e:
            # A record is a convenience; never fail a live task over it.
            self.widget.webodmLogTextEdit.append(f"  (could not write task record: {e})")
            return None
        return path

    def checkScale(self, outDir):
        """
        Compare the finished cameras with the markers the model was scaled from: size,
        height and handedness (ODMLib/scalecheck.py). The result goes into the log and the
        task record; a failure is shown, and nothing is rescaled or deleted.
        """
        recordPath = outDir + ".json"
        try:
            with open(recordPath) as f:
                record = json.load(f)
        except Exception:
            return  # not a task of this folder: nothing to check against
        layout, setName = record.get("scale_layout"), record.get("scale_from")
        if not layout or not setName:
            return
        log = self.widget.webodmLogTextEdit
        try:
            setFolder = scale.find_sets(os.path.dirname(outDir)).get(setName)
            markers = scale.saved_markers(setFolder) if setFolder else None
            camerasPath = os.path.join(outDir, self.CAMERAS_FILE)
            if not markers or not os.path.isfile(camerasPath):
                log.append("Scale check not possible: "
                           + ("the final cameras are not in the results." if markers else
                              f"the markers of '{setName}' are no longer in the images folder."))
                return
            sticks = {int(m): s for m, s in (record.get("scale_sticks") or {}).items()}
            result = scalecheck.check(markers.get("images", {}), layout,
                                      scalecheck.read_reconstruction(camerasPath), list(sticks), sticks)
        except Exception as e:
            log.append(f"Scale check not possible: {e}")
            return
        log.append(result["message"])
        record["scale_check"] = result
        try:
            with open(recordPath, "w") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except Exception as e:
            log.append(f"  (could not write the scale check to the task record: {e})")
        if result["status"] == scalecheck.FAILED:
            slicer.util.warningDisplay(
                f"{result['message']}\n\nThe model does not agree with the scale markers of '{setName}'. "
                f"The results are kept as they are, in:\n{outDir}\nNothing was rescaled.")

    def readTaskRecords(self, inputFolder):
        """uuid -> record, for every job submitted from this folder."""
        records = {}
        try:
            names = os.listdir(inputFolder)
        except Exception:
            return records
        for fn in names:
            if not (fn.startswith("WebODM_") and fn.endswith(".json")):
                continue
            try:
                with open(os.path.join(inputFolder, fn)) as f:
                    rec = json.load(f)
            except Exception:
                continue  # hand-edited or truncated; ignore rather than break the picker
            if isinstance(rec, dict) and rec.get("uuid"):
                records[rec["uuid"]] = rec
        return records

    def describeTask(self, info, records=None):
        """
        One line per task for the reconnect picker.

        Leads with the UUID: the picker returns the chosen string and we map it back by
        index, so two tasks rendering the same text would attach the wrong one -- and
        unnamed tasks with matching status/date/count do collide. The UUID is unique by
        construction, and it is also the first thing the NodeODM dashboard shows, so it
        is what you match against by eye.
        """
        stamp = info.date_created.strftime("%Y-%m-%d %H:%M") if info.date_created else "?"
        tag = "   <- from this folder" if records and info.uuid in records else ""
        return (f"{info.uuid[:8]}  |  {info.name or '(unnamed)'}  |  {info.status.name}  |  "
                f"{stamp} UTC  |  {info.images_count} images{tag}")

    def onReconnectTaskClicked(self):
        """
        Attach to a task that is already on the node -- left running by Stop Monitoring,
        or started in an earlier Slicer session -- and resume monitoring it, so its
        results can still be downloaded.
        """
        if self.webodmTask is not None:
            slicer.util.warningDisplay(
                "A task is already being monitored.\n\nUse 'Stop Monitoring' first."
            )
            return

        inputFolder = self.widget.imagesFolder()
        if not inputFolder or not os.path.isdir(inputFolder):
            slicer.util.errorDisplay(
                "Select the masked images folder first - it is where the results are downloaded to."
            )
            return

        try:
            from pyodm import Node
        except ImportError:
            slicer.util.errorDisplay("pyodm module not found. Please install it via pip.")
            return

        dashboardUrl = self.widget.nodeDashboardUrl()
        node = Node(self.widget.nodeIPLineEdit.text.strip(), self.widget.nodePortSpinBox.value)

        try:
            entries = node.get('/task/list') or []
        except Exception as e:
            slicer.util.errorDisplay(
                f"Could not reach NodeODM at {dashboardUrl}\n\n{str(e)}\n\n"
                "Is the node running? Use 'Launch NodeODM' above to start it."
            )
            return

        if not entries:
            slicer.util.infoDisplay(f"The node at {dashboardUrl} has no tasks.")
            return

        # /task/list returns UUIDs only, so ask each task for its name/status/date.
        tasks = []
        for entry in entries:
            uuid = entry.get('uuid') if isinstance(entry, dict) else None
            if not uuid:
                continue
            try:
                tasks.append(node.get_task(uuid).info())
            except Exception:
                continue  # vanished between listing and asking; skip it

        if not tasks:
            slicer.util.warningDisplay(
                f"The node at {dashboardUrl} listed tasks, but none of them could be read."
            )
            return

        # Cross-reference the node's tasks against the records written from this folder,
        # so the picker can say which of them are yours.
        records = self.readTaskRecords(inputFolder)
        tasks.sort(key=lambda i: i.date_created, reverse=True)
        labels = [self.describeTask(i, records) for i in tasks]

        # PythonQt's binding for QInputDialog.getItem returns just the selected string
        # (empty on cancel), not the (value, ok) tuple the C++/PyQt API uses.
        chosen = qt.QInputDialog.getItem(
            slicer.util.mainWindow(),
            "Reconnect to Task",
            f"Tasks on {dashboardUrl}:",
            labels,
            0,
            False,
        )
        if not chosen or chosen not in labels:
            return

        self.attachToTask(node, tasks[labels.index(chosen)], inputFolder, dashboardUrl, records)

    def attachToTask(self, node, info, inputFolder, dashboardUrl, records=None):
        """Resume monitoring an existing node task and route its results to disk."""
        self.webodmTask = node.get_task(info.uuid)

        # A record written when we submitted the task is authoritative about where its
        # results belong. Failing that, fall back to the task name (which is what names
        # WebODM_<name>), and for tasks created outside Slicer, which have no name, to
        # the UUID.
        record = (records or {}).get(info.uuid)
        if record and record.get("output_folder"):
            folderKey = record["output_folder"][len("WebODM_"):]
        else:
            folderKey = info.name or f"task_{info.uuid[:8]}"
        self.webodmOutDir = os.path.join(inputFolder, f"WebODM_{folderKey}")

        self.widget.webodmLogTextEdit.clear()
        self.widget.webodmLogTextEdit.append(f"Reconnected to '{folderKey}' on {dashboardUrl}")
        self.widget.webodmLogTextEdit.append(f"  node task UUID: {info.uuid}")
        self.widget.webodmLogTextEdit.append(f"  results will download to: {self.webodmOutDir}")

        self.lastWebODMOutputLineIndex = 0
        # What the pipeline's checks on camera placement have said during the monitored task.
        self.placementChecks = []
        self._stopMonitoringTimer()
        self.webodmTimer = qt.QTimer()
        self.webodmTimer.setInterval(5000)
        self.webodmTimer.timeout.connect(self.checkWebODMTaskStatus)
        self.webodmTimer.start()
        self._updateTaskButtons()

        # Poll once now rather than making the user wait for the first tick -- and if the
        # task already finished, this downloads it immediately.
        self.checkWebODMTaskStatus()

    def queuedTaskCount(self):
        """
        How many tasks are QUEUED or RUNNING on the node (this one included), or None if
        it can't be asked. Used to explain a task sitting at 'Queued, Progress: 0%'.
        """
        try:
            from pyodm import Node
            node = Node(self.widget.nodeIPLineEdit.text.strip(), self.widget.nodePortSpinBox.value)
            return node.info().task_queue_count
        except Exception:
            return None

    def checkWebODMTaskStatus(self):
        """
        Poll the WebODM task for status and output updates
        """
        if not self.webodmTask:
            return
        try:
            info = self.webodmTask.info(with_output=self.lastWebODMOutputLineIndex)
        except Exception as e:
            self.widget.webodmLogTextEdit.append(f"Error retrieving task info: {str(e)}")
            slicer.app.processEvents()
            return

        newLines = info.output or []
        if len(newLines) > 0:
            # A reconnect starts from line 0 and a long task has 100k+ lines: appending them
            # one by one re-lays out the text box each time and freezes Slicer. Show only the
            # tail, in a single append.
            maxLines = 500
            if len(newLines) > maxLines:
                self.widget.webodmLogTextEdit.append(f"... {len(newLines) - maxLines} earlier lines not shown ...")
            self.widget.webodmLogTextEdit.append("\n".join(newLines[-maxLines:]))
            self.lastWebODMOutputLineIndex += len(newLines)
            self._collectPlacementChecks(newLines)

        statusLine = f"Status: {info.status.name}, Progress: {info.progress}%"
        if info.status.name.lower() == "queued":
            # "Queued, 0%" on its own reads as a hang. Say what it is waiting behind.
            # NodeODM counts QUEUED+RUNNING including this task, so drop it to get the
            # number actually ahead.
            totalCount = self.queuedTaskCount()
            if totalCount is not None and totalCount > 1:
                statusLine += (
                    f" -- {totalCount - 1} task(s) ahead of yours on this node. "
                    f"See {self.widget.nodeDashboardUrl()}"
                )
        self.widget.webodmLogTextEdit.append(statusLine)
        cursor = self.widget.webodmLogTextEdit.textCursor()
        cursor.movePosition(qt.QTextCursor.End)
        self.widget.webodmLogTextEdit.setTextCursor(cursor)
        self.widget.webodmLogTextEdit.ensureCursorVisible()
        slicer.app.processEvents()

        if info.status.name.lower() == "completed":
            self._reportPlacementChecks()
            self.widget.webodmLogTextEdit.append(f"Task completed! Downloading results to {self.webodmOutDir} ...")
            slicer.app.processEvents()
            try:
                os.makedirs(self.webodmOutDir, exist_ok=True)
                self.webodmTask.download_assets(self.webodmOutDir)
                slicer.util.infoDisplay(f"Results downloaded to:\n{self.webodmOutDir}")
            except Exception as e:
                slicer.util.warningDisplay(f"Download failed: {str(e)}")
            else:
                self.checkScale(self.webodmOutDir)

            self._stopMonitoringTimer()
            self.webodmTask = None
            self._updateTaskButtons()
        elif info.status.name.lower() in ["failed", "canceled"]:
            self._reportPlacementChecks()
            self.widget.webodmLogTextEdit.append("Task failed or canceled. Stopping.")
            slicer.app.processEvents()
            self._stopMonitoringTimer()
            self.webodmTask = None
            self._updateTaskButtons()

    def _collectPlacementChecks(self, lines):
        """
        Keep what the pipeline's checks print: on camera placement (mirror guard, block
        join, pose guard), which say whether the model can be trusted, and on the graphics
        card, which says when a task ran on the processor. They are otherwise lost among
        tens of thousands of log lines.
        """
        for line in lines:
            for tag in ("[mirror guard]", "[block join]", "[pose guard]", "[gpu check]"):
                at = line.find(tag)
                if at >= 0 and line[at:].strip() not in self.placementChecks:
                    self.placementChecks.append(line[at:].strip())

    def _reportPlacementChecks(self):
        if self.placementChecks:
            self.widget.webodmLogTextEdit.append(
                "Checks on camera placement:\n  " + "\n  ".join(self.placementChecks))

    def onImportModelClicked(self):
        """
        Import the reconstructed 3D model (OBJ) into Slicer
        """
        inputFolder = self.widget.imagesFolder()
        if not inputFolder or not os.path.isdir(inputFolder):
            slicer.util.errorDisplay("No input folder selected.")
            return

        # Results folders only. writeTaskRecord drops a WebODM_<name>.json beside each
        # results folder, and "WebODM_X.json" sorts after "WebODM_X", so matching on the
        # prefix alone would pick the record file every time.
        #
        # Order by mtime, not by name: a name leads with the dataset name and a settings
        # hash, so lexicographic order stops being chronological as soon as either
        # differs between runs. mtime is when the results actually landed.
        webodm_dirs = sorted(
            (d for d in os.listdir(inputFolder)
             if d.startswith("WebODM_") and os.path.isdir(os.path.join(inputFolder, d))),
            key=lambda d: os.path.getmtime(os.path.join(inputFolder, d))
        )
        if not webodm_dirs:
            slicer.util.errorDisplay("No WebODM output folders found.")
            return

        latest_dir = os.path.join(inputFolder, webodm_dirs[-1])
        odm_texturing = os.path.join(latest_dir, "odm_texturing")
        
        if not os.path.isdir(odm_texturing):
            slicer.util.errorDisplay(f"odm_texturing folder not found in {latest_dir}")
            return

        obj_files = [f for f in os.listdir(odm_texturing) if f.lower().endswith('.obj')]
        if not obj_files:
            slicer.util.errorDisplay("No .obj file found in odm_texturing.")
            return

        obj_path = os.path.join(odm_texturing, obj_files[0])
        slicer.util.infoDisplay(f"Importing model from:\n{obj_path}")

        try:
            modelNode = slicer.util.loadModel(obj_path)
            if modelNode:
                slicer.util.setSliceViewerLayers(background=None, foreground=None, label=None, fit=True)
                layoutManager = slicer.app.layoutManager()
                layoutManager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
                slicer.util.infoDisplay("Model imported successfully!")
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to import model:\n{str(e)}")


class ODMLogic(ScriptedLoadableModuleLogic):
    """
    Logic class for ODM module
    Currently minimal - most logic is in ODMManager
    """
    pass
