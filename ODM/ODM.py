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
import shutil
import tempfile
from slicer.ScriptedLoadableModule import *
from ODMLib import estimatejob, jobs, memory, pipeline, scale, scalecheck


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
        self.nodeTokenLineEdit = None
        
        # WebODM task UI
        self.launchWebODMTaskButton = None
        self.webodmLogTextEdit = None
        self.jobsTable = None
        self.removeJobButton = None
        self.cancelTaskButton = None
        self.reconnectTaskButton = None
        self.nodeDashboardLabel = None
        self.nodeStateLabel = None
        self.nodeResourcesLabel = None
        self.inputSummaryLabel = None
        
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
            # Not on the panel: a launched node sets the mesh cell from what the photos resolve
            # (meshcell_helper.py in the image's repository). This value is only the finest cell allowed and
            # what a run falls back on, and 12 was finer than the photos in every session so far.
            "mesh-octree-depth": 12,
        }
        self.baselineParams.update(pipeline.TASK_OPTIONS)
        
        # WebODM parameter levels
        self.factorLevels = {
            "matcher-neighbors": [16, 0, 8, 10, 12, 24],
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

    # The two names of the one button under the job list (see ODMManager._updateTaskButtons).
    MOST_THREADS = 32      # max-concurrency never goes above this: more threads are hardly faster and need more memory
    REMOVE_FROM_LIST = "Remove From List"
    DELETE_FAILED = "Delete Failed Job"

    @staticmethod
    def smallerFont(widget, steps=2):
        """Set the widget's font `steps` sizes below the one it has (the user's Slicer font, not a fixed size)."""
        font = widget.font
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(6.0, font.pointSizeF() - steps))
        elif font.pixelSize() > 0:
            font.setPixelSize(max(8, font.pixelSize() - steps))
        widget.setFont(font)

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        
        # Check and install pyodm if needed
        self._ensurePyODMInstalled()
        
        #
        # The masked photos, and what gives the model its size. Not in a section of its own: it is
        # the first thing to set, and it is what every other line of the panel depends on.
        #
        inputFormLayout = qt.QFormLayout()
        self.layout.addLayout(inputFormLayout)

        self.inputFolderSelector = ctk.ctkDirectoryButton()
        self.inputFolderSelector.setToolTip("Select the folder containing masked images from PhotoMasking or VideoMasking")
        # A new button stands on the current directory, often the home folder. That is not a
        # choice (see imagesFolder), so it is not shown as one.
        self.inputFolderSelector.text = "Choose the folder with the masked images..."
        inputLabel = qt.QLabel("Masked images:")
        labelFont = inputLabel.font
        labelFont.setBold(True)
        inputLabel.setFont(labelFont)
        inputFormLayout.addRow(inputLabel, self.inputFolderSelector)
        # What the folder holds, so that a choice shows at once whether it is the right one.
        self.inputSummaryLabel = qt.QLabel("")
        self.inputSummaryLabel.setWordWrap(True)          # wraps instead of widening the panel
        inputFormLayout.addRow("", self.inputSummaryLabel)

        # Scale: the markers of one set (one acquisition) give the model its size
        self.scaleSetCombo = qt.QComboBox()
        self.scaleSetCombo.setToolTip(
            "The set whose ArUco markers give the model its size in mm. Use one acquisition in which the\n"
            "markers stay fixed relative to the specimen; the markers of all other sets are ignored.\n"
            "Without markers the model's size is arbitrary.")
        inputFormLayout.addRow("Model size from:", self.scaleSetCombo)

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
        inputFormLayout.addRow(self.markerLayoutLabel, self.markerLayoutSelector)

        # Only needed for folders that were not masked with ImageMasking (which saves the
        # markers it found, with their dictionary); shown only then.
        self.markerDictCombo = qt.QComboBox()
        self.markerDictCombo.addItems(["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
                                       "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_6X6_50",
                                       "DICT_6X6_250", "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_36h11"])
        self.markerDictLabel = qt.QLabel("Marker dictionary:")
        inputFormLayout.addRow(self.markerDictLabel, self.markerDictCombo)

        self.scaleSetCombo.connect('currentIndexChanged(int)', self.updateScaleControls)
        self.scaleSetCombo.connect('activated(int)', self.onScaleSetChosen)
        self.markerLayoutSelector.connect('currentPathChanged(QString)', self.onMarkerLayoutChanged)

        #
        # Reconstruction Settings: a long list that is rarely changed, so it is set in two columns
        # and in a smaller font than the rest of the panel.
        #
        settingsCollapsible = ctk.ctkCollapsibleButton()
        settingsCollapsible.text = "Reconstruction Settings"
        self.layout.addWidget(settingsCollapsible)
        settingsLayout = qt.QVBoxLayout(settingsCollapsible)

        # What changing each setting does.
        parameterTooltips = {
            "matcher-neighbors": (
                "No effect on photos without GPS: every photo is matched with every other."
            ),
            "mesh-size": (
                "Upper limit on the model's polygons (twice this value).\n"
                "Lower: coarser surface, faster texturing, less memory."
            ),
            "min-num-features": (
                "Features found per photo to place the cameras.\n"
                "Higher: more time and memory in matching.\n"
                "Raised automatically (up to 4x) when photo sets do not join."
            ),
            "pc-filter": (
                "Removes stray points; lower removes more.\n"
                "1 or 2 also delete real surface that few photos see."
            ),
            "matcher-type": (
                "How features are matched between photos.\n"
                "bow: faster, may miss matches. bruteforce: slowest."
            ),
            "feature-type": (
                "Kind of feature used to place the cameras.\n"
                "Only hahog has been tested with this module."
            ),
            "feature-quality": (
                "Size of the photo copies used to find features: ultra is full size (up to 4480 px),\n"
                "each step down is half.\n"
                "Lower: faster, but photo sets may fail to join."
            ),
            "pc-quality": (
                "Size of the depth maps: ultra is half the photo size, each step down half again.\n"
                "Lower: coarser surface, about a quarter of the memory and disk per step."
            ),
            "optimize-disk-space": (
                "True: working files are deleted during the run, which lowers the disk peak."
            ),
            "no-gpu": (
                "True: depth maps are computed on the CPU, about 7 times slower."
            ),
        }

        settingRows = []  # (name, tooltip, widget), in the order they are laid out
        for factorName, levels in self.factorLevels.items():
            combo = qt.QComboBox()
            # Two columns must not make the module panel wider (Slicer widens the panel to what its
            # widest row asks for): a box asks for a few characters and takes the room there is.
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            for val in levels:
                combo.addItem(str(val))
            if factorName in self.factorDefaults:
                combo.setCurrentIndex(combo.findText(str(self.factorDefaults[factorName])))
            self.factorComboBoxes[factorName] = combo
            settingRows.append((factorName, parameterTooltips.get(factorName, ""), combo))

        # Max concurrency: one thread per processor core of this computer, and never more than 32.
        # Beyond 32 a task is hardly faster and the steps that grow with threads need more memory
        # (primate skull, 720 photos: 76 min at 32 threads, 73 min at 64; mountain beaver, 320
        # photos: 14.7 and 14.2 min, peak memory 18 and 27 GB). When the task is sent the value is
        # lowered to the node's processor count, and further when a step that grows with threads
        # would not fit the node's memory (memory.threads_to_use).
        default_concurrency = min(memory.physical_cores(), self.MOST_THREADS)

        self.maxConcurrencySpinBox = qt.QSpinBox()
        self.maxConcurrencySpinBox.setRange(1, self.MOST_THREADS)
        self.maxConcurrencySpinBox.setValue(default_concurrency)
        settingRows.append(("max-concurrency",
                            "Threads used. More: faster, and more memory in feature detection\n"
                            "and undistortion.\n"
                            f"Default: {default_concurrency}, the processor cores of this computer. Most: {self.MOST_THREADS}; more is\n"
                            "hardly faster.\n"
                            f"Lowered when the task is sent, to the node's processors and, {memory.MIN_THREADS} at\n"
                            "the least, to what fits the node's memory.",
                            self.maxConcurrencySpinBox))

        settingsGrid = qt.QGridLayout()
        settingsLayout.addLayout(settingsGrid)
        perColumn = (len(settingRows) + 1) // 2
        for index, (name, toolTip, settingWidget) in enumerate(settingRows):
            column, row = (0, index) if index < perColumn else (1, index - perColumn)
            nameLabel = qt.QLabel(f"{name}:")
            for part in (nameLabel, settingWidget):
                part.setToolTip(toolTip)
                self.smallerFont(part)
            settingsGrid.addWidget(nameLabel, row, 2 * column)
            settingsGrid.addWidget(settingWidget, row, 2 * column + 1)
        settingsGrid.setColumnStretch(1, 1)
        settingsGrid.setColumnStretch(3, 1)

        # Limits for large datasets. Off by default: a task then uses what it needs. Ticked, the task is
        # given a memory and a disk limit and gives up texture detail first, then as little geometry as
        # needed (ODMLib/rules/fitbudget.py). The limits are offered from the node and can be changed.
        limitsFormLayout = qt.QFormLayout()
        settingsLayout.addLayout(limitsFormLayout)
        self.efficientCheckBox = qt.QCheckBox(memory.SWITCH)
        self.efficientCheckBox.setToolTip(
            "The task is kept inside the two limits below.\n"
            "Photos that fit as they are lose nothing. Otherwise the texture is made from fewer of the\n"
            "photos first, and then the depth maps are made a little smaller, by no more than needed."
        )
        limitsFormLayout.addRow(self.efficientCheckBox)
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
        limitsFormLayout.addRow(self.limitsWidget)
        self.fitRowLabel = qt.QLabel("Changed to fit:")
        self.fitLabel = qt.QLabel("")
        self.fitLabel.setWordWrap(True)
        limitsFormLayout.addRow(self.fitRowLabel, self.fitLabel)
        for limitWidget in (self.limitsWidget, self.fitRowLabel, self.fitLabel):
            limitWidget.setVisible(False)

        #
        # NodeODM: the node, and sending a reconstruction to it
        #
        nodeCollapsible = ctk.ctkCollapsibleButton()
        nodeCollapsible.text = "NodeODM"
        self.layout.addWidget(nodeCollapsible)
        nodeFormLayout = qt.QFormLayout(nodeCollapsible)

        buttonRow = qt.QHBoxLayout()
        self.launchWebODMButton = qt.QPushButton("Launch NodeODM")
        self.stopWebODMButton = qt.QPushButton("Stop Node")
        for nodeButton in (self.launchWebODMButton, self.stopWebODMButton):
            buttonFont = nodeButton.font
            buttonFont.setBold(True)
            nodeButton.setFont(buttonFont)
            buttonRow.addWidget(nodeButton, 1)            # half the row each
        nodeFormLayout.addRow(buttonRow)
        # Whether the node of the fields below answers (green) or not (red), and under it what it
        # has. Both follow the estimate lines. Neither widens the panel: the second wraps.
        self.nodeStateLabel = qt.QLabel("")
        nodeFormLayout.addRow(self.nodeStateLabel)
        self.nodeResourcesLabel = qt.QLabel("")
        self.nodeResourcesLabel.setWordWrap(True)
        self.nodeResourcesLabel.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        nodeFormLayout.addRow(self.nodeResourcesLabel)

        self.nodeIPLineEdit = qt.QLineEdit("127.0.0.1")
        self.nodeIPLineEdit.setToolTip("Enter the IP address of the NodeODM instance (e.g. 127.0.0.1).")
        self.nodePortSpinBox = qt.QSpinBox()
        self.nodePortSpinBox.setMinimum(1)
        self.nodePortSpinBox.setMaximum(65535)
        self.nodePortSpinBox.setValue(3002)
        self.nodePortSpinBox.setToolTip("Port number on which NodeODM is listening. Commonly 3001 or 3002.")
        self.nodeTokenLineEdit = qt.QLineEdit()
        self.nodeTokenLineEdit.setEchoMode(qt.QLineEdit.Password)
        self.nodeTokenLineEdit.setToolTip("Access token of the node. Empty for a node launched here.")
        addressRow = qt.QHBoxLayout()
        for label, field, stretch in (("Node IP:", self.nodeIPLineEdit, 2), ("Port:", self.nodePortSpinBox, 0),
                                      ("Token:", self.nodeTokenLineEdit, 1)):
            addressRow.addWidget(qt.QLabel(label))
            addressRow.addWidget(field, stretch)
            if stretch:
                # The two text fields share the room there is. Left to ask for their usual width, three
                # fields on one row made this the widest row of the panel, and Slicer widens the panel to it.
                field.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        nodeFormLayout.addRow(addressRow)

        self.nodeDashboardLabel = qt.QLabel()
        self.nodeDashboardLabel.setOpenExternalLinks(True)
        self.nodeDashboardLabel.setToolTip(
            "Opens the NodeODM dashboard in your browser.\n"
            "Shows every task on this node (running, queued and finished) and lets you cancel them."
        )
        nodeFormLayout.addRow("Dashboard:", self.nodeDashboardLabel)
        self.nodeIPLineEdit.connect('textChanged(QString)', self.onNodeAddressChanged)
        self.nodePortSpinBox.connect('valueChanged(int)', self.onNodeAddressChanged)
        self.nodeTokenLineEdit.connect('editingFinished()', self.onNodeAddressChanged)
        self.updateNodeDashboardLink()

        self.datasetNameLineEdit = qt.QLineEdit("SlicerReconstruction")
        self.datasetNameLineEdit.setToolTip(
            "Labels this dataset on the node, and names the WebODM_<name> results folder.\n\n"
            "Defaults to the images folder's own name (e.g. UWBM_82409), so a task on the node\n"
            "says which photos it came from rather than only when it ran.\n"
            "Type your own and it stops following the folder."
        )
        nodeFormLayout.addRow("Name:", self.datasetNameLineEdit)

        # Memory the task is expected to need, against what the node has; follows the folder,
        # the node and the settings above.
        self.expectedMemoryLabel = qt.QLabel("")
        self.expectedMemoryLabel.setWordWrap(True)
        nodeFormLayout.addRow("Expected memory:", self.expectedMemoryLabel)
        self.expectedDiskLabel = qt.QLabel("")
        self.expectedDiskLabel.setWordWrap(True)
        nodeFormLayout.addRow("Expected disk space:", self.expectedDiskLabel)
        self._photoSurvey = (None, None)
        self.memoryEstimateTimer = qt.QTimer(self.expectedMemoryLabel)  # goes away with the panel
        self.memoryEstimateTimer.setSingleShot(True)
        self.memoryEstimateTimer.setInterval(400)
        self.memoryEstimateTimer.connect('timeout()', self.updateMemoryEstimate)

        # The one button that starts the work: the largest on the panel.
        self.launchWebODMTaskButton = qt.QPushButton("Run/Queue Reconstruction")
        self.launchWebODMTaskButton.setToolTip(
            "Sends one reconstruction to the node. It starts at once, or waits in the node's queue\n"
            "behind the ones already there. The photos are uploaded in the background."
        )
        runFont = self.launchWebODMTaskButton.font
        runFont.setBold(True)
        self.launchWebODMTaskButton.setFont(runFont)
        self.launchWebODMTaskButton.setMinimumHeight(int(1.8 * self.launchWebODMTaskButton.sizeHint.height()))
        nodeFormLayout.addRow(self.launchWebODMTaskButton)
        self.launchWebODMTaskButton.setEnabled(True)

        #
        # Jobs: every job sent from here, on whichever node, until it is taken off the list.
        #
        jobsCollapsible = ctk.ctkCollapsibleButton()
        jobsCollapsible.text = "Jobs"
        self.layout.addWidget(jobsCollapsible)
        jobsFormLayout = qt.QFormLayout(jobsCollapsible)

        self.jobsTable = qt.QTableWidget(0, 3)
        self.jobsTable.setHorizontalHeaderLabels(["Job", "Node", "State"])
        self.jobsTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.jobsTable.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.jobsTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.jobsTable.verticalHeader().setVisible(False)
        # The name is what tells jobs apart; the other two columns take what they need.
        self.jobsTable.horizontalHeader().setSectionResizeMode(0, qt.QHeaderView.Stretch)
        self.jobsTable.horizontalHeader().setSectionResizeMode(1, qt.QHeaderView.ResizeToContents)
        self.jobsTable.horizontalHeader().setSectionResizeMode(2, qt.QHeaderView.ResizeToContents)
        self.jobsTable.setMinimumHeight(120)
        jobsFormLayout.addRow(self.jobsTable)

        taskControlRow = qt.QHBoxLayout()
        self.cancelTaskButton = qt.QPushButton("Cancel Job")
        self.cancelTaskButton.setEnabled(False)
        self.cancelTaskButton.setToolTip("Stops the selected job and deletes its files on the node.")
        taskControlRow.addWidget(self.cancelTaskButton)

        # One button, named for what it does to the selected job (ODMManager._updateTaskButtons):
        # a finished job is only taken off the list, a failed one is deleted on the node first.
        self.removeJobButton = qt.QPushButton(self.DELETE_FAILED)
        self.removeJobButton.setMinimumWidth(self.removeJobButton.sizeHint.width())  # no jump when the name changes
        self.removeJobButton.text = self.REMOVE_FROM_LIST
        self.removeJobButton.setEnabled(False)
        self.removeJobButton.setToolTip(
            "A finished job is taken off the list; its downloaded results stay where they are.\n"
            "A failed job is also deleted on the node, with the files it left there."
        )
        taskControlRow.addWidget(self.removeJobButton)

        self.reconnectTaskButton = qt.QPushButton("Add Task From Node...")
        self.reconnectTaskButton.setToolTip(
            "Puts a task that is already on the node on the list, for instance one sent from another\n"
            "Slicer session. Its results are downloaded to the folder chosen above when it finishes."
        )
        taskControlRow.addWidget(self.reconnectTaskButton)
        jobsFormLayout.addRow(taskControlRow)

        self.webodmLogTextEdit = qt.QTextEdit()
        self.webodmLogTextEdit.setReadOnly(True)
        self.webodmLogTextEdit.setToolTip("Log of the job selected above.")
        # A long task prints hundreds of thousands of lines. Without a limit the box keeps them all and
        # Slicer stands still for minutes laying them out each time the panel is shown again.
        self.webodmLogTextEdit.document.setMaximumBlockCount(2000)
        # Its name on a line of its own, so that the box has the whole width; log lines are long,
        # so they are set in the smaller font of the settings.
        self.smallerFont(self.webodmLogTextEdit)
        jobsFormLayout.addRow(qt.QLabel("Console Log:"))
        jobsFormLayout.addRow(self.webodmLogTextEdit)

        self.importModelButton = qt.QPushButton("Import Reconstructed Model")
        self.importModelButton.setToolTip(
            "Loads the model of the selected job once it has finished.\n"
            "With no job selected: the newest model in the masked images folder."
        )
        jobsFormLayout.addRow(self.importModelButton)
        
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
        self.removeJobButton.connect('clicked(bool)', self.onRemoveJobClicked)
        self.jobsTable.connect('itemSelectionChanged()', self.onJobSelected)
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
        """Where a developer launch (pipeline.developer_checkout) keeps its copies of ODM's files (per user)."""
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
    
    def onRemoveJobClicked(self):
        """Take the selected finished job off the list"""
        self.webODMManager.onRemoveJobClicked()

    def onJobSelected(self):
        """The console and the job buttons follow the selected job"""
        self.webODMManager.onJobSelected()

    def onCancelTaskClicked(self):
        """Cancel the selected job on its node"""
        self.webODMManager.onCancelTaskClicked()

    def onReconnectTaskClicked(self):
        """Put a task that is already on the node on the list"""
        self.webODMManager.onReconnectTaskClicked()

    def cleanup(self):
        if self.webODMManager is not None:
            self.webODMManager.shutdown()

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

    def nodeToken(self):
        return self.nodeTokenLineEdit.text.strip()

    def nodeDescription(self):
        """The node of the fields above, as ODMLib/jobs.py takes it."""
        return {"ip": self.nodeIPLineEdit.text.strip(), "port": self.nodePortSpinBox.value, "token": self.nodeToken()}

    def nodeResources(self, timeout=2, address=None):
        """(memory installed GB, memory free GB, processors) of the node, or None when it does not answer."""
        try:
            from pyodm import Node
            ip, port = address or self.nodeAddress()
            info = Node(ip, port, self.nodeToken(), timeout=timeout).info()
            return info.total_memory / 2.0 ** 30, info.available_memory / 2.0 ** 30, info.cpu_cores
        except Exception:
            return None

    def memoryEstimate(self, found, resources, threads=None, quality=None, meshSize=None, limits=None):
        """memory.for_node for the parameters on the panel: the estimate of the task as it is sent. Threads
        are limited to the node's processors and to what fits its memory (est["threads"] of est["threads_set"]).
        limits: (disk GB, memory GB) the task is given, or None."""
        threads = threads or self.maxConcurrencySpinBox.value
        if resources and resources[2]:
            threads = min(threads, resources[2])
        return memory.for_node(found, threads, quality or self.factorComboBoxes["pc-quality"].currentText,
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
        self.inputSummaryLabel.setText(self.inputSummary(result))
        state, style, resources = self.nodeState(result)
        self.nodeStateLabel.setText(state)
        self.nodeStateLabel.setStyleSheet(style)
        self.nodeResourcesLabel.setText(resources)
        self.nodeResourcesLabel.setVisible(bool(resources))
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

    def inputSummary(self, result):
        """What the chosen folder holds, e.g. '4 sets · 500 photos · all masked'."""
        if not self.imagesFolder():
            return ""
        key = result.get("key")
        if not key or not key[1]:
            return "No photos found."
        photos, masks, sets = int(key[1]), int(key[2]), int(result.get("sets") or 0)
        parts = [f"{sets} sets"] if sets > 1 else []
        parts.append(f"{photos} photos")
        parts.append("all masked" if masks >= photos else f"{masks} of {photos} masked" if masks else "no masks")
        return " \u00b7 ".join(parts)

    NODE_UP = "color: #1e8449; font-weight: bold;"
    NODE_DOWN = "color: #c0392b; font-weight: bold;"

    def nodeState(self, result):
        """(state, its style, what the node has) for the node of the address fields."""
        if "node" not in result:
            return "", "", ""                             # the question was not answered
        node = result["node"]
        if not node:
            local = self.nodeAddress()[0] in ("127.0.0.1", "localhost")
            return ("ODM Stopped" if local else "ODM Not Answering"), self.NODE_DOWN, ""
        parts = []
        if node[2]:
            parts.append(f"{int(node[2])} threads")
        if node[1] is not None:
            parts.append(f"{node[1]:.0f} GB memory free")
        return "ODM Running", self.NODE_UP, " \u00b7 ".join(parts)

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
        request = {"folder": self.imagesFolder(), "ip": ip, "port": port, "token": self.nodeToken(),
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
        if self.webODMManager is not None:
            # another Slicer window may have sent, finished or removed jobs meanwhile
            self.webODMManager.saveJobs()
            self.webODMManager.showJobs()
            self.webODMManager._watch()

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
        self.scaleSetCombo.addItem("No markers (size unknown)", "")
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
                what = scale.target_text(target).replace(" (", "; ").rstrip(")")
                text = f"{name} ({what})" if target.get("status") == "none" else f"Markers in {name} ({what})"
            elif found is None:
                text = f"Markers in {name} ({nPhotos} photos, not detected yet)"
            else:
                text = f"Markers in {name} (seen in {len(found)} of {nPhotos} photos)"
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
        # Every job sent from here (ODMLib/jobs.py), kept across sessions.
        self.jobsPath = os.path.join(os.path.dirname(slicer.app.slicerUserSettingsFilePath), "ODM", "jobs.json")
        # The saved list is shared by every Slicer window of this user. A job is worked on (uploaded, asked
        # about, downloaded, changed) only by the window that holds its lock: job id -> jobs.Lock.
        self.locks = {}
        self.removed = set()                              # ids taken off the list here, until that is saved
        self.jobs = []
        # job id -> (process, "submit" or "fetch", its folder, [output not yet ended by a newline])
        self.work = {}
        self.shownJobId = None
        self.jobTimer = qt.QTimer()
        self.jobTimer.setInterval(5000)
        self.jobTimer.connect('timeout()', self.pollJobs)
        self.saveJobs()                                   # nothing of this window's yet: reads the saved list
        for job in list(self.jobs):
            if job["state"] in jobs.OPEN:
                self.adopt(job)                           # those no other window is working on
        self.saveJobs()
        self.showJobs()
        self._watch()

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
        busy = self.busyOnLocalNode()
        proceed = slicer.util.confirmYesNoDisplay(
            "This action will download the NodeODM image if needed, "
            "stop any running container on port 3002, and launch a new one.\n\n"
            + (f"The node that is running now is working on: {', '.join(busy)}.\n"
               "Stopping it ends these jobs.\n\n" if busy else "")
            + "Proceed?"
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
        
        # The module's own image, which has the corrections to ODM in it. A developer launch starts the
        # base image instead and mounts them (see ODMLib/pipeline.py).
        image, developerArguments = pipeline.IMAGE, []
        checkout = pipeline.developer_checkout()
        if checkout:
            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            try:
                prepared, problem = pipeline.developer_files(
                    checkout, self.widget.pipelineFolder(), os.path.dirname(slicer.modules.odm.path))
            finally:
                qt.QApplication.restoreOverrideCursor()
            if prepared is None:
                slicer.util.errorDisplay(f"The corrections could not be prepared from {checkout}:\n{problem}")
                return
            image, developerArguments = prepared

        # Check if image exists, pull if needed
        try:
            check_process = subprocess.run(
                ["docker", "images", "-q", image],
                capture_output=True,
                text=True,
                check=True
            )
            image_id = check_process.stdout.strip()
            if not image_id:
                slicer.util.infoDisplay("The NodeODM image is not on this computer yet; downloading it (about 9 GB, this may take a while).")
                pull_process = subprocess.run(
                    ["docker", "pull", image],
                    text=True
                )
                if pull_process.returncode != 0:
                    slicer.util.errorDisplay(f"Failed to download the NodeODM image {image}. Check logs.")
                    return
                else:
                    slicer.util.infoDisplay("NodeODM image downloaded.")
        except subprocess.CalledProcessError as e:
            slicer.util.errorDisplay(f"Error checking for the NodeODM image: {str(e)}")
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
        
        # Launch container with volume mount
        slicer.util.infoDisplay("Launching NodeODM container on port 3002...")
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
        cmd += developerArguments
        cmd.append(image)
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
        busy = self.busyOnLocalNode()
        if busy:
            proceed = slicer.util.confirmYesNoDisplay(
                f"The node is working on: {', '.join(busy)}.\nStopping it now ends these jobs.\n\n"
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
            self.widget.scheduleMemoryEstimate()          # the node's state line follows
        except Exception as e:
            slicer.util.errorDisplay(f"Failed to stop container:\n{str(e)}")

    LOCAL_NODE = {"ip": "127.0.0.1", "port": 3002, "token": ""}

    def busyOnLocalNode(self):
        """Names of the jobs the node on this machine is working on or has waiting, whichever Slicer window
        sent them: the node itself is asked, and the saved list adds what is still uploading to it or
        downloading from it."""
        names = []
        try:
            for uuid in jobs.task_list(self.LOCAL_NODE, timeout=3):
                info = jobs.task_info(self.LOCAL_NODE, uuid, timeout=3)
                if info["state"] in jobs.ON_NODE:
                    names.append(info["name"] or uuid[:8])
        except (jobs.NodeSilent, jobs.NodeError):
            pass                                          # no node there, or one that cannot say
        self.saveJobs()                                   # the other windows' jobs, as they are now
        for job in self.jobs:
            if (job["state"] in jobs.OPEN and job["node"]["ip"] in ("127.0.0.1", "localhost")
                    and int(job["node"]["port"]) == self.LOCAL_NODE["port"] and job["name"] not in names):
                names.append(job["name"])
        return names

    @staticmethod
    def leftOnNode(job):
        """True for a failed job whose task is still on its node, with the files it had made."""
        return (job is not None and job["state"] == jobs.FAILED and bool(job.get("uuid"))
                and not str(job.get("note") or "").startswith("the node no longer has it"))

    def _updateTaskButtons(self):
        """Cancel is for a job that is still on its way; the other button is for one that is not, and is
        named for what it will do: a failed job is deleted on the node, any other only leaves the list."""
        job = self.selectedJob()
        self.widget.cancelTaskButton.setEnabled(job is not None and job["state"] in jobs.OPEN
                                                and not job.get("_elsewhere"))
        self.widget.removeJobButton.setEnabled(job is not None and job["state"] not in jobs.OPEN)
        text = self.widget.DELETE_FAILED if self.leftOnNode(job) else self.widget.REMOVE_FROM_LIST
        if self.widget.removeJobButton.text != text:
            self.widget.removeJobButton.text = text
        # Import loads the selected job's own model, so it waits for that job to have one. Without this a
        # job still running had the newest results folder loaded instead: the model of an earlier run.
        self.widget.importModelButton.setEnabled(job is None or self.modelOf(job) is not None)

    @staticmethod
    def modelOf(job):
        """The model file of a finished job, or None."""
        return jobs.model_file(job["output_folder"]) if job["state"] == jobs.DONE else None

    def onRunWebODMTask(self):
        """
        Create and execute a WebODM reconstruction task.

        Run is disabled while the questions before the upload are asked, so that clicks do
        not queue up behind them; the upload itself runs in a process of its own.
        """
        self.widget.launchWebODMTaskButton.setEnabled(False)
        try:
            self._runWebODMTask()
        finally:
            self.widget.launchWebODMTaskButton.setEnabled(True)
            self._updateTaskButtons()

    def confirmNodePipeline(self, node, onThisComputer):
        """False when the node does not have this module's corrections and the user does not want the task
        sent to it. A node that cannot say what it has is not asked about."""
        try:
            version = pipeline.node_pipeline_version(node.options())
        except Exception:
            return True
        if version == pipeline.PIPELINE_VERSION:
            return True
        if version is not None:
            return slicer.util.confirmYesNoDisplay(
                f"This NodeODM node has version {version} of this module's corrections to ODM; "
                f"this module expects version {pipeline.PIPELINE_VERSION}.\n\n"
                "Run the task on this node anyway?")
        return slicer.util.confirmYesNoDisplay(
            "This NodeODM node does not have this module's corrections, so it runs ODM as it is.\n\n"
            "The task will take several times longer and use more memory, and photo sets "
            "taken from different camera positions or specimen poses can be joined wrongly "
            "(the specimen appears twice) without any error.\n\n"
            + ("'Launch NodeODM' restarts the node with this module's corrections.\n\n" if onThisComputer else "")
            + "Run the task on this node as it is?")

    def _runWebODMTask(self):
        try:
            from pyodm import Node
        except ImportError:
            slicer.util.errorDisplay("pyodm module not found. Please install it via pip.")
            return

        node_ip = self.widget.nodeIPLineEdit.text.strip()
        node_port = self.widget.nodePortSpinBox.value
        try:
            node = Node(node_ip, node_port, self.widget.nodeToken())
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

        # Any node, here or elsewhere, is asked which corrections it has.
        onThisComputer = node_ip in ("127.0.0.1", "localhost")
        if not self.confirmNodePipeline(node, onThisComputer):
            return

        if onThisComputer:
            containerId = pipeline.local_container_on_port(node_port)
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

        # Never more threads than the node has processors, or than fit its memory (further down).
        threadNote = None
        memoryThreadNote = None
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
                        "This node cannot keep to limits; only one with this module's corrections can.\n\n"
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
            if est["threads"] < params["max-concurrency"]:
                memoryThreadNote = (f"max-concurrency lowered from {params['max-concurrency']} to {est['threads']}, "
                                    "so that the steps that grow with threads fit the node's memory")
                params["max-concurrency"] = est["threads"]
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

        # The upload takes minutes for a few hundred photos. ODMLib/jobs.py does it in a process
        # of its own, so the next sample can be masked and sent meanwhile.
        job = jobs.new_job(
            shortTaskName, self.widget.nodeDescription(), inputFolder,
            os.path.join(inputFolder, f"WebODM_{shortTaskName}"),
            record={"node": dashboardUrl, "options": params, "image_count": len(all_images),
                    "scale_from": self.widget.scaleSetCombo.currentData or None,
                    "scale_layout": getattr(self.widget, "scaleLayoutUsed", None)})
        job["_tail"] = [f"Job '{shortTaskName}' is uploading to {dashboardUrl}",
                        f"  results will download to: {job['output_folder']}",
                        f"  {scaleNote}"]
        job["_tail"] += [f"  {note}" for note in (threadNote, memoryThreadNote, memoryNote, diskNote, fitNote) if note]
        work = tempfile.mkdtemp(prefix="odm_job_")
        if gcpPath:
            # The file in the images folder is written again by the next job sent from that folder.
            files_to_upload[-1] = shutil.copy(gcpPath, os.path.join(work, os.path.basename(gcpPath)))
        self.jobs.append(job)
        self.take(job)
        self.startWork(job, "submit", {
            "node": job["node"], "files": files_to_upload, "options": params, "name": shortTaskName,
            # With a scale set, the final cameras are returned as well: the scale check
            # compares them with the markers (they are not in NodeODM's own list).
            "outputs": self.RESULT_PATHS_WITH_CAMERAS if gcpPath else []}, work)
        self.saveJobs()
        self.showJobs(select=job)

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

    # ------------------------------------------------------------------ jobs
    def job(self, jobId):
        for job in self.jobs:
            if job["id"] == jobId:
                return job
        return None

    def selectedJob(self):
        return self.job(self.shownJobId) if self.shownJobId else None

    # ------------------------------------------------------------------ one window per job
    def owns(self, job):
        return job["id"] in self.locks

    def take(self, job):
        """Make this window the one that works on the job. False if another window is."""
        if job["id"] in self.locks:
            return True
        lock = jobs.Lock(os.path.join(os.path.dirname(self.jobsPath), "locks", job["id"] + ".lock"))
        if not lock.acquire():
            job["_elsewhere"] = True
            return False
        job.pop("_elsewhere", None)
        self.locks[job["id"]] = lock
        return True

    def give(self, jobId, forget=False):
        """Let go of a job; `forget` for one that is off the list."""
        lock = self.locks.pop(jobId, None)
        if lock is not None:
            lock.release()
            if forget:
                try:
                    os.remove(lock.path)
                except OSError:
                    pass

    def adopt(self, job):
        """Take over a job that is on its way and that no window is working on: its window was closed, or
        this is the first one. The job is read again as that window left it. False if a window has it."""
        if self.owns(job):
            return True
        if not self.take(job):
            return False
        saved = jobs.saved_job(self.jobsPath, job["id"])
        if saved is None:                                 # taken off the list meanwhile
            self.give(job["id"], forget=True)
            if job in self.jobs:
                self.jobs.remove(job)
            return False
        jobs.take_over(job, saved)
        jobs.after_restart([job])
        return True

    def claim(self, job):
        """Before this window changes a job that has ended: no other window may be at it, and it must still
        be what this window shows. If not, the list is brought up to date and nothing is done."""
        if not self.take(job):
            slicer.util.infoDisplay("Another Slicer window is working on this job.")
            return False
        saved = jobs.saved_job(self.jobsPath, job["id"])
        if saved == jobs.kept(job):
            return True
        if saved is None:
            self.give(job["id"], forget=True)
            if job in self.jobs:
                self.jobs.remove(job)
        else:
            jobs.take_over(job, saved)
        self.saveJobs()
        self.showJobs()
        return False

    def saveJobs(self):
        """Write the jobs this window works on to the saved list and take the others from it."""
        try:
            self.jobs[:] = jobs.sync(self.jobsPath, self.jobs, set(self.locks), self.removed)
            self.removed.clear()
        except Exception as e:
            self.widget.webodmLogTextEdit.append(f"(the job list could not be saved: {e})")
            return
        for jobId in [i for i in self.locks if i not in self.work]:
            job = self.job(jobId)
            if job is None or job["state"] not in jobs.OPEN:
                self.give(jobId, forget=job is None)      # a job that has ended needs no window

    def showJobs(self, select=None):
        """Bring the table in line with the list; `select` makes that job the selected one."""
        table = self.widget.jobsTable
        if select is not None:
            self.shownJobId = select["id"]
        blocked = table.blockSignals(True)
        try:
            table.setRowCount(len(self.jobs))
            for row, job in enumerate(self.jobs):
                state = jobs.state_text(job)
                if job["state"] in jobs.OPEN and job.get("_elsewhere"):
                    state += " \u00b7 another window"
                for column, text in enumerate((job["name"], jobs.node_text(job["node"]), state)):
                    item = table.item(row, column)
                    if item is None:
                        item = qt.QTableWidgetItem()
                        table.setItem(row, column, item)
                    if item.text() != text:
                        item.setText(text)
                        item.setToolTip(text)
            rows = [row for row, job in enumerate(self.jobs) if job["id"] == self.shownJobId]
            if rows:
                if table.currentRow() != rows[0]:
                    table.selectRow(rows[0])
            else:
                self.shownJobId = None
                table.clearSelection()
        finally:
            table.blockSignals(blocked)
        if select is not None or not rows:
            self.showConsole()
        self._updateTaskButtons()

    def onJobSelected(self):
        row = self.widget.jobsTable.currentRow()
        chosen = self.jobs[row]["id"] if 0 <= row < len(self.jobs) and self.widget.jobsTable.selectedItems() else None
        if chosen != self.shownJobId:
            self.shownJobId = chosen
            self.showConsole()
        self._updateTaskButtons()

    def showConsole(self):
        """The console holds the log of the selected job."""
        job = self.selectedJob()
        self.widget.webodmLogTextEdit.setPlainText("\n".join(job.get("_tail", [])) if job else "")
        self._consoleToEnd()

    def _consoleToEnd(self):
        cursor = self.widget.webodmLogTextEdit.textCursor()
        cursor.movePosition(qt.QTextCursor.End)
        self.widget.webodmLogTextEdit.setTextCursor(cursor)
        self.widget.webodmLogTextEdit.ensureCursorVisible()

    def log(self, job, text):
        """Add to a job's log; it is on the console when that job is the selected one."""
        lines = text.split("\n")
        tail = job.setdefault("_tail", [])
        tail.extend(lines)
        # A long task prints 100,000+ lines, and a text box that long freezes Slicer.
        if len(tail) > 500:
            del tail[:len(tail) - 500]
        if job["id"] == self.shownJobId:
            self.widget.webodmLogTextEdit.append(text)
            self._consoleToEnd()

    def _watch(self):
        """The timer runs for as long as a job is on its way."""
        wanted = any(job["state"] in jobs.OPEN for job in self.jobs)
        if wanted and not self.jobTimer.isActive():
            self.jobTimer.start()
        elif not wanted and self.jobTimer.isActive():
            self.jobTimer.stop()

    def shutdown(self):
        """The panel goes away: an upload or download under way goes with it."""
        self.jobTimer.stop()
        for jobId in list(self.work):
            process, kind, work, unusedRest = self.work.pop(jobId)
            process.kill()
            process.waitForFinished(2000)
            shutil.rmtree(work, ignore_errors=True)
        jobs.after_restart([job for job in self.jobs if self.owns(job)])
        self.saveJobs()
        for jobId in list(self.locks):
            self.give(jobId)                              # another window, or the next session, takes them over

    # ------------------------------------------------------------------ upload and download
    def startWork(self, job, kind, request, work=None):
        """Run ODMLib/jobs.py `kind` for the job, in a process of its own."""
        work = work or tempfile.mkdtemp(prefix="odm_job_")
        requestPath = os.path.join(work, "request.json")
        with open(requestPath, "w") as f:
            json.dump(request, f)
        process = qt.QProcess()
        jobId = job["id"]
        self.work[jobId] = (process, kind, work, [""])
        job["_said"] = {}
        process.connect('readyReadStandardOutput()', lambda jobId=jobId: self.onWorkOutput(jobId))
        process.connect('finished(int,QProcess::ExitStatus)',
                        lambda unusedCode, unusedStatus, jobId=jobId: self.onWorkFinished(jobId))
        process.connect('errorOccurred(QProcess::ProcessError)',
                        lambda unusedError, jobId=jobId: self.onWorkFinished(jobId, started=False))
        process.start(sys.executable, [jobs.__file__, kind, requestPath])
        self._watch()

    def onWorkOutput(self, jobId, show=True):
        entry, job = self.work.get(jobId), self.job(jobId)
        if entry is None:
            return
        process, unusedKind, unusedWork, rest = entry
        text = rest[0] + bytes(process.readAllStandardOutput().data()).decode(errors="replace")
        lines = text.split("\n")
        rest[0] = lines.pop()
        if job is None:
            return
        for line in lines:
            try:
                said = json.loads(line)
            except ValueError:
                continue
            job["_said"].update(said)
            if "progress" in said and job["state"] in (jobs.UPLOADING, jobs.DOWNLOADING):
                job["progress"] = said["progress"]
        if show:
            self.showJobs()

    def onWorkFinished(self, jobId, started=True):
        if jobId not in self.work:
            return                                        # already dealt with (a process that is killed reports twice)
        self.onWorkOutput(jobId, show=False)
        process, kind, work, unusedRest = self.work.pop(jobId)
        process.deleteLater()
        shutil.rmtree(work, ignore_errors=True)
        job = self.job(jobId)
        if job is None:
            return
        said = job.pop("_said", {})
        why = said.get("error") or ("it could not be started" if not started else "it stopped without an answer")
        if job["state"] == jobs.CANCELED:
            pass
        elif kind == "submit":
            if said.get("uuid"):
                job.update(uuid=said["uuid"], state=jobs.QUEUED, progress=0, note="")
                self.log(job, f"Uploaded. Node task UUID: {job['uuid']}")
                recordPath = self.writeTaskRecord(job)
                if recordPath:
                    self.log(job, f"  task record: {recordPath}")
            else:
                job.update(state=jobs.FAILED, note=f"upload failed: {why}")
                self.log(job, f"Upload failed: {why}")
        elif said.get("model"):
            job.update(state=jobs.DONE, progress=100, note="" if said.get("removed") else "still on the node")
            job.pop("undownloaded", None)
            self.log(job, f"Results are in {job['output_folder']}")
            if said.get("removed"):
                self.log(job, "Removed from the node.")
            self.checkScale(job["output_folder"], job)
        else:
            # The results are still on the node, so the download is tried again when the node is asked next.
            job["_fetches"] = job.get("_fetches", 0) + 1
            if job["_fetches"] < 3:
                job.update(state=jobs.RUNNING, note="download failed, trying again")
            else:
                # finished on the node, results still there: "Delete Failed Job" says so and offers the download again
                job.update(state=jobs.FAILED, note=f"download failed: {why}", undownloaded=True)
            self.log(job, f"Download failed: {why}")
        self.saveJobs()
        self.showJobs()
        self._watch()

    NODE_ANSWERED = "the node answered: "

    def pollJobs(self):
        """Ask the nodes about the jobs they have; start the download of one that has finished."""
        silent = set()
        refusing = {}                                     # node -> the error it answers with
        self.saveJobs()                                   # what other windows have sent, finished or removed
        for job in list(self.jobs):
            if job["state"] in jobs.OPEN and not self.adopt(job):
                continue                                  # another window works on it; saveJobs brings its news
            if job["state"] not in jobs.ON_NODE or job["id"] in self.work:
                continue
            where = jobs.node_text(job["node"])
            if where in silent:
                job["note"] = "node not answering"
                continue
            if where in refusing:
                job["note"] = refusing[where]
                continue
            try:
                info = jobs.task_info(job["node"], job["uuid"], timeout=3)
                if info["state"] != jobs.QUEUED:
                    # One task runs at a time on a node, so its log is the only one that grows.
                    self._collectOutput(job)
            except jobs.NodeSilent:
                silent.add(where)
                job["note"] = "node not answering"
                continue
            except jobs.NodeGone as e:
                job.update(state=jobs.FAILED, note=f"the node no longer has it ({e})")
                self.log(job, f"The node at {where} no longer has this task: {e}")
                continue
            except jobs.NodeError as e:
                # An error that is not about the task (the node's own, a proxy's, a refused token) says
                # nothing about the task: it keeps its state, and the node is asked again next time.
                refusing[where] = job["note"] = self.NODE_ANSWERED + str(e)[:80]
                continue
            if job["note"] == "node not answering" or job["note"].startswith(self.NODE_ANSWERED):
                job["note"] = ""
            job["progress"] = info["progress"]
            if info["state"] in (jobs.QUEUED, jobs.RUNNING):
                if job["state"] != info["state"]:
                    self.log(job, "Running on the node." if info["state"] == jobs.RUNNING else "Queued on the node.")
                job["state"] = info["state"]
            elif info["state"] == jobs.DONE:
                self._reportPlacementChecks(job)
                self.log(job, f"Finished on the node. Downloading the results to {job['output_folder']} ...")
                job.update(state=jobs.DOWNLOADING, progress=0)
                self.startWork(job, "fetch", {"node": job["node"], "uuid": job["uuid"],
                                              "out": job["output_folder"], "remove": True})
            elif info["state"] == jobs.FAILED:
                self._reportPlacementChecks(job)
                job.update(state=jobs.FAILED, note=info["error"] or "see the log")
                self.log(job, "Failed on the node" + (f": {info['error']}" if info["error"] else "."))
                self.recordFailure(job)
            else:
                job.update(state=jobs.CANCELED, note="on the node")
                self.log(job, "Canceled on the node.")
        self.saveJobs()
        self.showJobs()
        self._watch()

    def _collectOutput(self, job):
        """Add what the task has printed since it was last asked to the job's log."""
        lines = jobs.task_info(job["node"], job["uuid"], from_line=job.get("_line", 0), timeout=15)["lines"] or []
        if lines:
            job["_line"] = job.get("_line", 0) + len(lines)
            self._collectPlacementChecks(job, lines)
            if len(lines) > 500:
                self.log(job, f"... {len(lines) - 500} earlier lines not shown ...")
            self.log(job, "\n".join(lines[-500:]))

    def onCancelTaskClicked(self):
        """Stop the selected job and delete what it has on the node."""
        job = self.selectedJob()
        if job is None or job["state"] not in jobs.OPEN:
            return
        if not self.adopt(job):
            self.showJobs()
            slicer.util.infoDisplay("Another Slicer window is working on this job.")
            return
        if job["state"] not in jobs.OPEN:                 # it had ended when its window went
            self.saveJobs()
            self.showJobs()
            return
        if not slicer.util.confirmYesNoDisplay(
                f"Cancel '{job['name']}'?\n\nIts files on the node are deleted."):
            return
        entry = self.work.get(job["id"])
        try:
            if job.get("uuid"):
                if job["state"] in jobs.ON_NODE:
                    jobs.task_cancel(job["node"], job["uuid"])
                jobs.task_remove(job["node"], job["uuid"])
        except jobs.NodeGone:
            pass                                          # the node no longer has it
        except (jobs.NodeSilent, jobs.NodeError) as e:
            how = "does not answer" if isinstance(e, jobs.NodeSilent) else "answered with an error"
            slicer.util.warningDisplay(
                f"The node at {jobs.node_text(job['node'])} {how}, so the job is still on it.\n\n{e}")
            return
        job.update(state=jobs.CANCELED, note="")
        if entry is not None:
            entry[0].kill()                               # onWorkFinished clears up
        self.log(job, "Canceled.")
        self.saveJobs()
        self.showJobs()
        self._watch()

    def onRemoveJobClicked(self):
        """Take the selected job off the list. A failed job is first deleted on its node, after a question:
        what it left there can be most of a task's working files. Downloaded results are never touched."""
        job = self.selectedJob()
        if job is None or job["state"] in jobs.OPEN or not self.claim(job):
            return
        try:
            self._removeJob(job)
        finally:
            self.saveJobs()                               # lets go of the job, whatever was decided

    def _removeJob(self, job):
        if self.leftOnNode(job):
            # A job whose download failed is not a failed reconstruction: its finished results are
            # what would be deleted, so the question says so and offers the download again.
            waiting = bool(job.get("undownloaded"))
            box = qt.QMessageBox(qt.QMessageBox.Question, self.widget.DELETE_FAILED,
                                 "This job finished, but its results could not be downloaded.\n"
                                 "They are still on the node. Delete them?" if waiting else
                                 "Delete what this failed job left on the node?", qt.QMessageBox.Cancel,
                                 slicer.util.mainWindow())
            againButton = box.addButton("Download Again", qt.QMessageBox.ActionRole) if waiting else None
            deleteButton = box.addButton("Delete", qt.QMessageBox.DestructiveRole)
            box.exec_()
            if againButton is not None and box.clickedButton() == againButton:
                job.pop("undownloaded", None)
                job["_fetches"] = 0
                job.update(state=jobs.RUNNING, note="")   # the node is asked next, and the download starts
                self.log(job, "Trying the download again.")
                self.saveJobs()
                self.showJobs()
                self._watch()
                return
            if box.clickedButton() != deleteButton:
                return
            try:
                jobs.task_remove(job["node"], job["uuid"])
            except jobs.NodeGone:
                pass                                      # the node no longer has it: nothing is left there
            except (jobs.NodeSilent, jobs.NodeError) as e:
                # Its files are still there: the job stays on the list so that this can be done later.
                how = "is not answering" if isinstance(e, jobs.NodeSilent) else f"answered with an error ({e})"
                slicer.util.warningDisplay(f"The node at {jobs.node_text(job['node'])} {how}. "
                                           "The job's files are still on it.")
                return
        elif job.get("uuid") and (job["state"] != jobs.DONE or job.get("note")):
            # a job canceled on the node itself, or one whose task could not be removed after the download
            try:
                jobs.task_remove(job["node"], job["uuid"])
            except (jobs.NodeSilent, jobs.NodeError):
                pass                                      # nothing left there, or nothing to be done about it now
        self.jobs.remove(job)
        self.removed.add(job["id"])
        self.shownJobId = None
        self.saveJobs()
        self.showJobs()

    def taskRecordPath(self, inputFolder, taskName):
        """The record sits beside the results: WebODM_<name>.json next to WebODM_<name>/."""
        return os.path.join(inputFolder, f"WebODM_{taskName}.json")

    def writeTaskRecord(self, job):
        """
        Write down the tie between the images folder and the node's task.

        The node's UUID is the only identifier that is unique by construction, but it
        lives only on the node, and the task is removed from the node once its results
        are here. The record is what stays, and it makes an images folder
        self-describing: one .json per job submitted from it, sitting next to the
        results folder it will produce.
        """
        details = job.get("record") or {}
        layout = details.get("scale_layout") or {}
        record = {
            "uuid": job["uuid"],
            "name": job["name"],
            "node": details.get("node"),
            "created": job["created"],
            "images_folder": job["images_folder"],
            "image_count": details.get("image_count"),
            "output_folder": os.path.basename(job["output_folder"]),
            "options": details.get("options"),
            "scale_from": details.get("scale_from"),
            # marker positions (mm) the GCP file was written from, and which of them are sticks
            "scale_layout": layout.get("layout"),
            "scale_sticks": layout.get("sticks"),
        }
        path = self.taskRecordPath(job["images_folder"], job["name"])
        try:
            with open(path, "w") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except Exception as e:
            # A record is a convenience; never fail a live task over it.
            self.log(job, f"  (could not write task record: {e})")
            return None
        return path

    FAILURE_LOG_LINES = 300

    def recordFailure(self, job):
        """Add why a job failed, and the end of its log, to its task record. The log itself is on the node
        and goes with the job's files when the job is deleted there; the record is what the user keeps."""
        path = self.taskRecordPath(job["images_folder"], job["name"])
        try:
            with open(path) as f:
                record = json.load(f)
            record["failed"] = {"error": job.get("note") or "", "log_end": list(job.get("_tail", []))[-self.FAILURE_LOG_LINES:]}
            with open(path, "w") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except Exception as e:
            self.log(job, f"  (could not add the failure to the task record: {e})")

    def checkScale(self, outDir, job=None):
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
        say = (lambda text: self.log(job, text)) if job is not None else self.widget.webodmLogTextEdit.append
        try:
            setFolder = scale.find_sets(os.path.dirname(outDir)).get(setName)
            markers = scale.saved_markers(setFolder) if setFolder else None
            camerasPath = os.path.join(outDir, self.CAMERAS_FILE)
            if not markers or not os.path.isfile(camerasPath):
                say("Scale check not possible: "
                           + ("the final cameras are not in the results." if markers else
                              f"the markers of '{setName}' are no longer in the images folder."))
                return
            sticks = {int(m): s for m, s in (record.get("scale_sticks") or {}).items()}
            result = scalecheck.check(markers.get("images", {}), layout,
                                      scalecheck.read_reconstruction(camerasPath), list(sticks), sticks)
        except Exception as e:
            say(f"Scale check not possible: {e}")
            return
        say(result["message"])
        record["scale_check"] = result
        try:
            with open(recordPath, "w") as f:
                json.dump(record, f, indent=2, sort_keys=True)
        except Exception as e:
            say(f"  (could not write the scale check to the task record: {e})")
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
        node = Node(self.widget.nodeIPLineEdit.text.strip(), self.widget.nodePortSpinBox.value,
                    self.widget.nodeToken())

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

        self.attachToTask(tasks[labels.index(chosen)], inputFolder, dashboardUrl, records)

    def attachToTask(self, info, inputFolder, dashboardUrl, records=None):
        """Put a task that is already on the node on the list and route its results to disk."""
        self.saveJobs()                                   # another window may have put it on the list
        known = [job for job in self.jobs if job.get("uuid") == info.uuid]
        if known:
            self.showJobs(select=known[0])
            return

        # A record written when we submitted the task is authoritative about where its
        # results belong. Failing that, fall back to the task name (which is what names
        # WebODM_<name>), and for tasks created outside Slicer, which have no name, to
        # the UUID.
        record = (records or {}).get(info.uuid)
        if record and record.get("output_folder"):
            folderKey = record["output_folder"][len("WebODM_"):]
        else:
            folderKey = info.name or f"task_{info.uuid[:8]}"
        job = jobs.new_job(folderKey, self.widget.nodeDescription(), inputFolder,
                           os.path.join(inputFolder, f"WebODM_{folderKey}"))
        job.update(uuid=info.uuid, state=jobs.QUEUED)
        job["_tail"] = [f"'{folderKey}' on {dashboardUrl}", f"  node task UUID: {info.uuid}",
                        f"  results will download to: {job['output_folder']}"]
        self.jobs.append(job)
        self.take(job)
        self.saveJobs()
        self.showJobs(select=job)
        # Ask now rather than at the next tick: a task that has already finished is downloaded at once.
        self.pollJobs()

    def _collectPlacementChecks(self, job, lines):
        """
        Keep what the pipeline's checks print: on camera placement (mirror guard, block
        join, pose guard), which say whether the model can be trusted, and on the graphics
        card, which says when a task ran on the processor. They are otherwise lost among
        tens of thousands of log lines.
        """
        checks = job.setdefault("_checks", [])
        for line in lines:
            for tag in ("[mirror guard]", "[block join]", "[pose guard]", "[gpu check]"):
                at = line.find(tag)
                if at >= 0 and line[at:].strip() not in checks:
                    checks.append(line[at:].strip())

    def _reportPlacementChecks(self, job):
        if job.get("_checks"):
            self.log(job, "Checks on camera placement:\n  " + "\n  ".join(job["_checks"]))

    def onImportModelClicked(self):
        """
        Import the reconstructed 3D model (OBJ) into Slicer
        """
        job = self.selectedJob()
        if job is not None:
            # Only this job's own model: never the results of another run in the same folder.
            model = self.modelOf(job)
            if model:
                self._importModel(model)
            else:
                slicer.util.errorDisplay("The selected job has no model yet.")
            return

        # No job selected: the newest results in the folder, e.g. of a job no longer on the list.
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

        self._importModel(os.path.join(odm_texturing, obj_files[0]))

    def _importModel(self, obj_path):
        slicer.util.infoDisplay(f"Importing model from:\n{obj_path}")

        try:
            # SlicerMorph's OBJ reader (OBJFile), which also attaches the texture; loadModel would not
            modelNode = slicer.util.loadNodeFromFile(obj_path, "OBJ")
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
