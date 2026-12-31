#
# ImageMasking.py
#
# Seed every image set with a few clicks on one image, then mask all sets
# unattended with SAM 2 propagation. Any image can be clicked on to make it a
# (further) seed, before or after a run.
#
import json
import logging
import os
import sys
import time

import numpy as np
import qt
import ctk
import vtk
import slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleWidget,
                                           ScriptedLoadableModuleLogic, ScriptedLoadableModuleTest)
from slicer.util import VTKObservationMixin

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)
from ImageMaskingLib import engine, markerring  # noqa: E402  (numpy-only at import time)

LAYOUT_ID = 1013
LAYOUT_XML = """
<layout type="horizontal" split="true">
  <item splitSize="500">
    <view class="vtkMRMLSliceNode" singletontag="Red">
      <property name="orientation" action="default">Axial</property>
      <property name="viewlabel" action="default">R</property>
      <property name="viewcolor" action="default">#F34A33</property>
    </view>
  </item>
  <item splitSize="500">
    <view class="vtkMRMLSliceNode" singletontag="Red2">
      <property name="orientation" action="default">Axial</property>
      <property name="viewlabel" action="default">R2</property>
      <property name="viewcolor" action="default">#F34A33</property>
    </view>
  </item>
</layout>
"""

SPECIMEN_RGB = (0.20, 0.55, 1.00)
MARKER_RGB = (1.00, 0.60, 0.10)
IMAGE_JUMP = 15  # images the << and >> buttons move
FLAG_TEXT = {"empty": "empty", "area_jump": "size jump", "fragmented": "in pieces",
             "seeds_disagree": "seeds disagree"}


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(255 * c) for c in rgb)


class ImageMasking(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "ImageMasking"
        self.parent.categories = ["SlicerMorph.Photogrammetry"]
        self.parent.dependencies = []
        self.parent.contributors = ["Oshane Thomas (SCRI), A. Murat Maga (SCRI)"]
        self.parent.helpText = """Masks photogrammetry image sets with SAM 2 (seed a few images, propagate
through each set). ArUco markers stay visible in the masked images but are left out of the masks, so
they are not reconstructed; the ODM module can use one set's markers to scale the model."""
        self.parent.acknowledgementText = """This module was developed with support from the National Science
Foundation under grants DBI/2301405 and OAC/2118240 awarded to AMM at Seattle Children's Research Institute.
Uses Meta's SAM 2 (Apache 2.0)."""


# -----------------------------------------------------------------------------
class ImageMaskingWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.seedPredictor = None
        self.loadedModel = None
        self.sets = {}           # name -> {"folder", "files", "seeds": {file: {...}}}
        self.reports = {}        # name -> {file: report row}  (last run)
        self.curSet = None
        self.curFile = None
        self.showing = None      # "image" when an image is shown
        self.work = None         # reduced image (H, W, 3) uint8 currently shown
        self.workKey = None      # (set, file) of self.work
        self.workMarkers = None  # markers detected on self.work
        self.fullShape = None
        self.curLogits = None
        self.curPreviewMask = None
        self.dirty = False       # points differ from the accepted seed of this image
        self.loadingPoints = False
        self.pointStack = []
        self.process = None
        self.finishedProcess = None
        self.stdoutBuffer = ""
        self.runInfo = None

    # ------------------------------------------------------------------ setup
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = ImageMaskingLogic()
        settings = slicer.app.settings()

        # --- model -----------------------------------------------------------
        self.modelBox = ctk.ctkCollapsibleButton()
        self.modelBox.text = "Model"
        self.modelBox.collapsed = True
        self.layout.addWidget(self.modelBox)
        f = qt.QFormLayout(self.modelBox)
        self.modelCombo = qt.QComboBox()
        self.modelCombo.addItems(list(engine.SAM2_MODELS.keys()))
        f.addRow("Model:", self.modelCombo)
        self.deviceCombo = qt.QComboBox()
        f.addRow("Device:", self.deviceCombo)

        # --- folders ---------------------------------------------------------
        foldersBox = ctk.ctkCollapsibleButton()
        foldersBox.text = "Folders"
        self.layout.addWidget(foldersBox)
        f = qt.QFormLayout(foldersBox)
        self.inputDir = ctk.ctkDirectoryButton()
        self.inputDir.directory = settings.value("ImageMasking/input", os.path.expanduser("~"))
        f.addRow("Image sets:", self.inputDir)
        self.outputDir = ctk.ctkDirectoryButton()
        self.outputDir.directory = settings.value("ImageMasking/output", os.path.expanduser("~"))
        f.addRow("Output:", self.outputDir)
        self.loadSetsButton = qt.QPushButton("Load sets")
        f.addRow(self.loadSetsButton)

        # --- sets ------------------------------------------------------------
        setsBox = ctk.ctkCollapsibleButton()
        setsBox.text = "Sets"
        self.layout.addWidget(setsBox)
        v = qt.QVBoxLayout(setsBox)
        self.setTable = qt.QTableWidget(0, 5)
        self.setTable.setHorizontalHeaderLabels(["Set", "Images", "Seed images", "Status", "Scale markers"])
        hh = self.setTable.horizontalHeader()
        hh.setSectionResizeMode(0, qt.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, qt.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, qt.QHeaderView.Stretch)
        hh.setSectionResizeMode(3, qt.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, qt.QHeaderView.ResizeToContents)
        self.setTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.setTable.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.setTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        v.addWidget(self.setTable)
        self.fitSetTable()

        # --- image -----------------------------------------------------------
        imageBox = ctk.ctkCollapsibleButton()
        imageBox.text = "Image"
        self.layout.addWidget(imageBox)
        v = qt.QVBoxLayout(imageBox)
        nav = qt.QHBoxLayout()
        self.jumpBackButton = qt.QPushButton("<<")
        self.jumpBackButton.setMaximumWidth(36)
        self.jumpBackButton.toolTip = f"Back {IMAGE_JUMP} images"
        self.prevButton = qt.QPushButton("<")
        self.prevButton.setMaximumWidth(36)
        self.prevButton.toolTip = "Previous image"
        self.frameSpin = qt.QSpinBox()
        self.frameSpin.setMinimum(1)
        self.frameSpin.setMinimumWidth(60)
        self.frameSpin.keyboardTracking = False  # jump when Enter is pressed, not on every digit
        self.nextButton = qt.QPushButton(">")
        self.nextButton.setMaximumWidth(36)
        self.nextButton.toolTip = "Next image"
        self.jumpForwardButton = qt.QPushButton(">>")
        self.jumpForwardButton.setMaximumWidth(36)
        self.jumpForwardButton.toolTip = f"Forward {IMAGE_JUMP} images"
        self.flaggedButton = qt.QPushButton("Show only flagged")
        self.flaggedButton.checkable = True
        self.flaggedButton.toolTip = "Step only through images whose mask may be wrong"
        nav.addWidget(self.jumpBackButton)
        nav.addWidget(self.prevButton)
        nav.addWidget(self.frameSpin)
        nav.addWidget(self.nextButton)
        nav.addWidget(self.jumpForwardButton)
        nav.addWidget(self.flaggedButton)
        v.addLayout(nav)
        self.imageState = qt.QLabel("")
        self.imageState.setStyleSheet("font-weight: bold;")
        v.addWidget(self.imageState)

        tools = qt.QHBoxLayout()
        self.includeButton = qt.QPushButton("+ Specimen")
        self.excludeButton = qt.QPushButton("\u2212 Not specimen")
        for b, rgb in ((self.includeButton, (0.15, 0.65, 0.15)), (self.excludeButton, (0.8, 0.15, 0.15))):
            b.checkable = True
            b.setStyleSheet(f"QPushButton:checked {{ background-color: {_hex(rgb)}; color: white; }}")
        self.undoButton = qt.QPushButton("Undo")
        self.clearButton = qt.QPushButton("Clear")
        for b in (self.includeButton, self.excludeButton, self.undoButton, self.clearButton):
            tools.addWidget(b)
        v.addLayout(tools)

        acts = qt.QHBoxLayout()
        self.acceptButton = qt.QPushButton("Use as seed")
        self.acceptButton.setStyleSheet("font-weight: bold;")
        acts.addWidget(self.acceptButton)
        v.addLayout(acts)
        legend = qt.QLabel(f'<span style="color:{_hex(SPECIMEN_RGB)}">\u25a0</span> specimen &nbsp;&nbsp; '
                           f'<span style="color:{_hex(MARKER_RGB)}">\u25a0</span> markers (kept in photos, not reconstructed)')
        v.addWidget(legend)

        # --- run -------------------------------------------------------------
        runBox = ctk.ctkCollapsibleButton()
        runBox.text = "Run"
        self.layout.addWidget(runBox)
        f = qt.QFormLayout(runBox)
        self.orderCombo = qt.QComboBox()
        for k, label in engine.ORDERINGS.items():
            self.orderCombo.addItem(label, k)
        f.addRow("Image order:", self.orderCombo)
        # Known targets first (their geometry is built in, so scale needs nothing more), then
        # plain ArUco dictionaries for any other target (userData: target name, or None).
        self.arucoCombo = qt.QComboBox()
        for name, label in engine.MARKER_TARGETS.items():
            self.arucoCombo.addItem(label, name)
        self.arucoCombo.insertSeparator(self.arucoCombo.count)
        for d in engine.MARKER_DICTIONARIES:
            self.arucoCombo.addItem(d, None)
        f.addRow("Scale markers:", self.arucoCombo)
        self.saveMaskedCheck = qt.QCheckBox("Save masked images (for ODM)")
        self.saveMaskedCheck.checked = True
        f.addRow(self.saveMaskedCheck)
        adv = ctk.ctkCollapsibleGroupBox()
        adv.title = "Advanced"
        adv.collapsed = True
        af = qt.QFormLayout(adv)
        self.overlapSpin = qt.QSpinBox()
        self.overlapSpin.setRange(0, 20)
        self.overlapSpin.value = 4
        af.addRow("Segment overlap:", self.overlapSpin)
        self.chunkSpin = qt.QSpinBox()
        self.chunkSpin.setRange(20, 2000)
        self.chunkSpin.value = 200
        af.addRow("Chunk size:", self.chunkSpin)
        self.qualitySpin = qt.QSpinBox()
        self.qualitySpin.setRange(70, 100)
        self.qualitySpin.value = 95
        af.addRow("JPEG quality:", self.qualitySpin)
        self.forceCheck = qt.QCheckBox("Re-run finished sets too")
        af.addRow(self.forceCheck)
        f.addRow(adv)
        rb = qt.QHBoxLayout()
        self.runButton = qt.QPushButton("Run")
        self.runButton.setStyleSheet("font-weight: bold;")
        self.stopButton = qt.QPushButton("Stop")
        self.stopButton.enabled = False
        rb.addWidget(self.runButton, 2)
        rb.addWidget(self.stopButton, 1)
        f.addRow(rb)
        self.progressBar = qt.QProgressBar()
        self.progressBar.setVisible(False)
        f.addRow(self.progressBar)
        self.logText = qt.QPlainTextEdit()
        self.logText.setReadOnly(True)
        self.logText.setMaximumHeight(110)
        f.addRow(self.logText)
        self.layout.addStretch(1)

        # --- connections -----------------------------------------------------
        self.modelCombo.currentIndexChanged.connect(lambda *_: self.ensureModel())
        self.deviceCombo.currentIndexChanged.connect(lambda *_: self.ensureModel())
        self.loadSetsButton.clicked.connect(self.onLoadSets)
        self.setTable.itemSelectionChanged.connect(self.onSetSelected)
        self.prevButton.clicked.connect(lambda: self.step(-1))
        self.nextButton.clicked.connect(lambda: self.step(1))
        self.jumpBackButton.clicked.connect(lambda: self.step(-IMAGE_JUMP))
        self.jumpForwardButton.clicked.connect(lambda: self.step(IMAGE_JUMP))
        self.frameSpin.valueChanged.connect(self.onFrameSpin)
        self.flaggedButton.toggled.connect(self.onFlaggedToggled)
        self.includeButton.toggled.connect(lambda on: self.onToolToggled(self.includeButton, on))
        self.excludeButton.toggled.connect(lambda on: self.onToolToggled(self.excludeButton, on))
        self.undoButton.clicked.connect(self.onUndoPoint)
        self.clearButton.clicked.connect(self.onClearPoints)
        self.acceptButton.clicked.connect(self.onAcceptSeed)
        self.runButton.clicked.connect(self.onRun)
        self.stopButton.clicked.connect(self.onStop)
        for w in (self.orderCombo, self.arucoCombo):
            w.currentIndexChanged.connect(lambda *_: self.refreshSetTable())
        for w in (self.saveMaskedCheck, self.forceCheck):
            w.toggled.connect(lambda *_: self.refreshSetTable())

        self.previewTimer = qt.QTimer()
        self.previewTimer.setSingleShot(True)
        self.previewTimer.setInterval(60)
        self.previewTimer.timeout.connect(self.updatePreview)

        self.setupScene()
        self.fillDevices()
        self.updateControls()
        if os.path.isfile(self.seedsFile()):  # continue the last session
            qt.QTimer.singleShot(0, self.onLoadSets)

    def cleanup(self):
        self.stopPlacing()
        self.removeObservers()
        self.previewTimer.stop()
        if self.process is not None:
            for sig in (self.process.readyReadStandardOutput, self.process.readyReadStandardError,
                        self.process.finished):
                try:
                    sig.disconnect()
                except Exception:
                    pass
            if self.process.state() != qt.QProcess.NotRunning:
                self.process.kill()
                self.process.waitForFinished(5000)

    def enter(self):
        lm = slicer.app.layoutManager()
        if not lm.layoutLogic().GetLayoutNode().IsLayoutDescription(LAYOUT_ID):
            lm.layoutLogic().GetLayoutNode().AddLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        lm.setLayout(LAYOUT_ID)
        self.showVolumes()

    def exit(self):
        self.stopPlacing()

    # ------------------------------------------------------------- scene nodes
    def setupScene(self):
        def getOrAdd(cls, name):
            n = slicer.mrmlScene.GetFirstNodeByName(name)
            if n is None or not n.IsA(cls):
                n = slicer.mrmlScene.AddNewNodeByClass(cls, name)
            return n

        self.imageNode = getOrAdd("vtkMRMLVectorVolumeNode", "IM_Image")
        self.cutNode = getOrAdd("vtkMRMLVectorVolumeNode", "IM_Cutout")
        self.maskNode = getOrAdd("vtkMRMLLabelMapVolumeNode", "IM_Mask")
        empty = np.zeros((1, 8, 8, 3), np.uint8)
        slicer.util.updateVolumeFromArray(self.imageNode, empty)
        slicer.util.updateVolumeFromArray(self.cutNode, empty)
        slicer.util.updateVolumeFromArray(self.maskNode, np.zeros((1, 8, 8), np.uint8))
        for n in (self.imageNode, self.cutNode, self.maskNode):
            n.SetIJKToRASDirections(-1, 0, 0, 0, -1, 0, 0, 0, 1)  # row 0 at the top, column 0 at the left
            if not n.GetDisplayNode():
                n.CreateDefaultDisplayNodes()
        self.fixColorDisplay()

        colors = slicer.mrmlScene.GetFirstNodeByName("IM_Labels")
        if colors is None:
            colors = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "IM_Labels")
            colors.SetTypeToUser()
            colors.SetNumberOfColors(3)
            colors.SetColor(0, "background", 0, 0, 0, 0)
            colors.SetColor(1, "specimen", *SPECIMEN_RGB, 1)
            colors.SetColor(2, "marker", *MARKER_RGB, 1)
        self.maskNode.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())

        self.includeNode = getOrAdd("vtkMRMLMarkupsFiducialNode", "IM_Include")
        self.excludeNode = getOrAdd("vtkMRMLMarkupsFiducialNode", "IM_Exclude")
        for node, color in ((self.includeNode, (0.1, 0.9, 0.1)), (self.excludeNode, (0.95, 0.15, 0.15))):
            if not node.GetDisplayNode():
                node.CreateDefaultDisplayNodes()
            d = node.GetDisplayNode()
            d.SetSelectedColor(*color)
            d.SetColor(*color)
            d.SetActiveColor(*color)
            d.SetPointLabelsVisibility(False)
            d.SetGlyphScale(2.0)
            d.SetViewNodeIDs(["vtkMRMLSliceNodeRed"])
            node.SetMaximumNumberOfControlPoints(-1)
            node.RemoveAllControlPoints()
            for ev in (slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                       slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
                       slicer.vtkMRMLMarkupsNode.PointRemovedEvent):
                self.addObserver(node, ev, self.onPointsModified)
        self.addObserver(slicer.app.applicationLogic().GetInteractionNode(), vtk.vtkCommand.ModifiedEvent,
                         self.onInteractionModeChanged)

    def fixColorDisplay(self):
        for n in (self.imageNode, self.cutNode):
            d = n.GetDisplayNode()
            if d:
                d.SetAutoWindowLevel(False)
                d.SetWindowLevelMinMax(0, 255)

    def showVolumes(self):
        lm = slicer.app.layoutManager()
        if lm.sliceWidget("Red") is None or lm.sliceWidget("Red2") is None:
            return
        red = lm.sliceWidget("Red").sliceLogic().GetSliceCompositeNode()
        red.SetBackgroundVolumeID(self.imageNode.GetID())
        red.SetForegroundVolumeID(None)
        red.SetLabelVolumeID(self.maskNode.GetID())
        red.SetLabelOpacity(0.45)
        red2 = lm.sliceWidget("Red2").sliceLogic().GetSliceCompositeNode()
        red2.SetBackgroundVolumeID(self.cutNode.GetID())
        red2.SetForegroundVolumeID(None)
        red2.SetLabelVolumeID(None)
        for name in ("Red", "Red2"):
            lm.sliceWidget(name).sliceLogic().FitSliceToAll()

    @staticmethod
    def _labels(mask, markers):
        lab = (mask > 0).astype(np.uint8)
        if markers is not None:
            lab[markers > 0] = 2  # markers are kept whatever the specimen mask says
        return lab

    def display(self, rgb, mask=None, markers=None):
        """Left: image with overlay; right: what is kept."""
        if mask is None:
            mask = np.zeros(rgb.shape[:2], bool)
        lab = self._labels(mask, markers)
        slicer.util.updateVolumeFromArray(self.imageNode, rgb[np.newaxis])
        slicer.util.updateVolumeFromArray(self.maskNode, lab[np.newaxis])
        slicer.util.updateVolumeFromArray(self.cutNode, (rgb * (lab > 0)[..., None].astype(np.uint8))[np.newaxis])
        for n in (self.imageNode, self.cutNode, self.maskNode):
            n.SetIJKToRASDirections(-1, 0, 0, 0, -1, 0, 0, 0, 1)
        self.fixColorDisplay()
        sizeChanged = getattr(self, "_shownShape", None) != rgb.shape
        self._shownShape = rgb.shape
        if slicer.app.layoutManager().layout != LAYOUT_ID:
            self.enter()
        elif sizeChanged:
            self.showVolumes()

    def displayMask(self, mask):
        lab = self._labels(mask, self.workMarkers)
        slicer.util.updateVolumeFromArray(self.maskNode, lab[np.newaxis])
        slicer.util.updateVolumeFromArray(self.cutNode, (self.work * (lab > 0)[..., None].astype(np.uint8))[np.newaxis])
        for n in (self.cutNode, self.maskNode):
            n.SetIJKToRASDirections(-1, 0, 0, 0, -1, 0, 0, 0, 1)

    # ------------------------------------------------------------ coordinates
    def _scale(self):
        return self.work.shape[1] / self.fullShape[1]

    def rasToFull(self, ras):
        m = vtk.vtkMatrix4x4()
        self.imageNode.GetRASToIJKMatrix(m)
        ijk = m.MultiplyPoint([ras[0], ras[1], ras[2], 1.0])
        s = self._scale()
        return [(ijk[0] + 0.5) / s - 0.5, (ijk[1] + 0.5) / s - 0.5]

    def fullToRas(self, xy):
        m = vtk.vtkMatrix4x4()
        self.imageNode.GetIJKToRASMatrix(m)
        s = self._scale()
        return m.MultiplyPoint([(xy[0] + 0.5) * s - 0.5, (xy[1] + 0.5) * s - 0.5, 0.0, 1.0])[:3]

    def nodePoints(self, node):
        out = []
        for i in range(node.GetNumberOfControlPoints()):
            if node.GetNthControlPointPositionStatus(i) != slicer.vtkMRMLMarkupsNode.PositionDefined:
                continue
            ras = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, ras)
            out.append(self.rasToFull(ras))
        return out

    def setNodePoints(self, node, pts):
        self.loadingPoints = True
        try:
            node.RemoveAllControlPoints()
            for xy in pts:
                node.AddControlPoint(vtk.vtkVector3d(*self.fullToRas(xy)))
        finally:
            self.loadingPoints = False

    # ------------------------------------------------------------------ model
    def fillDevices(self):
        # Without signals: a change of device loads the model, and loading the model fills this
        # list when torch has just been installed, so each would call the other without end.
        blocked = self.deviceCombo.blockSignals(True)
        try:
            self.deviceCombo.clear()
            try:
                import torch
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        p = torch.cuda.get_device_properties(i)
                        self.deviceCombo.addItem(f"cuda:{i}  {p.name} ({p.total_memory // 2**30} GB)", f"cuda:{i}")
            except ImportError:
                pass
            self.deviceCombo.addItem("cpu (slow)", "cpu")
            self.deviceCombo.setCurrentIndex(max(0, self.deviceCombo.findData(
                engine.best_device() if self.deviceCombo.count > 1 else "cpu")))
        finally:
            self.deviceCombo.blockSignals(blocked)

    def device(self):
        return self.deviceCombo.currentData or "cpu"

    def ensureModel(self):
        """Load the selected model if needed. Loaded models survive a module reload."""
        if not self.sets:
            return False  # nothing to show yet; loaded when sets are loaded
        label, device = self.modelCombo.currentText, self.device()
        cache = getattr(slicer, "_imageMaskingModels", None)
        if cache is None:
            cache = slicer._imageMaskingModels = {}
        key = (label, device)
        if key not in cache:
            with slicer.util.tryWithErrorDisplay("Could not load SAM 2.", waitCursor=True):
                if not self.logic.ensureDependencies():
                    return False
                if self.deviceCombo.count <= 1:
                    self.fillDevices()
                    device = self.device()
                    key = (label, device)
                ckpt = self.logic.ensureCheckpoint(label)
                slicer.util.showStatusMessage(f"Loading {label} ...")
                try:
                    cache.clear()  # keep one model in GPU memory
                    cache[key] = (engine.SeedPredictor(label, ckpt, device), ckpt)
                finally:
                    # the status bar keeps a message until it is replaced, also when loading fails
                    slicer.util.showStatusMessage("")
        if key not in cache:
            return False
        predictor, ckpt = cache[key]
        if predictor is not self.seedPredictor:
            self.seedPredictor, self.loadedModel = predictor, (label, ckpt)
            predictor.key = None  # re-encode the image shown
            if self.curSet and self.showing == "image":
                self.showImage(self.curSet, self.curFile)
        self.updateControls()
        return True

    # ------------------------------------------------------------------- sets
    def stateDir(self):
        return os.path.join(self.outputDir.directory, engine.STATE_DIR)

    def seedsFile(self):
        return os.path.join(self.stateDir(), "seeds.json")

    def onLoadSets(self):
        inp, out = self.inputDir.directory, self.outputDir.directory
        if not os.path.isdir(inp):
            slicer.util.errorDisplay("The image sets folder does not exist.")
            return
        if os.path.abspath(inp) == os.path.abspath(out):
            slicer.util.errorDisplay("Output must be a different folder than the image sets.")
            return
        os.makedirs(out, exist_ok=True)
        slicer.app.settings().setValue("ImageMasking/input", inp)
        slicer.app.settings().setValue("ImageMasking/output", out)
        found = engine.discover_sets(inp, exclude=[out])
        if not found:
            slicer.util.errorDisplay("No images found in this folder or its sub-folders.")
            return
        saved = {}
        if os.path.isfile(self.seedsFile()):
            with open(self.seedsFile()) as f:
                saved = json.load(f)
        self.sets = {}
        for name, folder in found.items():
            files = engine.list_images(folder)
            seeds = {}
            for fn, s in saved.get(name, {}).items():
                mp = os.path.join(self.stateDir(), s["mask"])
                if fn in files and os.path.isfile(mp):
                    seeds[fn] = dict(s, maskPath=mp)
            self.sets[name] = {"folder": folder, "files": files, "seeds": seeds}
        self.curSet = self.curFile = None  # nothing of the previous folder may stay on screen
        self.flaggedButton.blockSignals(True)
        self.flaggedButton.checked = False  # a filter set for the previous folder does not carry over
        self.flaggedButton.blockSignals(False)
        self.restoreMarkerChoice()
        self.loadReports()
        self.refreshSetTable()
        self.setTable.blockSignals(True)
        self.setTable.selectRow(0)
        self.setTable.blockSignals(False)
        self.onSetSelected()  # always redraw, even if row 0 was already selected
        if self.process is None:   # keep the messages of a run that is still going
            self.logText.clear()   # nothing of the previous folder may stay in the log either
        self.log(f"{len(self.sets)} sets in {inp}")
        self.ensureModel()

    def restoreMarkerChoice(self):
        """Show the marker target this output folder was last run with, so that opening a
        finished folder does not ask for it to be masked again. A new folder gets the first entry."""
        choice = None
        try:
            jobPath = os.path.join(self.stateDir(), "job.json")
            if os.path.isfile(jobPath):
                with open(jobPath) as f:
                    o = json.load(f).get("options", {})
                choice = (o.get("marker_target"), o.get("aruco_dict"))
            else:
                for name in self.sets:
                    m = markerring.read_markers(os.path.join(self.outputDir.directory, name, engine.MARKERS_FILE))
                    if m:
                        choice = ((m.get("target") or {}).get("name"), m.get("dictionary"))
                        break
        except (OSError, ValueError):
            choice = None
        index = 0
        if choice:
            target, dictionary = choice
            found = self.arucoCombo.findData(target) if target else self.arucoCombo.findText(dictionary or "")
            index = found if found >= 0 else 0
        self.arucoCombo.blockSignals(True)
        self.arucoCombo.setCurrentIndex(index)
        self.arucoCombo.blockSignals(False)

    def saveSeeds(self):
        os.makedirs(self.stateDir(), exist_ok=True)
        data = {name: {fn: {k: v for k, v in s.items() if k != "maskPath"} for fn, s in st["seeds"].items()}
                for name, st in self.sets.items()}
        with open(self.seedsFile(), "w") as f:
            json.dump(data, f, indent=1)

    def loadReports(self):
        self.reports = {}
        for name in self.sets:
            rp = os.path.join(self.outputDir.directory, name, engine.REPORT_FILE)
            if os.path.isfile(rp):
                try:
                    with open(rp) as f:
                        self.reports[name] = {r["file"]: r for r in json.load(f)["frames"]}
                except (OSError, ValueError, KeyError):
                    continue

    def flaggedOpen(self, name):
        """Flagged images of a set, in file order."""
        rep = self.reports.get(name, {})
        return [fn for fn in self.sets[name]["files"] if rep.get(fn, {}).get("flags")]

    def options(self):
        label = self.loadedModel[0] if self.loadedModel else self.modelCombo.currentText
        ckpt = self.logic.checkpointPath(label)  # where it is kept now, not where it was when loaded
        target = self.arucoCombo.currentData or None
        dictionary = engine.marker_dictionary({"marker_target": target, "aruco_dict": self.arucoCombo.currentText})
        return {
            "model": label, "checkpoint": ckpt, "device": self.device(),
            "ordering": self.orderCombo.currentData, "overlap": self.overlapSpin.value,
            "chunk_size": self.chunkSpin.value,
            "aruco_dict": dictionary, "marker_target": target, "marker_pad": 0.25,
            "save_masked": self.saveMaskedCheck.checked, "jpeg_quality": self.qualitySpin.value,
            "force": self.forceCheck.checked, "state_dir": self.stateDir(),
        }

    def setSpec(self, name, options):
        st = self.sets[name]
        spec = {"name": name, "folder": st["folder"], "files": st["files"],
                "out": os.path.join(self.outputDir.directory, name),
                "seeds": [{"file": fn, "mask": s["maskPath"]} for fn, s in sorted(st["seeds"].items())]}
        spec["signature"] = engine.set_signature(spec, options) if spec["seeds"] else None
        return spec

    def setState(self, name, options):
        """(status text, color, needs run, only its markers need reading, markers text, markers tooltip)."""
        st = self.sets[name]
        spec = self.setSpec(name, options)
        saved, current = engine.markers_state(spec, options)
        if saved is None:
            mtext, mtip = "\u2014", ""
        elif not current:
            mtext, mtip = "to be read again", ""
        else:
            target = saved.get("target") or {}
            mtext = markerring.summary(saved)
            mtip = "\n".join(target.get("warnings", []) + ([target["reason"]] if target.get("reason") else []))
        if not st["seeds"]:
            return "needs a seed", qt.QColor(255, 225, 225), False, False, mtext, mtip
        done = engine.read_done(spec["out"])
        if done and done.get("signature") == spec["signature"]:
            k = len(self.flaggedOpen(name))
            text, color = (f"done \u00b7 {k} flagged", qt.QColor(255, 240, 200)) if k else ("done", qt.QColor(215, 245, 215))
            if options["force"]:
                return text, color, True, False, mtext, mtip
            # the masks are up to date; only the markers may have to be read (again)
            return text, color, not current, not current, mtext, mtip
        return ("re-run needed" if done else "ready"), qt.QColor(225, 235, 255), True, False, mtext, mtip

    SET_ROWS_SHOWN = (3, 8)  # the table is as tall as its sets, within these; more sets scroll

    def fitSetTable(self):
        table = self.setTable
        least, most = self.SET_ROWS_SHOWN
        rows = min(max(table.rowCount, least), most)
        table.setFixedHeight(table.horizontalHeader().sizeHint.height()
                             + rows * table.verticalHeader().defaultSectionSize + 2 * table.frameWidth)

    def refreshSetTable(self):
        if not self.sets:
            return
        options = self.options()
        self.setTable.blockSignals(True)
        self.setTable.setRowCount(len(self.sets))
        self.toRun = []
        self.markersOnly = set()  # sets of toRun whose masks are up to date
        for r, (name, st) in enumerate(self.sets.items()):
            status, color, run, markersOnly, markersText, markersTip = self.setState(name, options)
            if run:
                self.toRun.append(name)
                if markersOnly:
                    self.markersOnly.add(name)
            seedNums = ", ".join(str(st["files"].index(fn) + 1) for fn in sorted(st["seeds"])) or "\u2014"
            for c, text in enumerate([name, str(len(st["files"])), seedNums, status, markersText]):
                it = qt.QTableWidgetItem(text)
                it.setBackground(qt.QBrush(color))
                if c == 4:
                    it.setToolTip(markersTip)
                self.setTable.setItem(r, c, it)
            if name == self.curSet:
                self.setTable.selectRow(r)
        self.setTable.blockSignals(False)
        self.fitSetTable()
        toMask = [s for s in self.toRun if s not in self.markersOnly]
        n, k = len(toMask), len(self.markersOnly)
        rerun = any(engine.read_done(os.path.join(self.outputDir.directory, s)) for s in toMask)
        if n:
            self.runButton.text = (f"{'Re-run' if rerun else 'Run'} {n} set{'s' if n != 1 else ''}"
                                   + (f", read markers of {k} more" if k else ""))
        elif k:
            self.runButton.text = f"Read markers of {k} set{'s' if k != 1 else ''}"
        else:
            self.runButton.text = "Nothing to run"
        self.updateControls()

    # ------------------------------------------------------------- navigation
    def onSetSelected(self):
        rows = self.setTable.selectionModel().selectedRows()
        if not rows:
            return
        name = list(self.sets)[rows[0].row()]
        st = self.sets[name]
        flagged = self.flaggedOpen(name)
        if self.flaggedButton.checked and flagged:
            fn = flagged[0]
        elif st["seeds"]:
            fn = sorted(st["seeds"])[0]
        else:
            fn = st["files"][0]
        self.showImage(name, fn)

    def onFrameSpin(self, value):
        if self.loadingPoints or not self.curSet:
            return
        files = self.sets[self.curSet]["files"]
        fn = files[min(max(value, 1), len(files)) - 1]
        if fn != self.curFile:
            self.showImage(self.curSet, fn)

    def step(self, d):
        if not self.curSet:
            return
        files = self.sets[self.curSet]["files"]
        i = files.index(self.curFile) if self.curFile in files else 0
        idx = [files.index(fn) for fn in self.flaggedOpen(self.curSet)] if self.flaggedButton.checked else []
        if idx:
            nxt = [k for k in idx if (k > i if d > 0 else k < i)]
            nxt.sort(reverse=d < 0)  # nearest first
            i = nxt[min(abs(d), len(nxt)) - 1] if nxt else (idx[0] if d > 0 else idx[-1])
        else:
            i = (i + d) % len(files)
        self.showImage(self.curSet, files[i])

    def onFlaggedToggled(self, on):
        if on and self.curSet and self.curFile not in self.flaggedOpen(self.curSet):
            self.step(1)
        self.updateControls()

    # ---------------------------------------------------------------- image
    def detectWorkMarkers(self):
        """Marker areas of the shown image, found the way a run finds them (same detector, same
        colour channel once the set's markers have been read)."""
        try:
            o = self.options()
            saved = markerring.read_markers(os.path.join(self.outputDir.directory, self.curSet, engine.MARKERS_FILE))
            channel = saved.get("channel") if saved and saved.get("dictionary") == o["aruco_dict"] else None
            masker = engine.MarkerMasker(o["aruco_dict"], o["marker_pad"], target=o["marker_target"], channel=channel)
            mm, _, n = masker.marker_mask(self.work, full_width=self.fullShape[1])
            return mm if n else None
        except Exception as e:
            logging.debug(f"ImageMasking: marker preview failed: {e}")
            return None

    def readMask(self, path):
        import cv2
        m = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if m is None:
            return None
        return cv2.resize(m, (self.work.shape[1], self.work.shape[0]), interpolation=cv2.INTER_AREA) > 127

    def showImage(self, name, fn):
        self.previewTimer.stop()  # a pending preview must not run against the next image
        st = self.sets[name]
        self.showing = None
        with slicer.util.WaitCursor():
            work, fullShape = engine.load_work_image(os.path.join(st["folder"], fn))
            self.work, self.fullShape, self.workKey = work, fullShape, (name, fn)
            self.curSet, self.curFile, self.showing = name, fn, "image"
            self.workMarkers = self.detectWorkMarkers()
            self.curLogits = None
            seed = st["seeds"].get(fn)
            mask = None
            if seed is not None:
                mask = self.readMask(seed["maskPath"])
            else:
                out = os.path.join(self.outputDir.directory, name, engine.mask_name(fn))
                if os.path.isfile(out):
                    mask = self.readMask(out)
            self.display(self.work, mask, self.workMarkers)
            pts = seed or {"include": [], "exclude": []}
            self.setNodePoints(self.includeNode, pts["include"])
            self.setNodePoints(self.excludeNode, pts["exclude"])
            self.pointStack = []
            self.dirty = False
            if self.seedPredictor is not None:
                self.seedPredictor.set_image(self.workKey, self.work, self.fullShape)
        self.loadingPoints = True
        self.frameSpin.maximum = len(st["files"])
        self.frameSpin.value = st["files"].index(fn) + 1
        self.loadingPoints = False
        self.updateControls()

    def imageStateText(self):
        if self.showing != "image" or not self.curSet:
            return ""
        st = self.sets[self.curSet]
        fn = self.curFile
        n = len(st["files"])
        pos = f"{st['files'].index(fn) + 1}/{n}  {fn}"
        if self.dirty:
            state = "new points, not saved" if self.curLogits is not None else "no points"
        elif fn in st["seeds"]:
            state = "seed"
        else:
            row = self.reports.get(self.curSet, {}).get(fn)
            if row is None:
                state = "not masked yet"
            elif row.get("flags"):
                state = "masked \u00b7 flagged: " + ", ".join(FLAG_TEXT.get(x, x) for x in row["flags"])
            else:
                state = "masked"
        return f"{pos}  \u2014  {state}"

    def updateControls(self):
        image = self.showing == "image" and self.curSet is not None
        model = self.seedPredictor is not None
        self.loadSetsButton.enabled = True
        for w in (self.jumpBackButton, self.prevButton, self.frameSpin, self.nextButton, self.jumpForwardButton):
            w.enabled = image
        nflag = sum(len(self.flaggedOpen(n)) for n in self.sets) if self.sets else 0
        ncur = len(self.flaggedOpen(self.curSet)) if image else 0
        if image and self.flaggedButton.checked and not ncur:
            # nothing flagged in this set (all fixed, or another set or folder was opened): with the
            # filter left on, the arrows would have no image to go to
            self.flaggedButton.blockSignals(True)
            self.flaggedButton.checked = False
            self.flaggedButton.blockSignals(False)
        self.flaggedButton.enabled = ncur > 0 if image else nflag > 0 or self.flaggedButton.checked
        self.flaggedButton.text = f"Show only flagged ({ncur})" if image else "Show only flagged"
        for b in (self.includeButton, self.excludeButton, self.undoButton, self.clearButton):
            b.enabled = image and model
        seed = self.sets[self.curSet]["seeds"].get(self.curFile) if image else None
        self.acceptButton.enabled = image and model and self.dirty and self.curLogits is not None
        masked = bool(image and self.reports.get(self.curSet, {}).get(self.curFile))
        self.acceptButton.text = "Save fix" if masked and seed is None else "Use as seed"
        self.runButton.enabled = (model and self.process is None and bool(getattr(self, "toRun", [])))
        self.runButton.setStyleSheet("font-weight: bold;" + (" background-color: #2e7d32; color: white;"
                                                             if self.runButton.enabled else ""))
        self.imageState.text = self.imageStateText()

    # ----------------------------------------------------------------- points
    def onToolToggled(self, button, on):
        """Placement is on only while one of the two tool buttons is down."""
        if on:
            other = self.excludeButton if button is self.includeButton else self.includeButton
            other.blockSignals(True)
            other.checked = False
            other.blockSignals(False)
            node = self.includeNode if button is self.includeButton else self.excludeNode
            sel = slicer.app.applicationLogic().GetSelectionNode()
            sel.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
            sel.SetActivePlaceNodeID(node.GetID())
            inter = slicer.app.applicationLogic().GetInteractionNode()
            self.switchingMode = True  # our own mode change: keep the button down
            try:
                inter.SetPlaceModePersistence(1)
                inter.SetCurrentInteractionMode(inter.Place)
            finally:
                self.switchingMode = False
        elif not (self.includeButton.checked or self.excludeButton.checked):
            self.stopPlacing()

    def stopPlacing(self):
        inter = slicer.app.applicationLogic().GetInteractionNode()
        if inter.GetCurrentInteractionMode() == inter.Place:
            inter.SetPlaceModePersistence(0)
            inter.SetCurrentInteractionMode(inter.ViewTransform)
        self.releaseToolButtons()

    def releaseToolButtons(self):
        for b in (self.includeButton, self.excludeButton):
            b.blockSignals(True)
            b.checked = False
            b.blockSignals(False)

    def onInteractionModeChanged(self, caller, event):
        # right-click or Esc in the view ends placement: release the button too
        if not getattr(self, "switchingMode", False) and caller.GetCurrentInteractionMode() != caller.Place:
            self.releaseToolButtons()

    def onPointsModified(self, caller, event):
        if self.loadingPoints or self.showing != "image":
            return
        if event == slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent:
            self.pointStack.append(caller)
        self.dirty = True
        self.previewTimer.start()

    def onUndoPoint(self):
        while self.pointStack:
            node = self.pointStack.pop()
            n = node.GetNumberOfControlPoints()
            if n:
                idx = n - 1
                if node.GetNthControlPointPositionStatus(idx) != slicer.vtkMRMLMarkupsNode.PositionDefined and n > 1:
                    idx = n - 2
                node.RemoveNthControlPoint(idx)
                return

    def onClearPoints(self):
        """Clear this image: its points, its preview and, if it is a seed, the seed."""
        self.previewTimer.stop()
        st = self.sets[self.curSet]
        seed = st["seeds"].pop(self.curFile, None)
        if seed is not None:
            if os.path.isfile(seed["maskPath"]):
                os.remove(seed["maskPath"])
            self.saveSeeds()
            self.refreshSetTable()
        self.dirty = False
        self.showImage(self.curSet, self.curFile)  # redraw: run result if there is one, else nothing

    def updatePreview(self):
        if self.showing != "image" or self.seedPredictor is None or self.work is None:
            return
        if self.workKey != (self.curSet, self.curFile):
            return
        inc, exc = self.nodePoints(self.includeNode), self.nodePoints(self.excludeNode)
        self.seedPredictor.set_image(self.workKey, self.work, self.fullShape)
        self.curLogits = self.seedPredictor.predict(inc, exc) if inc else None
        mask = self.curLogits > 0 if self.curLogits is not None else np.zeros(self.work.shape[:2], bool)
        if mask.shape != self.work.shape[:2]:
            import cv2
            mask = cv2.resize(mask.astype(np.uint8), (self.work.shape[1], self.work.shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
        self.curPreviewMask = mask
        self.displayMask(mask)
        self.updateControls()

    def onAcceptSeed(self):
        import cv2
        self.previewTimer.stop()
        self.updatePreview()  # from the points as they are now, on the image shown now
        if self.curLogits is None:
            return
        sp = self.seedPredictor
        if sp.key != self.workKey or tuple(sp.full_shape) != tuple(self.fullShape):
            slicer.util.errorDisplay("Internal error: preview and image do not match. Seed not saved.")
            return
        inc, exc = self.nodePoints(self.includeNode), self.nodePoints(self.excludeNode)
        full = sp.full_mask(self.curLogits)
        os.makedirs(os.path.join(self.stateDir(), "seeds"), exist_ok=True)
        rel = os.path.join("seeds", f"{self.curSet}__{os.path.splitext(self.curFile)[0]}.png")
        path = os.path.join(self.stateDir(), rel)
        cv2.imwrite(path, full.astype(np.uint8) * 255)
        st = self.sets[self.curSet]
        st["seeds"][self.curFile] = {"include": inc, "exclude": exc, "mask": rel, "maskPath": path,
                                     "accepted": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.dirty = False
        self.saveSeeds()
        self.refreshSetTable()

    # -------------------------------------------------------------------- run
    def log(self, msg):
        self.logText.appendPlainText(msg)
        logging.info(f"ImageMasking: {msg}")

    def onRun(self):
        if self.process is not None:
            return
        self.previewTimer.stop()
        options = self.options()
        names = list(getattr(self, "toRun", []))
        if not names:
            return
        unseeded = [n for n, s in self.sets.items() if not s["seeds"]]
        if unseeded and not slicer.util.confirmOkCancelDisplay(
                "No seed, skipped: " + ", ".join(unseeded), "Run"):
            return
        markersOnly = set(getattr(self, "markersOnly", ()))
        if any(n not in markersOnly for n in names):
            # The model in memory serves the seeds; a run reads the file. It may be gone since the
            # model was loaded, so it is checked (and fetched again) before every run.
            try:
                with slicer.util.tryWithErrorDisplay("The SAM 2 model file is missing and could not be downloaded.",
                                                     waitCursor=True):
                    options["checkpoint"] = self.logic.ensureCheckpoint(options["model"])
            except Exception:
                return
        specs = [dict(self.setSpec(n, options), markers_only=n in markersOnly) for n in names]
        os.makedirs(self.stateDir(), exist_ok=True)
        self.jobPath = os.path.join(self.stateDir(), "job.json")
        with open(self.jobPath, "w") as f:
            json.dump({"options": dict(options, force=True), "sets": specs}, f, indent=1)
        if os.path.exists(self.jobPath + ".stop"):
            os.remove(self.jobPath + ".stop")
        self.runInfo = {"total": sum(len(s["files"]) for s in specs if not s["markers_only"]), "doneBefore": 0,
                        "cur": None, "curTotal": 0, "t0": time.time()}
        self.finishedProcess = None  # safe to release the previous run's process now
        self.stdoutBuffer = ""
        self.process = qt.QProcess()
        self.process.setProcessChannelMode(qt.QProcess.SeparateChannels)
        self.process.readyReadStandardOutput.connect(self.onWorkerStdout)
        self.process.readyReadStandardError.connect(self.onWorkerStderr)
        self.process.finished.connect(self.onWorkerFinished)
        toMask = [n for n in names if n not in markersOnly]
        if toMask:
            self.log(f"Run: {', '.join(toMask)} ({self.runInfo['total']} images)")
        if markersOnly:
            self.log(f"Read markers: {', '.join(n for n in names if n in markersOnly)}")
        self.progressBar.setVisible(True)
        self.progressBar.setRange(0, max(1, self.runInfo["total"]))
        self.progressBar.setValue(0)
        self.progressBar.setFormat("Reading markers ...")
        self.stopButton.enabled = True
        self.updateControls()
        self.process.start(sys.executable, [os.path.join(MODULE_DIR, "ImageMaskingLib", "worker.py"), self.jobPath])

    @staticmethod
    def _qbytes(qba):
        data = qba.data()  # PythonQt: QByteArray -> bytes
        return data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)

    def onWorkerStdout(self):
        if self.process is None:
            return
        self.stdoutBuffer += self._qbytes(self.process.readAllStandardOutput())
        while "\n" in self.stdoutBuffer:
            line, self.stdoutBuffer = self.stdoutBuffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                logging.debug(f"ImageMasking worker: {line}")
                continue
            self.onWorkerEvent(ev)

    def onWorkerStderr(self):
        if self.process is None:
            return
        for line in self._qbytes(self.process.readAllStandardError()).splitlines():
            logging.debug(f"ImageMasking worker: {line}")

    def onWorkerEvent(self, ev):
        t = ev.get("type")
        ri = self.runInfo
        if t == "set_start":
            ri["cur"], ri["curTotal"] = ev["set"], ev["images"]
        elif t == "markers_start":
            self.progressBar.setFormat(f"Reading markers: {ev['set']} ...")
        elif t == "markers":
            # A set without scale markers is normal (a camera level with the turntable sees no
            # flat marker), so it is reported like any other result; the reason is added only
            # when the target was seen but cannot be used.
            self.log(f"{ev['set']}: {ev['summary']}"
                     + (f" \u2014 {ev['reason']}" if ev.get("reason") and ev.get("seen") else ""))
            for w in ev.get("warnings", []):
                self.log(f"    {w}")
            self.refreshSetTable()
        elif t == "markers_error":
            self.log(f"{ev['set']}: markers could not be read: {ev['message']}")
            logging.error(ev.get("trace", ""))
        elif t == "log" and str(ev.get("message", "")).startswith("Loading "):
            self.progressBar.setFormat("Loading model ...")
        elif t == "progress":
            done = ri["doneBefore"] + ev["done"]
            self.progressBar.setValue(done)
            el = time.time() - ri["t0"]
            rem = el / max(done, 1) * (ri["total"] - done)
            self.progressBar.setFormat(f"{ev['set']}  {ev['done']}/{ev['total']}   \u00b7   "
                                       f"{done}/{ri['total']}   \u00b7   ~{rem / 60:.1f} min left")
        elif t == "set_done":
            ri["doneBefore"] += ri["curTotal"]
            self.log(f"{ev['set']}: {ev['seconds']:.0f} s, {ev['flagged']} flagged"
                     + (f", {ev['errors']} errors" if ev.get("errors") else ""))
            self.loadReports()
            self.refreshSetTable()
        elif t == "set_error":
            ri["doneBefore"] += ri["curTotal"]
            self.log(f"{ev['set']}: failed: {ev['message']}")
            logging.error(ev.get("trace", ""))
        elif t == "stopped":
            self.log("Stopped.")
        elif t == "fatal":
            self.log(f"Run failed: {ev['message']}")
            logging.error(ev.get("trace", ""))

    def onWorkerFinished(self, *args):
        self.onWorkerStdout()
        code = self.process.exitCode()
        if code != 0:
            self.log(f"Worker exited with code {code} (see application log).")
        # keep the QProcess alive: deleting it inside its own 'finished' signal crashes Slicer
        self.finishedProcess = self.process
        self.process = None
        self.progressBar.setVisible(False)
        self.stopButton.enabled = False
        self.loadReports()
        self.refreshSetTable()
        if self.curSet and self.showing == "image" and not self.dirty:  # never drop unsaved points
            self.showImage(self.curSet, self.curFile)
        else:
            self.updateControls()

    def onStop(self):
        if self.process is None:
            return
        open(self.jobPath + ".stop", "w").close()
        self.stopButton.enabled = False
        qt.QTimer.singleShot(60000, lambda: self.process.kill() if self.process is not None else None)


# -----------------------------------------------------------------------------
class ImageMaskingLogic(ScriptedLoadableModuleLogic):

    SAM2_ARCHIVE = "https://github.com/facebookresearch/sam2/archive/refs/heads/main.zip"

    @staticmethod
    def installedVersions():
        """{distribution name: version} of every Python package installed for Slicer."""
        import importlib.metadata as metadata
        versions = {}
        for dist in metadata.distributions():
            name = dist.metadata["Name"] if dist.metadata else None
            if name:
                versions[name] = dist.version
        return versions

    @classmethod
    def replacedInUse(cls, before):
        """Packages an install replaced with another version while this session has them loaded:
        [(name, version before, version now)]. The session keeps the old code in memory and finds
        the new files on disk, so nothing that imports such a package afterwards can be relied on
        (a first install of SAM 2 replaces numpy this way)."""
        import importlib.metadata as metadata
        after = cls.installedVersions()
        changed = {name: (old, after[name]) for name, old in before.items()
                   if name in after and after[name] != old}
        if not changed:
            return []
        modules = {name: [name.replace("-", "_")] for name in changed}
        try:
            for module, names in metadata.packages_distributions().items():
                for name in names:
                    if name in changed:
                        modules[name].append(module)
        except AttributeError:  # Python older than 3.10
            pass
        return sorted((name, old, new) for name, (old, new) in changed.items()
                      if any(m in sys.modules for m in modules[name]))

    @staticmethod
    def askRestart():
        """True if this session cannot load SAM 2 until Slicer restarts (the user has been asked)."""
        replaced = getattr(slicer, "_imageMaskingReplaced", None)  # survives a module reload
        if not replaced:
            return False
        changes = ", ".join(f"{name} {old} to {new}" for name, old, new in replaced)
        if slicer.util.confirmOkCancelDisplay(
                f"Slicer has to restart before SAM 2 can load: the install updated packages that are "
                f"in use ({changes}).\n\nRestart now?", "Restart Slicer"):
            slicer.util.restart()
        return True

    def ensureDependencies(self):
        if self.askRestart():
            return False
        before = self.installedVersions()
        try:
            import torch  # noqa: F401
        except ImportError:
            try:
                import PyTorchUtils
                torch = PyTorchUtils.PyTorchUtilsLogic().installTorch(askConfirmation=True)
                if torch is None:
                    return False
            except ImportError:
                slicer.util.errorDisplay("ImageMasking needs the PyTorch extension (Extensions Manager).")
                return False
        try:
            import cv2  # noqa: F401
            import sam2  # noqa: F401
            import hydra  # noqa: F401
            import iopath  # noqa: F401
            missing = False
        except ImportError:
            missing = True
        if missing:
            if not slicer.util.confirmOkCancelDisplay("Install SAM 2 (and hydra-core, iopath)? Needs a network "
                                                      "connection.", "Install Python packages"):
                return False
            try:
                import cv2  # noqa: F401
            except ImportError:
                slicer.util.pip_install("opencv-contrib-python")
            slicer.util.pip_install("hydra-core>=1.3.2 iopath>=0.1.10")
            # without its optional CUDA extension, and without dependencies so pip keeps the PyTorch extension's torch
            os.environ["SAM2_BUILD_CUDA"] = "0"
            try:
                slicer.util.pip_install(f"--no-deps --no-build-isolation {self.SAM2_ARCHIVE}")
            except Exception:
                slicer.util.pip_install(f"--no-deps {self.SAM2_ARCHIVE}")
            import importlib
            importlib.invalidate_caches()
        # An install that replaced a package this session has loaded (numpy, on a first install)
        # leaves the session unable to import SAM 2: restart instead of failing in the import.
        replaced = self.replacedInUse(before)
        if replaced:
            slicer._imageMaskingReplaced = replaced
            self.askRestart()
            return False
        if missing:
            import sam2  # noqa: F401
        return True

    def checkpointDir(self):
        """Where the SAM 2 model files are kept: with the module, as PhotoMasking keeps its weights.
        Not Slicer's cache folder: every Slicer that starts, also a second window, trims that
        folder to its size limit, and the models are larger than the limit."""
        return os.path.join(MODULE_DIR, "Resources", "Models")

    def checkpointPath(self, label):
        return os.path.join(self.checkpointDir(), engine.SAM2_MODELS[label][0])

    def ensureCheckpoint(self, label):
        """The model file of `label`; downloaded if it is not there. Raises if that fails."""
        path = self.checkpointPath(label)

        def present():
            return os.path.isfile(path) and os.path.getsize(path) >= 1_000_000

        if present():
            return path
        fn = os.path.basename(path)
        os.makedirs(self.checkpointDir(), exist_ok=True)
        # Under a name of its own first: another Slicer window may be downloading the same model,
        # and a run must never read a file that is still being written.
        part = f"{path}.{os.getpid()}.part"
        slicer.util.showStatusMessage(f"Downloading {fn} ...")
        slicer.app.processEvents()
        if present():  # fetched by something that was waiting to run in this window
            slicer.util.showStatusMessage("")
            return path
        try:
            if os.path.exists(part):
                os.remove(part)
            if not slicer.util.downloadFile(engine.SAM2_URL + fn, part) or os.path.getsize(part) < 1_000_000:
                raise RuntimeError(f"{fn} could not be downloaded.")
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)
            slicer.util.showStatusMessage("")
        return path


# -----------------------------------------------------------------------------
class ImageMaskingTest(ScriptedLoadableModuleTest):
    def runTest(self):
        slicer.mrmlScene.Clear()
        self.test_plan_segments()
        self.test_ring_geometry()
        self.test_layout_file()
        self.test_one_scale_set()

    def test_layout_file(self):
        """gcp_coord.txt: written from a target's layout, removed only when it is outdated."""
        import tempfile
        known = {"target": {"layout": {"20": [-26.25, -101.15, 10.0], "0": [0.0, 90.0, 0.0]}}}
        none = {"target": {"layout": {}}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, engine.LAYOUT_FILE)
            self.assertTrue(markerring.write_layout(path, known))
            with open(path) as f:
                self.assertEqual(f.read(), "0 0.0000 90.0000 0.0000\n20 -26.2500 -101.1500 10.0000\n")
            self.assertFalse(markerring.write_layout(path, none, {}))      # not known to be ours: kept
            self.assertTrue(os.path.isfile(path))
            self.assertFalse(markerring.write_layout(path, none, known))   # outdated: removed
            self.assertFalse(os.path.isfile(path))

    def test_one_scale_set(self):
        """Only one pose may supply ground control points."""
        import tempfile
        def markers(status):
            return {"target": {"status": status, "layout": {} if status == "none" else {"0": [0.0, 90.0, 0.0]}}}
        with tempfile.TemporaryDirectory() as d:
            def run(**sets):
                for name, status in sets.items():
                    os.makedirs(os.path.join(d, name), exist_ok=True)
                    markerring.write_markers(os.path.join(d, name, engine.MARKERS_FILE), markers(status))
                chosen = engine.choose_scale_set(d)
                return chosen, [n for n in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, n, engine.LAYOUT_FILE))]
            self.assertEqual(run(a="none", b="flat_only"), (("b", []), ["b"]))
            self.assertEqual(run(c="ready", d="ready"), (("c", ["b", "d"]), ["c"]))  # moves to the better set

    def test_ring_geometry(self):
        """The turntable ring's design as markerring reads it (no photos needed)."""
        ring = engine.marker_target("turntable_ring")
        self.assertEqual(len(ring.flat), 16)
        self.assertEqual(sorted(ring.partner.items()), [(20, 50), (21, 51), (22, 52), (23, 53), (24, 54)])
        # 12 holes x 2 facings per stick side; a turned stick sits 2 x tang offset (1 mm) further out
        self.assertEqual({len(s) for s in ring.seats.values()}, {24})
        normal = next(s for s in ring.seats[20] if s[0] == "O1" and not s[1])
        turned = next(s for s in ring.seats[20] if s[0] == "O1" and s[1])
        back = next(s for s in ring.seats[50] if s[0] == "O1" and not s[1])
        self.assertAlmostEqual(float(np.linalg.norm(normal[2][:2])) + 1.0, float(np.linalg.norm(turned[2][:2])), 1)
        self.assertAlmostEqual(float(normal[3] @ turned[3]), -1.0, 6)       # turned: the front faces the other way
        self.assertAlmostEqual(float(np.linalg.norm(normal[2] - back[2])), 2.0, 6)  # two sides, one stick thickness apart
        self.assertAlmostEqual(markerring._span_deg([0, 90, 180]), 180.0, 6)

    def test_plan_segments(self):
        owner, segs = engine.plan_segments(10, [2, 7], loop=False, overlap=1)
        self.assertEqual(segs, [((0, 1), [2, 3, 4, 5]), ((0, -1), [2, 1, 0]),
                                ((1, 1), [7, 8, 9]), ((1, -1), [7, 6, 5, 4])])
        owner, segs = engine.plan_segments(180, [0], loop=True, overlap=4)
        self.assertEqual({x for _, s in segs for x in s}, set(range(180)))
        self.delayDisplay("plan_segments ok")
