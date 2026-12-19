"""
Rendering of the Workflow manager tab.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
                               QGroupBox, QLabel, QPlainTextEdit, QSplitter,
                               QTableWidget, QHeaderView, QAbstractItemView,
                               QProgressBar, QListWidget, QStackedWidget,
                               QTabWidget, QCheckBox, QSpinBox,
                               QTableWidgetItem, QStyledItemDelegate,
                               QComboBox, QSizePolicy, QLineEdit)

import algotomgui.lib.utilities as util
import algotomgui.lib.job_core as jcore
from algotomgui.lib.rendering import (BaseTab, SliderRow,
                                            EqualWidthTabBar)
from algotomgui.lib.recon_rendering import (LABEL_W, SampleButton,
                                                  make_pair, make_row)

JOB_COLUMNS = ("ID", "Name", "Workflow", "Input dataset", "Output",
               "Target", "Status", "Progress", "Elapsed", "Job ID")
COL_ID, COL_NAME, COL_WORKFLOW, COL_DATA, COL_OUTPUT, \
    COL_TARGET, COL_STATUS, COL_PROGRESS, COL_ELAPSED, COL_JOB_ID = \
    range(len(JOB_COLUMNS))
STATUS_SYMBOLS = {jcore.DRAFT: "\u270e", jcore.QUEUED: "\u25f7",
                  jcore.PENDING: "\u25f7", jcore.RUNNING: "\u25b6",
                  jcore.STOPPING: "\u25a0", jcore.COMPLETED: "\u2714",
                  jcore.FAILED: "\u2716", jcore.CANCELLED: "\u2298"}
STATUS_COLORS = {jcore.COMPLETED: util.COLORS["green"],
                 jcore.FAILED: util.COLORS["red"],
                 jcore.CANCELLED: "#ff7f0e", jcore.STOPPING: "#ff7f0e",
                 jcore.PENDING: "#ff7f0e", jcore.RUNNING: util.COLORS["blue"],
                 jcore.QUEUED: "#7f7f7f", jcore.DRAFT: "#7f7f7f"}
MY_QUEUE_COLUMNS = ("Job ID", "Name", "State", "Time")
USER_COLUMNS = ("User", "Run", "Pend", "CPUs", "GPUs")
TOOL_TEXTS = ("Add job...", "Batch add...", "Remove", "Run selected", "Run all", "Cancel", "Retry",
              "Job list", "Refresh")
# How Add job and Batch add find scans by number
SCAN_RULE_TIP = (
    "Scans are found by number in the scan base folder, for scans saved "
    "with a rule: one .nxs file per scan folder linking its tomography data "
    "and angles (and its flat and dark, if any); a dark-flat scan's .nxs "
    "linking its flat and dark (HDF paths: Data browser, Set rule).")
# Readable names of the main parameters (the others: their keys)
PARAM_LABELS = {
    ("inputs", "data", "path"): "Input dataset",
    ("inputs", "data", "key"): "Dataset key",
    ("inputs", "metadata", "path"): "Angles",
    ("inputs", "metadata", "angle_key"): "Angle key",
    ("inputs", "flat", "path"): "Flat field",
    ("inputs", "flat", "key"): "Flat field key",
    ("inputs", "dark", "path"): "Dark field",
    ("inputs", "dark", "key"): "Dark field key",
    ("datasets",): "Datasets",
    ("output", "base_folder"): "Output base (Data browser, when run)",
    ("output", "format"): "Output format",
    ("scan_type",): "Scan type",
    ("slices", "start"): "Start slice",
    ("slices", "stop"): "Stop slice (-1: last)",
    ("slices", "step"): "Step",
    ("chunk", "size"): "Chunk size",
    ("chunk", "ncore"): "CPU cores (null: all)",
    ("center", "value"): "Center (0: auto)",
    ("centers", "start"): "Centers: start",
    ("centers", "stop"): "Centers: stop",
    ("centers", "step"): "Centers: step",
    ("slice_index",): "Slice index (-1: middle)",
    ("cropping", "left"): "Crop left",
    ("cropping", "right"): "Crop right",
    ("downsampling", "binning"): "Binning",
    ("downsampling", "angle_skip"): "Angle factor",
    ("downsampling", "angle_method"): "Angle downsampling (skip/binning)",
    ("downsampling", "factor"): "Downsampling factor",
    ("ring_removal",): "Ring removal",
    ("reconstruction", "method"): "Reconstruction method",
    ("rescaling", "nbit"): "Data type (bits)",
    ("rescaling", "minmax"): "Global min/max",
    ("reslicing", "axis"): "Reslicing axis (0: none)",
}
HIDDEN_PARAMS = (("workflow",), ("output", "run_folder"))


class LeftElideDelegate(QStyledItemDelegate):
    """Long paths cut on the left: their end (file, scan folder) stays
    visible."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.textElideMode = Qt.ElideLeft


def param_label(path):
    return PARAM_LABELS.get(path) or " \u203a ".join(path)


class ParamTable(QTableWidget):
    """Parameters (nested dictionary) as editable rows: parameter, value.
    Edits change the dictionary in place (values keep their types); emits
    edited(path) or failed(message)."""

    edited = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__(0, 2)
        self.setHorizontalHeaderLabels(("Parameter", "Value"))
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(util.BTN_H - 4)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.setColumnWidth(0, 230)
        self.setWordWrap(False)
        self.params = None
        self.rows = []
        self.editable = False
        self.filling = False
        self.itemChanged.connect(self.on_item_changed)

    def set_params(self, params, editable):
        self.filling = True
        try:
            self.params = params
            self.editable = bool(editable)
            self.rows = [] if params is None else [
                (path, value) for path, value in jcore.flatten_params(params)
                if path not in HIDDEN_PARAMS]
            self.setRowCount(len(self.rows))
            for row, (path, value) in enumerate(self.rows):
                label = QTableWidgetItem(param_label(path))
                label.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                label.setToolTip(".".join(path))
                self.setItem(row, 0, label)
                item = QTableWidgetItem(jcore.param_text(value))
                flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
                if editable:
                    flags |= Qt.ItemIsEditable
                item.setFlags(flags)
                item.setToolTip(jcore.param_text(value))
                self.setItem(row, 1, item)
        finally:
            self.filling = False

    def set_editable(self, editable):
        """Values editable or not (the rows kept)."""
        editable = bool(editable)
        if editable == self.editable:
            return
        self.editable = editable
        if not editable and self.state() == QAbstractItemView.EditingState:
            self.setCurrentItem(None)
        for row in range(self.rowCount()):
            item = self.item(row, 1)
            if item is not None:
                flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
                if editable:
                    flags |= Qt.ItemIsEditable
                item.setFlags(flags)

    def on_item_changed(self, item):
        if self.filling or item.column() != 1 or self.params is None:
            return
        path, old = self.rows[item.row()]
        if not self.editable:
            # An edit committed after the job started
            self.filling = True
            item.setText(jcore.param_text(old))
            self.filling = False
            return
        try:
            value = jcore.parse_param(item.text(), old)
        except ValueError as error:
            self.failed.emit(f"{param_label(path)}: {error}")
            self.filling = True
            item.setText(jcore.param_text(old))
            self.filling = False
            return
        jcore.set_param(self.params, path, value)
        self.rows[item.row()] = (path, value)
        self.filling = True
        item.setText(jcore.param_text(value))
        item.setToolTip(jcore.param_text(value))
        self.filling = False
        self.edited.emit(path)


def small_table(columns, rows, tip):
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setWordWrap(False)
    table.verticalHeader().setDefaultSectionSize(util.BTN_H - 6)
    table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeToContents)
    table.setFixedHeight(rows * (util.BTN_H - 6) + util.BTN_H)
    table.setToolTip(tip)
    return table


class JobManagerUI(BaseTab):
    """Workflow manager: the workflows of the processing tabs applied to many
    datasets, run on this computer or, when connected, on a Slurm
    cluster."""

    def make_group(self, panel, title):
        grid = super().make_group(panel, title)
        grid.setColumnMinimumWidth(0, LABEL_W)
        return grid

    @staticmethod
    def make_combo_values(values, current, suffix=""):
        combo = QComboBox()
        for value in values:
            combo.addItem(f"{value}{suffix}", value)
        combo.setCurrentIndex(max(combo.findData(current), 0))
        return combo

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        layout.setSpacing(util.UI_SPACING_M)
        body = QHBoxLayout()
        body.setSpacing(util.UI_SPACING_L)
        self.build_left_panel(body)
        self.build_right_panel(body)
        layout.addLayout(body, 1)
        self.build_bottom_bar(layout)
        self.unify_widget_heights()

    # Left: settings, workflows, resources
    def build_left_panel(self, layout):
        column = QVBoxLayout()
        panel = self.make_left_panel(column)
        self.build_settings(panel)
        self.build_workflows(panel)
        self.build_custom_scripts(panel)
        self.build_resources(panel)
        panel.addStretch(1)
        layout.addLayout(column, 0)

    def path_row(self, grid, row, label, tip, browse):
        grid.addWidget(self.make_label(label, tip), row, 0)
        edit = self.make_line_edit(tip=tip)
        grid.addWidget(make_row(edit, self.make_button(
            "...", browse, f"Select the {label.lower()}."),
            stretch_last=True), row, 1)
        return edit

    def build_settings(self, panel):
        grid = self.make_group(panel, "Settings")
        # The output base, set in the Data browser (Output base): kept here,
        # not shown
        self.edit_output = QLineEdit(self)
        self.edit_output.hide()
        self.edit_local_python = self.path_row(
            grid, 0, "Local Python",
            "Python interpreter of the runs on this computer (the "
            "processing tabs and the local jobs; needs numpy, h5py and "
            "algotom). Empty: the Python of this application. Type a path "
            "and press Enter, or select it.", self.browse_local_python)
        self.edit_local_python.setPlaceholderText("Python of this app")
        self.edit_host = self.add_entry(
            grid, 1, "Slurm node", "", "Login node of the Slurm cluster (SSH, "
            "port 22).")
        self.edit_user = self.add_entry(grid, 2, "User", "",
                                        "User name on the cluster.")
        self.edit_python = self.path_row(
            grid, 3, "Slurm Python",
            "Python interpreter of the Slurm jobs, on the cluster (needs "
            "numpy, h5py and algotom). Type a path and press Enter, or "
            "select it (e.g. on a file system shared with the cluster).",
            self.browse_python)
        self.btn_connect = SampleButton("Connect", ("Connect",
                                                    "Disconnect"))
        self.btn_connect.setFixedHeight(util.BTN_H)
        self.btn_connect.clicked.connect(
            lambda _c=False: self.toggle_connection())
        self.btn_connect.setToolTip(
            "Connect to the cluster (SSH keys, then the password and Duo "
            "prompts if asked), or disconnect. Not connected: the jobs run "
            "on this computer, one at a time.")
        self.lbl_connection = QLabel("Not connected")
        self.lbl_connection.setToolTip(
            "Not connected: the jobs run on this computer. Connected: they "
            "are submitted to the cluster.")
        tip = ("Resources of each Slurm job (as cluster_runner): CPU or "
               "GPU (one GPU), cores, memory and the time limit (jobs "
               "exceeding it are stopped).")
        self.combo_device = self.make_combo_values(("CPU", "GPU"), "GPU")
        self.combo_cores = self.make_combo_values(jcore.SLURM_CORES, 16)
        self.combo_memory = self.make_combo_values(jcore.SLURM_MEMORY_GB, 32)
        self.combo_hours = self.make_combo_values(range(25), 24)
        self.combo_minutes = self.make_combo_values(range(0, 60, 5), 0)
        for combo in (self.combo_device, self.combo_cores, self.combo_memory,
                      self.combo_hours, self.combo_minutes):
            combo.setToolTip(tip)
        grid.addWidget(self.make_label("Device", tip), 4, 0)
        grid.addWidget(make_pair(self.combo_device, "Cores",
                                 self.combo_cores, tip), 4, 1)
        grid.addWidget(self.make_label("Memory (GB)", tip), 5, 0)
        grid.addWidget(make_pair(self.combo_memory, "Hours",
                                 self.combo_hours, tip), 5, 1)
        grid.addWidget(self.make_label("Minutes", tip), 6, 0)
        grid.addWidget(make_pair(self.combo_minutes), 6, 1)
        # Connection: at the bottom
        grid.addWidget(make_row(self.btn_connect, self.lbl_connection),
                       7, 0, 1, 2)

    def build_workflows(self, panel):
        grid = self.make_group(panel, "Workflow")
        self.workflow_list = QListWidget()
        for workflow in jcore.WORKFLOWS:
            self.workflow_list.addItem(jcore.workflow_title(workflow))
        # As high as its rows (the built-in workflows), no empty space
        rows = sum(self.workflow_list.sizeHintForRow(i)
                   for i in range(self.workflow_list.count()))
        self.workflow_list.setFixedHeight(
            rows + 2 * self.workflow_list.frameWidth() + 2)
        self.workflow_list.setToolTip(
            "The workflows of the processing tabs (each runs as a Python "
            "script). A workflow applies to a single dataset or to multiple "
            "datasets, e.g. by scan number (250-260: the workflow's dataset "
            "with its scan number replaced).\n"
            "Double-click: show and edit its parameters. Add to job (one "
            "dataset) or Batch add (several datasets), also by "
            "right-click.\n"
            "Grey: no parameters yet (Get from tab, or Add to "
            "job list in the tab).")
        self.workflow_list.setContextMenuPolicy(Qt.CustomContextMenu)
        grid.addWidget(self.workflow_list, 0, 0, 1, 2)
        self.btn_get_params, self.btn_edit_params = self.add_buttons(
            grid, 1, [("Get from tab", self.params_from_tab),
                      ("Show/edit", self.edit_workflow)])
        # As the Custom scripts: jobs of the selected workflow
        self.btn_workflow_job, self.btn_workflow_batch = self.add_buttons(
            grid, 2, [("Add to job", lambda: self.add_job_with_workflow(
                          False)),
                      ("Batch add", lambda: self.add_job_with_workflow(
                          True))])
        self.btn_workflow_job.setToolTip(
            "Add a job of the selected workflow on one scan. " + SCAN_RULE_TIP
            + " Other data: set the paths yourself.")
        self.btn_workflow_batch.setToolTip(
            "Add jobs of the selected workflow on several scans, e.g. 74-80, "
            "85 (or a scan list). " + SCAN_RULE_TIP + " Not for arbitrary "
            "files.")
        # Equal halves of the panel (not wider than it)
        for button in (self.btn_get_params, self.btn_edit_params,
                       self.btn_workflow_job, self.btn_workflow_batch):
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            button.setStyleSheet("padding-left: 2px; padding-right: 2px;")
        self.btn_get_params.setToolTip(
            "Set the selected workflow to the current parameters of its "
            "tab (configured on one of the datasets).")
        self.btn_edit_params.setToolTip("Show and edit the parameters of "
                                        "the selected workflow.")

    def build_custom_scripts(self, panel):
        grid = self.make_group(panel, "Custom scripts")
        self.script_list = QListWidget()
        self.script_list.setFixedHeight(4 * (util.BTN_H - 6) + 8)
        self.script_list.setToolTip(
            "Your Python scripts, run as jobs (on this computer or the "
            "cluster, as the workflows). Scripts with argparse arguments "
            "get their values for each job (the script is not changed); "
            "Batch add takes lists of values (several jobs).\n"
            "Double-click: Add to job. Right-click: Edit script (and the "
            "other actions). Hover: the path of the script.")
        self.script_list.setContextMenuPolicy(Qt.CustomContextMenu)
        grid.addWidget(self.script_list, 0, 0, 1, 2)
        buttons = self.add_buttons(grid, 1, [
            ("Add script", self.add_custom_script),
            ("Remove script", self.remove_custom_script)])
        buttons += self.add_buttons(grid, 2, [
            ("Add to job", lambda: self.add_script_jobs(False)),
            ("Batch add", lambda: self.add_script_jobs(True))])
        (self.btn_add_script, self.btn_remove_script, self.btn_script_job,
         self.btn_script_batch) = buttons
        for button in buttons:
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.btn_add_script.setToolTip("Add Python scripts to the list "
                                       "(several can be selected).")
        self.btn_remove_script.setToolTip("Remove the selected script from "
                                          "the list (not the file).")
        self.btn_script_job.setToolTip(
            "Add a job of the selected script: its argparse arguments, "
            "with your values (a script without arguments: shown, and run "
            "as it is).")
        self.btn_script_batch.setToolTip(
            "Add jobs of the selected script: tick 'List' for the "
            "arguments given several values (one job each).")

    def make_bar(self, tip):
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setFixedHeight(util.BTN_H - 6)
        bar.setToolTip(tip)
        return bar

    def build_resources(self, panel):
        grid = self.make_group(panel, "Resources")
        # Tabs styled as the main ones
        self.resource_tabs = EqualWidthTabBar()
        self.resource_tabs.setDrawBase(False)
        for index, (title, tip) in enumerate((
                ("Local workstation", "CPU load, memory and GPU use of this "
                 "computer."),
                ("Cluster", "Availability of the cluster, your jobs and "
                 "those of each user (connect first)."))):
            self.resource_tabs.addTab(title)
            self.resource_tabs.setTabToolTip(index, tip)
        self.resource_tabs.currentChanged.connect(self.show_resources_page)
        grid.addWidget(self.resource_tabs, 0, 0, 1, 2)
        self.resource_pages = QStackedWidget()
        grid.addWidget(self.resource_pages, 1, 0, 1, 2)
        page = QWidget()
        local = QGridLayout(page)
        local.setContentsMargins(0, 0, 0, 0)
        local.setColumnMinimumWidth(0, LABEL_W)
        local.setColumnStretch(1, 1)
        self.lbl_cpu_info = QLabel("-")
        self.bar_load = self.make_bar(
            "Load of the CPU cores (1-minute load average / cores).")
        self.bar_memory = self.make_bar("Memory used (not available).")
        for row, (label, widget) in enumerate((
                ("CPU", self.lbl_cpu_info), ("Load", self.bar_load),
                ("Memory", self.bar_memory))):
            local.addWidget(self.make_label(label), row, 0)
            local.addWidget(widget, row, 1)
        self.resources_grid = local
        self.gpu_bars = []
        self.resource_pages.addWidget(page)
        page = QWidget()
        cluster = QGridLayout(page)
        cluster.setContentsMargins(0, 0, 0, 0)
        cluster.setColumnMinimumWidth(0, LABEL_W)
        cluster.setColumnStretch(1, 1)
        self.lbl_cluster = QLabel("Connect to the cluster (Settings).")
        self.lbl_cluster.setWordWrap(True)
        cluster.addWidget(self.lbl_cluster, 0, 0, 1, 2)
        # Availability where the jobs would run (the Device of Settings)
        self.lbl_nodes = QLabel("-")
        self.lbl_nodes.setWordWrap(True)
        self.bar_cluster_cpus = self.make_bar(
            "CPU cores allocated / total, on the usable nodes (not down or "
            "drained) a job would run on (GPU nodes for the GPU device).")
        self.bar_cluster_gpus = self.make_bar(
            "GPUs allocated / total, on the usable nodes.")
        self.bar_cluster_memory = self.make_bar(
            "Memory allocated / total, on the usable nodes.")
        for row, (label, widget) in enumerate((
                ("Nodes", self.lbl_nodes), ("CPUs", self.bar_cluster_cpus),
                ("GPUs", self.bar_cluster_gpus),
                ("Memory", self.bar_cluster_memory)), 1):
            cluster.addWidget(self.make_label(label), row, 0)
            cluster.addWidget(widget, row, 1)
        cluster.addWidget(QLabel("Your jobs"), 5, 0, 1, 2)
        self.my_queue_table = small_table(
            MY_QUEUE_COLUMNS, 4, "Your jobs on the cluster, running first: "
            "the name of the job in this job list if it is one of them; "
            "elapsed time (running) or estimated start (pending, from the "
            "scheduler).")
        cluster.addWidget(self.my_queue_table, 6, 0, 1, 2)
        cluster.addWidget(QLabel("All users"), 7, 0, 1, 2)
        self.users_table = small_table(
            USER_COLUMNS, 6, "Jobs of each user: running, pending, and the "
            "CPUs and GPUs of the running ones; you are in bold.")
        cluster.addWidget(self.users_table, 8, 0, 1, 2)
        self.lbl_cluster_updated = QLabel("")
        self.lbl_cluster_updated.setStyleSheet("color: gray;")
        cluster.addWidget(self.lbl_cluster_updated, 9, 0, 1, 2)
        # Fit the width of the panel: the name columns stretch
        for table, stretch in ((self.my_queue_table, 1),
                               (self.users_table, 0)):
            table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            table.setSizePolicy(QSizePolicy.Ignored,
                                table.sizePolicy().verticalPolicy())
            header = table.horizontalHeader()
            header.setMinimumSectionSize(30)
            header.setStretchLastSection(False)
            if stretch:
                # Your jobs: the name takes the room left
                header.setSectionResizeMode(QHeaderView.ResizeToContents)
                header.setSectionResizeMode(stretch, QHeaderView.Stretch)
            else:
                header.setSectionResizeMode(QHeaderView.Stretch)
        for bar in (self.bar_cluster_cpus, self.bar_cluster_gpus,
                    self.bar_cluster_memory):
            bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_nodes.setSizePolicy(QSizePolicy.Ignored,
                                     QSizePolicy.Preferred)
        cluster.setRowStretch(10, 1)
        self.resource_pages.addWidget(page)

    # Right: toolbar, jobs, details
    def make_tool(self, text, tip, callback=None):
        button = SampleButton(text, TOOL_TEXTS)
        button.setFixedHeight(util.BTN_H)
        button.setToolTip(tip)
        if callback is not None:
            button.clicked.connect(lambda _c=False: callback())
        return button

    def build_right_panel(self, layout):
        right = QVBoxLayout()
        right.setSpacing(util.UI_SPACING_M)
        bar = QHBoxLayout()
        bar.setSpacing(util.UI_SPACING_ML)
        tools = (
            ("Add job...", "Add a job: a workflow applied to one scan. "
             + SCAN_RULE_TIP + " Other data: set the paths yourself.",
             self.add_job),
            ("Batch add...", "Add jobs: a workflow applied to several scans "
             "(numbers, or a scan list: the CSV of centers of Center "
             "finding). " + SCAN_RULE_TIP + " Not for arbitrary files.",
             self.batch_add),
            ("Remove", "Remove the selected jobs from the list "
             "(their run folders are kept).", self.remove_jobs),
            ("Run selected", "Run the selected jobs: on the "
             "cluster if connected, else on this computer.",
             self.run_selected),
            ("Run all", "Run all the draft jobs.", self.run_all),
            ("Cancel", "Stop the selected jobs: running ones "
             "end cleanly (killed after 30 s if needed), queued ones go "
             "back to draft, Slurm jobs are cancelled.", self.cancel_jobs),
            ("Retry", "Run the selected failed or cancelled "
             "jobs again, in new run folders.", self.retry_jobs),
            "stretch",
        )
        self.tool_buttons = {}
        for tool in tools:
            if tool is None:
                bar.addSpacing(util.UI_SPACING_L)
            elif tool == "stretch":
                bar.addStretch(1)
            else:
                text, tip, callback = tool
                self.tool_buttons[text] = self.make_tool(text, tip, callback)
                bar.addWidget(self.tool_buttons[text])
        self.btn_job_list = self.make_tool(
            "Job list", "The file of the job list (saved after every "
            "change, reopened at start): new, open, save as.")
        bar.addWidget(self.btn_job_list)
        self.btn_refresh = self.make_tool(
            "Refresh", "Check the jobs now (processes, Slurm states, "
            "progress).", self.refresh_jobs)
        bar.addWidget(self.btn_refresh)
        right.addLayout(bar, 0)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        self.table = QTableWidget(0, len(JOB_COLUMNS))
        self.table.setHorizontalHeaderLabels(JOB_COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.job_menu)
        self.table.verticalHeader().setDefaultSectionSize(util.BTN_H - 2)
        header = self.table.horizontalHeader()
        for col in range(len(JOB_COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.Interactive)
        for col in (COL_ID, COL_TARGET, COL_ELAPSED, COL_JOB_ID):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        # One line per job (wrapping would break the paths)
        self.table.setWordWrap(False)
        self.path_delegate = LeftElideDelegate(self.table)
        for col in (COL_DATA, COL_OUTPUT):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
            self.table.setItemDelegateForColumn(col, self.path_delegate)
        for col, width in ((COL_NAME, 120), (COL_WORKFLOW, 150),
                           (COL_STATUS, 110), (COL_PROGRESS, 100)):
            self.table.setColumnWidth(col, width)
        self.table.setToolTip(
            "Jobs: a dataset with a snapshot of a workflow's parameters. "
            "Select several jobs (Ctrl/Shift+click) to act on them; the "
            "details of the selected job are below. Right click: Mark as "
            "failed, for jobs that can't be followed any more.")
        splitter.addWidget(self.table)
        splitter.addWidget(self.build_details())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        right.addWidget(splitter, 1)
        layout.addLayout(right, 1)

    def build_preview(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        glw = self.make_plot_widget()
        self.p_preview = self.add_plot(glw, 0, 0, "", "X (pixel)",
                                       "Y (pixel)", image=True)
        layout.addWidget(glw, 1)
        self.slider_preview = SliderRow("Image", "Images of the job's "
                                        "output (refreshed while it runs).")
        layout.addWidget(self.slider_preview, 0)
        return page

    def build_details(self):
        box = QGroupBox()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(util.UI_MARGIN_M, util.UI_MARGIN_M,
                                  util.UI_MARGIN_M, util.UI_MARGIN_M)
        head = QHBoxLayout()
        self.lbl_details = QLabel("Job details")
        head.addWidget(self.lbl_details)
        head.addStretch(1)
        layout.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(util.UI_SPACING_L)
        self.detail_tabs = QTabWidget()
        self.detail_tabs.setTabBar(EqualWidthTabBar())
        self.param_table = ParamTable()
        self.param_table.setToolTip(
            "Parameters of the job (a snapshot of its workflow, with its "
            "dataset): double-click a value to edit it (jobs not running). "
            "Tooltips give the keys.")
        self.text_resources = QPlainTextEdit()
        self.text_resources.setReadOnly(True)
        self.text_log = QPlainTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setMaximumBlockCount(5000)
        self.text_command = QPlainTextEdit()
        self.text_command.setReadOnly(True)
        self.preview_page = self.build_preview()
        for widget, title in ((self.param_table, "Parameters"),
                              (self.text_resources, "Resources"),
                              (self.text_log, "Log"),
                              (self.text_command, "Command"),
                              (self.preview_page, "Preview")):
            self.detail_tabs.addTab(widget, title)
        body.addWidget(self.detail_tabs, 1)

        layout.addLayout(body, 1)
        return box

    def build_bottom_bar(self, layout):
        row = QHBoxLayout()
        row.setSpacing(util.UI_SPACING_L)
        self.lbl_summary = QLabel("No jobs.")
        row.addWidget(self.lbl_summary)
        row.addStretch(1)
        self.lbl_list_path = QLabel("")
        self.lbl_list_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.lbl_list_path)
        row.addSpacing(util.UI_SPACING_L)
        self.check_auto_refresh = QCheckBox("Auto-refresh")
        self.check_auto_refresh.setChecked(True)
        self.check_auto_refresh.setToolTip(
            "Poll the Slurm jobs (sacct), the cluster view and the preview "
            "every interval. Local jobs are always followed.")
        self.spin_refresh = QSpinBox()
        self.spin_refresh.setRange(5, 600)
        self.spin_refresh.setValue(20)
        self.spin_refresh.setSuffix(" s")
        self.spin_refresh.setToolTip("Interval of the automatic refresh.")
        row.addWidget(self.check_auto_refresh)
        row.addWidget(self.spin_refresh)
        layout.addLayout(row, 0)
