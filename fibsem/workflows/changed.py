"""What `AppSession.changed` names, so the code below the app that edits an
experiment can name what it changed. The last three are the open experiment
edited where no widget drew the edit (the App Server): whoever draws it
redraws."""

MICROSCOPE = "microscope"
EXPERIMENT = "experiment"
PROTOCOL = "protocol"
GRID_RECORDS = "grid_records"
# With what the edit was: its level, item_name, task_name and result.
CONFIG = "config"

__all__ = ["CONFIG", "EXPERIMENT", "GRID_RECORDS", "MICROSCOPE", "PROTOCOL"]
