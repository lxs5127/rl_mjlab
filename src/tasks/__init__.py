from mjlab.tasks.registry import list_tasks
from mjlab.utils.lab_api.tasks.importer import import_packages

_BLACKLIST_PKGS = ["utils", ".mdp"]

import_packages(__name__, _BLACKLIST_PKGS)


def list_go2_tasks() -> list[str]:
  """Return this project's Go2 tasks from the shared mjlab registry."""
  return [task_id for task_id in list_tasks() if task_id.startswith("Unitree-GO2-")]
