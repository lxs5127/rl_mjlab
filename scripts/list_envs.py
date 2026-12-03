"""Script to list Go2 environments."""

import tyro
from prettytable import PrettyTable

from mjlab import TYRO_FLAGS
from src.tasks import list_go2_tasks


def list_environments(keyword: str | None = None):
  """List registered Go2 environments.

  Args:
    keyword: Optional filter to only show environments containing this keyword.
  """
  table = PrettyTable(["#", "Task ID"])
  table.title = "Available Go2 Environments"
  table.align["Task ID"] = "l"

  idx = 0
  for task_id in list_go2_tasks():
    try:
      # Optionally filter by keyword.
      if keyword and keyword.lower() not in task_id.lower():
        continue

      table.add_row([idx + 1, task_id])
      idx += 1
    except Exception:
      continue

  print(table)
  if idx == 0:
    msg = "[INFO] No tasks matched"
    if keyword:
      msg += f" keyword '{keyword}'"
    print(msg)
  return idx


def main():
  return tyro.cli(list_environments, config=TYRO_FLAGS)


if __name__ == "__main__":
  main()
