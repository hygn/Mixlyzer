from dataclasses import dataclass
import numpy as np
from core.workflows.event_bus import EventBus

ANALYSIS = "analysis"        # a task's kind: the Workers window's tab it is listed in
TIEUP_LOOKUP = "tieup_lookup"


@dataclass
class task():
    taskid: int
    songname: str
    status: str
    progress: float
    kind: str = ANALYSIS
    waiting: bool = False    # its last update said it waits its turn (else it is being worked on: shown by Workers)

class taskmanager():
    def __init__(self, bus: EventBus):
        self.tasks = {}          # a task's id -> the task (an id is free while not in it: one lookup, not a list's walk)
        self.bus = bus
    def addtask(self, songname:str, status:str, progress:float, send_sig:bool=True,
                kind: str = ANALYSIS) -> task:
        tid = np.random.randint(low=0, high=int(2**31-1))
        while tid in self.tasks:
            tid = np.random.randint(low=0, high=int(2**31-1))
        tasktoadd = task(
            taskid=tid,
            songname=songname,
            status=status,
            progress=progress,
            kind=kind,
        )
        self.tasks.update({tid:tasktoadd})
        if send_sig:
            self.bus.sig_task_created.emit(tid, tasktoadd)
        return tasktoadd
    
    def updatetask(self, tid:int, status:str, progress:float, send_sig:bool=True, waiting: bool = False) -> task:
        """``waiting``: the task waits its turn (an update without it: the task is being worked on)."""
        self.tasks[tid].status = status
        self.tasks[tid].progress = progress
        self.tasks[tid].waiting = waiting
        if send_sig:
            self.bus.sig_task_progress.emit(tid, progress, status)
        return self.tasks[tid]
    
    def rmtask(self, tid:int, err:str = None, send_sig:bool=True) -> None:
        self.tasks.pop(tid)
        if send_sig:
            self.bus.sig_task_finished.emit(tid, err)
