import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

from fibsem.cancellation import raise_if_cancelled
from fibsem.microscope import FibsemMicroscope
from fibsem.milling import setup_milling
from fibsem.milling.base import (
    FibsemMillingStage,
    MillingStrategy,
    MillingStrategyConfig,
    MillingStrategyResult,
)
from fibsem.milling.progress import MillingProgress, MillingProgressStatus
from fibsem.services.milling import report_progress

logger = logging.getLogger(__name__)


@dataclass
class StandardMillingConfig(MillingStrategyConfig):
    """Configuration for standard milling strategy"""

    pass


class StandardMillingStrategy(MillingStrategy[StandardMillingConfig]):
    """Basic milling strategy that mills continuously until completion"""

    name: str = "Standard"
    fullname: str = "Standard Milling"
    config_class = StandardMillingConfig

    def run(
        self,
        microscope: FibsemMicroscope,
        stage: FibsemMillingStage,
        stop_event: Optional[threading.Event] = None,
    ) -> MillingStrategyResult:
        """Mill the stage's patterns once through; says which pattern it
        milled."""
        logger.info(f"Running {self.name} Milling Strategy for {stage.name}")
        setup_milling(microscope, milling_stage=stage, stop_event=stop_event)

        microscope.milling.draw(stage.define_patterns())

        estimated_time = microscope.milling.estimate_time()["seconds"]
        logger.info(f"Estimated time for {stage.name}: {estimated_time:.2f} seconds")

        # The strategy's own words. This used to carry no `state` at all, so it matched
        # no branch in any of the three consumers and rendered nowhere -- the one
        # message a strategy sends was precisely the one that was dropped. A consumer
        # keeps it standing across the messageless ticks that follow, which is what a
        # *delegating* strategy needs: `run_milling` below hands the loop to a backend
        # that has no idea what this strategy calls itself.
        report_progress(
            microscope,
            MillingProgress(
                status=MillingProgressStatus.STAGE_UPDATE,
                message=f"Running {stage.name}...",
                stage_name=stage.name,
                start_time=time.time(),
                estimated_time=estimated_time,
            ),
        )

        raise_if_cancelled(stop_event)  # last chance before the beam starts
        microscope.milling.run(stop_event=stop_event)
        return MillingStrategyResult(facts={"Pattern": stage.pattern.name})
