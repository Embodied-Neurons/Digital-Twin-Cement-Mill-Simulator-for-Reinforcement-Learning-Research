import json
import math
from pathlib import Path

from .parameters import MAX_HARDNESS, MIN_HARDNESS


DEFAULT_HARDNESS_SCHEDULE = Path(__file__).with_name("hardnessData.json")


class HardnessController:
    fields = ("start_time", "end_time", "start_hardness", "end_hardness")

    def __init__(self, initial_hardness, hardness_data_path=DEFAULT_HARDNESS_SCHEDULE, *, schedule=None):
        self.initial_hardness = initial_hardness
        if schedule is None and hardness_data_path is not None:
            with open(hardness_data_path, encoding="utf-8-sig") as source:
                data = json.load(source)
            if not isinstance(data, dict) or not isinstance(data.get("shift_schedule"), list):
                raise ValueError("The schedule file must contain a shift_schedule list.")
            schedule = data["shift_schedule"]

        try:
            self.segments = [
                tuple(float(segment[field]) for field in self.fields)
                for segment in ([] if schedule is None else schedule)
            ]
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Each grinding resistance segment needs start and end times and values.") from error
        self.segments.sort(key=lambda segment: segment[0])

        previous_end = 0.0
        for start, end, first, last in self.segments:
            if not (math.isfinite(start) and math.isfinite(end) and previous_end <= start <= end):
                raise ValueError("Grinding resistance segments need finite, non-negative times and must not overlap.")
            if not (MIN_HARDNESS <= first <= MAX_HARDNESS and MIN_HARDNESS <= last <= MAX_HARDNESS):
                raise ValueError("Scheduled grinding resistance must be between 0.5 and 2.")
            previous_end = end

    def get_hardness(self, t) -> float:
        hardness = self.initial_hardness

        for start_t, end_t, start_hardness, end_hardness in self.segments:
            if t < start_t:
                return hardness

            if start_t <= t <= end_t:
                if end_t == start_t:
                    return end_hardness

                ratio = (t - start_t) / (end_t - start_t)
                return start_hardness + ratio * (end_hardness - start_hardness)

            hardness = end_hardness

        return hardness
