import { useEffect, useRef } from "react";

import { apiUrl } from "@/shared/lib/http";
import type { TrainEvent } from "@/shared/lib/types";

const EVENT_NAMES = [
  "state",
  "control",
  "log",
  "step",
  "epoch_start",
  "epoch_end",
  "paused",
  "stopped",
  "completed",
  "error",
];

export function useTrainingEvents(onEvent: (event: TrainEvent) => void) {
  const callbackRef = useRef(onEvent);

  useEffect(() => {
    callbackRef.current = onEvent;
  }, [onEvent]);

  useEffect(() => {
    const source = new EventSource(apiUrl("/api/train/events"));

    const handler = (event: MessageEvent) => {
      if (!event.data) {
        return;
      }
      try {
        const parsed = JSON.parse(event.data) as TrainEvent;
        callbackRef.current(parsed);
      } catch {
        // Ignore malformed events from broken connections.
      }
    };

    EVENT_NAMES.forEach((name) => source.addEventListener(name, handler));

    return () => {
      EVENT_NAMES.forEach((name) => source.removeEventListener(name, handler));
      source.close();
    };
  }, []);
}
