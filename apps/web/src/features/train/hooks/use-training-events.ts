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
    "ping",
];

// Maximum delay between reconnect attempts (ms).
const MAX_RECONNECT_DELAY_MS = 30_000;

interface UseTrainingEventsOptions {
    onEvent: (event: TrainEvent) => void;
    /** Called each time a new SSE connection is successfully opened (including the first). */
    onReconnect?: () => void;
}

export function useTrainingEvents({ onEvent, onReconnect }: UseTrainingEventsOptions) {
    const callbackRef = useRef(onEvent);
    const reconnectCallbackRef = useRef(onReconnect);
    // Track the highest event id we have successfully processed so we can
    // resume from that point after a reconnect instead of replaying the full
    // history from the server deque.
    const lastEventIdRef = useRef<number>(0);

    useEffect(() => {
        callbackRef.current = onEvent;
    }, [onEvent]);

    useEffect(() => {
        reconnectCallbackRef.current = onReconnect;
    }, [onReconnect]);

    useEffect(() => {
        let source: EventSource | null = null;
        let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
        let reconnectDelay = 1_000;
        let destroyed = false;

        function connect() {
            if (destroyed) return;

            const url = apiUrl(
                `/api/train/events?last_event_id=${lastEventIdRef.current}`,
            );
            source = new EventSource(url);

            // Successful connection — reset backoff and notify caller so it can
            // re-fetch a clean REST snapshot (avoids stale state after reconnect).
            source.addEventListener("open", () => {
                reconnectDelay = 1_000;
                reconnectCallbackRef.current?.();
            });

            const handler = (event: MessageEvent) => {
                if (!event.data || event.data === "{}") return;
                try {
                    const parsed = JSON.parse(event.data) as TrainEvent;
                    // Advance our cursor so the next reconnect starts from here.
                    if (typeof parsed.id === "number" && parsed.id > lastEventIdRef.current) {
                        lastEventIdRef.current = parsed.id;
                    }
                    callbackRef.current(parsed);
                } catch {
                    // Ignore malformed frames.
                }
            };

            EVENT_NAMES.forEach((name) => source!.addEventListener(name, handler));

            // On error (network drop, server restart, etc.) close and reconnect
            // with exponential back-off.
            source.addEventListener("error", () => {
                if (destroyed) return;
                source?.close();
                source = null;
                reconnectTimer = setTimeout(() => {
                    reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_DELAY_MS);
                    connect();
                }, reconnectDelay);
            });
        }

        connect();

        return () => {
            destroyed = true;
            if (reconnectTimer !== null) clearTimeout(reconnectTimer);
            source?.close();
        };
    }, []);
}
