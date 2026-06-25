import { useEffect, useRef } from "react";

import type { JobEvent } from "@/shared/lib/types";
import { projectJobEventsUrl } from "@/features/project/lib/project-api";

interface UseProjectJobEventsOptions {
    onEvent: (event: JobEvent) => void;
    onReconnect?: () => void;
}

export function useProjectJobEvents({ onEvent, onReconnect }: UseProjectJobEventsOptions) {
    const lastEventIdRef = useRef(0);

    useEffect(() => {
        let closed = false;
        let source: EventSource | null = null;

        const connect = () => {
            if (closed) return;
            source = new EventSource(projectJobEventsUrl(lastEventIdRef.current));
            onReconnect?.();

            const handle = (event: MessageEvent) => {
                try {
                    const payload = JSON.parse(event.data) as JobEvent;
                    lastEventIdRef.current = payload.id;
                    onEvent(payload);
                } catch {
                    // Les pings SSE ne contiennent pas toujours un état métier.
                }
            };

            source.addEventListener("state", handle);
            source.addEventListener("log", handle);
            source.addEventListener("error", handle);
            source.onerror = () => {
                source?.close();
                if (!closed) window.setTimeout(connect, 1500);
            };
        };

        connect();
        return () => {
            closed = true;
            source?.close();
        };
    }, [onEvent, onReconnect]);
}
